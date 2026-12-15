"""Rank an explicit frozen cohort without loading evaluation labels."""
import argparse
import csv
import json
import shlex
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from time import perf_counter

from development_check import COMMIT, ROOT, sha
from encoder import FIELDS, TextQueryScorer, asset_text, normalize
from run import check_protocol, load, starter_at

METHOD = 'original_text_cbf_7fields'
DEV_HASH = '50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417'
ENCODER_HASH = 'db7f05f4984d01dd6f895abbe6dc8ba2452cb2c04be67a035215f4da126643d3'
STARTER_HASH = 'c19b21adeb824737d09835fb5b8818e2d310fee83e5af909eaf8897ea1705b24'
GSB_V2_PROTOCOL_ID = 'far-trans-gsb-fkn-final-433-v1'
OFFICIAL_USER_COUNTS = {None: 500, GSB_V2_PROTOCOL_ID: 433}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare_saved(path, rankings):
    saved = {}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['method'] != METHOD:
                continue
            rank = saved.setdefault(row['user_id'], [])
            require(int(row['rank']) == len(rank) + 1, 'Invalid saved ranking order')
            rank.append(row['ISIN'])
    require(saved.keys() == rankings.keys(), 'Saved and regenerated development cohorts differ')
    matches = sum(rankings[uid] == saved[uid] for uid in rankings)
    require(matches == len(rankings), f'Only {matches}/{len(rankings)} development rankings match')
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True,
                        help='Label-free JSON with cutoff, ordered users, eligible_assets, k, and exclude_seen')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--starter', type=Path, required=True, help='Directory holding the pinned teaching starter')
    parser.add_argument('--output', type=Path, required=True, help='Fresh directory for local artifacts')
    parser.add_argument('--regression', type=Path, action='append', default=[],
                        help='Saved development predictions, repeatable; enables development mode')
    args = parser.parse_args()
    require(not args.output.exists(), 'Choose a fresh output directory')
    start = perf_counter()
    encoder_file = ROOT / 'experiments/session2/encoder.py'
    starter_file = args.starter / 'starter.py'
    require(sha(encoder_file) == ENCODER_HASH, 'Published Encoder hash differs')
    require(sha(starter_file) == STARTER_HASH, 'Pinned starter hash differs')
    protocol = load(args.protocol)
    users, eligible, cutoff = protocol['users'], protocol['eligible_assets'], protocol['cutoff']
    require(date.fromisoformat(cutoff).isoformat() == cutoff, 'Use an ISO cutoff date')
    require(protocol['k'] == 10 and protocol['exclude_seen'] is False,
            'The frozen method ranks the full eligible universe with repeats allowed')
    protocol_id = protocol.get('protocol_id')
    require(protocol_id in OFFICIAL_USER_COUNTS, 'Unsupported ranking protocol')
    expected_users = 100 if args.regression else OFFICIAL_USER_COUNTS[protocol_id]
    require(isinstance(users, list) and all(isinstance(u, str) and u for u in users)
            and len(users) == len(set(users)) == expected_users, 'Invalid frozen users')
    require(isinstance(eligible, list) and all(isinstance(i, str) and i for i in eligible)
            and len(eligible) == len(set(eligible)) >= 10, 'Invalid frozen eligible universe')
    if args.regression:
        check_protocol(protocol)
        require(protocol['protocol_hash'] == DEV_HASH, 'Development protocol does not match the freeze')

    starter = starter_at(args.starter)
    metadata_file = args.data / 'asset_information.csv'
    assets = starter.latest_before(metadata_file, 'ISIN', cutoff)
    require(set(eligible) <= assets.keys(), 'Missing pre-cutoff metadata for an eligible asset')
    assets = {isin: assets[isin] for isin in sorted(eligible)}
    events = starter.scan_recent_events(args.data, cutoff, assets)
    history = {uid: Counter(isin for _, isin, kind in rows if kind == 'Buy') for uid, rows in events.items()}
    corpus = {isin: asset_text({f: normalize(asset.get(f)) for f in FIELDS}) for isin, asset in assets.items()}
    scorer = TextQueryScorer(corpus, starter.popularity_scores(history, assets))
    preparation = perf_counter() - start

    t = perf_counter()
    rankings, fallbacks = {}, 0
    no_history = 0
    for uid in users:
        counts = history.get(uid, {})
        ranking, diagnostic = scorer.centroid(counts)
        starter.validate_ranking(ranking, assets)
        rankings[uid] = ranking
        no_history += not counts
        fallbacks += diagnostic['zero_score_popularity_fallback']
    generation = perf_counter() - t
    regressions = {str(path): {'matching_top10_lists': compare_saved(path, rankings), 'sha256': sha(path)}
                   for path in args.regression}
    # Dev only: also confirm the input file identities in the frozen protocol.
    if args.regression:
        require(all(sha(args.data / name) == expected for name, expected in protocol['source_sha256'].items()),
                'Development data files differ from the frozen protocol')

    args.output.mkdir()
    predictions = args.output / 'predictions.csv'
    t = perf_counter()
    with predictions.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
        for uid in users:
            writer.writerows((METHOD, uid, rank, isin) for rank, isin in enumerate(rankings[uid], 1))
    writing = perf_counter() - t
    predictions.chmod(0o444)
    freeze = ROOT / 'SUBMISSION_METHOD_FREEZE.md'
    result = {'mode': 'development_regression' if args.regression else 'prediction_generation',
              'method': METHOD, 'commit_for_encoder': COMMIT, 'cutoff': cutoff,
              'protocol_id': protocol_id, 'python_version': sys.version,
              'users': len(users), 'eligible_assets': len(eligible), 'prediction_rows': 10 * len(users),
              'population_with_no_eligible_buy_history': no_history, 'popularity_fallbacks': fallbacks,
              'preparation_seconds': preparation, 'generation_seconds': generation, 'csv_write_seconds': writing,
              'predictions_sha256': sha(predictions), 'protocol_file_sha256': sha(args.protocol),
              'method_freeze_sha256': sha(freeze), 'runner_sha256': sha(Path(__file__)),
              'encoder_sha256': ENCODER_HASH, 'starter_sha256': STARTER_HASH,
              'inputs': {str(p): sha(p) for p in (metadata_file, args.data / 'transactions.csv')},
              'regressions': regressions, 'cwd': str(Path.cwd()), 'argv': sys.orig_argv,
              'command': shlex.join(sys.orig_argv)}
    receipt = json.dumps(result, indent=2)
    (args.output / 'prediction_freeze.json').write_text(receipt + '\n', encoding='utf-8')
    print(receipt)


if __name__ == '__main__':
    main()
