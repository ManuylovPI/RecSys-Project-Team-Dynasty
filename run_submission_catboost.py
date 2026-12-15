"""Generate GSB v2 predictions with the frozen repeat-buy CatBoost model."""

import argparse
import csv
import json
import math
import shlex
import subprocess
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from catboost import CatBoostRanker, Pool

import run_repeat_buy_catboost as repeat_buy


ROOT = Path(__file__).resolve().parent
FREEZE_PATH = ROOT / 'GSB_V2_CATBOOST_FREEZE.json'
USER_COUNT = 433
ASSET_COUNT = 785
TOP_K = repeat_buy.TOP_K
CSV_HEADER = ('method', 'user_id', 'rank', 'ISIN')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_inputs(freeze, data):
    inputs = {}
    for name, frozen in freeze['inputs'].items():
        path = ROOT / frozen['path']
        digest = repeat_buy.sha256(path)
        if 'sha256' in frozen and digest != frozen['sha256']:
            raise ValueError(f'Frozen {name} checksum mismatch: {path}')
        inputs[name] = {'path': str(path), 'sha256': digest}

    protocol = read_json(inputs['ranking_protocol']['path'])
    receipt = read_json(inputs['ranking_receipt']['path'])
    training = read_json(inputs['training_config']['path'])
    development = read_json(inputs['development_run_config']['path'])
    if inputs['ranking_protocol']['sha256'] != receipt['ranking_protocol_sha256']:
        raise ValueError('Ranking protocol checksum differs from the preparation receipt')
    if (protocol['protocol_id'] != freeze['protocol_id'] or protocol['cutoff'] != freeze['cutoff']
            or protocol['cutoff'] != receipt['official_evaluation_window']['cutoff']
            or protocol['k'] != TOP_K or protocol['exclude_seen'] is not False):
        raise ValueError('Unexpected GSB v2 ranking policy')
    for key, receipt_key, count in (('users', 'users', USER_COUNT), ('eligible_assets', 'eligible_assets', ASSET_COUNT)):
        values = protocol[key]
        if (not isinstance(values, list) or not all(isinstance(value, str) and value for value in values)
                or len(values) != count or len(set(values)) != count or receipt[receipt_key] != count):
            raise ValueError(f'Invalid GSB v2 {key}, expected {count} distinct entries')

    if inputs['model']['sha256'] != development['model']['sha256']:
        raise ValueError('Model checksum differs from the 60-day development run config')
    if tuple(training['features']) != repeat_buy.FEATURES or tuple(development['model']['features']) != repeat_buy.FEATURES:
        raise ValueError('Training and development configs must use the frozen repeat-buy feature schema')
    sources = {name: repeat_buy.sha256(data / name) for name in repeat_buy.DATA_FILES}
    if sources != receipt['source_sha256']:
        raise ValueError('FAR-Trans source checksums differ from the ranking receipt')
    if sources != training['source_sha256'] or sources != development['source_sha256']:
        raise ValueError('FAR-Trans source checksums differ from the model development runs')

    code = {'generator': repeat_buy.sha256(Path(__file__)), 'starter': repeat_buy.STARTER_SHA256,
            'catboost_experiment': repeat_buy.sha256(Path(repeat_buy.__file__))}
    if any(code[key] != development['code_sha256'][key] for key in ('starter', 'catboost_experiment')):
        raise ValueError('Starter or CatBoost feature code differs from the 60-day development run config')
    provenance = {'inputs': inputs, 'source_sha256': sources, 'code_sha256': code,
                  'official_protocol_sha256': receipt['official_protocol_sha256'],
                  'official_user_file_sha256': receipt['official_user_file_sha256']}
    return protocol, provenance


def rank_users(starter, model, protocol, events):
    users, eligible, cutoff = protocol['users'], protocol['eligible_assets'], protocol['cutoff']
    universe = set(eligible)
    history = {uid: Counter(isin for _, isin, kind in rows if kind == 'Buy') for uid, rows in events.items()}
    popularity = starter.popularity_scores(history, eligible)
    contexts = {uid: {'eligible_asset_ids': eligible} for uid in users}
    candidates = starter.recency_rankings(contexts, popularity, events, k=repeat_buy.CANDIDATE_COUNT)
    baseline = starter.recency_rankings(contexts, popularity, events, k=TOP_K)
    cutoff_date = date.fromisoformat(cutoff)
    features, candidate_lists, fillers = [], {}, {}
    for uid in users:
        order = candidates[uid]['latest_buy']
        unique = set(order)
        if (len(order) != repeat_buy.CANDIDATE_COUNT or len(unique) != len(order)
                or not unique <= universe or order[:TOP_K] != baseline[uid]['latest_buy']):
            raise ValueError(f'Invalid Latest Buy candidates for {uid}')
        candidate_lists[uid] = order
        fillers[uid] = unique - history.get(uid, {}).keys()
        features.extend(repeat_buy.candidate_features(cutoff_date, order, events.get(uid, ())))

    threads = repeat_buy.MODEL_PARAMS['thread_count']
    pool = Pool(features, feature_names=list(repeat_buy.FEATURES), thread_count=threads)
    scores = model.predict(pool, thread_count=threads)
    if len(scores) != len(features) or not all(math.isfinite(score) for score in scores):
        raise ValueError('Invalid CatBoost scores')

    rankings = {}
    offset = 0
    for uid, order in candidate_lists.items():
        end = offset + len(order)
        scored = zip(order, scores[offset:end], strict=True)
        # Stable sorting preserves Latest Buy order when CatBoost scores tie.
        rankings[uid] = [isin for isin, _ in sorted(scored, key=lambda row: -row[1])[:TOP_K]]
        offset = end
    selected_fill = {uid: fillers[uid].intersection(rankings[uid]) for uid in users}
    fill_counts = {'candidate_slots': sum(map(len, fillers.values())),
                   'users_with_candidate_fill': sum(bool(items) for items in fillers.values()),
                   'prediction_rows_from_fill': sum(map(len, selected_fill.values())),
                   'users_with_fill_in_predictions': sum(bool(items) for items in selected_fill.values()),
                   'users_without_pre_cutoff_eligible_buys': sum(not history.get(uid) for uid in users)}
    return rankings, fill_counts


def write_predictions(path, method, users, rankings):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(CSV_HEADER)
        for uid in users:
            writer.writerows((method, uid, rank, isin) for rank, isin in enumerate(rankings[uid], 1))


def validate_predictions(path, method, users, eligible):
    universe = set(eligible)
    with path.open(encoding='utf-8', newline='') as stream:
        rows = csv.reader(stream)
        if tuple(next(rows, ())) != CSV_HEADER:
            raise ValueError('Unexpected predictions header')
        for uid in users:
            seen = set()
            for rank in range(1, TOP_K + 1):
                row = next(rows, [])
                if len(row) != 4 or row[:3] != [method, uid, str(rank)]:
                    raise ValueError(f'Expected {method}, user {uid}, rank {rank}')
                isin = row[3]
                if isin not in universe or isin in seen:
                    raise ValueError(f'Ineligible or repeated ISIN for {uid}: {isin}')
                seen.add(isin)
        if next(rows, None) is not None:
            raise ValueError('Unexpected extra prediction rows')
    return len(users) * TOP_K


def git_version():
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=normal'], cwd=ROOT, text=True)
    return {'commit': commit, 'worktree_dirty': bool(status.strip())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Directory with the FAR-Trans CSVs')
    parser.add_argument('--output', type=Path, required=True, help='Fresh directory for the GSB v2 submission')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a fresh output directory')

    freeze = read_json(FREEZE_PATH)
    protocol, provenance = verify_inputs(freeze, args.data)
    version = git_version()
    starter = repeat_buy.load_starter()
    model = CatBoostRanker().load_model(provenance['inputs']['model']['path'])
    if tuple(model.feature_names_) != repeat_buy.FEATURES:
        raise ValueError('Saved model does not match the frozen feature schema')
    events = starter.scan_recent_events(args.data, protocol['cutoff'], set(protocol['eligible_assets']))
    rankings, fill_counts = rank_users(starter, model, protocol, events)

    args.output.mkdir(parents=True)
    predictions = args.output / 'predictions.csv'
    method = freeze['method']
    write_predictions(predictions, method, protocol['users'], rankings)
    count = validate_predictions(predictions, method, protocol['users'], protocol['eligible_assets'])
    manifest = {
        'method': method, 'cutoff': protocol['cutoff'], 'protocol_id': protocol['protocol_id'],
        'users': USER_COUNT, 'eligible_assets': ASSET_COUNT, 'prediction_rows': count,
        'predictions_path': str(predictions.resolve()), 'predictions_sha256': repeat_buy.sha256(predictions),
        'freeze': {'path': str(FREEZE_PATH), 'sha256': repeat_buy.sha256(FREEZE_PATH)},
        'selection_decision': freeze['decision'],
        'candidate_count': repeat_buy.CANDIDATE_COUNT, 'features': repeat_buy.FEATURES,
        'score_tie_break': 'Original Latest Buy order', 'popularity_fill': fill_counts,
        'prediction_fallbacks': 0, 'prediction_error_policy': 'Abort on invalid CatBoost scores',
        'source_version': version, 'python_version': sys.version, 'catboost_version': repeat_buy.catboost_version,
        'cwd': str(Path.cwd()), 'argv': sys.orig_argv, 'command': shlex.join(sys.orig_argv),
        **provenance,
    }
    repeat_buy.write_json(args.output / 'manifest.json', manifest)
    print(f"Validated {count} prediction rows | SHA-256 {manifest['predictions_sha256']}")
    print(f"Manifest: {args.output / 'manifest.json'}")


if __name__ == '__main__':
    main()
