"""Translate an official FAR-Trans final package into a ranking-only protocol."""
import argparse
import json
import shlex
import sys
from datetime import date
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from development_check import RUN, sha
from run import check_protocol, load, starter_at
from run_submission_centroid import DEV_HASH, GSB_V2_PROTOCOL_ID, OFFICIAL_USER_COUNTS, STARTER_HASH, require

GSB_V2_PROTOCOL_HASH = '6bd2b7ef52c4e213f82537c73247e8d920ffcaa8430bff7153015ec23ea764a9'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'package', 'data', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    protocol_file = args.package / 'protocol.json'
    official = load(protocol_file)
    protocol_hash = sha(protocol_file)
    protocol_id = GSB_V2_PROTOCOL_ID if official.get('protocol_id') == GSB_V2_PROTOCOL_ID else None
    archive_root = 'FAR_Trans_FKN_Final'
    reference_file = 'reference_metrics/encoder.json'
    if protocol_id == GSB_V2_PROTOCOL_ID:
        require(protocol_hash == GSB_V2_PROTOCOL_HASH, 'Unexpected GSB v2 protocol checksum')
        archive_root = 'FAR_Trans_GSB_Final_433_v2'
        reference_file = 'reference_metrics/result.json'
    starter_dir = args.package / 'far_trans_starter'
    user_file = args.package / official['users_file']
    with ZipFile(args.archive) as archive:
        for path in (protocol_file, user_file, starter_dir / 'starter.py', args.package / 'fkn_final_evaluate.py',
                     args.package / reference_file):
            member = path.relative_to(args.package).as_posix()
            require(path.read_bytes() == archive.read(f'{archive_root}/{member}'),
                    f'Extracted package differs from archive: {member}')
    require(sha(starter_dir / 'starter.py') == STARTER_HASH, 'Unexpected starter')
    require(sha(user_file) == official['users_sha256'], 'User checksum mismatch')
    require(all(sha(args.data / name) == expected for name, expected in official['source_sha256'].items()),
            'Source data checksum mismatch')
    users = user_file.read_text(encoding='utf-8').splitlines()
    require(len(users) == len(set(users)) == official['users'] == OFFICIAL_USER_COUNTS[protocol_id],
            'Invalid official users')
    dev = load(RUN / 'protocol.json')
    check_protocol(dev)
    require(dev['protocol_hash'] == DEV_HASH, 'Development protocol does not match the freeze')
    dev_start, dev_end = (date.fromisoformat(dev[key]) for key in ('cutoff', 'end_exclusive'))
    official_start, official_end = (date.fromisoformat(official[key]) for key in ('cutoff', 'end_exclusive'))
    require(dev_start < dev_end <= official_start < official_end,
            'Development evaluation must end before official evaluation starts')
    development_overlap = len(set(users) & set(dev['users']))
    require(official['repeat_allowed'] is True and official['k'] == 10 and official['cohort'] == 'warm',
            'Unsupported official ranking policy')
    cutoff = official['cutoff']
    starter = starter_at(starter_dir)
    assets = starter.latest_before(args.data/'asset_information.csv', 'ISIN', cutoff)
    priced = {r['ISIN'] for r in starter.rows(args.data/'close_prices.csv')
              if r['timestamp'][:10] < cutoff and float(r['closePrice']) > 0}
    eligible = sorted(assets.keys() & priced)
    require(len(eligible) == official['eligible_assets'] == 785, 'Eligible universe count mismatch')
    profiles = starter.latest_before(args.data/'customer_information.csv', 'customerID', cutoff)
    require(set(users) <= profiles.keys(), 'Unknown pre-cutoff user')
    ranking_protocol = dict(cutoff=cutoff, users=users, eligible_assets=eligible, k=official['k'], exclude_seen=False)
    if protocol_id is not None:
        ranking_protocol['protocol_id'] = protocol_id
    with args.output.open('x') as out:
        json.dump(ranking_protocol, out, indent=2)
        out.write('\n')
    receipt = {'command': shlex.join(sys.orig_argv), 'cwd': str(Path.cwd()),
               'archive_sha256': sha(args.archive), 'official_protocol_sha256': protocol_hash,
               'official_user_file_sha256': sha(user_file), 'ranking_protocol_sha256': sha(args.output),
               'source_sha256': official['source_sha256'], 'development_protocol_hash': DEV_HASH,
               'development_evaluation_window': {'cutoff': dev['cutoff'], 'end_exclusive': dev['end_exclusive']},
               'official_evaluation_window': {'cutoff': cutoff, 'end_exclusive': official['end_exclusive']},
               'users': len(users), 'development_overlap': development_overlap, 'eligible_assets': len(eligible),
               'preparation_seconds': perf_counter() - start}
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
