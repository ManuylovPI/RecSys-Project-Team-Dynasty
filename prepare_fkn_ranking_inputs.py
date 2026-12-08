"""Translate the official FKN package into a ranking-only protocol."""
import argparse
import json
import shlex
import sys
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from development_check import RUN, sha
from run import load, starter_at
from run_submission_centroid import DEV_HASH, STARTER_HASH, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'package', 'data', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    protocol_file = args.package / 'protocol.json'
    official = load(protocol_file)
    starter_dir = args.package / 'far_trans_starter'
    user_file = args.package / official['users_file']
    with ZipFile(args.archive) as archive:
        for path in (protocol_file, user_file, starter_dir/'starter.py', args.package/'fkn_final_evaluate.py',
                     args.package/'reference_metrics/encoder.json'):
            require(path.read_bytes() == archive.read('FAR_Trans_FKN_Final/' + str(path.relative_to(args.package))),
                    f'Extracted package differs from archive: {path.name}')
    require(sha(starter_dir/'starter.py') == STARTER_HASH, 'Unexpected starter')
    require(sha(user_file) == official['users_sha256'], 'User checksum mismatch')
    require(all(sha(args.data / name) == expected for name, expected in official['source_sha256'].items()),
            'Source data checksum mismatch')
    users = user_file.read_text().splitlines()
    require(len(users) == len(set(users)) == official['users'] == 500, 'Invalid official users')
    dev = load(RUN/'protocol.json')
    require(dev['protocol_hash'] == DEV_HASH and not set(users) & set(dev['users']), 'Unexpected development overlap')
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
    with args.output.open('x') as out:
        json.dump(ranking_protocol, out, indent=2)
        out.write('\n')
    receipt = {'command': shlex.join(sys.orig_argv), 'cwd': str(Path.cwd()),
               'archive_sha256': sha(args.archive), 'official_protocol_sha256': sha(protocol_file),
               'official_user_file_sha256': sha(user_file), 'ranking_protocol_sha256': sha(args.output),
               'users': len(users), 'development_overlap': 0, 'eligible_assets': len(eligible),
               'preparation_seconds': perf_counter() - start}
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
