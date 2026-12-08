"""Rebuild the frozen June teaching protocol without computing evaluation labels."""
import argparse
import json
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path

from development_check import RUN, sha
from run import check_protocol, save, starter_at
from run_submission_centroid import DEV_HASH, STARTER_HASH, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--starter', type=Path, required=True)
    args = parser.parse_args()
    output = RUN / 'protocol.json'
    require(not output.exists(), f'Choose a clean checkout: {output} already exists')
    require(sha(args.starter / 'starter.py') == STARTER_HASH, 'Unexpected course starter')
    starter = starter_at(args.starter)
    cutoff = '2021-06-01'
    assets = starter.latest_before(args.data / 'asset_information.csv', 'ISIN', cutoff)
    profiles = starter.latest_before(args.data / 'customer_information.csv', 'customerID', cutoff)
    priced = {r['ISIN'] for r in starter.rows(args.data / 'close_prices.csv')
              if r['timestamp'][:10] < cutoff and float(r['closePrice']) > 0}
    eligible = sorted(assets.keys() & priced)
    history = {uid: True for uid, events in starter.scan_recent_events(args.data, cutoff, set(eligible)).items()
               if any(kind == 'Buy' for _, _, kind in events)}
    protocol = {
        'teaching_defaults_not_official_grading_protocol': True,
        'cutoff': cutoff,
        'end_exclusive': (date.fromisoformat(cutoff) + timedelta(days=30)).isoformat(),
        'users': starter.select_users(profiles, history, 'warm', 100, None),
        'cohort_selection': 'warm', 'eligible_assets': eligible, 'exclude_seen': False,
        'candidate_count': 50, 'k': 10,
        'empty_truth_policy': 'zero in primary mean; nonempty mean also reported',
        'initial_positions': 'excluded', 'duplicate_policy': 'exact full rows only',
        'profile_use': 'display only in classical baselines',
        'asset_feature_fields': ['assetCategory', 'assetSubCategory', 'sector', 'industry', 'marketID'],
        'source_sha256': {name: sha(args.data / name) for name in (
            'transactions.csv', 'asset_information.csv', 'customer_information.csv', 'close_prices.csv')},
    }
    protocol['protocol_hash'] = sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    require(protocol['protocol_hash'] == DEV_HASH, 'Reconstructed protocol does not match the development freeze')
    check_protocol(protocol)
    output.parent.mkdir(parents=True, exist_ok=True)
    save(output, protocol)
    print(f'{output}: {DEV_HASH}')


if __name__ == '__main__':
    main()
