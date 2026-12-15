"""Test Latest Buy and centroid rank fusion on pre-GSB development windows."""

import argparse
import csv
import json
import sys
from datetime import date
from fractions import Fraction
from pathlib import Path
from statistics import fmean

from development_check import ROOT, sha
from encoder import FIELDS, TextQueryScorer, asset_text, normalize
from run import starter_at
from run_submission_centroid import ENCODER_HASH, METHOD, STARTER_HASH, require


DEVELOPMENT_WINDOWS = (('2021-05-01', '2021-06-01'), ('2021-06-01', '2021-07-01'))
HOLDOUT_WINDOW = ('2021-07-01', '2021-08-01')
AUGUST_WINDOW = ('2021-08-01', '2021-09-01')
AUGUST_WEIGHT = Fraction('0.75')
WARM_USERS = 300
TOP_K = 10
RANK_OFFSET = 10
WEIGHTS = tuple(Fraction(weight) for weight in ('0.75', '0.85', '0.95'))
DATA_FILES = ('transactions.csv', 'asset_information.csv', 'customer_information.csv', 'close_prices.csv')


def fusion_name(weight):
    return f'rrf_latest_buy_w{float(weight):.2f}'


def fuse(latest_buy, centroid, weight):
    # Exact fractions keep mathematical ties subject to the ISIN tie-break.
    scores = {isin: weight / (RANK_OFFSET + rank) for rank, isin in enumerate(latest_buy, 1)}
    for rank, isin in enumerate(centroid, 1):
        scores[isin] = scores.get(isin, 0) + (1 - weight) / (RANK_OFFSET + rank)
    return sorted(scores, key=lambda isin: (-scores[isin], isin))[:TOP_K]


def summarize(starter, scores, latest_buy):
    summary = starter.aggregate(scores)
    gains = [row['ndcg_at_10'] - baseline['ndcg_at_10']
             for row, baseline in zip(scores, latest_buy, strict=True)]
    nonempty_gains = [gain for gain, row in zip(gains, scores) if row['relevant_count']]
    summary['paired_gain_vs_latest_buy'] = fmean(gains)
    summary['paired_gain_vs_latest_buy_nonempty'] = fmean(nonempty_gains) if nonempty_gains else None
    return summary


def evaluate_window(starter, data, cutoff, end_exclusive, weights, *, report_centroid=True):
    horizon_days = (date.fromisoformat(end_exclusive) - date.fromisoformat(cutoff)).days
    assets, profiles, history, truth, end, _ = starter.load_data(data, cutoff, horizon_days)
    require(end == end_exclusive, f'Unexpected evaluation window end: {end}')
    users = starter.select_users(profiles, history, 'warm', WARM_USERS, None)
    require(len(users) == WARM_USERS, f'{cutoff}: expected {WARM_USERS} warm users')

    eligible = sorted(assets)
    popularity = starter.popularity_scores(history, eligible)
    events = starter.scan_recent_events(data, cutoff, assets)
    contexts = {uid: {'eligible_asset_ids': eligible} for uid in users}
    recency = starter.recency_rankings(contexts, popularity, events, k=TOP_K)
    corpus = {isin: asset_text({field: normalize(assets[isin].get(field)) for field in FIELDS})
              for isin in eligible}
    scorer = TextQueryScorer(corpus, popularity)

    scores = {'latest_buy': [], 'latest_buy_or_sell': []}
    if report_centroid:
        scores[METHOD] = []
    scores.update({fusion_name(weight): [] for weight in weights})
    for uid in users:
        rankings = recency[uid]
        rankings[METHOD] = scorer.centroid(history[uid])[0]
        rankings.update({fusion_name(weight): fuse(rankings['latest_buy'], rankings[METHOD], weight)
                         for weight in weights})
        relevant = truth.get(uid, set())
        for method, rows in scores.items():
            ranking = rankings[method]
            starter.validate_ranking(ranking, assets)
            rows.append({'relevant_count': len(relevant), 'ndcg_at_10': starter.ndcg10(ranking, relevant)})

    return {method: summarize(starter, rows, scores['latest_buy']) for method, rows in scores.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Directory with the FAR-Trans CSVs')
    parser.add_argument('--output', type=Path, required=True, help='Fresh directory for development results')
    parser.add_argument('--august-only', action='store_true',
                        help='Evaluate August with the frozen Latest Buy weight of 0.75')
    args = parser.parse_args()
    require(not args.output.exists(), 'Choose a fresh development output directory')

    starter_dir = ROOT / 'project/far-trans'
    require(sha(starter_dir / 'starter.py') == STARTER_HASH, 'Pinned course starter hash differs')
    require(sha(ROOT / 'experiments/session2/encoder.py') == ENCODER_HASH, 'Frozen Encoder hash differs')
    starter = starter_at(starter_dir)
    source_hashes = {name: sha(args.data / name) for name in DATA_FILES}
    args.output.mkdir(parents=True)

    if args.august_only:
        holdout = AUGUST_WINDOW
        windows = (holdout,)
        weights = (AUGUST_WEIGHT,)
        chosen_weight = AUGUST_WEIGHT
        results = {}
        selection = {'weight_selection': 'Fixed at 0.75 before the August check'}
    else:
        holdout = HOLDOUT_WINDOW
        windows = (*DEVELOPMENT_WINDOWS, holdout)
        weights = WEIGHTS
        results = {cutoff: evaluate_window(starter, args.data, cutoff, end, weights)
                   for cutoff, end in DEVELOPMENT_WINDOWS}
        tuning_means = {weight: fmean(window[fusion_name(weight)]['ndcg_at_10'] for window in results.values())
                        for weight in weights}
        chosen_weight = max(weights, key=lambda weight: (tuning_means[weight], weight))
        selection = {
            'weight_selection': 'Mean all-user nDCG@10 across May and June; ties favor the higher Latest Buy weight',
            'development_mean_ndcg_at_10': {fusion_name(weight): score for weight, score in tuning_means.items()},
        }

    config = {
        'windows': [{'cutoff': cutoff, 'end_exclusive': end,
                     'stage': 'holdout' if (cutoff, end) == holdout else 'development'}
                    for cutoff, end in windows],
        'warm_users_per_window': WARM_USERS,
        'user_selection': 'First 300 users with a pre-cutoff profile and eligible Buy history, ordered by '
                          'ascending SHA-256 of UTF-8 42:<user_id>, then ascending user ID',
        'eligible_assets': 'All assets with as-of metadata and a positive closing price strictly before cutoff',
        'labels': 'Distinct eligible Buy ISINs in the cutoff-inclusive, end-exclusive window',
        'primary_metric': 'ndcg_at_10',
        'empty_truth_policy': 'Zero in all-user nDCG@10 and omitted from the nonempty mean',
        'k': TOP_K,
        'centroid': METHOD,
        'centroid_fields': FIELDS,
        'fusion': {'rank_offset': RANK_OFFSET, 'latest_buy_weights': [float(weight) for weight in weights],
                   'item_tie_break': 'ascending ISIN'},
        **selection,
        'chosen_latest_buy_weight': float(chosen_weight),
        'source_sha256': source_hashes,
        'starter_sha256': STARTER_HASH,
        'encoder_sha256': ENCODER_HASH,
        'script_sha256': sha(Path(__file__)),
        'python_version': sys.version,
        'argv': sys.orig_argv,
    }
    with (args.output / 'run_config.json').open('x', encoding='utf-8') as stream:
        json.dump(config, stream, indent=2)
        stream.write('\n')

    holdout_cutoff, holdout_end = holdout
    results[holdout_cutoff] = evaluate_window(starter, args.data, holdout_cutoff, holdout_end, (chosen_weight,),
                                               report_centroid=not args.august_only)
    metrics_path = args.output / 'metrics.csv'
    columns = ('cutoff', 'end_exclusive', 'method', 'users', 'nonempty_truth_users', 'empty_truth_users',
               'ndcg_at_10', 'ndcg_at_10_nonempty', 'paired_gain_vs_latest_buy',
               'paired_gain_vs_latest_buy_nonempty')
    with metrics_path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for cutoff, end in windows:
            writer.writerows(dict(cutoff=cutoff, end_exclusive=end, method=method, **summary)
                             for method, summary in results[cutoff].items())
    print(f'Frozen Latest Buy weight: {float(chosen_weight):.2f}')
    print(f'Window metrics: {metrics_path}')


if __name__ == '__main__':
    main()
