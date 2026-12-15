"""Compare three frozen rankers on two previously used development periods."""

import argparse
import math
import sys
from datetime import date, timedelta
from pathlib import Path
from statistics import fmean

from catboost import CatBoostRanker, Pool

import run_recency_centroid_development as blend
import run_repeat_buy_catboost as repeat_buy


WINDOWS = (('2021-05-01', '2021-02-01'), ('2021-07-01', '2021-04-01'))
HORIZON_DAYS = 60
MIN_LABELS = 3
TOP_K = repeat_buy.TOP_K
FUSION_METHOD = blend.fusion_name(blend.AUGUST_WEIGHT)
METHODS = ('latest_buy', FUSION_METHOD, 'catboost_ranker')
PRIMARY_METRIC = 'equal_weight_mean_ndcg_at_10'


def rank_users(starter, model, cutoff, users, assets, history, events):
    eligible = sorted(assets)
    popularity = starter.popularity_scores(history, eligible)
    contexts = {uid: {'eligible_asset_ids': eligible} for uid in users}
    candidates = starter.recency_rankings(contexts, popularity, events, k=repeat_buy.CANDIDATE_COUNT)
    latest = starter.recency_rankings(contexts, popularity, events, k=TOP_K)
    corpus = {isin: blend.asset_text({field: blend.normalize(assets[isin].get(field)) for field in blend.FIELDS})
              for isin in eligible}
    scorer = blend.TextQueryScorer(corpus, popularity)
    rankings = {method: {} for method in METHODS}
    features, candidate_lists = [], {}
    cutoff_date = date.fromisoformat(cutoff)
    for uid in users:
        order = candidates[uid]['latest_buy']
        baseline = latest[uid]['latest_buy']
        order_set = set(order)
        if (len(order) != repeat_buy.CANDIDATE_COUNT or len(order_set) != len(order)
                or not order_set <= assets.keys() or order[:TOP_K] != baseline):
            raise ValueError(f'{cutoff}: invalid CatBoost candidates or Latest Buy prefix for {uid}')
        candidate_lists[uid] = order
        features.extend(repeat_buy.candidate_features(cutoff_date, order, events.get(uid, ())))
        centroid = scorer.centroid(history[uid])[0]
        rankings['latest_buy'][uid] = baseline
        rankings[FUSION_METHOD][uid] = blend.fuse(baseline, centroid, blend.AUGUST_WEIGHT)

    threads = repeat_buy.MODEL_PARAMS['thread_count']
    pool = Pool(features, feature_names=list(repeat_buy.FEATURES), thread_count=threads)
    predictions = model.predict(pool, thread_count=threads)
    if len(predictions) != len(features) or not all(math.isfinite(score) for score in predictions):
        raise ValueError(f'{cutoff}: invalid CatBoost scores')
    offset = 0
    for uid, order in candidate_lists.items():
        end = offset + len(order)
        scored = zip(order, predictions[offset:end], strict=True)
        # Stable ties preserve Latest Buy order, as in the original CatBoost experiment.
        rankings['catboost_ranker'][uid] = [isin for isin, _ in sorted(scored, key=lambda row: -row[1])[:TOP_K]]
        offset = end
    return rankings


def evaluate_window(starter, model, data, cutoff, lookback_start):
    assets, profiles, history, truth, end, _ = starter.load_data(data, cutoff, HORIZON_DAYS)
    events = starter.scan_recent_events(data, cutoff, assets)
    warm = starter.select_users(profiles, history, 'warm', None, None)
    recent = [uid for uid in warm
              if any(kind == 'Buy' and lookback_start <= day < cutoff for day, _, kind in events.get(uid, ()))]
    users = [uid for uid in recent if len(truth.get(uid, ())) >= MIN_LABELS]
    if not users:
        raise ValueError(f'{cutoff}: no users meet both development cohort requirements')

    rankings = rank_users(starter, model, cutoff, users, assets, history, events)
    records = {method: [] for method in METHODS}
    for method, ranked_users in rankings.items():
        for uid in users:
            ranking = starter.validate_ranking(ranked_users[uid], assets)
            relevant = truth[uid]
            records[method].append({'relevant_count': len(relevant), 'ndcg_at_10': starter.ndcg10(ranking, relevant)})
    metrics = {method: blend.summarize(starter, rows, records['latest_buy']) for method, rows in records.items()}
    return {'cutoff': cutoff, 'end_exclusive': end, 'lookback_start_inclusive': lookback_start,
            'eligible_assets': len(assets), 'warm_users': len(warm), 'recent_buy_users': len(recent),
            'excluded_by_label_minimum': len(recent) - len(users), 'evaluated_users': len(users), 'methods': metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Directory with the FAR-Trans CSVs')
    parser.add_argument('--model', type=Path, required=True, help='Saved repeat-buy CatBoost model.cbm')
    parser.add_argument('--output', type=Path, required=True, help='Fresh directory for development results')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a fresh output directory')

    starter = repeat_buy.load_starter()
    encoder_file = blend.ROOT / 'experiments/session2/encoder.py'
    encoder_hash = repeat_buy.sha256(encoder_file)
    if encoder_hash != blend.ENCODER_HASH:
        raise ValueError('Frozen centroid encoder checksum differs from the earlier experiments')
    model = CatBoostRanker()
    model.load_model(str(args.model))
    if tuple(model.feature_names_) != repeat_buy.FEATURES:
        raise ValueError('Saved CatBoost model does not match the repeat-buy feature schema')

    config = {
        'comparison': 'Development comparison on previously used periods',
        'primary_metric': PRIMARY_METRIC,
        'windows': [{'cutoff': cutoff, 'end_exclusive': (date.fromisoformat(cutoff) + timedelta(days=HORIZON_DAYS)).isoformat(),
                     'lookback_start_inclusive': lookback_start} for cutoff, lookback_start in WINDOWS],
        'cohort': 'All course warm users with an eligible Buy in the three calendar months before cutoff '
                  'and at least three distinct eligible Buy labels in the 60-day scoring window',
        'cohort_minimum_distinct_labels': MIN_LABELS, 'horizon_days': HORIZON_DAYS, 'k': TOP_K,
        'eligible_assets': 'Course eligibility using pre-cutoff metadata and a positive pre-cutoff closing price',
        'fusion_latest_buy_weight': float(blend.AUGUST_WEIGHT),
        'model': {'path': str(args.model), 'sha256': repeat_buy.sha256(args.model),
                  'catboost_version': repeat_buy.catboost_version, 'features': repeat_buy.FEATURES},
        'source_sha256': {name: repeat_buy.sha256(args.data / name) for name in repeat_buy.DATA_FILES},
        'code_sha256': {'starter': repeat_buy.STARTER_SHA256, 'centroid_encoder': encoder_hash,
                        'blend_experiment': repeat_buy.sha256(Path(blend.__file__)),
                        'catboost_experiment': repeat_buy.sha256(Path(repeat_buy.__file__)),
                        'evaluation_script': repeat_buy.sha256(Path(__file__))},
        'python_version': sys.version, 'argv': sys.orig_argv,
    }
    args.output.mkdir(parents=True)
    repeat_buy.write_json(args.output / 'run_config.json', config)
    results = [evaluate_window(starter, model, args.data, cutoff, lookback_start)
               for cutoff, lookback_start in WINDOWS]
    means = {method: {PRIMARY_METRIC: fmean(window['methods'][method]['ndcg_at_10'] for window in results),
                      'mean_paired_gain_vs_latest_buy': fmean(window['methods'][method]['paired_gain_vs_latest_buy']
                                                             for window in results)}
             for method in METHODS}
    metrics_path = args.output / 'metrics.json'
    repeat_buy.write_json(metrics_path, {'primary_metric': PRIMARY_METRIC, 'method_means': means, 'windows': results})
    for window in results:
        print(f"{window['cutoff']} to {window['end_exclusive']} exclusive | {window['evaluated_users']} users")
        for method, row in window['methods'].items():
            print(f"  {method}: {row['ndcg_at_10']:.6f} ({row['paired_gain_vs_latest_buy']:+.6f} vs Latest Buy)")
    print('Equal-weight mean nDCG@10 across both development windows')
    for method, row in means.items():
        print(f"  {method}: {row[PRIMARY_METRIC]:.6f} ({row['mean_paired_gain_vs_latest_buy']:+.6f} vs Latest Buy)")
    print(f'Metrics: {metrics_path}')


if __name__ == '__main__':
    main()
