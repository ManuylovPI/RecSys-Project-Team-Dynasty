"""Rerank the course Latest Buy candidates on pre-GSB FAR-Trans snapshots."""

import argparse
import csv
import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from datetime import date
from hashlib import file_digest
from pathlib import Path
from statistics import fmean
from time import perf_counter

from catboost import CatBoostRanker, Pool, __version__ as catboost_version


STARTER_PATH = Path(__file__).resolve().parent / 'project/far-trans/starter.py'
STARTER_SHA256 = 'c19b21adeb824737d09835fb5b8818e2d310fee83e5af909eaf8897ea1705b24'
DATA_FILES = ('transactions.csv', 'asset_information.csv', 'customer_information.csv', 'close_prices.csv')
TRAIN_WINDOWS = (('2021-02-01', '2021-03-01'), ('2021-03-01', '2021-04-01'), ('2021-04-01', '2021-05-01'))
EVAL_WINDOWS = (('2021-07-01', '2021-08-01'), ('2021-08-01', '2021-09-01'))
TRAIN_USER_LIMIT = 1500
EVAL_USERS = 300
CANDIDATE_COUNT = 30
TOP_K = 10
MISSING_DAYS = -1
FEATURES = ('latest_buy_rank', 'days_since_last_buy', 'days_since_previous_buy',
            'buy_count_30d', 'buy_count_90d', 'buy_count_history', 'sell_after_last_buy')
MODEL_PARAMS = {
    'loss_function': 'PairLogit', 'iterations': 160, 'depth': 5, 'learning_rate': 0.05,
    'random_seed': 42, 'thread_count': 4, 'task_type': 'CPU',
    'allow_writing_files': False, 'verbose': False,
}
EARLIER_BLEND = {
    '2021-07-01': {'source': 'outputs/recency_centroid_development/metrics.csv',
                   'ndcg_at_10': 0.07580875483907484, 'paired_delta_vs_latest_buy': 0.0013192342152207517},
    '2021-08-01': {'source': 'outputs/recency_centroid_august/metrics.csv',
                   'ndcg_at_10': 0.03955865803818567, 'paired_delta_vs_latest_buy': -0.0005164289166861933},
}


@dataclass
class Snapshot:
    cutoff: str
    end_exclusive: str
    candidates: dict[str, list[str]]
    features: list[tuple[int, ...]]
    truth: dict[str, set[str]]
    eligible_assets: int
    preparation_seconds: float

    def summary(self):
        return {'cutoff': self.cutoff, 'end_exclusive': self.end_exclusive, 'users': len(self.candidates),
                'eligible_assets': self.eligible_assets, 'candidate_rows': len(self.features),
                'verified_latest_buy_top10_users': len(self.candidates), 'preparation_seconds': self.preparation_seconds}


def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def load_starter():
    if sha256(STARTER_PATH) != STARTER_SHA256:
        raise ValueError('Course starter checksum differs from the earlier development runs')
    spec = importlib.util.spec_from_file_location('course_starter', STARTER_PATH)
    starter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(starter)
    return starter


def candidate_features(cutoff_date, candidates, events):
    candidate_events = {isin: [] for isin in candidates}
    for day, isin, kind in events:
        if isin in candidate_events:
            age = (cutoff_date - date.fromisoformat(day)).days
            if age <= 0:
                raise ValueError(f'Candidate event is on or after the cutoff: {day}')
            candidate_events[isin].append((age, kind))

    rows = []
    for rank, observations in enumerate(candidate_events.values(), 1):
        buys = sorted(age for age, kind in observations if kind == 'Buy')
        last_buy = buys[0] if buys else MISSING_DAYS
        previous_buy = buys[1] if len(buys) > 1 else MISSING_DAYS
        sell_after_buy = any(kind == 'Sell' and age < last_buy for age, kind in observations)
        rows.append((rank, last_buy, previous_buy, sum(age <= 30 for age in buys),
                     sum(age <= 90 for age in buys), len(buys), int(sell_after_buy)))
    return rows


def prepare_snapshot(starter, data, cutoff, end_exclusive, user_limit, *, require_full_cohort=False):
    started = perf_counter()
    cutoff_date = date.fromisoformat(cutoff)
    horizon_days = (date.fromisoformat(end_exclusive) - cutoff_date).days
    assets, profiles, history, truth, end, _ = starter.load_data(data, cutoff, horizon_days)
    if end != end_exclusive:
        raise ValueError(f'{cutoff}: expected an exclusive end of {end_exclusive}, got {end}')
    users = starter.select_users(profiles, history, 'warm', user_limit, None)
    if not users or (require_full_cohort and len(users) != user_limit):
        raise ValueError(f'{cutoff}: unsuitable warm cohort size ({len(users)})')

    eligible = sorted(assets)
    contexts = {uid: {'eligible_asset_ids': eligible} for uid in users}
    popularity = starter.popularity_scores(history, eligible)
    events = starter.scan_recent_events(data, cutoff, assets)
    top30 = starter.recency_rankings(contexts, popularity, events, k=CANDIDATE_COUNT)
    top10 = starter.recency_rankings(contexts, popularity, events, k=TOP_K)
    candidates, features = {}, []
    for uid in users:
        ranking = top30[uid]['latest_buy']
        if len(ranking) != CANDIDATE_COUNT or len(set(ranking)) != CANDIDATE_COUNT or not set(ranking) <= assets.keys():
            raise ValueError(f'{cutoff}: invalid Latest Buy candidates for {uid}')
        if ranking[:TOP_K] != top10[uid]['latest_buy']:
            raise ValueError(f'{cutoff}: Latest Buy candidate prefix differs from the course top 10 for {uid}')
        candidates[uid] = ranking
        features.extend(candidate_features(cutoff_date, ranking, events.get(uid, ())))

    return Snapshot(cutoff, end_exclusive, candidates, features, {uid: truth.get(uid, set()) for uid in users},
                    len(assets), perf_counter() - started)


def train_ranker(starter, data):
    features, labels, groups, snapshots = [], [], [], []
    for cutoff, end in TRAIN_WINDOWS:
        snapshot = prepare_snapshot(starter, data, cutoff, end, TRAIN_USER_LIMIT)
        features.extend(snapshot.features)
        informative_groups = 0
        for uid, candidates in snapshot.candidates.items():
            targets = [int(isin in snapshot.truth[uid]) for isin in candidates]
            labels.extend(targets)
            groups.extend([f'{cutoff}:{uid}'] * len(candidates))
            informative_groups += 0 < sum(targets) < len(candidates)
        snapshots.append({**snapshot.summary(), 'groups_with_positive_and_negative_candidates': informative_groups})

    if not any(row['groups_with_positive_and_negative_candidates'] for row in snapshots):
        raise ValueError('The training snapshots contain no within-group preference pairs')
    started = perf_counter()
    pool = Pool(features, label=labels, group_id=groups, feature_names=list(FEATURES),
                thread_count=MODEL_PARAMS['thread_count'])
    pool_seconds = perf_counter() - started
    model = CatBoostRanker(**MODEL_PARAMS)
    started = perf_counter()
    model.fit(pool)
    report = {'snapshots': snapshots, 'rows': len(labels), 'pool_seconds': pool_seconds,
              'fit_seconds': perf_counter() - started}
    return model, report


def evaluate_snapshot(starter, model, snapshot):
    started = perf_counter()
    pool = Pool(snapshot.features, feature_names=list(FEATURES), thread_count=MODEL_PARAMS['thread_count'])
    scores = model.predict(pool, thread_count=MODEL_PARAMS['thread_count'])
    prediction_seconds = perf_counter() - started
    if len(scores) != len(snapshot.features) or not all(math.isfinite(score) for score in scores):
        raise ValueError(f'{snapshot.cutoff}: invalid model scores')

    started = perf_counter()
    baseline_records, model_records, per_user = [], [], []
    offset = 0
    for uid, candidates in snapshot.candidates.items():
        end = offset + len(candidates)
        scored = zip(candidates, scores[offset:end], strict=True)
        # Stable sorting keeps the original Latest Buy order for tied predictions.
        reranked = [isin for isin, _ in sorted(scored, key=lambda item: -item[1])[:TOP_K]]
        starter.validate_ranking(reranked, candidates)
        offset = end
        relevant = snapshot.truth[uid]
        baseline = starter.ndcg10(candidates[:TOP_K], relevant)
        reranker = starter.ndcg10(reranked, relevant)
        baseline_records.append({'relevant_count': len(relevant), 'ndcg_at_10': baseline})
        model_records.append({'relevant_count': len(relevant), 'ndcg_at_10': reranker})
        per_user.append({'cutoff': snapshot.cutoff, 'user_id': uid, 'relevant_count': len(relevant),
                         'latest_buy_ndcg_at_10': baseline, 'catboost_ndcg_at_10': reranker,
                         'delta_ndcg_at_10': reranker - baseline})

    report = {**snapshot.summary(), 'latest_buy': starter.aggregate(baseline_records),
              'catboost_ranker': starter.aggregate(model_records),
              'paired_delta_vs_latest_buy': fmean(row['delta_ndcg_at_10'] for row in per_user),
              'earlier_centroid_blend': {'latest_buy_weight': 0.75, **EARLIER_BLEND[snapshot.cutoff]},
              'prediction_seconds': prediction_seconds, 'scoring_seconds': perf_counter() - started}
    report['elapsed_seconds'] = snapshot.preparation_seconds + prediction_seconds + report['scoring_seconds']
    return report, per_user


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Directory with the FAR-Trans CSVs')
    parser.add_argument('--output', type=Path, required=True, help='Fresh directory for CatBoost experiment results')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a fresh output directory')

    started = perf_counter()
    starter = load_starter()
    source_sha256 = {name: sha256(args.data / name) for name in DATA_FILES}
    args.output.mkdir(parents=True)
    config = {
        'training_windows_cutoff_and_end_exclusive': TRAIN_WINDOWS, 'training_user_limit_per_window': TRAIN_USER_LIMIT,
        'evaluation_windows_cutoff_and_end_exclusive': EVAL_WINDOWS, 'evaluation_users_per_window': EVAL_USERS,
        'user_selection': 'Course warm-user selection from pre-cutoff profiles and eligible Buy history, '
                          'ordered by SHA-256 of UTF-8 42:<user_id>, then user ID',
        'candidates': 'First 30 course Latest Buy items, with popularity fill',
        'score_tie_break': 'Original Latest Buy order', 'top_k': TOP_K, 'primary_metric': 'ndcg_at_10',
        'labels': 'Distinct eligible Buy ISINs in the cutoff-inclusive, end-exclusive window. '
                  'Training uses binary labels within candidates; evaluation uses all eligible labels.',
        'training_group': 'One group per cutoff and user ID',
        'features': FEATURES, 'missing_buy_age_days': MISSING_DAYS, 'missing_buy_counts': 0,
        'buy_count_windows': 'Inclusive lookback start, exclusive cutoff',
        'sell_after_last_buy': '1 for a strictly later pre-cutoff sell date, 0 otherwise (including no buy or sell)',
        'catboost_version': catboost_version, 'model_params': MODEL_PARAMS,
        'source_sha256': source_sha256, 'starter_sha256': STARTER_SHA256, 'script_sha256': sha256(Path(__file__)),
        'python_version': sys.version, 'argv': sys.orig_argv,
    }
    write_json(args.output / 'run_config.json', config)
    model, training = train_ranker(starter, args.data)
    model.save_model(str(args.output / 'model.cbm'))

    evaluation, paired_rows = [], []
    for cutoff, end in EVAL_WINDOWS:
        snapshot = prepare_snapshot(starter, args.data, cutoff, end, EVAL_USERS, require_full_cohort=True)
        report, per_user = evaluate_snapshot(starter, model, snapshot)
        evaluation.append(report)
        paired_rows.extend(per_user)

    with (args.output / 'per_user_deltas.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=paired_rows[0].keys())
        writer.writeheader()
        writer.writerows(paired_rows)
    write_json(args.output / 'metrics.json', {'training': training, 'evaluation': evaluation,
                                            'elapsed_seconds': perf_counter() - started})
    for report in evaluation:
        latest_buy = report['latest_buy']
        ranker = report['catboost_ranker']
        blend = report['earlier_centroid_blend']
        print(f"{report['cutoff']} | {latest_buy['nonempty_truth_users']}/{report['users']} with labels | "
              f"Latest Buy {latest_buy['ndcg_at_10']:.6f} | CatBoost {ranker['ndcg_at_10']:.6f} "
              f"({report['paired_delta_vs_latest_buy']:+.6f}) | Earlier blend {blend['ndcg_at_10']:.6f} | "
              f"{report['elapsed_seconds']:.2f} s")
    print(f"CatBoost fit: {training['fit_seconds']:.2f} s | Total: {perf_counter() - started:.2f} s")


if __name__ == '__main__':
    main()
