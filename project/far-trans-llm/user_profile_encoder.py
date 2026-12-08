"""Rank FAR-Trans assets with purchase-history profiles and a shared TF-IDF matcher."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from time import perf_counter
from urllib.parse import quote


STARTER_PATH = Path(__file__).resolve().parents[1] / 'far-trans' / 'starter.py'
_starter_spec = importlib.util.spec_from_file_location('far_trans_starter', STARTER_PATH)
starter = importlib.util.module_from_spec(_starter_spec)
_starter_spec.loader.exec_module(starter)

ASSET_FIELDS = ('assetCategory', 'assetSubCategory', 'sector', 'industry', 'marketID')
SOURCE_FILES = ('transactions.csv', 'asset_information.csv', 'customer_information.csv',
                'close_prices.csv')
HISTORY_LIMIT = 50
PROFILE_LENGTH = 64
TOP_K = 10


def asset_document(asset):
    """Serialize the five available as-of attributes as whitespace-delimited tokens."""
    tokens = []
    for field in ASSET_FIELDS:
        value = ' '.join((asset.get(field) or '').lower().split())
        if value not in ('', 'not_available', 'nan'):
            tokens.append(f'{field}={quote(value, safe="")}')
    return ' '.join(tokens)


def history_attribute_counts(data_dir, users, cutoff, documents):
    """Count attributes from up to 50 retained Buys ordered by date, ISIN and ID."""
    user_set = set(users)
    events = defaultdict(list)
    seen = set()
    for row in starter.rows(data_dir / 'transactions.csv'):
        uid, isin, day = row['customerID'], row['ISIN'], row['timestamp'][:10]
        if uid not in user_set or isin not in documents or day >= cutoff or row['transactionType'] != 'Buy':
            continue
        transaction_id = int(row['transactionID'])
        if transaction_id < 0:
            continue
        # The starter's scan drops transaction IDs, which are needed at the 50-event boundary.
        key = tuple(sorted(row.items()))
        if key not in seen:
            seen.add(key)
            events[uid].append((-date.fromisoformat(day).toordinal(), isin, transaction_id))

    asset_tokens = {isin: document.split() for isin, document in documents.items()}
    return {uid: Counter(token for _, isin, _ in sorted(events[uid])[:HISTORY_LIMIT]
                         for token in asset_tokens[isin]) for uid in users}


def template_profile(counts):
    """Allocate profile slots by largest remainder with lexicographic ties."""
    total = sum(counts.values())
    if not total:
        return ''
    shares = {token: divmod(count * PROFILE_LENGTH, total) for token, count in counts.items()}
    slots = {token: whole for token, (whole, _) in shares.items()}
    remaining = PROFILE_LENGTH - sum(slots.values())
    for token in sorted(shares, key=lambda token: (-shares[token][1], token))[:remaining]:
        slots[token] += 1
    return ' '.join(token for token in sorted(slots) for _ in range(slots[token]))


def validate_model_profile(response, counts):
    if not isinstance(response, str):
        raise ValueError('non_text_response')
    tokens = response.split()
    if len(tokens) != PROFILE_LENGTH:
        raise ValueError('wrong_token_count')
    if not set(tokens) <= counts.keys():
        raise ValueError('token_outside_user_vocabulary')
    return ' '.join(tokens)


class TfidfMatcher:
    def __init__(self, documents):
        counts = {isin: Counter(document.split()) for isin, document in documents.items()}
        document_frequency = Counter(token for terms in counts.values() for token in terms)
        self.idf = {token: 1 + math.log((len(documents) + 1) / (frequency + 1))
                    for token, frequency in document_frequency.items()}
        self.asset_vectors = {isin: self._transform(terms) for isin, terms in counts.items()}

    def _transform(self, counts):
        weights = {token: count * self.idf[token] for token, count in counts.items()
                   if token in self.idf}
        norm = math.sqrt(math.fsum(weight * weight for weight in weights.values()))
        if not math.isfinite(norm):
            raise ValueError('Non-finite TF-IDF norm')
        return {token: weight / norm for token, weight in weights.items()} if norm else {}

    def cosine_scores(self, profile):
        vector = self._transform(Counter(profile.split()))
        return {isin: math.fsum(vector.get(token, 0.0) * weight for token, weight in asset.items())
                for isin, asset in self.asset_vectors.items()}

    def rank(self, profile):
        scores = self.cosine_scores(profile)
        return starter.order(scores)[:TOP_K] if any(scores.values()) else None


@dataclass
class Recommendation:
    ranking: list[str]
    fallback_reason: str = ''
    raw_response: str | None = None


@dataclass(frozen=True)
class GeneratedProfile:
    raw_response: str
    profile: str = ''
    validation_error: str = ''


def recommend(counts, matcher, popular_ranking, generate_profile=None):
    """An optional generator receives the same counts and returns profile text."""
    ranking = matcher.rank(template_profile(counts))
    template = Recommendation(ranking) if ranking else Recommendation(
        popular_ranking, 'no_overlap' if counts else 'empty_attribute_counts')
    methods = {'template': template}
    if generate_profile is None:
        return methods
    if not counts:
        methods['llm_profile'] = Recommendation(template.ranking, 'empty_attribute_counts')
        return methods

    response = generate_profile(dict(counts))
    raw = response if isinstance(response, str) else repr(response)
    if isinstance(response, GeneratedProfile):
        raw = response.raw_response
        if response.validation_error:
            methods['llm_profile'] = Recommendation(template.ranking, response.validation_error, raw)
            return methods
        response = response.profile
    try:
        profile = validate_model_profile(response, counts)
    except ValueError as exc:
        methods['llm_profile'] = Recommendation(template.ranking, str(exc), raw)
    else:
        ranking = matcher.rank(profile)
        methods['llm_profile'] = (Recommendation(ranking) if ranking else
                                  Recommendation(template.ranking, 'no_overlap', raw))
    return methods


def load_reference(path, data_dir):
    contents = path.read_bytes()
    protocol = json.loads(contents)
    hashed_fields = {key: value for key, value in protocol.items() if key != 'protocol_hash'}
    digest = hashlib.sha256(json.dumps(hashed_fields, sort_keys=True).encode()).hexdigest()
    if digest != protocol.get('protocol_hash'):
        raise ValueError('Reference protocol hash does not match its contents')
    if protocol['k'] != TOP_K or protocol['exclude_seen'] is not False:
        raise ValueError('Reference protocol must use top ten and allow repeat purchases')
    if protocol['asset_feature_fields'] != list(ASSET_FIELDS):
        raise ValueError('Reference protocol asset fields do not match the Encoder fields')
    source_hashes = {}
    for name in SOURCE_FILES:
        with (data_dir / name).open('rb') as stream:
            source_hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    if source_hashes != protocol['source_sha256']:
        raise ValueError('Dataset CSV hashes do not match the reference protocol')
    return contents, protocol


def prepare_run(data_dir, reference_path, output_dir, *, first_users=None):
    """Freeze the full reference protocol or a prefix selected in reference order."""
    if output_dir.exists():
        raise FileExistsError(f'Use a new output directory: {output_dir}')
    reference_bytes, protocol = load_reference(reference_path, data_dir)
    if first_users is not None:
        total = len(protocol['users'])
        if not 0 < first_users < total:
            raise ValueError('Prefix size must be smaller than the reference cohort')
        parent_hash = protocol.pop('protocol_hash')
        protocol['users'] = protocol['users'][:first_users]
        protocol['parent_protocol_hash'] = parent_hash
        protocol['cohort_subset'] = {'selection': 'first users in reference protocol order',
                                     'users': first_users, 'reference_users': total}
        protocol['protocol_hash'] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        reference_bytes = (json.dumps(protocol, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    output_dir.mkdir(parents=True)
    (output_dir / 'protocol.json').write_bytes(reference_bytes)
    return protocol


def evaluate_profiles(data_dir, protocol, output_dir, *, generator_for_user=None, response_source=None):
    """Rank the frozen cohort, then use the held-out Buy labels to score the rankings."""
    cutoff = protocol['cutoff']
    horizon = (date.fromisoformat(protocol['end_exclusive']) - date.fromisoformat(cutoff)).days
    if horizon < 1:
        raise ValueError('Reference protocol must have a positive evaluation window')
    assets, profiles, history, truth, end, excluded = starter.load_data(data_dir, cutoff, horizon)
    users = protocol['users']
    if not users or len(users) != len(set(users)) or not set(users) <= profiles.keys():
        raise ValueError('Reference cohort must contain unique users known before cutoff')
    if protocol['cohort_selection'] == 'warm' and any(not history.get(uid) for uid in users):
        raise ValueError('Reference warm cohort includes a user without eligible purchase history')
    if sorted(assets) != protocol['eligible_assets'] or end != protocol['end_exclusive']:
        raise ValueError('Loaded eligibility or window differs from the reference protocol')
    if len(assets) < TOP_K:
        raise ValueError('Reference protocol has fewer than ten eligible assets')

    documents = {isin: asset_document(metadata) for isin, metadata in assets.items()}
    counts = history_attribute_counts(data_dir, users, cutoff, documents)
    matcher = TfidfMatcher(documents)
    popular = starter.order(starter.popularity_scores(history, assets))[:TOP_K]
    predictions = {}
    failure_log = output_dir / 'llm_failures.jsonl'
    if generator_for_user is not None:
        failure_log.touch(exist_ok=False)
    for uid in users:
        generate_profile = generator_for_user(uid) if generator_for_user is not None else None
        methods = recommend(counts[uid], matcher, popular, generate_profile)
        predictions[uid] = methods
        llm = methods.get('llm_profile')
        if llm is not None and llm.fallback_reason:
            failure = {'user_id': uid, 'response_source': response_source,
                       'fallback_method': 'template', 'reason': llm.fallback_reason,
                       'raw_response': llm.raw_response}
            with failure_log.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(failure, ensure_ascii=False) + '\n')

    records = defaultdict(list)
    prediction_rows = []
    eligible = set(assets)
    for uid, methods in predictions.items():
        relevant = truth.get(uid, set()) & eligible
        for method, result in methods.items():
            ranking = starter.validate_ranking(result.ranking, eligible)
            prediction_rows.extend((method, uid, rank, isin) for rank, isin in enumerate(ranking, 1))
            records[method].append({'user_id': uid, 'method': method, 'relevant_count': len(relevant),
                                    'ndcg_at_10': starter.ndcg10(ranking, relevant),
                                    'fallback_reason': result.fallback_reason})

    metrics = {'protocol_hash': protocol['protocol_hash'], 'methods': {}, 'excluded_rows': excluded,
               'profile_token_slots': PROFILE_LENGTH, 'max_buy_events': HISTORY_LIMIT,
               'eligible_assets_scored': len(assets), 'response_source': response_source}
    for method, rows in records.items():
        reasons = Counter(row['fallback_reason'] for row in rows if row['fallback_reason'])
        metrics['methods'][method] = dict(starter.aggregate(rows), fallback_users=sum(reasons.values()),
                                         fallback_reasons=dict(reasons))
    if generator_for_user is not None:
        metrics['profiles_passed_validation'] = sum(
            methods['llm_profile'].fallback_reason in ('', 'no_overlap') for methods in predictions.values())
        changed_users = {uid for uid, methods in predictions.items()
                         if methods['llm_profile'].ranking != methods['template'].ranking}
        metrics['top10_lists_changed'] = len(changed_users)
        metrics['top10_lists_changed_nonempty_truth'] = sum(
            row['user_id'] in changed_users and row['relevant_count'] > 0 for row in records['template'])
    with (output_dir / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
        writer.writerows(prediction_rows)
    with (output_dir / 'per_user.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records['template'][0]))
        writer.writeheader()
        writer.writerows(row for rows in records.values() for row in rows)
    return metrics


def run(data_dir, reference_path, output_dir, *, generate_profile=None, response_source=None):
    """Run the pinned cohort. Label any injected response source in the output."""
    started = perf_counter()
    if (generate_profile is None) != (response_source is None):
        raise ValueError('Supply a response source label with the profile generator')
    protocol = prepare_run(data_dir, reference_path, output_dir)
    generator_for_user = None
    if generate_profile is not None:
        def generator_for_user(uid):
            return generate_profile
    metrics = evaluate_profiles(data_dir, protocol, output_dir, generator_for_user=generator_for_user,
                                response_source=response_source)
    metrics['elapsed_seconds'] = perf_counter() - started
    starter.json_file(output_dir / 'metrics.json', metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    metrics = run(args.data_dir, args.protocol, args.output_dir)
    template = metrics['methods']['template']
    nonempty = template['ndcg_at_10_nonempty']
    nonempty_text = f'{nonempty:.4f}' if nonempty is not None else 'n/a'
    print(f'Template | {template["users"]} users | {template["nonempty_truth_users"]} nonempty truth | '
          f'nDCG@10 {template["ndcg_at_10"]:.4f} all / {nonempty_text} nonempty | '
          f'{template["fallback_users"]} fallbacks | {metrics["elapsed_seconds"]:.3f} s')


if __name__ == '__main__':
    main()
