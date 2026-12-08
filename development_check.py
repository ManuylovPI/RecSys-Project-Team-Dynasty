"""Verify regenerated Session 2 evidence; export a blind queue of valid profiles."""
import argparse
import csv
import hashlib
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'experiments/session2'))
from encoder import FIELDS, TextQueryScorer, automatic_check, digest, messages
from run import CONFIG, check_protocol, load, read_lines, save

RUN = ROOT / 'outputs/session2_seed42'
COMMIT = 'b3db24130c4061e8b07907d7b0db473106e268a9'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue-only', action='store_true', help='export available profiles while inference runs')
    args = parser.parse_args()
    protocol = load(RUN / 'protocol.json')
    check_protocol(protocol)
    assert protocol == load(ROOT.parent / 'far-trans-hw2-baselines/protocol.json')
    for name, expected in protocol['source_sha256'].items():
        assert sha(ROOT.parent / 'data/FAR-Trans' / name) == expected
    frozen = load(RUN / 'method_config.json')
    assert frozen['config'] == CONFIG and frozen['protocol_hash'] == protocol['protocol_hash']
    assert digest({k: v for k, v in frozen.items() if k != 'method_config_hash'}) == frozen['method_config_hash']
    payloads = load(RUN / 'payloads.json')
    users = protocol['users']
    rows = read_lines(RUN / 'responses_seed42.jsonl')
    assert [r['user_id'] for r in rows] == users[:len(rows)]
    queue, counts = [], Counter()
    for index, row in enumerate(rows, 1):
        uid = row['user_id']
        payload = payloads[uid]
        assert list(payload) == ['history']
        assert all(list(entry) == ['buy_count', *FIELDS] for entry in payload['history'])
        assert row['replicate_seed'] == 42
        assert row['seed'] == int(hashlib.sha256(f'42:{uid}'.encode()).hexdigest()[:8], 16)
        assert row['method_config_hash'] == frozen['method_config_hash']
        assert row['payload_hash'] == digest(payload) and row['messages'] == messages(payload)
        if 'output_token_ids' in row:
            ids = row['output_token_ids']
            assert row['output_tokens'] == len(ids) <= 256
            assert row['ended_eos'] == bool(ids and ids[-1] == 151645)
            assert row['automatic_failures'] == automatic_check(row['raw_text'], row['ended_eos'])
        reason = row['error'] or ','.join(row['automatic_failures'])
        if reason:
            counts[reason] += 1
        else:
            assert not automatic_check(row['raw_text'], row['ended_eos'])
            queue.append({'anonymous_user': f'U{index:03}', 'history': payload,
                          'raw_profile': row['raw_text'], 'verdict': 'pending',
                          'reviewer': None, 'reviewed_at': None, 'clauses_and_support': []})
    tmp = RUN / '.queue.tmp'
    save(tmp, queue)
    tmp.replace(RUN / 'grounding_review_pending.json')
    if args.queue_only:
        print(f'{len(rows)}/100 attempted; {len(queue)} pending review')
        return

    assert len(rows) == len(users) == 100
    coverage = load(RUN / 'coverage.json')
    assert coverage['generation_complete'] and coverage['unattempted_users'] == 0
    assert dict(counts, mechanically_valid_pending_human=len(queue)) == coverage['fallback_and_validation_counts']
    environment = load(RUN / 'environment.json')
    assert environment['config'] == CONFIG and environment['model_revision'] == CONFIG['revision']
    assert environment['mps_available']
    weight_check = load(RUN / 'weight_verification.json')
    assert weight_check['revision'] == CONFIG['revision'] and len(weight_check['shards']) == 2
    assert all(r['expected_sha256'] == r['sha256_verified'] for r in weight_check['shards'])
    methods = load(RUN / 'automatic_diagnostic/metrics.json')
    truth = load(RUN / 'truth.json')
    ranks = {m: {uid: [] for uid in users} for m in methods}
    with (RUN / 'automatic_diagnostic/predictions.csv').open() as stream:
        for row in csv.DictReader(stream):
            ranking = ranks[row['method']][row['user_id']]
            assert int(row['rank']) == len(ranking) + 1
            ranking.append(row['ISIN'])
    sidecar = load(RUN / 'provenance_sidecar.json')
    eligible = set(protocol['eligible_assets'])
    scorer = TextQueryScorer(load(RUN / 'corpus.json'), load(RUN / 'popularity.json'))
    assert all(scorer.centroid({e['ISIN']: e['buy_count'] for e in sidecar[uid]})[0]
               == ranks['original_text_cbf_7fields'][uid] for uid in users)
    valid_aliases = {r['anonymous_user'] for r in queue}
    for index, uid in enumerate(users, 1):
        if f'U{index:03}' not in valid_aliases:
            assert ranks['llm_automatic_only_seed42'][uid] == ranks['template_query_tfidf'][uid]
    for method, rankings in ranks.items():
        scores, nonempty = [], []
        for uid, ranking in rankings.items():
            relevant = set(truth[uid]) & eligible
            assert len(ranking) == len(set(ranking)) == 10 and set(ranking) <= eligible
            weights = [1 / math.log2(pos + 2) for pos in range(10)]
            score = (math.fsum(w for item, w in zip(ranking, weights) if item in relevant)
                     / math.fsum(weights[:len(relevant)])) if relevant else 0.0
            scores.append(score)
            if relevant:
                nonempty.append(score)
        assert len(nonempty) == methods[method]['nonempty_truth_users'] == 11
        assert abs(math.fsum(scores)/len(scores) - methods[method]['ndcg_at_10']) < 1e-12
        assert abs(math.fsum(nonempty)/len(nonempty) - methods[method]['ndcg_at_10_nonempty']) < 1e-12
    control_diagnostics = load(RUN / 'control_diagnostics.json')
    diagnostic_fallbacks = {
        method: sum(record[label]['zero_score_popularity_fallback'] for record in control_diagnostics.values())
        for method, label in [('template_query_tfidf', 'template'), ('original_text_cbf_7fields', 'centroid')]
    }
    diagnostic_fallbacks['llm_automatic_only_seed42'] = sum(
        record['zero_score_popularity_fallback'] for record in load(RUN / 'treatment_diagnostics.json'))
    evidence = {'team_commit': COMMIT, 'protocol_hash': protocol['protocol_hash'],
                'method_config_hash': frozen['method_config_hash'], 'model_revision': CONFIG['revision'],
                'responses_sha256': sha(RUN / 'responses_seed42.jsonl'),
                'origins': {'qwen_responses': 'regenerated', 'protocol': 'recomputed and matched workspace freeze'},
                'generation_attempts': len(rows), 'mechanically_valid_pending_human': len(queue),
                'template_fallbacks': counts.total(), 'fallback_reasons': dict(counts),
                'zero_score_popularity_fallbacks': diagnostic_fallbacks, 'metrics': methods,
                'grounding_status': 'pending human review', 'scope': 'June 2021 development cohort only'}
    save(RUN / 'development_reproducibility.json', evidence)
    print(evidence)


if __name__ == '__main__':
    main()
