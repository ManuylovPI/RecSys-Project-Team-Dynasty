"""Evaluate the final grounding-reviewed treatment only after actual human review.

The input is a completed copy of human_grounding_queue.json. For every generated
profile fill reviewer (human identity), reviewed_at, verdict (supported/unsupported),
and clauses_and_support (clause, input_entry, field, verdict, reason).
No language model or automatic lexical check substitutes for that review.
"""
import argparse
import time
from pathlib import Path

from encoder import TextQueryScorer, digest
from run import evaluate_predictions, load, save, starter_at, read_lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--starter', type=Path, default=Path('.local/course-starter'))
    args = parser.parse_args()
    start = time.perf_counter()
    protocol = load(args.output / 'protocol.json')
    responses = {r['user_id']: r for r in read_lines(args.output / 'responses_seed42.jsonl')}
    assert set(responses) == set(protocol['users']), 'Generation incomplete'
    queue = {r['user_id']: r for r in load(args.output / 'human_grounding_queue.json')}
    raw_review = load(args.review)
    review = {r['user_id']: r for r in raw_review}
    assert len(review) == len(raw_review) == len(protocol['users'])
    assert set(review) == set(protocol['users'])
    scorer = TextQueryScorer(load(args.output / 'corpus.json'), load(args.output / 'popularity.json'))
    templates = load(args.output / 'templates.json')
    predictions, audit = {}, []
    for uid in protocol['users']:
        record, response = review[uid], responses[uid]
        assert record['history'] == queue[uid]['history']
        assert record['raw_profile'] == response['raw_text'] == queue[uid]['raw_profile']
        assert record['reviewer'] and record.get('reviewed_at'), 'Real human review must be identified'
        assert record['verdict'] in ('supported', 'unsupported')
        if response['raw_text'].strip():
            assert record['clauses_and_support'], 'Record assertion-level supporting evidence'
            for clause in record['clauses_and_support']:
                assert all(k in clause for k in ('clause', 'input_entry', 'field', 'verdict', 'reason'))
        fallback = response['error'] or response['automatic_failures'] or record['verdict'] == 'unsupported'
        ranking, info = scorer.rank(templates[uid] if fallback else response['raw_text'])
        predictions[uid] = {'llm_profile_query_tfidf_human_reviewed_seed42': ranking}
        audit.append({'user_id': uid, 'template_fallback': bool(fallback),
                      'reviewer': record['reviewer'], 'verdict': record['verdict'], **info})
    save(args.output / 'human_review_receipt.json', {'review_file': str(args.review),
        'review_hash': digest(raw_review), 'evaluated_seconds': time.perf_counter() - start,
        'audit': audit, 'note': 'This tool checks review completeness, not semantic truthfulness.'})
    metrics = evaluate_predictions(starter_at(args.starter), protocol,
        load(args.output / 'truth.json'), predictions, args.output / 'human_reviewed_final')
    print(metrics)


if __name__ == '__main__':
    main()
