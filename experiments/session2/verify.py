"""Verify saved full-cohort evidence without any inference or profile modification."""
import argparse
import csv
import hashlib
import math
import time
from collections import defaultdict
from pathlib import Path

from encoder import (FIELDS, TextQueryScorer, automatic_check, digest, messages, template)
from run import CONFIG, check_protocol, load, read_lines, save, starter_at

EXPECTED_STARTER = 'c19b21adeb824737d09835fb5b8818e2d310fee83e5af909eaf8897ea1705b24'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--starter', type=Path, default=Path('.local/course-starter'))
    args = parser.parse_args()
    start = time.perf_counter()
    root = args.output
    starter = starter_at(args.starter)
    assert hashlib.sha256((args.starter / 'starter.py').read_bytes()).hexdigest() == EXPECTED_STARTER
    protocol = load(root / 'protocol.json')
    check_protocol(protocol)
    for folder in ('baseline', 'control', 'automatic_diagnostic'):
        assert load(root / folder / 'protocol.json') == protocol
    frozen = load(root / 'method_config.json')
    assert frozen['config'] == CONFIG
    here = Path(__file__).resolve().parent
    assert frozen['scorer_source_hash'] == digest((here / 'encoder.py').read_text())
    assert frozen['runner_source_hash'] == digest((here / 'run.py').read_text())
    corpus = load(root / 'corpus.json')
    scorer = TextQueryScorer(corpus, load(root / 'popularity.json'))
    assert digest(corpus) == frozen['corpus_hash']
    assert digest(scorer.idf) == frozen['idf_hash']
    payloads = load(root / 'payloads.json')
    sidecar = load(root / 'provenance_sidecar.json')
    templates = load(root / 'templates.json')
    truth = load(root / 'truth.json')
    responses = read_lines(root / 'responses_seed42.jsonl')
    by_user = {row['user_id']: row for row in responses}
    assert len(responses) == len(by_user) == 100
    assert set(by_user) == set(protocol['users'])
    for uid in protocol['users']:
        payload, response = payloads[uid], by_user[uid]
        assert list(payload) == ['history']
        assert all(list(entry) == ['buy_count', *FIELDS] for entry in payload['history'])
        assert all(row['metadata_timestamp'][:10] < protocol['cutoff'] for row in sidecar[uid])
        assert len(payload['history']) == len(sidecar[uid])
        assert [entry['buy_count'] for entry in payload['history']] == [row['buy_count'] for row in sidecar[uid]]
        assert templates[uid] == template(payload)
        assert response['messages'] == messages(payload)
        assert response['payload_hash'] == digest(payload)
        assert response['method_config_hash'] == frozen['method_config_hash']
        if not response['error']:
            assert response['automatic_failures'] == automatic_check(response['raw_text'], response['ended_eos'])
        expected_seed = int(hashlib.sha256(f'42:{uid}'.encode()).hexdigest()[:8], 16)
        assert response['seed'] == expected_seed
    checked_lists, checked_scores = 0, 0
    all_rankings = {}
    for folder, method_count in [('baseline', 4), ('control', 2), ('automatic_diagnostic', 3)]:
        grouped = defaultdict(list)
        with (root / folder / 'predictions.csv').open() as stream:
            for row in csv.DictReader(stream):
                grouped[(row['user_id'], row['method'])].append(row['ISIN'])
        assert len(grouped) == 100 * method_count
        for (uid, method), ranking in grouped.items():
            assert uid in protocol['users']
            starter.validate_ranking(ranking, protocol['eligible_assets'])
            if method == 'template_query_tfidf':
                assert ranking == scorer.rank(templates[uid])[0]
            if method == 'llm_automatic_only_seed42':
                response = by_user[uid]
                invalid = response['error'] or response['automatic_failures']
                assert ranking == scorer.rank(templates[uid] if invalid else response['raw_text'])[0]
            checked_lists += 1
        with (root / folder / 'per_user.csv').open() as stream:
            for row in csv.DictReader(stream):
                relevant = set(truth[row['user_id']])
                ranking = grouped[(row['user_id'], row['method'])]
                # Independent expression and starter evaluator must agree with stored scores.
                dcg = math.fsum(int(item in relevant) / math.log2(rank + 1)
                                for rank, item in enumerate(ranking, 1))
                idcg = math.fsum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(relevant)) + 1))
                independent = dcg / idcg if relevant else 0.0
                assert abs(independent - float(row['ndcg_at_10'])) < 1e-12
                assert abs(starter.ndcg10(ranking, relevant) - independent) < 1e-12
                assert int(row['relevant_count']) == len(relevant)
                checked_scores += 1
        all_rankings[folder] = grouped
    for filename in ('anonymized_example.json', 'discounted_example.json'):
        if not (root / filename).exists():
            continue
        example = load(root / filename)
        for method, row in example['methods'].items():
            dcg = math.fsum(1 / math.log2(rank + 1) for rank, item in enumerate(row['ranked_ids'], 1)
                            if item in example['truth'])
            assert abs(dcg - row['dcg']) < 1e-12
            assert abs(dcg / row['idcg'] - row['ndcg']) < 1e-12
    result = {'status': 'passed', 'lists_checked': checked_lists, 'per_user_scores_checked': checked_scores,
              'users': 100, 'prompt_payload_matches': 100, 'source_and_config_hashes_match': True,
              'full_adapter_rankings_reproduced': True, 'anonymized_calculation_checked': True,
              'human_grounding_review': 'pending; not established by this verifier',
              'seconds': time.perf_counter() - start}
    save(root / 'evidence_verification.json', result)
    print(result)


if __name__ == '__main__':
    main()
