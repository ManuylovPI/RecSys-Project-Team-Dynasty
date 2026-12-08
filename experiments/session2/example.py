"""Save a discounted-gain example from an actual mechanically valid LLM profile.

Selection is descriptive, after evaluation: first frozen user with nonperfect
positive LLM nDCG and changed ranking, otherwise first nonperfect positive user.
This never changes model generation, scoring, or the reported cohort means.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from run import load, read_lines, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    protocol = load(root / 'protocol.json')
    truth = load(root / 'truth.json')
    responses = {r['user_id']: r for r in read_lines(root / 'responses_seed42.jsonl')}
    ranks = defaultdict(dict)
    with (root / 'automatic_diagnostic/predictions.csv').open() as stream:
        for row in csv.DictReader(stream):
            ranks[row['user_id']].setdefault(row['method'], []).append(row['ISIN'])
    treatment = 'llm_automatic_only_seed42'

    def discounted(ranking, relevant):
        gains = [int(i in relevant) / math.log2(rank + 1) for rank, i in enumerate(ranking, 1)]
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(relevant)) + 1))
        return gains, ideal, sum(gains) / ideal if ideal else 0

    candidates = [uid for uid in protocol['users']
                  if not responses[uid]['error'] and not responses[uid]['automatic_failures']
                  and 0 < discounted(ranks[uid][treatment], truth[uid])[2] < 1]
    assert candidates, 'No eligible discounted-gain example in this run'
    uid = next((u for u in candidates if ranks[u][treatment] != ranks[u]['template_query_tfidf']), candidates[0])
    ids = sorted(set(truth[uid]) | {i for ranking in ranks[uid].values() for i in ranking})
    aliases = {i: f'A{n:03}' for n, i in enumerate(ids, 1)}
    result = {'user': f"U{protocol['users'].index(uid) + 1:03}",
              'selection': __doc__, 'truth': [aliases[i] for i in truth[uid]],
              'llm_mechanically_valid': True, 'human_grounding': 'pending', 'methods': {}}
    for method, ranking in ranks[uid].items():
        gains, ideal, value = discounted(ranking, truth[uid])
        result['methods'][method] = {'ranked_ids': [aliases[i] for i in ranking],
                                    'gains': gains, 'dcg': sum(gains), 'idcg': ideal, 'ndcg': value}
    save(root / 'discounted_example.json', result)
    save(root / 'discounted_example_private_mapping.json', {'user_id': uid, 'asset_aliases': aliases})
    print(result)


if __name__ == '__main__':
    main()
