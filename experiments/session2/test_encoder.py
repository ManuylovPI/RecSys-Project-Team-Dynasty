"""Meaningful scorer, input isolation, and failure-policy regression checks."""
import math
import unittest

from encoder import (FIELDS, TextQueryScorer, asset_text, automatic_check, history_input,
                     messages, normalize, template, tokenize)


class EncoderTests(unittest.TestCase):
    def test_idf_cosine_and_tie_break(self):
        scorer = TextQueryScorer({'B': 'beta', 'A': 'alpha alpha', 'C': 'beta'},
                                 {'A': 1, 'B': 5, 'C': 3})
        self.assertAlmostEqual(scorer.idf['alpha'], 1 + math.log(4 / 2))
        ranking, info = scorer.rank('alpha')
        self.assertEqual(ranking, ['A', 'B', 'C'])
        self.assertEqual(info['ranked_scores'], [1.0, 0.0, 0.0])
        self.assertEqual(scorer.rank('beta')[0], ['B', 'C', 'A'])
        self.assertEqual(scorer.rank('notincorpus')[0], ['B', 'C', 'A'])
        self.assertTrue(scorer.rank('unknown null')[1]['zero_score_popularity_fallback'])

    def test_all_history_counts_and_input_isolation(self):
        assets = {f'ID{i:02}': dict.fromkeys(FIELDS, 'cafe\u0301') for i in range(23)}
        assets['ID00'].update(timestamp='2099-01-01', truth='future', riskLevel='secret')
        counts = {i: 1 for i in assets}
        counts['ID00'] = 3
        payload = history_input(counts, assets)
        self.assertEqual(len(payload['history']), 23)
        self.assertEqual(payload['history'][0]['buy_count'], 3)
        self.assertEqual(list(payload['history'][0]), ['buy_count', *FIELDS])
        self.assertEqual(template(payload).count('The recorded Buy history includes this asset.'), 25)
        self.assertNotIn('2099', str(messages(payload)))
        self.assertNotIn('secret', str(messages(payload)))
        self.assertNotIn('ID00', str(messages(payload)))
        self.assertEqual(normalize('  Not_Available '), None)
        self.assertEqual(normalize('cafe\u0301'), 'café')

    def test_corpus_only_vocabulary_and_unicode(self):
        corpus = {'A': asset_text(dict.fromkeys(FIELDS, None)), 'B': 'ÉQUITY equity'}
        scorer = TextQueryScorer(corpus, {'A': 2, 'B': 1})
        before = scorer.idf.copy()
        scorer.rank('new future label')
        self.assertEqual(before, scorer.idf)
        self.assertEqual(tokenize('assetName: null UNKNOWN ÉQUITY'), ['équity'])
        self.assertEqual(scorer.vectors['A'], {})

    def test_invalid_outputs_preserved_for_fallback(self):
        self.assertEqual(automatic_check('Recorded equity assets.', True), [])
        self.assertIn('word_cap', automatic_check('asset ' * 161, True))
        self.assertIn('no_eos_or_token_cap', automatic_check('Recorded assets.', False))
        self.assertIn('format_or_reasoning', automatic_check('<think>reason</think>', True))
        self.assertIn('multiple_lines_or_paragraphs', automatic_check('first\n\nsecond', True))


if __name__ == '__main__':
    unittest.main()
