"""Synthetic profile-response tests with no model or external data."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from json_weight_constraint import WeightJsonConstraint
from user_profile_encoder import (ASSET_FIELDS, TfidfMatcher, asset_document, recommend,
                                  run, template_profile, validate_model_profile)
from user_profile_pilot import feature_table, generate_and_log, parse_feature_weights


ENERGY = 'sector=energy'
UTILITIES = 'sector=utilities'
FILLERS = [f'F{i:02d}' for i in range(10)]


def synthetic_documents():
    return {'A': ENERGY, 'B': UTILITIES, **dict.fromkeys(FILLERS, '')}


class ProfileTests(unittest.TestCase):
    def test_tokens_and_missing_attribute_values(self):
        row = {'sector': ' Health\t Care ', 'industry': 'A&B=100%', 'marketID': 'Not_Available',
               'assetCategory': ' Equity ', 'assetSubCategory': 'NAN', 'assetName': 'Ignored'}
        self.assertEqual(asset_document(row), 'assetCategory=equity sector=health%20care industry=a%26b%3D100%25')

    def test_rounding_and_lexicographic_remainder_ties(self):
        counts = {UTILITIES: 1, 'sector=materials': 1, ENERGY: 1}
        profile = template_profile(counts).split()
        self.assertEqual(profile, [ENERGY] * 22 + ['sector=materials'] * 21 + [UTILITIES] * 21)
        self.assertEqual(Counter(template_profile({ENERGY: 3, UTILITIES: 1}).split()),
                         {ENERGY: 48, UTILITIES: 16})
        self.assertEqual(template_profile({}), '')

    def test_synthetic_valid_profiles_change_the_ranking(self):
        counts = {ENERGY: 3, UTILITIES: 1}
        matcher = TfidfMatcher(synthetic_documents())
        response = ' '.join([UTILITIES] * 64)

        def synthetic_model(model_counts):
            self.assertEqual(model_counts, counts)
            return response

        self.assertEqual(validate_model_profile(response, counts), response)
        rankings = recommend(counts, matcher, FILLERS, synthetic_model)
        self.assertEqual(rankings['template'].ranking, ['A', 'B', *FILLERS[:8]])
        self.assertEqual(rankings['llm_profile'].ranking, ['B', 'A', *FILLERS[:8]])
        self.assertEqual(rankings['llm_profile'].fallback_reason, '')
        self.assertAlmostEqual(matcher.cosine_scores(template_profile(counts))['A'], 3 / math.sqrt(10))
        self.assertAlmostEqual(matcher.cosine_scores(response)['B'], 1.0)

    def test_idf_is_fit_to_the_catalogue_and_weights_raw_counts(self):
        matcher = TfidfMatcher({'A': f'assetCategory=equity {ENERGY}', 'B': 'assetCategory=equity'})
        self.assertAlmostEqual(matcher.idf[ENERGY], 1 + math.log(3 / 2))
        self.assertEqual(matcher.idf['assetCategory=equity'], 1.0)
        scores = matcher.cosine_scores(f'assetCategory=equity assetCategory=equity {ENERGY}')
        self.assertAlmostEqual(scores['B'], 2 / math.hypot(2, 1 + math.log(3 / 2)))

    def test_invalid_output_and_zero_overlap_fall_back(self):
        counts = {ENERGY: 3, UTILITIES: 1}
        matcher = TfidfMatcher(synthetic_documents())
        for response, reason in ((ENERGY, 'wrong_token_count'), (None, 'non_text_response'),
                                 (' '.join(['sector=other'] * 64), 'token_outside_user_vocabulary')):
            with self.subTest(reason=reason):
                rankings = recommend(counts, matcher, FILLERS, lambda supplied: response)
                self.assertEqual(rankings['llm_profile'].fallback_reason, reason)
                self.assertEqual(rankings['llm_profile'].ranking, rankings['template'].ranking)

        other = 'sector=other'
        response = template_profile({other: 1})
        rankings = recommend({ENERGY: 1, other: 1}, matcher, FILLERS, lambda supplied: response)
        self.assertEqual(rankings['llm_profile'].fallback_reason, 'no_overlap')
        self.assertEqual(rankings['llm_profile'].raw_response, response)
        self.assertEqual(rankings['llm_profile'].ranking, rankings['template'].ranking)
        rankings = recommend({other: 1}, matcher, FILLERS)
        self.assertEqual(rankings['template'].fallback_reason, 'no_overlap')
        self.assertEqual(rankings['template'].ranking, FILLERS)
        rankings = recommend({}, matcher, FILLERS, lambda supplied: self.fail('No attributes to send'))
        self.assertEqual(rankings['template'].ranking, FILLERS)
        self.assertEqual(rankings['llm_profile'].ranking, FILLERS)
        self.assertEqual(rankings['llm_profile'].fallback_reason, 'empty_attribute_counts')


class JsonWeightTests(unittest.TestCase):
    def test_rejects_invalid_responses(self):
        features = feature_table({f'sector={i}': 1 for i in range(9)})
        invalid = {
            '```json\n{"1":1}\n```': 'invalid_json',
            '{"1":1} extra': 'invalid_json',
            '{"1":NaN}': 'invalid_json',
            '[{"1":1}]': 'expected_json_object',
            '{}': 'empty_weights',
            '{"1":1,"1":2}': 'duplicate_feature_id',
            '{"01":1}': 'unknown_feature_id',
            '{"10":1}': 'unknown_feature_id',
            json.dumps(dict.fromkeys(features, 1)): 'too_many_features',
        }
        invalid.update({f'{{"1":{weight}}}': 'invalid_weight'
                        for weight in ('true', '1.0', '"2"', '0', '-1', '10', '[]', 'null')})
        for response, reason in invalid.items():
            with self.subTest(response=response), self.assertRaisesRegex(ValueError, f'^{reason}$'):
                parse_feature_weights(response, features)

    def test_expands_and_logs_valid_weights(self):
        counts = {UTILITIES: 8, 'sector=materials': 1, ENERGY: 5}
        self.assertEqual(feature_table(counts), feature_table(dict(reversed(list(counts.items())))))
        raw = '{"3":2,"1":2,"2":2}\n'
        backend = Mock()
        backend.generate.return_value = {'text': raw, 'seconds': 0.25}
        with TemporaryDirectory() as directory:
            log = Path(directory) / 'generations.jsonl'
            generated = generate_and_log(backend, log, 1, 'fixture', counts, response_format='weights-json')
            record = json.loads(log.read_text(encoding='utf-8'))
        expected = [ENERGY] * 22 + ['sector=materials'] * 21 + [UTILITIES] * 21
        self.assertEqual(generated.profile.split(), expected)
        self.assertEqual(record['expanded_profile'], generated.profile)
        self.assertEqual(record['response'], {'text': raw, 'seconds': 0.25})
        self.assertEqual(record['parsed_weights'], {'1': 2, '2': 2, '3': 2})
        self.assertEqual(json.loads(record['prompt'].splitlines()[-1]),
                         [[1, ENERGY, 5], [2, 'sector=materials', 1], [3, UTILITIES, 8]])
        backend.generate.assert_called_once_with(record['prompt'], max_new_tokens=192)

    def test_invalid_response_falls_back_with_original_text(self):
        raw = '{"1":1,"1":9}'
        for constraint in (None, Mock()):
            with self.subTest(constrained=constraint is not None), TemporaryDirectory() as directory:
                backend = Mock()
                backend.generate.return_value = {'text': raw, 'seconds': 0.25}
                log = Path(directory) / 'generations.jsonl'

                def generate(counts):
                    return generate_and_log(backend, log, 1, 'fixture', counts,
                                            response_format='weights-json', json_constraint=constraint)

                rankings = recommend({ENERGY: 1}, TfidfMatcher(synthetic_documents()), FILLERS, generate)
                record = json.loads(log.read_text(encoding='utf-8'))
                if constraint is not None:
                    constraint.for_features.assert_called_once_with(record['feature_table'])
                    backend.generate.assert_called_once_with(record['prompt'], max_new_tokens=192,
                                                              allowed_next_tokens=constraint.for_features.return_value)
                self.assertEqual(rankings['llm_profile'].ranking, rankings['template'].ranking)
                self.assertEqual(rankings['llm_profile'].fallback_reason, 'duplicate_feature_id')
                self.assertEqual(rankings['llm_profile'].raw_response, raw)
                self.assertEqual(record['profile_validation_error'], 'duplicate_feature_id')
                self.assertNotIn('parsed_weights', record)


class JsonWeightConstraintTests(unittest.TestCase):
    def setUp(self):
        pieces = [*'{}":,0123456789', '{"', '":', ',"', '10', '7}', '{"1":',
                  ',"1":', '},', ' ', '<eos>', '<alt-eos>']
        self.vocab = {piece: index for index, piece in enumerate(pieces)}
        self.eos_ids = [self.vocab['<eos>'], self.vocab['<alt-eos>']]
        tokenizer = Mock(all_special_ids=self.eos_ids)
        tokenizer.get_vocab.return_value = self.vocab
        tokenizer.batch_decode.side_effect = lambda rows, **kwargs: [pieces[index] for (index,) in rows]
        self.constraint = WeightJsonConstraint(tokenizer, self.eos_ids, max_features=8, max_weight=9)

    def follow(self, allowed, pieces):
        ids = []
        for piece in pieces:
            token_id = self.vocab[piece]
            self.assertIn(token_id, allowed(ids), (pieces, piece))
            ids.append(token_id)
        return allowed(ids)

    def test_multi_digit_ids_and_unique_keys(self):
        allowed = self.constraint.for_features({'1', '10'})
        after_first = self.follow(allowed, ['{"1":', '9'])
        self.assertNotIn(self.vocab[',"1":'], after_first)
        after_shared_prefix = self.follow(allowed, ['{"1":', '9', ',"', '1'])
        self.assertEqual(after_shared_prefix, [self.vocab['0']])
        self.assertEqual(self.follow(allowed, ['{"1":', '9', ',"', '1', '0', '":', '7}']), self.eos_ids)
        self.assertEqual(self.follow(allowed, ['{"', '10', '":', '7}']), self.eos_ids)

    def test_only_complete_nonempty_object_allows_eos(self):
        allowed = self.constraint.for_features({'1'})
        for pieces in ([], ['{'], ['{"1":'], ['{"1":', '7']):
            with self.subTest(pieces=pieces):
                self.assertTrue(set(self.eos_ids).isdisjoint(self.follow(allowed, pieces)))
        self.assertNotIn(self.vocab['}'], self.follow(allowed, ['{']))
        self.assertNotIn(self.vocab['},'], self.follow(allowed, ['{"1":', '7']))
        self.assertEqual(self.follow(allowed, ['{"1":', '7}']), self.eos_ids)

    def test_weights_and_object_size_are_bounded(self):
        allowed = self.constraint.for_features(set('123456789'))
        weights = self.follow(allowed, ['{"1":'])
        self.assertTrue({self.vocab[weight] for weight in '123456789'} <= set(weights))
        self.assertTrue({self.vocab['0'], self.vocab['10'], self.vocab[' ']}.isdisjoint(weights))
        pieces = ['{"1":', '1']
        for key in '2345678':
            pieces.extend([',"', key, '":', '1'])
        self.assertEqual(self.follow(allowed, pieces), [self.vocab['}']])
        self.assertEqual(self.follow(allowed, [*pieces, '}']), self.eos_ids)


class SyntheticRunTests(unittest.TestCase):
    def test_cutoff_history_limit_and_saved_failure(self):
        cutoff = '2021-06-01'
        end = '2021-07-01'
        docs = synthetic_documents()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'run'
            tables = {
                'asset_information.csv': [('ISIN', 'timestamp', 'sector'),
                                          ('A', '2021-05-31', 'Energy'), ('A', cutoff, 'Future'),
                                          ('B', '2021-01-01', 'Utilities'), ('X', '2021-01-01', 'Other'),
                                          *((isin, '2021-01-01', '') for isin in FILLERS)],
                'customer_information.csv': [('customerID', 'timestamp'), ('fixture_user', '2021-01-01')],
                'close_prices.csv': [('ISIN', 'timestamp', 'closePrice'), ('X', cutoff, 1),
                                     *((isin, '2021-05-31', 1) for isin in docs)],
                'transactions.csv': [('customerID', 'ISIN', 'transactionID', 'transactionType', 'timestamp'),
                                     *(('fixture_user', 'B', i, 'Buy', '2021-05-31') for i in range(1, 49)),
                                     ('fixture_user', 'B', 1, 'Buy', '2021-05-31'),  # Exact duplicate.
                                     ('fixture_user', 'B', 50, 'Buy', '2021-05-30'),
                                     ('fixture_user', 'A', 52, 'Buy', '2021-05-30'),
                                     ('fixture_user', 'A', 51, 'Buy', '2021-05-30'),
                                     ('fixture_user', 'A', 53, 'Buy', '2021-05-29'),
                                     ('fixture_user', 'A', -1, 'Buy', '2021-05-31'),
                                     ('fixture_user', 'A', 54, 'Sell', '2021-05-31'),
                                     ('fixture_user', 'X', 55, 'Buy', '2021-05-31'),
                                     ('fixture_user', 'B', 56, 'Buy', cutoff),
                                     ('fixture_user', 'B', 57, 'Buy', '2021-06-02'),
                                     ('fixture_user', FILLERS[0], 58, 'Buy', '2021-06-30'),
                                     ('fixture_user', 'A', 59, 'Buy', end)],
            }
            for name, rows in tables.items():
                with (root / name).open('w', encoding='utf-8', newline='') as stream:
                    csv.writer(stream).writerows(rows)
            protocol = {'cutoff': cutoff, 'end_exclusive': end, 'k': 10, 'exclude_seen': False,
                        'asset_feature_fields': list(ASSET_FIELDS), 'users': ['fixture_user'],
                        'eligible_assets': sorted(docs), 'cohort_selection': 'warm',
                        'source_sha256': {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                          for name in tables}}
            protocol['protocol_hash'] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
            reference = root / 'reference.json'
            reference.write_text(json.dumps(protocol), encoding='utf-8')

            def synthetic_invalid_response(counts):
                self.assertEqual(counts, {ENERGY: 2, UTILITIES: 48})
                return 'short synthetic response'

            metrics = run(root, reference, output, generate_profile=synthetic_invalid_response,
                          response_source='synthetic test input')
            self.assertEqual((output / 'protocol.json').read_bytes(), reference.read_bytes())
            self.assertEqual(metrics['excluded_rows'], {'exact_duplicate_rows': 1,
                                                        'reconstructed_initial_position_rows': 1})
            self.assertEqual(metrics['methods']['llm_profile']['fallback_reasons'], {'wrong_token_count': 1})
            self.assertEqual(metrics['response_source'], 'synthetic test input')
            failure = json.loads((output / 'llm_failures.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(failure['raw_response'], 'short synthetic response')
            self.assertEqual(failure['fallback_method'], 'template')
            rankings = defaultdict(list)
            with (output / 'predictions.csv').open(encoding='utf-8', newline='') as stream:
                for row in csv.DictReader(stream):
                    rankings[row['method']].append(row['ISIN'])
            self.assertEqual(rankings['template'], ['B', 'A', *FILLERS[:8]])
            self.assertEqual(rankings['llm_profile'], rankings['template'])
            expected_ndcg = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
            with (output / 'per_user.csv').open(encoding='utf-8', newline='') as stream:
                for row in csv.DictReader(stream):
                    self.assertEqual(row['relevant_count'], '2')
                    self.assertAlmostEqual(float(row['ndcg_at_10']), expected_ndcg)


if __name__ == '__main__':
    unittest.main()
