import json
import unittest

import pilot


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.tags = ['sector=a', 'sector=b', 'sector=c', 'sector=d']
        self.table = [{'tag': tag, 'purchase_count': 4 - i, 'last_buy_date': '2021-05-01'}
                      for i, tag in enumerate(self.tags)]
        self.template = self.tags[:3]

    def test_strata_use_frozen_order(self):
        users = ['a', 'b', 'c', 'd', 'e', 'f']
        counts = [7, 3, 5, 2, 4, 9]
        self.assertEqual(pilot.select_cohort(users, {u: [None] * n for u, n in zip(users, counts)}),
                         ['a', 'b', 'c', 'e'])

    def test_prompt_diff_is_only_required_list(self):
        one = pilot.prompt_for(self.table, self.template[:1])
        two = pilot.prompt_for(self.table, self.template[:2])
        self.assertEqual(one.replace(json.dumps(self.template[:1]), json.dumps(self.template[:2]), 1), two)

    def test_second_tag_omission_changes_only_main_validity(self):
        raw = json.dumps([self.tags[0], self.tags[2], self.tags[3]])
        one, two = [pilot.resolve_profile(raw, self.table, self.template, self.template[:n])
                    for n in (1, 2)]
        self.assertTrue(one['raw_valid'])
        self.assertFalse(one['template_fallback'])
        self.assertEqual(one['effective_profile'], json.loads(raw))
        self.assertFalse(two['raw_has_all_required_tags'])
        self.assertEqual(two['raw_missing_required_tags'], [self.tags[1]])
        self.assertEqual(two['failure_kind'], 'missing_required_tags')
        self.assertTrue(two['template_fallback'])
        self.assertEqual(two['effective_profile'], self.template)

    def test_invalid_profiles_fall_back_even_when_required_tags_present(self):
        for raw, kind, compliance in (
            ('not JSON', 'invalid_json', False),
            ('{"tags": ["sector=a", "sector=b"]}', 'invalid_selection', False),
            ('["sector=a", "sector=b"]', 'invalid_selection', True),
            ('["sector=a", "sector=b", "sector=b"]', 'invalid_selection', True),
            ('["sector=a", "sector=b", "sector=unknown"]', 'invalid_selection', True),
            ('["sector=a", "sector=B", "sector=c"]', 'invalid_selection', False),
        ):
            with self.subTest(raw=raw):
                result = pilot.resolve_profile(raw, self.table, self.template, self.template[:2])
                self.assertEqual(result['failure_kind'], kind)
                self.assertEqual(result['raw_has_all_required_tags'], compliance)
                self.assertTrue(result['template_fallback'])
                self.assertEqual(result['effective_profile'], self.template)

    def test_one_observed_tag_and_generation_error(self):
        table, template = self.table[:1], self.template[:1]
        result = pilot.resolve_profile(json.dumps(template), table, template, template[:2])
        self.assertTrue(result['raw_valid'])
        result = pilot.resolve_profile(None, table, template, template[:2], 'device failure')
        self.assertEqual(result['failure_kind'], 'generation_error')
        self.assertFalse(result['raw_has_all_required_tags'])
        self.assertTrue(result['template_fallback'])
        self.assertEqual(result['effective_profile'], template)


if __name__ == '__main__':
    unittest.main()
