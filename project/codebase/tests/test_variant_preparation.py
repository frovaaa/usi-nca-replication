"""Software checks only: no LLM calls, Docker, or research results."""
import ast
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from suggest import parse_suggestion
from prepare_variants import mutations, mappings, rename, structure


class PreparationChecks(unittest.TestCase):
    def test_three_names_and_null(self):
        item = {'original': 'length', 'descriptive': 'elapsed_time', 'misleading': 'remaining_time'}
        self.assertEqual(parse_suggestion(json.dumps(item))[0], item)
        self.assertEqual(parse_suggestion('```json\n' + json.dumps(item) + '\n```')[0], item)
        self.assertEqual(parse_suggestion('null'), (None, False))

    def test_parser_rejects_invalid_names_or_extra_fields(self):
        item = {'original': 'length', 'descriptive': 'longest_run', 'misleading': 'shortest_run'}
        for bad in [{**item, 'misleading': 'shortest run'}, {**item, 'reason': 'extra'},
                    {**item, 'misleading': 'longest_run'}, {**item, 'original': 'for'}]:
            with self.assertRaises(ValueError):
                parse_suggestion(json.dumps(bad))

    def test_mapping_assigns_neutral_and_preserves_interface(self):
        code = 'def f(x):\n    length = x\n    return length\n'
        suggestion = {'suitable': True, 'renamings': [
            {'original': 'length', 'descriptive': 'longest_run', 'misleading': 'shortest_run'}]}
        mapping = mappings(code, suggestion)
        self.assertEqual(mapping['neutral'], {'length': 'value_1'})
        renamed = rename(code, mapping['descriptive'])
        self.assertIn('def f(x):', renamed)
        for original in ('x', 'missing'):
            with self.assertRaises(ValueError):
                mappings(code, {'suitable': True, 'renamings': [
                    {'original': original, 'descriptive': 'longest_run', 'misleading': 'shortest_run'}]})

    def test_swap_is_simultaneous_and_preserves_literals(self):
        code = 'def f(x):\n    max_count = x\n    min_count = 0\n    # max_count\n    return max_count, min_count, "max_count"\n'
        renamed = rename(code, {'max_count': 'min_count', 'min_count': 'max_count'})
        self.assertIn('return min_count, max_count, "max_count"', renamed)
        self.assertIn('# max_count', renamed)

    def test_expanded_mutations_are_deterministic_and_single_location(self):
        code = 'def f(xs):\n    total = 0\n    for i in range(len(xs)):\n        total += xs[0] + i\n    return total > 2\n'
        first = list(mutations(code))
        self.assertEqual(first, list(mutations(code)))
        rules = {m['rule'] for m, _ in first}
        self.assertTrue({'comparison_boundary', 'reverse_comparison', 'arithmetic_operator',
                         'range_stop_plus_one', 'range_stop_minus_one', 'first_to_last_index'} <= rules)
        fingerprints = set()
        for mutation, changed in first:
            self.assertEqual(code.count(mutation['original']), 1)
            self.assertEqual(changed, code.replace(mutation['original'], mutation['replacement'], 1))
            compile(changed, '<fixture>', 'exec')
            self.assertNotEqual(structure(code), structure(changed))
            fingerprints.add(structure(changed))
        self.assertEqual(len(fingerprints), len(first))

    def test_range_step_is_unchanged(self):
        code = 'def f(n):\n    total = 0\n    for i in range(1, n, 2):\n        total += i\n    return total\n'
        for mutation, changed in mutations(code):
            if mutation['rule'].startswith('range_stop_'):
                tree = ast.parse(changed)
                call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'range')
                self.assertEqual(call.args[0].value, 1)
                self.assertEqual(call.args[2].value, 2)


if __name__ == '__main__':
    unittest.main()
