"""Check the configured prime on both backends, including actual field dependence."""
import importlib.util
import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import HOMOLOGY_COEFF_FIELD
from ordered_complex import OrderedComplex, _coefficient_field

spec = importlib.util.spec_from_file_location('coefficient_step04', ROOT / '04_simplex_tree_to_persistence_diagram.py')
m4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m4)


class CoefficientFieldTests(unittest.TestCase):
    def test_configured_field_is_supported(self):
        self.assertEqual(_coefficient_field(HOMOLOGY_COEFF_FIELD), HOMOLOGY_COEFF_FIELD)
        tree = OrderedComplex({(0,): 0})
        self.assertEqual(m4.get_persistence_with_singleton(tree), [(0, (0.0, float('inf')))])

    def test_projective_plane_detects_coefficient_dependence_in_both_backends(self):
        # The six-vertex triangulation of RP^2: H_1 and H_2 over F_2, neither
        # over odd prime fields. This prevents a silent fallback to F_2.
        facets = [(0, 1, 2), (0, 1, 3), (0, 2, 4), (0, 3, 5), (0, 4, 5),
                  (1, 2, 5), (1, 3, 4), (1, 4, 5), (2, 3, 4), (2, 3, 5)]
        words = {face: 0.0 for facet in facets for size in (1, 2, 3)
                 for face in itertools.combinations(facet, size)}
        tree = m4.build_gudhi_simplex_tree(words)
        ordered = OrderedComplex(words)
        for prime in (2, 11, 46337, 'Q'):
            expected = [0, 1, 2] if prime == 2 else [0]
            for backend in (tree, ordered):
                if prime == 'Q' and backend is tree:
                    continue  # GUDHI does not implement rational coefficients.
                with self.subTest(prime=prime, backend=type(backend).__name__):
                    with patch.object(m4, 'HOMOLOGY_COEFF_FIELD', prime):
                        bars = m4.get_persistence_with_singleton(backend)
                    self.assertEqual(sorted(d for d, _ in bars), expected)


if __name__ == '__main__':
    unittest.main()
