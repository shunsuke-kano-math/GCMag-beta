"""Hand-computable persistence cases for ordered injective words."""

from collections import Counter
import itertools
import math
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ordered_complex
from ordered_complex import OrderedComplex


def reference_filtration(words, tolerance=ordered_complex.FILTRATION_TOLERANCE):
    """The original word-by-word construction: ``{word: corrected birth}``."""
    births = dict(words)
    for word, birth in births.items():
        for face in (word[:i] + word[i + 1:] for i in range(len(word)) if len(word) > 1):
            if face not in births:
                raise ValueError(f'Missing ordered face {face} of {word}')
            if births[face] - birth > tolerance:
                raise ValueError(f'Face {face} is born after its coface {word}')
    for word in sorted(births, key=len, reverse=True):
        for face in (word[:i] + word[i + 1:] for i in range(len(word)) if len(word) > 1):
            births[face] = min(births[face], births[word])
    return births


def random_filtration_groups(rng, n_letters, n_generators, max_length):
    """Face-closed words as step 03 groups them: ``[(birth, [word, ...]), ...]``, births ascending."""
    births = {}
    for _ in range(n_generators):
        word = tuple(rng.sample(range(n_letters), rng.randint(1, min(max_length, n_letters))))
        birth = rng.uniform(0, 4)
        for length in range(1, len(word) + 1):
            for face in itertools.combinations(word, length):
                births[face] = min(births.get(face, birth), birth)
    groups = {}
    for word, birth in births.items():
        # Rounding noise within the tolerance, and some words listed again later.
        groups.setdefault(birth + rng.choice([0.0, 0.0, 1e-18, -1e-18]), []).append(list(word))
        if rng.random() < 0.2:
            groups.setdefault(birth + 1e-13, []).append(list(word))
    return sorted(groups.items())


class OrderedComplexTests(unittest.TestCase):
    def test_opposite_edges_form_a_circle(self):
        complex_ = OrderedComplex({(0,): 0, (1,): 0, (0, 1): 1, (1, 0): 1})
        expected = Counter({(0, (0.0, 1.0)): 1,
                            (0, (0.0, math.inf)): 1,
                            (1, (1.0, math.inf)): 1})
        for prime in (2, 3, 11, 46337):
            with self.subTest(prime=prime):
                self.assertEqual(Counter(complex_.persistence(prime)), expected)
        self.assertEqual(complex_.num_vertices(), 2)
        self.assertEqual(list(complex_.get_skeleton(0)), [([0], 0.0), ([1], 0.0)])
        self.assertEqual([word for word, _ in complex_.get_filtration()],
                         [[0], [1], [0, 1], [1, 0]])
        self.assertTrue(all(degree == 0 for degree, _ in
                            complex_.persistence(3, persistence_dim_max=False)))

    def test_triangle_fills_a_cycle(self):
        births = {(0,): 0, (1,): 0, (2,): 0,
                  (0, 1): 1, (0, 2): 1, (1, 2): 1, (0, 1, 2): 2}
        expected = Counter({(0, (0.0, 1.0)): 2,
                            (0, (0.0, math.inf)): 1,
                            (1, (1.0, 2.0)): 1})
        self.assertEqual(Counter(OrderedComplex(births).persistence(3)), expected)

    def test_all_three_letter_words_have_two_top_classes(self):
        # Six directed edges give four cycles; the six ordered triangles have
        # boundary rank four, leaving two independent two-dimensional cycles.
        # Odd characteristic checks the signs, not merely mod-two incidence.
        births = {word: len(word) - 1 for length in range(1, 4)
                  for word in itertools.permutations(range(3), length)}
        expected = Counter({(0, (0.0, 1.0)): 2,
                            (0, (0.0, math.inf)): 1,
                            (1, (1.0, 2.0)): 4,
                            (2, (2.0, math.inf)): 2})
        for prime in (2, 3, 5):
            with self.subTest(prime=prime):
                self.assertEqual(Counter(OrderedComplex(births).persistence(prime)), expected)

    def test_empty_complex_and_zero_length_intervals(self):
        self.assertEqual(OrderedComplex({}).persistence(), [])
        self.assertEqual(OrderedComplex({}).num_vertices(), 0)
        complex_ = OrderedComplex({(0,): 1, (1,): 1, (0, 1): 1})
        self.assertEqual(complex_.persistence(), [(0, (1.0, math.inf))])

    def test_signed_births(self):
        complex_ = OrderedComplex({(0,): -2, (1,): -1, (0, 1): 0})
        self.assertEqual(complex_.persistence(),
                         [(0, (-2.0, math.inf)), (0, (-1.0, 0.0))])

    def test_small_rounding_corrections_propagate_to_faces(self):
        births = {(0,): 1.5e-10, (1,): 1.5e-10, (2,): 1.5e-10,
                  (0, 1): 0.75e-10, (0, 2): 0.75e-10,
                  (1, 2): 0.75e-10, (0, 1, 2): 0}
        complex_ = OrderedComplex(births)
        self.assertTrue(all(birth == 0 for _, birth in complex_.get_filtration()))
        self.assertEqual(complex_.persistence(3), [(0, (0.0, math.inf))])
        # Constructing a complex must not mutate the input mapping.
        self.assertEqual(births[(0,)], 1.5e-10)

    def test_missing_faces_and_meaningful_filtration_errors_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Missing ordered face'):
            OrderedComplex({(0,): 0, (0, 1): 1})
        with self.assertRaisesRegex(ValueError, 'Missing ordered face'):
            OrderedComplex({(0,): 0, (1,): 0, (2,): 0,
                            (0, 1): 1, (2, 0): 1, (1, 2): 1, (0, 1, 2): 2})
        with self.assertRaisesRegex(ValueError, 'born after'):
            OrderedComplex({(0,): 1e-4, (1,): 0, (0, 1): 0})

    def test_invalid_words_and_nonfinite_births_are_rejected(self):
        for births in ({(): 0}, {(0, 0): 0}, {('a',): 0}, {(True,): 0},
                       {(0,): math.inf}, {(0,): -math.inf}, {(0,): math.nan}):
            with self.subTest(births=births), self.assertRaises(ValueError):
                OrderedComplex(births)

    def test_array_and_dictionary_constructions_agree(self):
        rng = random.Random(7)
        for trial in range(60):
            groups = random_filtration_groups(rng, rng.randint(1, 8), rng.randint(1, 10), 5)
            if trial % 3 == 2:  # large labels and labels of either sign
                groups = [(birth, [[letter * 10 ** 12 - 3 for letter in word] for word in words])
                          for birth, words in groups]
            expected = reference_filtration({tuple(word): birth for birth, words in reversed(groups)
                                             for word in words})
            results = []
            for threshold in (0, 10 ** 6):
                with patch.object(ordered_complex, 'SMALL_COMPLEX_WORDS', threshold):
                    complex_ = OrderedComplex.from_filtration_groups(groups)
                    mapping = OrderedComplex({tuple(word): birth for birth, words in reversed(groups)
                                              for word in words}, validate=False)
                for built in (complex_, mapping):
                    filtration = list(built.get_filtration())
                    self.assertEqual(dict((tuple(word), birth) for word, birth in filtration), expected)
                    self.assertEqual([tuple(word) for word, _ in filtration],
                                     sorted(expected, key=lambda word: (expected[word], len(word), word)))
                    results.append((filtration, built.persistence('Q'), built.persistence(2),
                                    built.persistence(11), built.num_vertices(), built.min_vertex_birth(),
                                    sorted(label for label in expected if built.has_vertex(label[0]))))
            self.assertTrue(all(result == results[0] for result in results), trial)

    def test_array_construction_rejects_the_same_inputs(self):
        with patch.object(ordered_complex, 'SMALL_COMPLEX_WORDS', 0):
            with self.assertRaisesRegex(ValueError, 'Missing ordered face'):
                OrderedComplex({(0,): 0, (1,): 0, (2,): 0, (0, 1): 1, (2, 0): 1, (1, 2): 1, (0, 1, 2): 2})
            with self.assertRaisesRegex(ValueError, 'born after'):
                OrderedComplex({(0,): 1e-4, (1,): 0, (0, 1): 0})
            with self.assertRaisesRegex(ValueError, 'distinct'):
                OrderedComplex.from_filtration_groups([(0.0, [[0], [1]]), (1.0, [[0, 0]])])
            with self.assertRaises(ValueError):
                OrderedComplex.from_filtration_groups([(math.inf, [[0]])])
            big = 10 ** 15
            complex_ = OrderedComplex({(0,): 0, (big,): 0, (0, big): 1, (big, 0): 1})
            self.assertEqual(Counter(complex_.persistence(2)),
                             Counter({(0, (0.0, 1.0)): 1, (0, (0.0, math.inf)): 1, (1, (1.0, math.inf)): 1}))
            self.assertTrue(complex_.has_vertex(big))

    def test_hash_collisions_are_detected_and_retried(self):
        rng = random.Random(11)
        groups = random_filtration_groups(rng, 6, 8, 4)
        expected = reference_filtration({tuple(word): birth for birth, words in reversed(groups) for word in words})
        # Multiplier 1 hashes a word to the sum of its letters, so anagrams collide;
        # the verification must notice and the next multiplier must take over.
        with patch.object(ordered_complex, 'SMALL_COMPLEX_WORDS', 0), patch.object(
                ordered_complex, '_HASH_MULTIPLIERS', (1, ordered_complex._HASH_MULTIPLIERS[0])):
            complex_ = OrderedComplex.from_filtration_groups(groups)
            self.assertEqual(dict((tuple(word), birth) for word, birth in complex_.get_filtration()), expected)
        with patch.object(ordered_complex, 'SMALL_COMPLEX_WORDS', 0), patch.object(
                ordered_complex, '_HASH_MULTIPLIERS', (1,)), self.assertRaises(RuntimeError):
            OrderedComplex({(0,): 0, (1,): 0, (0, 1): 1, (1, 0): 1})

    def test_coefficient_field_validation(self):
        complex_ = OrderedComplex({(0,): 0})
        for field in (0, 1, -2, 4, 9, 46338, 3.0, True, '3'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                complex_.persistence(field)


if __name__ == '__main__':
    unittest.main()
