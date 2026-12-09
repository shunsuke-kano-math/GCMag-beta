"""Filtered complexes of injective words, with ordered simplicial boundaries.

Unlike a simplex tree, this representation distinguishes ``(u, v)`` from
``(v, u)``.  A word of length n + 1 is an n-cell; its i-th face deletes the
i-th letter with coefficient (-1)**i.  Empty words and the augmentation used
for endpoint iBMH are handled by the caller.
"""

from collections.abc import Mapping
import itertools
import math
from numbers import Integral

import numpy as np


FILTRATION_TOLERANCE = 1e-10
MAX_COEFFICIENT_FIELD = 46337
# Inputs with at most this many words are closed with dictionaries; array
# operations have a fixed cost that only pays off above it.
SMALL_COMPLEX_WORDS = 128


def _coefficient_prime(value):
    """Validate the same prime range supported by GUDHI's persistence API."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError('The homology coefficient field must be an integer prime')
    value = int(value)
    if not 2 <= value <= MAX_COEFFICIENT_FIELD:
        raise ValueError(f'The homology coefficient field must be between 2 and {MAX_COEFFICIENT_FIELD}')
    if any(value % divisor == 0 for divisor in range(2, math.isqrt(value) + 1)):
        raise ValueError('The homology coefficient field must be prime')
    return value


def _coefficient_field(value):
    """A supported prime, or the literal ``'Q'`` for exact rational homology."""
    if isinstance(value, str) and value == 'Q':
        return value
    return _coefficient_prime(value)


def _primitive_column(column):
    """Remove a common integer factor, without changing the Q-column span."""
    divisor = 0
    for value in column.values():
        divisor = math.gcd(divisor, value)
        if divisor == 1:
            break
    if divisor > 1:
        return {row: value // divisor for row, value in column.items()}
    return column


def _cancel_rational_pivot(column, previous, pivot):
    """Cancel a pivot over Q using exact integers, with no Fraction objects.

    If the pivot coefficients are a and b, replace c by (b/g)c-(a/g)v,
    where g=gcd(a,b). This is a nonzero rescaling and an earlier-column
    operation over Q. Removing the resulting column's content controls
    coefficient growth; it is not reduction modulo an integer.
    """
    divisor = math.gcd(column[pivot], previous[pivot])
    scale, factor = previous[pivot] // divisor, column[pivot] // divisor
    if scale != 1:
        column = {row: value * scale for row, value in column.items()}
    for row, coefficient in previous.items():
        value = column.get(row, 0) - factor * coefficient
        if value:
            column[row] = value
        else:
            column.pop(row, None)
    return _primitive_column(column)


# Rows of the padded letter table are matched by 64-bit polynomial hashes
# (digits ``letter - pad``, multiplier R, arithmetic modulo 2**64). Every match
# is verified letter by letter, so a collision can only cost a retry with the
# next multiplier, never a wrong face.
_HASH_MULTIPLIERS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93)


class _HashCollision(Exception):
    pass


def _row_hashes(digits, multiplier):
    """Hashes of the rows of ``digits`` (uint64, zero-padded) and of their faces.

    A row's hash is ``sum(d_j * R**j)`` modulo 2**64, so trailing zeros (the
    padding) do not count. Deleting digit p keeps the terms below p and
    divides the terms above p by R, which is invertible modulo 2**64 because
    R is odd: ``face_p = prefix_p + (hash - prefix_{p+1}) * R**-1``.
    """
    rows, width = digits.shape
    r = np.uint64(multiplier)
    r_inverse = np.uint64(pow(multiplier, -1, 2 ** 64))
    with np.errstate(over='ignore'):
        powers = np.cumprod(np.array([1] + [multiplier] * (width - 1), dtype=np.uint64))
        np.multiply(digits, powers[None, :], out=digits)  # digits are not needed afterwards
        prefixes = np.zeros((rows, width + 1), dtype=np.uint64)
        np.cumsum(digits, axis=1, out=prefixes[:, 1:])
        keys = prefixes[:, width].copy()
        face_keys = keys[:, None] - prefixes[:, 1:]
        face_keys *= r_inverse
        face_keys += prefixes[:, :width]
    return keys, face_keys


def _match_faces(padded, lengths, multiplier):
    """Deduplicate the rows and look up every row's faces; verified exactly.

    Rows must be sorted by length, longest first. Returns ``(keep, face_index)``:
    the first row of each distinct word, and for the kept rows the row index
    of each face (column p deletes letter p; -1 beyond the word's length).
    Missing faces raise ``ValueError``; a hash collision raises
    ``_HashCollision`` so the caller can try another multiplier.
    """
    count, width = padded.shape
    pad = padded.min()
    digits = np.subtract(padded, pad, dtype=np.uint64, casting='unsafe')  # padding -> 0, letters >= 1
    keys, face_keys = _row_hashes(digits, multiplier)
    del digits
    _, keep, inverse = np.unique(keys, return_index=True, return_inverse=True)
    if len(keep) < count:  # repeated words, or distinct words with equal hashes
        if not np.array_equal(padded[keep[inverse]], padded):
            raise _HashCollision
        keep.sort()
        padded, lengths, keys, face_keys = padded[keep], lengths[keep], keys[keep], face_keys[keep]
        count = len(keep)
    else:
        keep = np.arange(count)
    del inverse
    order = np.argsort(keys, kind='stable')
    sorted_keys = keys[order]
    face_index = np.full((count, width), -1, dtype=np.int64)
    for position in range(width - 1 if width > 1 else 0, -1, -1):
        rows = int(np.count_nonzero(lengths > max(position, 1)))  # a prefix: longest words first
        if not rows:
            continue
        wanted = face_keys[:rows, position]
        found_at = np.minimum(np.searchsorted(sorted_keys, wanted), count - 1)
        found = sorted_keys[found_at] == wanted
        if not found.all():
            k = int(np.flatnonzero(~found)[0])
            word = padded[k, :lengths[k]].tolist()
            raise ValueError(f'Missing ordered face {tuple(word[:position] + word[position + 1:])} of {tuple(word)}')
        index = order[found_at]
        candidate = padded[index]
        if not (np.array_equal(candidate[:, :position], padded[:rows, :position])
                and np.array_equal(candidate[:, position:width - 1], padded[:rows, position + 1:])
                and np.all(candidate[:, width - 1] == pad)):
            raise _HashCollision
        face_index[:rows, position] = index
    return keep, face_index


def _word_faces(word):
    return (word[:index] + word[index + 1:] for index in range(len(word)))


def _close_small(words, births, tolerance):
    """Face closure, checks, and rounding correction with plain dictionaries.

    Returns the cells sorted by (birth, length, letters) as lists:
    ``lengths, births, letters, face indices``.
    """
    birth_of = {}
    for word, birth in zip(words, births, strict=True):
        word = tuple(word)
        if not word:
            raise ValueError('Each cell must be a nonempty tuple; handle the empty face separately')
        if len(set(word)) != len(word):
            raise ValueError(f'An ordered cell must have distinct vertices: {word}')
        if not math.isfinite(birth):
            raise ValueError(f'Filtration must be finite for word {word}')
        birth_of.setdefault(word, birth)  # the first occurrence of a repeated word wins
    # Check the original codimension-one inequalities before propagating
    # corrections: several tiny rounding errors may accumulate along faces.
    for word, birth in birth_of.items():
        if len(word) > 1:
            for face in _word_faces(word):
                if face not in birth_of:
                    raise ValueError(f'Missing ordered face {face} of {word}')
                if birth_of[face] - birth > tolerance:
                    raise ValueError(f'Face {face} is born after its coface {word}')
    for word in sorted(birth_of, key=len, reverse=True):
        if len(word) > 1:
            for face in _word_faces(word):
                birth_of[face] = min(birth_of[face], birth_of[word])
    ordered = sorted(birth_of, key=lambda word: (birth_of[word], len(word), word))
    rank = {word: index for index, word in enumerate(ordered)}
    faces = [[rank[face] for face in _word_faces(word)] if len(word) > 1 else [] for word in ordered]
    return [len(word) for word in ordered], [birth_of[word] for word in ordered], [list(word) for word in ordered], faces


def _close_vectorized(words, births, tolerance):
    """The same construction as :func:`_close_small` on whole arrays.

    Every word becomes one row of a padded integer table; rows and their
    faces are matched through hashed, verified row keys, so the face closure,
    the filtration checks, and the birth corrections are a handful of array
    operations instead of a loop over words and faces.
    """
    count = len(words)
    lengths = np.fromiter(map(len, words), dtype=np.int64, count=count)
    if lengths.min() < 1:
        raise ValueError('Each cell must be a nonempty tuple; handle the empty face separately')
    total = int(lengths.sum())
    flat = np.fromiter(itertools.chain.from_iterable(words), dtype=np.int64, count=total)
    width = int(lengths.max())
    pad = int(flat.min()) - 1

    starts = np.cumsum(lengths) - lengths
    padded = np.full((count, width), pad, dtype=np.int64)
    padded[np.repeat(np.arange(count), lengths), np.arange(total) - np.repeat(starts, lengths)] = flat
    del flat, starts
    # Longest words first (stable, so a repeated word still keeps its first birth).
    by_length = np.argsort(-lengths, kind='stable')
    lengths, births, padded = lengths[by_length], births[by_length], padded[by_length]
    if width > 1:
        ordered = np.sort(padded, axis=1)
        repeated = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] != pad)
        bad = np.flatnonzero(repeated.any(axis=1))
        if len(bad):
            raise ValueError('An ordered cell must have distinct vertices: '
                             f'{tuple(padded[bad[0], :lengths[bad[0]]].tolist())}')
    for multiplier in _HASH_MULTIPLIERS:
        try:
            keep, face_index = _match_faces(padded, lengths, multiplier)
            break
        except _HashCollision:
            continue
    else:  # pragma: no cover - four independent 64-bit collisions
        raise RuntimeError('Could not build collision-free row keys')
    # A repeated word keeps its first birth.
    lengths, births, padded = lengths[keep], births[keep], padded[keep]
    count = len(keep)
    current = births.copy()

    if width > 1:
        for position in range(width):
            rows = np.flatnonzero(face_index[:, position] >= 0)
            late = births[face_index[rows, position]] - births[rows] > tolerance
            if late.any():
                k = int(rows[int(np.flatnonzero(late)[0])])
                word = padded[k, :lengths[k]].tolist()
                raise ValueError(f'Face {tuple(word[:position] + word[position + 1:])} is born after '
                                 f'its coface {tuple(word)}')
        # Longest words first, so that corrections cascade down through the faces.
        for length in range(width, 1, -1):
            selected = np.flatnonzero(lengths == length)
            if len(selected):
                np.minimum.at(current, face_index[selected, :length].ravel(),
                              np.repeat(current[selected], length))

    # Global order: birth, then length, then the letters (padding never decides, as
    # cells of equal length are padded in the same columns).
    order = np.lexsort(tuple(padded[:, column] for column in range(width - 1, -1, -1)) + (lengths, current))
    rank = np.empty_like(order)
    rank[order] = np.arange(count)
    faces = rank[face_index]
    faces[face_index < 0] = -1
    del face_index
    faces = faces[order]
    padded = padded[order]
    return lengths[order], current[order], padded, faces


class OrderedComplex:
    """A finite, face-closed filtered complex of nonempty injective words.

    ``word_filtrations`` maps tuples of integer vertex labels to finite births.
    All nonempty codimension-one faces must be supplied explicitly.  Filtration
    violations up to ``filtration_tolerance`` are treated as rounding error:
    face births are lowered, propagating the correction through their faces.
    Larger violations are rejected instead of silently changing the input.

    The read and persistence methods use the corresponding SimplexTree return
    formats.  Persistence is ordinary, unaugmented homology, including essential
    intervals and excluding zero-length intervals.
    """

    def __init__(self, word_filtrations, *, filtration_tolerance=FILTRATION_TOLERANCE, validate=True):
        """``validate=False`` skips the per-letter type checks.

        The caller then guarantees nonempty tuples of ``int`` letters with
        finite float births, as step 03's files do. Distinct letters, the face
        closure, and the filtration order are always checked.
        """
        if not isinstance(word_filtrations, Mapping):
            raise TypeError('Word filtrations must be a mapping from tuples to births')
        if validate:
            words = []
            births = []
            for word, birth in word_filtrations.items():
                if not isinstance(word, tuple) or not word:
                    raise ValueError('Each cell must be a nonempty tuple; handle the empty face separately')
                if any(isinstance(vertex, bool) or not isinstance(vertex, Integral) for vertex in word):
                    raise ValueError('Vertex labels must be integers')
                word = tuple(int(vertex) for vertex in word)
                if len(set(word)) != len(word):
                    raise ValueError(f'An ordered cell must have distinct vertices: {word}')
                birth = float(birth)
                if not math.isfinite(birth):
                    raise ValueError(f'Filtration must be finite for word {word}')
                words.append(word)
                births.append(birth)
        else:
            words = list(word_filtrations.keys())
            births = list(word_filtrations.values())
        self._build(words, births, filtration_tolerance)

    @classmethod
    def from_filtration_groups(cls, groups, *, filtration_tolerance=FILTRATION_TOLERANCE):
        """Build from ``[(birth, [word, ...]), ...]`` as step 03 writes them, births ascending.

        Words are lists or tuples of ``int`` letters (their types are not
        checked, as with ``validate=False``). A word listed under several
        births keeps the first, i.e. smallest, one.
        """
        groups = list(groups)
        words = list(itertools.chain.from_iterable(group for _, group in groups))
        if len(words) <= SMALL_COMPLEX_WORDS:
            births = [float(birth) for birth, group in groups for _ in group]
        else:
            births = np.repeat(np.fromiter((birth for birth, _ in groups), dtype=float, count=len(groups)),
                               np.fromiter((len(group) for _, group in groups), dtype=np.int64, count=len(groups)))
        complex_ = cls.__new__(cls)
        complex_._build(words, births, filtration_tolerance)
        return complex_

    def _build(self, words, births, filtration_tolerance):
        """Face closure, rounding correction, and sorting; see :func:`_close_small`.

        Every nonempty codimension-one face must be present; a face born after
        its coface by more than the tolerance (both births as given) is an
        error; otherwise face births are lowered to their cofaces' births,
        longest words first, so that corrections propagate down through the
        faces. Cells are then ordered by (birth, length, letters). Inputs with
        more than ``SMALL_COMPLEX_WORDS`` words use the array implementation.
        """
        tolerance = float(filtration_tolerance)
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError('Filtration tolerance must be finite and nonnegative')
        if len(words) != len(births):
            raise ValueError('Every word needs one birth')
        if not words or len(words) <= SMALL_COMPLEX_WORDS:
            births = births.tolist() if isinstance(births, np.ndarray) else [float(birth) for birth in births]
            lengths, births, letters, faces = _close_small(words, births, tolerance)
            vertices = [row[0] for row, length in zip(letters, lengths) if length == 1]
        else:
            births = np.asarray(births, dtype=float)
            if not np.all(np.isfinite(births)):
                raise ValueError('Filtration must be finite for every word')
            lengths, births, letters, faces = _close_vectorized(words, births, tolerance)
            vertices = letters[lengths == 1, 0].tolist()
            lengths, births = lengths.tolist(), births.tolist()
        # Lengths and births are plain lists: the reduction is scalar work, where
        # array indexing is slow. Letters and faces from the array path stay padded
        # arrays (a list of lists of a large complex costs several times the memory);
        # the reduction converts the faces of one dimension at a time.
        self._lengths, self._births, self._letters, self._faces = lengths, births, letters, faces
        self._vertices = frozenset(vertices)
        self._num_vertices = len(self._vertices)
        self._dimension = max(self._lengths, default=0) - 1
        self._persistence_cache = {}

    def _cells(self, max_length=None):
        letters = self._letters.tolist() if isinstance(self._letters, np.ndarray) else self._letters
        return [(row[:length], birth) for row, length, birth in zip(letters, self._lengths, self._births)
                if max_length is None or length <= max_length]

    def num_vertices(self):
        return self._num_vertices

    def has_vertex(self, label):
        """Whether ``label`` is a vertex; by face closure, whether any word uses it."""
        return label in self._vertices

    def min_vertex_birth(self):
        """Birth of the earliest vertex, ``math.inf`` for the empty complex."""
        # Cells are sorted by birth, so the first vertex in the order is the earliest.
        return next((birth for birth, length in zip(self._births, self._lengths) if length == 1), math.inf)

    def get_filtration(self):
        """Iterate over (ordered vertex list, birth), with faces before cofaces."""
        return iter(self._cells())

    def get_skeleton(self, dimension):
        """Iterate over all cells of dimension at most ``dimension``."""
        return iter(self._cells(dimension + 1))

    def persistence(self, homology_coeff_field=11, persistence_dim_max=True):
        """Return intervals over F_p, or exactly over Q when the field is ``'Q'``.

        Death is ``math.inf`` for essential classes.  The returned list is sorted
        by degree, birth, and death.  Set ``persistence_dim_max=False`` to omit
        classes in the complex's highest cell dimension, as in SimplexTree.
        """
        prime = _coefficient_field(homology_coeff_field)
        if prime not in self._persistence_cache:
            self._persistence_cache[prime] = tuple(self._reduce_boundary(prime))
        intervals = self._persistence_cache[prime]
        return [interval for interval in intervals
                if persistence_dim_max or interval[0] < self._dimension]

    def _reduce_boundary(self, prime):
        """Standard column reduction with the clearing ('twist') optimization.

        Columns are reduced one dimension at a time from the top down. When a
        d-column acquires pivot row p, the (d-1)-cell p is known to be a cycle
        whose column would reduce to zero, so it is never reduced. The pairing,
        and therefore the barcode, is the same as for the plain column order.
        """
        rational = prime == 'Q'
        negative_one = -1 if rational else prime - 1
        lengths, births, faces = self._lengths, self._births, self._faces
        columns_by_dimension = {}
        for index, length in enumerate(lengths):
            columns_by_dimension.setdefault(length - 1, []).append(index)
        pivot_columns = {}
        cleared = set()
        zero_columns = set()
        intervals = []

        for dimension in sorted(columns_by_dimension, reverse=True):
            if dimension == 0:
                zero_columns.update(columns_by_dimension[0])
                continue
            columns = columns_by_dimension[dimension]
            if isinstance(faces, np.ndarray):
                face_lists = faces[columns, :dimension + 1].tolist()
            else:
                face_lists = [faces[column_index][:dimension + 1] for column_index in columns]
            for column_index, face_list in zip(columns, face_lists):
                if column_index in cleared:
                    zero_columns.add(column_index)
                    continue
                column = {face: (1 if k % 2 == 0 else negative_one) for k, face in enumerate(face_list)}
                while column:
                    pivot = max(column)
                    previous = pivot_columns.get(pivot)
                    if previous is None:
                        break
                    if rational:
                        column = _cancel_rational_pivot(column, previous, pivot)
                        continue
                    # Stored pivot columns are normalized to pivot coefficient one.
                    factor = column[pivot]
                    for row, coefficient in previous.items():
                        value = (column.get(row, 0) - factor * coefficient) % prime
                        if value:
                            column[row] = value
                        else:
                            column.pop(row, None)

                if not column:
                    zero_columns.add(column_index)
                    continue

                pivot = max(column)
                if rational:
                    column = _primitive_column(column)
                    if column[pivot] < 0:
                        column = {row: -value for row, value in column.items()}
                    pivot_columns[pivot] = column
                else:
                    inverse = pow(column[pivot], -1, prime)
                    pivot_columns[pivot] = {row: coefficient * inverse % prime
                                            for row, coefficient in column.items()}
                cleared.add(pivot)
                birth, death = births[pivot], births[column_index]
                if death > birth:
                    intervals.append((lengths[pivot] - 1, (birth, death)))

        for index in zero_columns.difference(pivot_columns):
            intervals.append((lengths[index] - 1, (births[index], math.inf)))
        return sorted(intervals, key=lambda interval: (interval[0], *interval[1]))
