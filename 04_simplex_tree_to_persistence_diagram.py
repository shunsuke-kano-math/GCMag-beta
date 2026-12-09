"""Endpoint-labeled iBMH barcodes, with Eulerian chains on cyclic graphs."""

from datetime import datetime
import itertools
import json
import math
from pathlib import Path
import pickle
import re

import numpy as np

from ordered_complex import OrderedComplex, _coefficient_field
from gcmag_parallel import resolve_n_jobs, run_parallel

from config import (
    SIMPLEX_TREE_DIR,
    SIMPLEX_MANIFEST_FILENAME,
    PERSISTENCE_DIAGRAM_DIR,
    HOMOLOGY_COEFF_FIELD,
    DAG_PERSISTENCE_BACKEND,
    PERSISTENCE_INTERVAL_TOLERANCE,
    AUGMENTATION_TOLERANCE,
)


def load_graph_manifest(folder_path):
    """Keep all input graphs, including those with no reachable vertex pairs."""
    path = Path(folder_path) / SIMPLEX_MANIFEST_FILENAME
    if not path.exists():
        raise ValueError('Missing simplex manifest; rerun step 03 to preserve empty graphs and graph IDs')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    schema_version = manifest.get('schema_version')
    if schema_version not in (1, 2) or manifest.get('status') != 'complete':
        raise ValueError('Simplex generation is incomplete or incompatible; rerun step 03 successfully')
    graphs = manifest['graphs']
    for graph in graphs:
        if schema_version == 1:
            # The original manifest was produced only for DAG inputs.
            graph['complex_type'] = 'simplicial'
        elif graph.get('complex_type') not in ('simplicial', 'ordered'):
            raise ValueError('Manifest requires a valid complex_type; rerun step 03')
    for key in ('matrix_index', 'graph_id'):
        ids = [graph[key] for graph in graphs]
        if any(not isinstance(index, int) or index < 0 for index in ids) or len(set(ids)) != len(ids):
            raise ValueError(f'Manifest requires distinct nonnegative {key} values')
    return graphs


def process_json_to_filtered_complex(json_file_path, complex_type='simplicial',
                                     augmentation_distance=None, endpoint_pair=None,
                                     backend=None):
    """Read the internal complex K and empty-face birth d(a,b).

    Both graph types default to sparse boundary reduction. DAG words also admit
    an optional GUDHI simplex tree. Cyclic inputs require ordered cells:
    (u,v) and (v,u) have the same vertex set but are distinct generators.
    The empty face is retained separately for the augmented degree shift.
    """
    if complex_type not in ('simplicial', 'ordered'):
        raise ValueError(f'Unknown complex type: {complex_type}')
    backend = DAG_PERSISTENCE_BACKEND if backend is None else backend
    if backend not in ('boundary', 'gudhi'):
        raise ValueError('DAG_PERSISTENCE_BACKEND must be "boundary" or "gudhi"')
    if endpoint_pair is not None and endpoint_pair[0] == endpoint_pair[1]:
        raise ValueError('Eulerian endpoint components must have distinct endpoints')
    groups, empty_face_birth = _read_filtration_groups(json_file_path)
    if empty_face_birth is not None:
        augmentation_distance = empty_face_birth
    if augmentation_distance is None or not math.isfinite(augmentation_distance):
        raise ValueError(f'Missing finite empty-simplex birth in {json_file_path}; rerun step 03')
    if complex_type == 'ordered' or backend == 'boundary':
        # Step 03 writes integer letters and finite births; the constructor checks
        # distinct letters, face closure, and the filtration order on whole arrays.
        tree = OrderedComplex.from_filtration_groups(groups)
        if endpoint_pair is not None and any(tree.has_vertex(vertex) for vertex in endpoint_pair):
            raise ValueError('An internal word cannot contain its endpoints')
    else:
        tree = build_gudhi_simplex_tree(_words_from_groups(groups, endpoint_pair))
    eta = _min_vertex_birth(tree)
    if eta < augmentation_distance - AUGMENTATION_TOLERANCE:
        raise ValueError('An internal vertex appears before its empty simplex')
    return tree, augmentation_distance


def _min_vertex_birth(tree):
    """Birth of the earliest vertex of a filtered complex, ``math.inf`` when empty."""
    if isinstance(tree, OrderedComplex):
        return tree.min_vertex_birth()
    return min((time for _, time in tree.get_skeleton(0)), default=math.inf)


def _read_filtration_groups(json_file_path):
    """Return ``([(birth, [word, ...]), ...], empty_face_birth)`` with births ascending.

    The file maps each birth (as a string) to the words born there; the empty
    word ``[]`` marks d(a,b). Words are left as the lists ``json`` produced, so
    no Python-level work is done per word here.
    """
    with open(json_file_path, encoding='utf-8') as file:
        distances_and_simplices = json.load(file)
    groups = []
    empty_face_birth = None
    for distance_str, simplices in sorted(distances_and_simplices.items(), key=lambda item: float(item[0])):
        distance = float(distance_str)
        if not math.isfinite(distance):
            raise ValueError(f'Nonfinite filtration in {json_file_path}')
        if simplices.count([]):
            if empty_face_birth is None:
                empty_face_birth = distance
            simplices = [simplex for simplex in simplices if simplex]
        groups.append((distance, simplices))
    return groups, empty_face_birth


def _words_from_groups(groups, endpoint_pair=None):
    """``{word: birth}`` with the smallest birth per word, checked word by word (GUDHI path)."""
    words = {}
    for distance, simplices in groups:
        for simplex in simplices:
            if len(set(simplex)) != len(simplex):
                raise ValueError('Eulerian words cannot contain repeated vertices')
            if endpoint_pair is not None and any(vertex in endpoint_pair for vertex in simplex):
                raise ValueError('An internal word cannot contain its endpoints')
            words.setdefault(tuple(simplex), distance)
    return words


def build_gudhi_simplex_tree(words):
    """Insert ``{word: birth}`` into a SimplexTree, one batch per dimension.

    ``insert_batch`` (GUDHI >= 3.5) replaces a Python loop of ``insert`` calls.
    Both set a simplex's filtration to the minimum over the values given for it,
    and the words of step 03 are face-closed, so the resulting tree is identical.
    """
    import gudhi as gd

    tree = gd.SimplexTree()
    if not words:
        return tree
    if not hasattr(tree, 'insert_batch'):
        for word, distance in words.items():
            tree.insert(word, filtration=distance)
        return tree
    by_dimension = {}
    for word, distance in words.items():
        by_dimension.setdefault(len(word), []).append((word, distance))
    for length in sorted(by_dimension):
        items = by_dimension[length]
        vertex_array = np.array([word for word, _ in items], dtype=np.int64).T
        filtrations = np.array([distance for _, distance in items], dtype=np.float64)
        tree.insert_batch(np.ascontiguousarray(vertex_array), filtrations)
    return tree


def process_json_to_gudhi_simplex_tree(json_file_path, augmentation_distance=None):
    """Compatibility entry point for DAG files, whose words form simplices."""
    return process_json_to_filtered_complex(
        json_file_path, complex_type='simplicial', augmentation_distance=augmentation_distance,
        backend='gudhi',
    )


def display_gudhi_simplex_tree(gudhi_simplex_tree, augmentation):
    for simplex, filtration in gudhi_simplex_tree.get_filtration():
        print(f'{simplex}: {filtration}')
    print(f'Augmentation: {augmentation}')


def _component_pair(matrix_index, filename):
    """The endpoint pair encoded in a manifest filename of graph ``matrix_index``."""
    match = re.fullmatch(r'simplex_tree_(\d+)_\((\d+),\s*(\d+)\)\.json', filename)
    if match is None or int(match[1]) != matrix_index:
        raise ValueError(f'Invalid simplex filename in manifest: {filename}')
    pair = (int(match[2]), int(match[3]))
    if pair[0] == pair[1]:
        raise ValueError('Eulerian iBMH has no positive-degree diagonal endpoint component')
    return pair


def load_graph_component(folder_path, matrix_index, complex_type, filename):
    """Read one endpoint component of a graph: ``(tree, pair, d(a,b))``."""
    pair = _component_pair(matrix_index, filename)
    tree, augmentation = process_json_to_filtered_complex(
        Path(folder_path) / filename, complex_type=complex_type, endpoint_pair=pair,
    )
    return tree, pair, augmentation


def load_graph_components(folder_path, graph):
    """Build the endpoint components ``[[tree, pair], ...]`` and births of one graph."""
    graph_trees, graph_augmentations = [], []
    for filename in graph['simplex_files']:
        tree, pair, augmentation = load_graph_component(
            folder_path, graph['matrix_index'], graph['complex_type'], filename)
        graph_trees.append([tree, pair])
        graph_augmentations.append(augmentation)
    return graph_trees, graph_augmentations


def process_all_simplex_files(folder_path):
    """Read exactly the files from the completed run; ignore stale files."""
    trees, augmentations = [], []
    for graph in load_graph_manifest(folder_path):
        graph_trees, graph_augmentations = load_graph_components(folder_path, graph)
        trees.append(graph_trees)
        augmentations.append(graph_augmentations)
        print(f"Matrix {graph['graph_id']} -> {len(graph_trees)} endpoint components")
    return trees, augmentations


def get_persistence_with_singleton(gudhi_simplex_tree):
    """Include dimension zero even for any number of isolated vertices."""
    field = _coefficient_field(HOMOLOGY_COEFF_FIELD)
    if field == 'Q' and not isinstance(gudhi_simplex_tree, OrderedComplex):
        raise ValueError('Exact rational persistence requires DAG_PERSISTENCE_BACKEND="boundary"')
    return gudhi_simplex_tree.persistence(
        homology_coeff_field=field,
        persistence_dim_max=True,
    )


def component_bars(tree, pair, delta, include_infinite=False):
    """Unsorted reduced/augmented bars ``(birth, death, pair, degree)`` of one component.

    Remove exactly one earliest essential H_0 bar of a nonempty internal
    complex to pass from ordinary to reduced homology. The empty internal
    complex instead contributes the essential degree-1 endpoint bar.
    """
    if pair[0] == pair[1]:
        raise ValueError('Eulerian endpoint components must have distinct endpoints')
    if not math.isfinite(delta):
        raise ValueError('Empty-simplex birth must be finite')
    eta = _min_vertex_birth(tree)
    if eta < delta - AUGMENTATION_TOLERANCE:
        raise ValueError('Internal vertex birth must not precede d(a,b)')
    records = []
    if (math.isfinite(eta) or include_infinite) and eta - delta > AUGMENTATION_TOLERANCE:
        records.append((delta, eta, pair, 1))
    if tree.num_vertices():
        intervals = get_persistence_with_singleton(tree)
        if include_infinite:
            essential_h0 = [i for i, (dim, (_, end)) in enumerate(intervals)
                            if dim == 0 and end == math.inf]
            if not essential_h0:
                raise ValueError("A nonempty internal complex must have an essential H_0 bar")
            removed = min(essential_h0, key=lambda i: intervals[i][1][0])
        else:
            removed = None
        for i, (dimension, (birth, death)) in enumerate(intervals):
            if i == removed:
                continue
            if (math.isfinite(death) or include_infinite) and death - birth > PERSISTENCE_INTERVAL_TOLERANCE:
                records.append((birth, death, pair, dimension + 2))
    return records


def graph_bars(components, births, include_infinite=False):
    """Sorted reduced/augmented bars ``(birth, death, pair, degree)`` of one graph."""
    records = []
    for (tree, pair), delta in zip(components, births, strict=True):
        records.extend(component_bars(tree, pair, delta, include_infinite))
    records.sort()
    return records


def graph_finite_bars(components, births):
    """Compatibility entry point for the original finite-only records."""
    return graph_bars(components, births)


def _records_to_diagram(records):
    diagram = [[[birth, death], pair, np.exp(-birth) + np.exp(-death)]
               for birth, death, pair, _ in records]
    return diagram, [degree for _, _, _, degree in records]


def calculate_persistence_diagrams(gudhi_simplex_trees, augmentations, return_degrees=False,
                                   include_infinite=False):
    """Return bars [interval, endpoint_pair, weight], merging degrees.

    H_1 is [delta, eta), with delta=d(a,b) and eta the first internal vertex.
    Finite bars of ordinary H_q(K) equal those of reduced H_q(K), and give
    iBMH degree q+2. Set include_infinite=True to retain essential bars,
    with reduced H_0 and the empty-face augmentation treated explicitly.
    """
    diagrams, degrees = [], []
    for components, births in zip(gudhi_simplex_trees, augmentations, strict=True):
        diagram, graph_degrees = _records_to_diagram(graph_bars(components, births, include_infinite))
        diagrams.append(diagram)
        degrees.append(graph_degrees)
    return (diagrams, degrees) if return_degrees else diagrams


# Parallel step 04 sends about this many tasks per worker, each a run of pair
# files of roughly equal total size: a large file is a task of its own, while
# many small graphs do not pay the dispatch cost of one task per file.
TASKS_PER_WORKER = 16


def _file_runs(folder_path, components, n_tasks):
    """Split ``components`` into runs of files of about ``1 / n_tasks`` of the total bytes."""
    sizes = [(Path(folder_path) / filename).stat().st_size for _, _, filename in components]
    target = sum(sizes) / max(n_tasks, 1)
    runs, run, run_size = [], [], 0
    for component, size in zip(components, sizes):
        if run and run_size + size > target:
            runs.append(run)
            run, run_size = [], 0
        run.append(component)
        run_size += size
    if run:
        runs.append(run)
    return runs


def _components_worker(folder_path, components, include_infinite=False):
    """Read endpoint components ``[(matrix_index, complex_type, filename), ...]``.

    Returns picklable results only: ``[(pair, d(a,b), bars), ...]``.
    """
    results = []
    for matrix_index, complex_type, filename in components:
        tree, pair, delta = load_graph_component(folder_path, matrix_index, complex_type, filename)
        results.append((pair, delta, component_bars(tree, pair, delta, include_infinite)))
    return results


def run_persistent_homology_analysis(folder_path, return_degrees=False, n_jobs=None,
                                    include_infinite=False):
    """Compute diagrams; endpoint components are processed in parallel.

    Returns ``(trees, augmentations, diagrams[, degrees])``. With a single
    worker the ``trees`` entries are ``[filtered_complex, pair]`` as before.
    With several workers the complexes live in the worker processes (GUDHI
    trees cannot be pickled), so each entry is ``[None, pair]``; the pairs,
    births, and diagrams are complete either way. The unit of work is a run
    of (graph, endpoint pair) files, so a few large graphs still fill all
    workers while many small graphs do not pay for one task per file.
    """
    field = _coefficient_field(HOMOLOGY_COEFF_FIELD)
    if DAG_PERSISTENCE_BACKEND not in ('boundary', 'gudhi'):
        raise ValueError('DAG_PERSISTENCE_BACKEND must be "boundary" or "gudhi"')
    graphs = load_graph_manifest(folder_path)
    if field == 'Q' and DAG_PERSISTENCE_BACKEND == 'gudhi' and any(
            graph['complex_type'] == 'simplicial' for graph in graphs):
        raise ValueError('Exact rational persistence requires DAG_PERSISTENCE_BACKEND="boundary"')
    components = [(graph['matrix_index'], graph['complex_type'], filename)
                  for graph in graphs for filename in graph['simplex_files']]
    workers = resolve_n_jobs(n_jobs, len(components))
    if workers == 1:
        trees, augmentations = process_all_simplex_files(folder_path)
        diagrams, degrees = calculate_persistence_diagrams(
            trees, augmentations, return_degrees=True, include_infinite=include_infinite)
    else:
        trees, augmentations, diagrams, degrees = [], [], [], []
        tasks = [(folder_path, run, include_infinite)
                 for run in _file_runs(folder_path, components, TASKS_PER_WORKER * workers)]
        outcomes = iter(itertools.chain.from_iterable(run_parallel(_components_worker, tasks, n_jobs=n_jobs)))
        for graph in graphs:
            components = [next(outcomes) for _ in graph['simplex_files']]
            records = sorted(record for _, _, bars in components for record in bars)
            diagram, graph_degrees = _records_to_diagram(records)
            trees.append([[None, pair] for pair, _, _ in components])
            augmentations.append([delta for _, delta, _ in components])
            diagrams.append(diagram)
            degrees.append(graph_degrees)
            print(f"Matrix {graph['graph_id']} -> {len(components)} endpoint components")
    for index, diagram in enumerate(diagrams):
        print(f'Matrix position {index} -> {len(diagram)} intervals (include_infinite={include_infinite})')
    result = (trees, augmentations, diagrams)
    return (*result, degrees) if return_degrees else result


def save_persistent_homology_results(gudhi_simplex_trees, augmentations, persistence_diagrams_by_csv,
                                   output_dir=PERSISTENCE_DIAGRAM_DIR, graph_metadata=None,
                                   ibmh_degrees=None, include_infinite=False):
    if graph_metadata is not None and len(graph_metadata) != len(persistence_diagrams_by_csv):
        raise ValueError('Graph metadata and diagrams must have the same length')
    if ibmh_degrees is None:
        _, ibmh_degrees = calculate_persistence_diagrams(
            gudhi_simplex_trees, augmentations, return_degrees=True, include_infinite=include_infinite)
    data = {
        'pdss': persistence_diagrams_by_csv,
        'ibmh_degrees': ibmh_degrees,
        'homology_coeff_field': HOMOLOGY_COEFF_FIELD,
        'finite_only': True,
        'graphs': graph_metadata,
        'timestamp': datetime.now().isoformat(timespec='seconds'),
    }
    if include_infinite:
        data['pdss_all'] = persistence_diagrams_by_csv
        data['ibmh_degrees_all'] = ibmh_degrees
        finite = [[(point, degree) for point, degree in zip(diagram, degrees, strict=True)
                   if math.isfinite(point[0][1])]
                  for diagram, degrees in zip(persistence_diagrams_by_csv, ibmh_degrees, strict=True)]
        # Keep legacy readers/plots and explicit finite-only OT on pdss.
        data['pdss'] = [[point for point, _ in graph] for graph in finite]
        data['ibmh_degrees'] = [[degree for _, degree in graph] for graph in finite]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    for name in (f'persistence_diagram_{stamp}.pkl', 'latest_persistence_diagram.pkl'):
        with (output / name).open('wb') as file:
            pickle.dump(data, file)
    print(f'Saved persistence diagrams to {output}')
    return True


if __name__ == '__main__':
    trees, augmentations, diagrams, degrees = run_persistent_homology_analysis(
        SIMPLEX_TREE_DIR, return_degrees=True, include_infinite=True,
    )
    save_persistent_homology_results(
        trees, augmentations, diagrams,
        graph_metadata=load_graph_manifest(SIMPLEX_TREE_DIR), ibmh_degrees=degrees, include_infinite=True,
    )
