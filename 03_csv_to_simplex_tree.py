import numpy as np
import networkx as nx
import math
import itertools
import time
import random
from collections import defaultdict
import heapq
import pandas as pd
import json
import os
from collections import OrderedDict
import glob
import re
import argparse

# Import configuration
from config import (
    DEBUG,
    TRANSPOSE_ADJACENCY_MATRIX,
    GRAPH_INPUT_DIR,
    SIMPLEX_TREE_DIR,
    SIMPLEX_MANIFEST_FILENAME,
    GRAPH_INPUT_PATTERN,
    GRAPH_WEIGHT_TRANSFORM,
    VERTEX_SUBSET,
    MAX_PATH_LENGTH,
    WEIGHT_NOISE,
    WEIGHT_ROUNDING_DECIMALS,
    SIMPLEX_TREE_TOLERANCE,
    CSV_PREVIEW_ROWS,
    CSV_PREVIEW_COLS,
    CSV_SEPARATORS,
    DISTANCE_DISPLAY_DECIMALS_GRAPH,
    DISTANCE_DISPLAY_DECIMALS_CONSOLE,
)
from gcmag_parallel import resolve_n_jobs, run_parallel


def extract_index_from_filename(file_path, fallback=10**12):
    """Extract a trailing numeric CSV index, or return a fallback value."""
    match = re.search(r'_(\d+)\.csv$', os.path.basename(file_path))
    return int(match.group(1)) if match else fallback


def get_weight_transform(transform_name):
    """Return a weight transformation callable for a named CLI/config option."""
    normalized_name = str(transform_name).lower()
    if normalized_name in {"identity", "none", "raw"}:
        return None
    if normalized_name == "neglogabs":
        return lambda x: -np.log(np.abs(x))
    raise ValueError(f"Unsupported weight transform: {transform_name}")


class WeightedDiGraph:
    """
    Weighted directed graph with distance computation capabilities.
    
    This class represents a weighted directed graph and provides methods
    for computing shortest paths and distances between vertices using NetworkX.
    Supports both positive and negative edge weights.
    
    Attributes:
        graph (nx.DiGraph): NetworkX directed graph object
        chosen_vertices (list): List of vertices to consider
        has_negative_weights (bool): Whether the graph contains negative weights
    """
    def __init__(
            self, 
            adjacency_matrix, 
            vertex_subset=None, 
            max_path_length=None,
            weight_noise=0, 
            weight_rounding_decimals=None, 
            adjacency_matrix_processing_function=None,
            zero_means_no_edge=True,
    ):
        """
        Initialize WeightedDiGraph from adjacency matrix.
        
        Parameters:
            adjacency_matrix (np.ndarray): Square matrix of edge weights
            vertex_subset (list, optional): Subset of vertices to process
            max_path_length (int, optional): Maximum number of edges in generated paths
            weight_noise (float): Noise factor for edge weights
            weight_rounding_decimals (int, optional): Decimal places for rounding
            adjacency_matrix_processing_function (callable, optional): 
                Function to transform adjacency matrix values
        """
        if adjacency_matrix.shape[0] != adjacency_matrix.shape[1]:
            raise ValueError('The input should be a square matrix')

        num_vertices = adjacency_matrix.shape[0]
        processed_adjacency_matrix = np.zeros((num_vertices, num_vertices))

        if vertex_subset is None:
            self.chosen_vertices = list(range(num_vertices))
        else:
            self.chosen_vertices = list(vertex_subset)
        self.max_path_length = self._resolve_max_path_length(max_path_length)

        processed_adjacency_matrix = adjacency_matrix.astype(float)
        if zero_means_no_edge:
            processed_adjacency_matrix[processed_adjacency_matrix == 0] = np.nan

        if adjacency_matrix_processing_function is not None:
            mask = ~np.isnan(processed_adjacency_matrix) & ~np.isinf(processed_adjacency_matrix)
            processed_adjacency_matrix[mask] = adjacency_matrix_processing_function(adjacency_matrix[mask])
        else:
            # If None, use original values with only weight_noise applied
            mask = ~np.isnan(processed_adjacency_matrix) & ~np.isinf(processed_adjacency_matrix)
            processed_adjacency_matrix[mask] = adjacency_matrix[mask] * (1 + weight_noise)
        

        if weight_rounding_decimals is not None:
            processed_adjacency_matrix[mask] = round(processed_adjacency_matrix[mask], weight_rounding_decimals)

        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(self.chosen_vertices)

        self.has_negative_weights = False

        for node_i in self.chosen_vertices:
            for node_j in self.chosen_vertices:
                i, j = node_i, node_j
                if np.isfinite(processed_adjacency_matrix[i, j]):
                    weight = processed_adjacency_matrix[i, j]
                    self.graph.add_edge(node_i, node_j, weight=weight)
                    if weight < 0:
                        self.has_negative_weights = True


    @classmethod
    def from_csv_to_weighted_digraph(cls, csv_file_path, transpose_adjacency_matrix=None, **kwargs):
        adjacency_matrix = cls._csv_to_adjacency_matrix(csv_file_path, transpose_adjacency_matrix)
        return cls(adjacency_matrix, **kwargs)


    def _resolve_max_path_length(self, max_path_length):
        """
        Resolve the configured maximum path length.

        If no value is specified, include every path with distinct vertices.
        """
        if max_path_length is None:
            return max(0, len(self.chosen_vertices) - 1)

        resolved = int(max_path_length)
        if resolved < 0:
            raise ValueError("max_path_length must be non-negative")
        return resolved


    @staticmethod
    def _csv_to_adjacency_matrix(csv_file_path, transpose_adjacency_matrix=None):
        """Read numeric or labeled square CSVs; zero sums are valid graph data."""
        for separator in CSV_SEPARATORS:
            for options in ({'header': None}, {'header': 0, 'index_col': 0}):
                try:
                    frame = pd.read_csv(csv_file_path, sep=separator, **options)
                    matrix = frame.to_numpy(dtype=float)
                except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):
                    continue
                if matrix.ndim == 2 and matrix.shape[0] > 0 and matrix.shape[0] == matrix.shape[1]:
                    transpose = (TRANSPOSE_ADJACENCY_MATRIX if transpose_adjacency_matrix is None
                                 else transpose_adjacency_matrix)
                    return matrix.T if transpose else matrix
        raise ValueError(f'Expected a square numeric adjacency matrix: {csv_file_path}')

    # NetworkX helper methods
    def vertices(self):
        return list(self.graph.nodes())

    def all_paths(self, source_vertex, target_vertex, max_path_length=None):
        """
        Return directed paths with distinct vertices, up to the edge limit.

        On the distance graph these are the Eulerian magnitude generators:
        shortest paths realizing individual steps need not be disjoint.
        """
        if source_vertex not in self.graph or target_vertex not in self.graph:
            return []

        path_length_limit = (
            self.max_path_length
            if max_path_length is None
            else self._resolve_max_path_length(max_path_length)
        )
        if source_vertex == target_vertex:
            return [[source_vertex]]
        if path_length_limit == 0:
            return []

        paths = []
        stack = [(source_vertex, [source_vertex], 0)]

        while stack:
            current_vertex, current_path, current_length = stack.pop()

            if current_length > 0 and current_vertex == target_vertex:
                paths.append(current_path)
                continue

            if current_length >= path_length_limit:
                continue

            successors = sorted(self.graph.successors(current_vertex), reverse=True)
            for next_vertex in successors:
                if next_vertex not in current_path:
                    stack.append((next_vertex, current_path + [next_vertex], current_length + 1))

        return paths

    def edge_label(self, source_vertex, target_vertex):
        if self.graph.has_edge(source_vertex, target_vertex):
            return self.graph[source_vertex][target_vertex]['weight']
        else:
            raise ValueError(f"Edge ({source_vertex}, {target_vertex}) does not exist")

    def weighted_distance(self, source_vertex, target_vertex, return_realization=False):
        distance_candidates = []
        all_possible_paths = self.all_paths(source_vertex, target_vertex)

        for current_path in all_possible_paths:
            path_weight = sum([self.edge_label(current_path[edge_index], current_path[edge_index+1])
                              for edge_index in range(len(current_path)-1)])
            distance_candidates.append(path_weight)

        if distance_candidates == []:
            return float('inf')
        else:
            minimum_distance = min(distance_candidates)
            if return_realization == False:
                return minimum_distance
            else:
                optimal_paths = [all_possible_paths[path_index] for path_index in range(len(distance_candidates))
                               if distance_candidates[path_index] == minimum_distance]
                return minimum_distance, optimal_paths

    def minimizing_path(self, source_vertex, target_vertex):
        shortest_distance = self.weighted_distance(source_vertex, target_vertex)
        for current_path in self.all_paths(source_vertex, target_vertex):
            current_path_weight = sum([self.edge_label(current_path[edge_index], current_path[edge_index+1])
                                     for edge_index in range(len(current_path)-1)])
            if shortest_distance == current_path_weight:
                return current_path

    def generate_all_graph_paths(self):
        single_vertex_paths = [[vertex] for vertex in self.vertices()]
        vertex_pair_paths = []

        for vertex_pair in itertools.permutations(self.vertices(), 2):
            first_vertex, second_vertex = vertex_pair
            vertex_pair_paths.extend(self.all_paths(first_vertex, second_vertex))

        return single_vertex_paths + vertex_pair_paths

    def generate_all_graph_paths_sub(self):
        subset_paths = []
        single_vertex_paths = [[vertex] for vertex in self.chosen_vertices]

        vertex_pair_paths = []
        for vertex_pair in itertools.combinations(self.chosen_vertices, 2):
            first_vertex, second_vertex = vertex_pair
            vertex_pair_paths.extend(self.all_paths(first_vertex, second_vertex))
            vertex_pair_paths.extend(self.all_paths(second_vertex, first_vertex))

        return single_vertex_paths + vertex_pair_paths

    def weighted_length(self, input_path):
        if len(input_path) == 1:
            return 0
        else:
            return sum([self.edge_label(input_path[edge_index], input_path[edge_index+1])
                       for edge_index in range(len(input_path)-1)])

    # ダイクストラ法
    def dijkstra_distance(self, source_vertex, target_vertex):
        """Compute shortest distance using Dijkstra's algorithm."""
        try:
            return nx.shortest_path_length(self.graph, source_vertex, target_vertex, weight='weight', method='dijkstra')
        except nx.NetworkXNoPath:
            return float('inf')

    def dijkstra_path(self, source_vertex, target_vertex):
        """Compute shortest path using Dijkstra's algorithm."""
        try:
            return nx.shortest_path(self.graph, source_vertex, target_vertex, weight='weight', method='dijkstra')
        except nx.NetworkXNoPath:
            return None

    def dijkstra_compute_distance_matrix(self, chosen_vertices, graph):
        n = len(chosen_vertices)
        distance_matrix = np.full((n, n), float('inf'))

        for i in range(n):
            distance_matrix[i, i] = 0

        for i, source in enumerate(chosen_vertices):
            for j, target in enumerate(chosen_vertices):
                if i != j:
                  distance_matrix[i, j] = self.dijkstra_distance(source, target)

        return distance_matrix

    def get_distance(self, source_vertex, target_vertex):
        try:
            if self.has_negative_weights:
                return nx.shortest_path_length(self.graph, source_vertex, target_vertex, weight='weight', method='bellman-ford')
            else:
                return nx.shortest_path_length(self.graph, source_vertex, target_vertex, weight='weight', method='dijkstra')
        except nx.NetworkXNoPath:
            return float('inf')
        except nx.NetworkXError as e:
            if "negative" in str(e).lower():
                raise ValueError(f"Negative cycle detected: source={source_vertex}, target={target_vertex}")
            return float('inf')

    def get_path(self, source_vertex, target_vertex):
        try:
            if self.has_negative_weights:
                return nx.shortest_path(self.graph, source_vertex, target_vertex, weight='weight', method='bellman-ford')
            else:
                return nx.shortest_path(self.graph, source_vertex, target_vertex, weight='weight', method='dijkstra')
        except nx.NetworkXNoPath:
            return None
        except nx.NetworkXError as e:
            if "negative" in str(e).lower():
                raise ValueError(f"Negative cycle detected: source={source_vertex}, target={target_vertex}")
            return None

    def compute_distance_matrix(self, chosen_vertices, graph):
        """All shortest distances with one single-source search per vertex.

        This replaces n*(n-1) pairwise shortest-path calls by n single-source
        calls of the same algorithm (Dijkstra, or Bellman-Ford when negative
        lengths exist), so every distance is the same float as before.
        """
        n = len(chosen_vertices)
        distance_matrix = np.full((n, n), float('inf'))
        column = {vertex: j for j, vertex in enumerate(chosen_vertices)}

        for i, source in enumerate(chosen_vertices):
            try:
                if self.has_negative_weights:
                    lengths = nx.single_source_bellman_ford_path_length(graph, source, weight='weight')
                else:
                    lengths = nx.single_source_dijkstra_path_length(graph, source, weight='weight')
            except nx.NetworkXUnbounded:
                raise ValueError(f"Negative cycle detected: source={source}")
            for target, length in lengths.items():
                j = column.get(target)
                if j is not None:
                    distance_matrix[i, j] = length
            distance_matrix[i, i] = 0

        return distance_matrix

    def get_unique_sorted_path_lengths(self):
            unique_path_lengths = sorted(list(set([self.weighted_length(path) for path in self.generate_all_graph_paths_sub()])))
            return unique_path_lengths

    # ========================================
    # Visualization Methods (Optional - for debugging)
    # ========================================
    # These methods are not used in the main pipeline but are useful
    # for interactive exploration and debugging.
    def visualize(self, title=None):
        """Visualize graph structure (debugging tool)."""
        import matplotlib.pyplot as plt

        if title is None:
            title = "Weighted Directed Graph"

        pos = nx.circular_layout(self.graph)
        plt.figure(figsize=(5, 4))

        nx.draw_networkx_nodes(self.graph, pos,
                              node_color='lightblue',
                              node_size=1000,
                              alpha=0.9)

        nx.draw_networkx_labels(self.graph, pos,
                              font_size=16,
                              font_weight='bold')

        nx.draw_networkx_edges(self.graph, pos,
                              edge_color='gray',
                              arrows=True,
                              arrowsize=20,
                              arrowstyle='->',
                              width=2,
                              alpha=0.8)

        edge_labels = nx.get_edge_attributes(self.graph, 'weight')
        edge_labels = {k: f"{v:.{DISTANCE_DISPLAY_DECIMALS_GRAPH}f}" if isinstance(v, float) else str(v)
                      for k, v in edge_labels.items()}

        nx.draw_networkx_edge_labels(self.graph, pos, edge_labels,
                                    font_size=12,
                                    font_color='red',
                                    font_weight='bold')

        plt.title(title, fontsize=16, fontweight='bold')
        plt.axis('off') 
        plt.tight_layout()
        plt.show()

        print(f"Graph info:")
        print(f"Nodes: {self.graph.number_of_nodes()}")
        print(f"Edges: {self.graph.number_of_edges()}")
        print(f"Edge list (source, target, weight):")
        for u, v, d in self.graph.edges(data=True):
            weight = d['weight']
            if isinstance(weight, float):
                print(f"  {u} → {v} (weight: {weight:.{DISTANCE_DISPLAY_DECIMALS_CONSOLE}f})")
            else:
                print(f"  {u} → {v} (weight: {weight})")

class MagnitudeComplex(WeightedDiGraph):
    """
    Magnitude complex computation for weighted directed graphs.
    
    DAGs use iBMH; other graphs use its Eulerian restriction to distinct
    vertices. Internal words are ordered cells, and only in the DAG case
    can they safely be represented by an ordinary simplicial complex.
    In this implementation, "path_length" is referred to as "support_degree".
    
    Main workflow:
        1. Compute distance matrix from adjacency matrix
        2. Build distance graph
        3. Generate simplex trees for vertex pairs
    
    Attributes:
        distance_matrix (np.ndarray): Shortest distance matrix between vertices
        distance_graph (WeightedDiGraph): Graph with distances as edge weights
    """

    def __init__(self, adjacency_matrix, vertex_subset=None,
                 max_path_length=None, weight_noise=0, weight_rounding_decimals=None,
                 adjacency_matrix_processing_function = None):
        """
        Initialize MagnitudeComplex and compute distance structures.
        
        Parameters:
            adjacency_matrix (np.ndarray): Square matrix of edge weights
            vertex_subset (list, optional): Subset of vertices to process
            max_path_length (int, optional): Maximum number of edges in generated paths
            weight_noise (float): Noise factor for edge weights
            weight_rounding_decimals (int, optional): Decimal places for rounding
            adjacency_matrix_processing_function (callable, optional): 
                Function to transform adjacency matrix values
        """         
        super().__init__(
            adjacency_matrix=adjacency_matrix,
            vertex_subset=vertex_subset,
            max_path_length=max_path_length,
            weight_noise=weight_noise,
            weight_rounding_decimals=weight_rounding_decimals,
            adjacency_matrix_processing_function=adjacency_matrix_processing_function
        )

        self.is_dag = nx.is_directed_acyclic_graph(self.graph)
        self.complex_type = 'simplicial' if self.is_dag else 'ordered'
        if self.has_negative_weights and nx.negative_edge_cycle(self.graph, weight='weight'):
            raise ValueError('Negative cycles are not supported: shortest-path distances must be finite when reachable')

        self.distance_matrix = self.compute_distance_matrix(self.chosen_vertices, self.graph)
        # Distances of zero between DISTINCT vertices are legitimate lengths.
        # Use the full vertex index space, including when a subset is selected.
        distance_adjacency = np.full(adjacency_matrix.shape, np.inf)
        distance_adjacency[np.ix_(self.chosen_vertices, self.chosen_vertices)] = self.distance_matrix
        np.fill_diagonal(distance_adjacency, np.inf)
        self.distance_graph = WeightedDiGraph(
            adjacency_matrix=distance_adjacency,
            vertex_subset=self.chosen_vertices,
            max_path_length=max_path_length,
            zero_means_no_edge=False,
        )

    def get_support_degrees(self, source_vertex, target_vertex):
        if source_vertex == target_vertex:
            return []  # Positive-degree Eulerian chains have distinct endpoints.
        return [
            self.distance_graph.weighted_length(path)
            for path in self.distance_graph.all_paths(source_vertex, target_vertex)
        ]

    def get_unique_support_degrees(self, source_vertex, target_vertex):
        unique_support = sorted(list(set(self.get_support_degrees(source_vertex, target_vertex))))
        return unique_support

    def complex(self, source_vertex, target_vertex, threshold_support_degree_index,
              rounding_decimals=None, show_length=True, check_mode=False):
        paths_from_source_to_target = self.distance_graph.all_paths(source_vertex, target_vertex)
        unique_support_degrees = self.get_unique_support_degrees(source_vertex, target_vertex)
        threshold_support_degree = unique_support_degrees[threshold_support_degree_index]

        if check_mode:
            print(threshold_support_degree)
        if show_length:
            print('threshold_support_degree=', threshold_support_degree)

        if rounding_decimals is None:
            # Generators exclude path endpoints
            generators = [path[1:-1] for path in paths_from_source_to_target if abs(self.distance_graph.weighted_length(path) - threshold_support_degree) < SIMPLEX_TREE_TOLERANCE]
        else:
            generators = [
                path[1:-1] for path in paths_from_source_to_target
                if round(self.distance_graph.weighted_length(path), rounding_decimals) ==
                  round(threshold_support_degree, rounding_decimals)
            ]
        return generators

    def get_simplex_tree(self, source_vertex, target_vertex,
                        rounding_decimals=None):
        """Group internal ordered words by total shortest-distance length.

        Enumerate once: cyclic distance graphs can have factorially many
        injective paths. The historical JSON format is retained, but the run
        manifest specifies whether words may be treated as unordered simplices.
        """
        if source_vertex == target_vertex:
            return OrderedDict()
        weighted_paths = [
            (self.distance_graph.weighted_length(path), path[1:-1])
            for path in self.distance_graph.all_paths(source_vertex, target_vertex)
        ]
        grouped = {}
        for support_degree, word in weighted_paths:
            grouped.setdefault(support_degree, []).append(word)
        if rounding_decimals is not None:
            # Preserve the optional display/grouping convention of complex().
            rounded_groups = {}
            for support_degree, word in weighted_paths:
                rounded_groups.setdefault(round(support_degree, rounding_decimals), []).append(word)
            return OrderedDict(
                (str(degree), rounded_groups[round(degree, rounding_decimals)])
                for degree in sorted(grouped)
            )
        return OrderedDict((str(degree), grouped[degree]) for degree in sorted(grouped))

    def get_all_simplex_trees(self, sources=None):
        """Return ``{(source, target): simplex_tree}`` for every reachable pair.

        One depth-first search per source vertex enumerates all simple paths
        starting there; every prefix ``source -> ... -> x`` is a chain for the
        endpoint pair ``(source, x)`` with internal word ``path[1:-1]``. This
        yields exactly the words of ``get_simplex_tree`` for all targets at
        once, in the same discovery order and with the same float lengths
        (summed left to right), without re-walking the graph for each target.
        ``sources`` restricts the searches to those source vertices.
        """
        graph = self.distance_graph.graph
        vertices = list(self.chosen_vertices)
        successors = {v: sorted(graph.successors(v)) for v in vertices}
        weights = {v: {u: graph[v][u]['weight'] for u in successors[v]} for v in vertices}
        limit = self.distance_graph.max_path_length
        grouped = {}
        for source in vertices if sources is None else sources:
            # stack entries: (path after the source, visited set, length); the
            # internal word of the chain source -> ... -> x is path[:-1].
            stack = [([], {source}, 0.0)]
            while stack:
                path, visited, length = stack.pop()
                if path:  # pre-order visit: same word order as the per-pair search
                    grouped.setdefault((source, path[-1]), {}).setdefault(length, []).append(path[:-1])
                if len(path) >= limit:
                    continue
                vertex = path[-1] if path else source
                for nxt in reversed(successors[vertex]):
                    if nxt not in visited:
                        stack.append((path + [nxt], visited | {nxt}, length + weights[vertex][nxt]))
        return {
            pair: OrderedDict((str(degree), by_degree[degree]) for degree in sorted(by_degree))
            for pair, by_degree in grouped.items()
        }

    def save_simplex_tree_to_json(self, simplex_tree, filepath):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(simplex_tree, f, ensure_ascii=False, separators=(',', ':'))
        if DEBUG:
            print(f"Simplex tree saved to: {filepath}")

    def vertex_pairs(self):
        """All ordered pairs of distinct chosen vertices, in output order."""
        pairs = []
        for first_vertex, second_vertex in itertools.combinations(self.chosen_vertices, 2):
            pairs.append((first_vertex, second_vertex))
            pairs.append((second_vertex, first_vertex))
        return pairs

    def process_all_vertex_pairs(self, output_dir='simplex_tree_output', matrix_id=0, return_files=False,
                                 sources=None):
        """Write one JSON file per reachable pair; ``sources`` restricts the pairs' sources."""
        os.makedirs(output_dir, exist_ok=True)

        if DEBUG:
            print(f"Processing matrix {matrix_id}")
            print(f"Number of vertices: {len(self.chosen_vertices)}")

        vertex_pairs = self.vertex_pairs()
        if sources is not None:
            vertex_pairs = [pair for pair in vertex_pairs if pair[0] in sources]

        if DEBUG:
            print(f"Number of vertex pairs (both directions): {len(vertex_pairs)}")

        saved_count = 0
        saved_files = []
        all_trees = self.get_all_simplex_trees(sources)
        for source, target in vertex_pairs:
            if DEBUG:
                print(f"  Processing vertices ({source}, {target})")

            simplex_tree = all_trees.get((source, target))

            if simplex_tree:
                filename = f'simplex_tree_{matrix_id}_{(source, target)}.json'
                filepath = os.path.join(output_dir, filename)

                # JSONファイルに保存
                self.save_simplex_tree_to_json(simplex_tree, filepath)
                saved_files.append(filename)
                saved_count += 1
            else:
                if DEBUG:
                    print(f"    No data for vertices ({source}, {target})")



        if DEBUG:
            print(f"✅ Matrix {matrix_id} processing completed!")
            print(f"📁 Saved {saved_count} files to {output_dir}")
        
        return saved_files if return_files else saved_count

    # ========================================
    # Visualization Methods (Optional - for debugging)
    # ========================================
    # These methods are not used in the main pipeline but are useful
    # for interactive exploration and debugging.
    def distance_visualize(self, title=None):
        """Visualize the distance graph (debugging tool)."""
        import matplotlib.pyplot as plt

        if title is None:
            title = "Metric Graph"

        pos = nx.circular_layout(self.distance_graph.graph)
        plt.figure(figsize=(5, 4))

        nx.draw_networkx_nodes(self.distance_graph.graph, pos,
                              node_color='lightblue',
                              node_size=1000,
                              alpha=0.9)

        nx.draw_networkx_labels(self.distance_graph.graph, pos,
                              font_size=16,
                              font_weight='bold')

        nx.draw_networkx_edges(self.distance_graph.graph, pos,
                              edge_color='gray',
                              arrows=True,
                              arrowsize=20,
                              arrowstyle='->',
                              width=2,
                              alpha=0.8)

        edge_labels = nx.get_edge_attributes(self.distance_graph.graph, 'weight')
        edge_labels = {k: f"{v:.{DISTANCE_DISPLAY_DECIMALS_GRAPH}f}" if isinstance(v, float) else str(v)
                      for k, v in edge_labels.items()}

        nx.draw_networkx_edge_labels(self.distance_graph.graph, pos, edge_labels,
                                    font_size=12,
                                    font_color='red',
                                    font_weight='bold')

        plt.title(title, fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        plt.show()

        print(f"Graph info:")
        print(f"Nodes: {self.distance_graph.graph.number_of_nodes()}")
        print(f"Edges: {self.distance_graph.graph.number_of_edges()}")
        print(f"Edge list (source, target, weight):")
        for u, v, d in self.distance_graph.graph.edges(data=True):
            weight = d['weight']
            if isinstance(weight, float):
                print(f"  {u} → {v} (weight: {weight:.{DISTANCE_DISPLAY_DECIMALS_CONSOLE}f})")
            else:
                print(f"  {u} → {v} (weight: {weight})")

    def show_distance_matrix(self):
        """Display the distance matrix (debugging tool)."""
        print(self.distance_matrix)

    def show_distance_graph_info(self):
        """Display information about the distance graph (debugging tool)."""
        print(f"Distance Graph Info:")
        print(f"Number of nodes: {self.distance_graph.graph.number_of_nodes()}")
        print(f"Number of edges: {self.distance_graph.graph.number_of_edges()}")
        print("Edges (source, target, weight):")
        for u, v, d in self.distance_graph.graph.edges(data=True):
            weight = d['weight']
            if isinstance(weight, float):
                print(f"  {u} -> {v} (weight: {weight:.{DISTANCE_DISPLAY_DECIMALS_CONSOLE}f})")
            else:
                print(f"  {u} -> {v} (weight: {weight})")


def _process_graph_file(matrix_index, csv_file, output_dir, adjacency_matrix_processing_function,
                        vertex_subset, max_path_length, weight_noise, weight_rounding_decimals,
                        transpose_adjacency_matrix, chunk=0, chunks=1):
    """Build one filtered complex and write its pair files (may run in a worker).

    With ``chunks > 1`` only the pairs whose source is every ``chunks``-th chosen
    vertex, starting at ``chunk``, are written; the caller merges the chunks.
    """
    try:
        mc = MagnitudeComplex.from_csv_to_weighted_digraph(
            csv_file,
            transpose_adjacency_matrix=transpose_adjacency_matrix,
            adjacency_matrix_processing_function=adjacency_matrix_processing_function,
            vertex_subset=vertex_subset,
            max_path_length=max_path_length,
            weight_noise=weight_noise,
            weight_rounding_decimals=weight_rounding_decimals,
        )
        sources = None if chunks == 1 else set(list(mc.chosen_vertices)[chunk::chunks])
        saved_files = mc.process_all_vertex_pairs(output_dir=output_dir, matrix_id=matrix_index,
                                                  return_files=True, sources=sources)
        return {'status': 'success', 'mc': mc, 'saved_files': saved_files, 'complex_type': mc.complex_type}
    except Exception as e:  # reported per graph by the caller
        return {'status': 'error', 'error': str(e)}


def _merge_graph_chunks(outcomes):
    """Combine the per-chunk outcomes of one graph into the single-task outcome."""
    if len(outcomes) == 1:
        return outcomes[0]
    errors = [outcome['error'] for outcome in outcomes if outcome['status'] != 'success']
    if errors:
        return {'status': 'error', 'error': errors[0]}
    mc = outcomes[0]['mc']
    pattern = re.compile(r'simplex_tree_\d+_\((\d+), (\d+)\)\.json')
    position = {pair: index for index, pair in enumerate(mc.vertex_pairs())}
    saved_files = sorted(
        (filename for outcome in outcomes for filename in outcome['saved_files']),
        key=lambda filename: position[tuple(int(x) for x in pattern.fullmatch(filename).groups())],
    )
    return {'status': 'success', 'mc': mc, 'saved_files': saved_files, 'complex_type': mc.complex_type}


def csv_to_simplex_tree(folder_path, pattern_text, output_dir='output',
                        adjacency_matrix_processing_function=None,
                        vertex_subset=None,
                        max_path_length=None,
                        weight_noise=0,
                        weight_rounding_decimals=None,
                        transpose_adjacency_matrix=None,
                        n_jobs=None):
    """Convert every matching CSV to pair-wise simplex-tree JSON files.

    Graphs are independent, so they are processed by ``n_jobs`` worker
    processes (``config.N_JOBS`` by default; 1 runs inline in this process).
    When there are fewer graphs than workers, each graph's source vertices are
    additionally split among the workers; the files written are the same.
    """
    if DEBUG:
        print(f"📁 Input folder: {folder_path}")
        print(f"🔍 Search pattern: {pattern_text}")
        print(f"📤 Output directory: {output_dir}")
    
    csv_pattern = os.path.join(folder_path, f"*{pattern_text}*.csv")
    csv_files = sorted(
        glob.glob(csv_pattern),
        key=lambda x: (extract_index_from_filename(x), os.path.basename(x)),
    )
    
    if not csv_files:
        print(f"❌ No CSV files containing '{pattern_text}' found in {folder_path}")
        print(f"Search pattern: {csv_pattern}")
        raise FileNotFoundError(f"No matching graph CSVs: {csv_pattern}")
    
    print(f"📄 Found CSV files: {len(csv_files)}")
    if DEBUG:
        print(f"File list: {[os.path.basename(f) for f in csv_files]}")

    os.makedirs(output_dir, exist_ok=True)
    if DEBUG:
        print(f"📁 Output directory created/verified: {output_dir}")
    
    results = {}
    manifest_path = os.path.join(output_dir, SIMPLEX_MANIFEST_FILENAME)
    manifest = {'schema_version': 2, 'status': 'in_progress', 'graphs': []}
    with open(manifest_path, 'w', encoding='utf-8') as file:
        json.dump(manifest, file, indent=2)
    graph_ids = [extract_index_from_filename(path, i) for i, path in enumerate(csv_files)]
    if len(set(graph_ids)) != len(graph_ids):
        raise ValueError('Input filenames must identify distinct graphs')

    chunks = max(1, -(-resolve_n_jobs(n_jobs) // len(csv_files)))  # ceil(workers / graphs)
    worker_args = [
        (i, csv_file, output_dir, adjacency_matrix_processing_function, vertex_subset,
         max_path_length, weight_noise, weight_rounding_decimals, transpose_adjacency_matrix, chunk, chunks)
        for i, csv_file in enumerate(csv_files) for chunk in range(chunks)
    ]
    chunk_outcomes = run_parallel(_process_graph_file, worker_args, n_jobs=n_jobs)
    outcomes = [_merge_graph_chunks(chunk_outcomes[i * chunks:(i + 1) * chunks]) for i in range(len(csv_files))]

    for i, csv_file in enumerate(csv_files):
        filename = os.path.basename(csv_file)
        outcome = outcomes[i]
        if outcome['status'] == 'success':
            saved_files = outcome['saved_files']
            manifest['graphs'].append({
                'matrix_index': i, 'graph_id': graph_ids[i],
                'source_file': filename, 'simplex_files': saved_files,
                'complex_type': outcome['complex_type'],
            })
            results[i] = {
                'filename': filename,
                'filepath': csv_file,
                'status': 'success',
                'mc': outcome['mc']
            }
            print(f"✓ {filename} → {len(saved_files)} simplex trees")
        else:
            results[i] = {
                'filename': filename,
                'filepath': csv_file,
                'status': 'error',
                'error': outcome['error']
            }
            print(f"✗ {filename} → Error: {outcome['error']}")
    
    # 結果サマリー
    success_count = sum(1 for r in results.values() if r['status'] == 'success')
    error_count = sum(1 for r in results.values() if r['status'] == 'error')
    manifest['status'] = 'failed' if error_count else 'complete'
    with open(manifest_path, 'w', encoding='utf-8') as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
    
    print(f"\n✅ Complete: {success_count}/{len(csv_files)} succeeded")
    if error_count > 0:
        print(f"❌ Failed: {error_count}")
        raise ValueError(f"Simplex generation failed for {error_count} graph(s); no complete manifest was produced")
    if DEBUG:
        print(f"📁 Output: {output_dir}")
    
    return results


def parse_arguments():
    """Parse command-line options for the simplex-tree generation step."""
    parser = argparse.ArgumentParser(description="Convert weighted graph CSV files to simplex tree JSON files.")
    parser.add_argument("--input-dir", default=GRAPH_INPUT_DIR)
    parser.add_argument("--pattern", default=GRAPH_INPUT_PATTERN)
    parser.add_argument("--output-dir", default=SIMPLEX_TREE_DIR)
    parser.add_argument('--transpose-adjacency-matrix', action=argparse.BooleanOptionalAction,
                        default=TRANSPOSE_ADJACENCY_MATRIX,
                        help='Read row=target, column=source input (the LiNGAM convention).')
    parser.add_argument(
        "--weight-transform",
        choices=["identity", "none", "raw", "neglogabs"],
        default=GRAPH_WEIGHT_TRANSFORM,
        help="Transform edge weights before iBMH computation. Use neglogabs for -log(abs(weight)).",
    )
    return parser.parse_args()


def main():
    """Run the weighted graph CSV-to-simplex-tree command-line step."""
    args = parse_arguments()
    start_time = time.time()
    
    if args.transpose_adjacency_matrix:
        print("⚠️ Adjacency matrix transposed (TRANSPOSE_ADJACENCY_MATRIX = True)")
    
    csv_to_simplex_tree(
        args.input_dir, 
        args.pattern, 
        args.output_dir, 
        adjacency_matrix_processing_function=get_weight_transform(args.weight_transform),
        vertex_subset=VERTEX_SUBSET,
        max_path_length=MAX_PATH_LENGTH,
        weight_noise=WEIGHT_NOISE,
        weight_rounding_decimals=WEIGHT_ROUNDING_DECIMALS,
        transpose_adjacency_matrix=args.transpose_adjacency_matrix
    )
    end_time = time.time()
    print(f"⏱️ Execution time: {end_time - start_time:.2f}s")

if __name__ == "__main__":
    main()
