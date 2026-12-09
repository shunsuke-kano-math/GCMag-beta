import pygraphviz as pgv
import pandas as pd
import numpy as np
import csv
import os
import glob

# Import configuration
from config import (
    DEBUG,
    ADJACENCY_MATRIX_DIR,
    ADJACENCY_MATRIX_PATTERN,
    LABEL_PATH,
    CAUSAL_GRAPH_DIR,
    CAUSAL_GRAPH_THRESHOLD,
    CAUSAL_GRAPH_BOLD,
    CAUSAL_GRAPH_HEAD,
    CAUSAL_GRAPH_EDGE_LABEL_DECIMALS,
    BLUE_FILL_NODES,
    CAUSAL_GRAPH_LAYOUT,
    CAUSAL_GRAPH_FORMAT,
)

def load_label_list(label_file_path=LABEL_PATH):
    """
    Load node labels from file.
    
    Parameters:
        label_file_path (str): Path to label file (default: from config)
        
    Returns:
        list: List of node labels
    """
    label_list = []
    
    with open(label_file_path) as f:
        reader = csv.reader(f)
        for row in reader:
            label_list.append(row[0])
    
    print(f"Loaded labels: {len(label_list)}")
    if DEBUG:
        print(f"Label list: {label_list}")
    
    return label_list

def set_graph_parameters():
    """
    Load graph rendering parameters from configuration.
    
    Returns:
        tuple: (threshold, bold, head) - Edge display threshold, 
               edge thickness coefficient, and arrow head style
    """
    threshold = CAUSAL_GRAPH_THRESHOLD 
    bold = CAUSAL_GRAPH_BOLD 
    head = CAUSAL_GRAPH_HEAD 
    
    if DEBUG:
        print(f"Parameters: threshold={threshold}, bold={bold}, head={head}")
    
    return threshold, bold, head


def load_adjacency_matrix(matrix_index, matrix_dir, label_list):
    """
    Load adjacency matrix from CSV and convert to labeled DataFrame.
    
    Parameters:
        matrix_index (int): Index of the adjacency matrix file
        matrix_dir (str): Directory containing adjacency matrix files
        label_list (list): List of node labels for rows and columns
        
    Returns:
        pd.DataFrame: Adjacency matrix with labeled rows and columns
    """
    matrix_file_path = f'{matrix_dir}/adjacency_matrix_{matrix_index}.csv'
    
    with open(matrix_file_path) as f:
        reader = csv.reader(f)
        matrix = np.array([row for row in reader], dtype='float')
    
    df = pd.DataFrame(data=matrix, index=label_list, columns=label_list)
    
    if DEBUG:
        print(f"Loaded adjacency matrix: Matrix {matrix_index}, shape={df.shape}")
    
    return df

def dilute_color(hex_color, ratio=1/3):
    """
    Lighten a hex color by blending with white.
    
    Parameters:
        hex_color (str): Hex color code (e.g., "#0000FF")
        ratio (float): Dilution ratio (0.0-1.0). Higher values result in more saturated colors
        
    Returns:
        str: Diluted hex color code
    """
    hex_color = hex_color.lstrip('#')
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    
    # Blend towards white background
    r = int(r + (255 - r) * (1 - ratio))
    g = int(g + (255 - g) * (1 - ratio))
    b = int(b + (255 - b) * (1 - ratio))
    
    return f"#{r:02X}{g:02X}{b:02X}"


def add_edges_to_graph(graph, adjacency_df, label_list, threshold, bold, head):
    """
    Add edges to graph based on adjacency matrix values.
    
    Only edges with absolute weight above threshold are displayed.
    Edge thickness is proportional to weight magnitude with an upper limit.
    
    Parameters:
        graph (pgv.AGraph): Graph object to add edges to
        adjacency_df (pd.DataFrame): Adjacency matrix
        label_list (list): List of node labels
        threshold (float): Minimum absolute weight for edge display
        bold (float): Edge thickness coefficient
        
    Returns:
        pgv.AGraph: Graph with edges added
    """
    edge_count = 0
    
    for causal in label_list:
        for result, weight in zip(label_list, list(adjacency_df[causal].astype(float))):
            if abs(weight) > threshold:
                label = f"{weight:.{CAUSAL_GRAPH_EDGE_LABEL_DECIMALS}f}"
                
                # Apply upper limit to edge width
                if abs(weight) < 5:
                    width = abs(weight) * bold
                else:
                    width = 5 * bold
                
                graph.add_edge(
                    causal,
                    result,
                    color="forestgreen",
                    penwidth=width,
                    label=label,
                    arrowhead=head,
                )
                edge_count += 1
    
    if DEBUG:
        print(f"Edges added: {edge_count}")
    
    return graph

def create_graph_with_nodes(label_list):
    """
    Create graph and add nodes with configured styling.
    
    All nodes are colored with the same blue fill color.
    
    Parameters:
        label_list (list): List of node labels
        
    Returns:
        pgv.AGraph: Graph object with nodes added
    """
    graph = pgv.AGraph(directed=True, strict=False, rankdir="TB")    
    style = {
        'fontname': 'MS UI Gothic',
        'penwidth': 2.0,
        'style': 'filled'
    }

    blue_fill = dilute_color("#0000FF", ratio=1/5)
    red_fill = dilute_color("#FF0000", ratio=1/5)
    
    for idx, node in enumerate(label_list):
        fill_color = blue_fill if idx in BLUE_FILL_NODES else red_fill
        graph.add_node(
            node,
            label=str(node),  
            fontcolor="black",
            fontsize="21",
            fillcolor=fill_color,
            **style
        )
    
    if DEBUG:
        print(f"Graph created: {len(label_list)} nodes added")
    
    return graph

def save_graph(graph, graph_index, output_dir):
    """
    Save graph to file with configured layout and format.
    
    Parameters:
        graph (pgv.AGraph): Graph object to save
        graph_index (int): Index for output filename
        output_dir (str): Output directory path
    """
    os.makedirs(output_dir, exist_ok=True)    
    graph.layout(CAUSAL_GRAPH_LAYOUT)
    filename = f"graph_{graph_index}.{CAUSAL_GRAPH_FORMAT}"
    filepath = os.path.join(output_dir, filename)
    graph.draw(filepath, format=CAUSAL_GRAPH_FORMAT)
    
    if DEBUG:
        print(f"Graph saved: {filepath}")

if __name__ == "__main__":
    print("=== Causal Graph Plotting ===")

    matrix_dir = ADJACENCY_MATRIX_DIR
    output_dir = CAUSAL_GRAPH_DIR
    label_file = LABEL_PATH
    matrix_files = glob.glob(os.path.join(matrix_dir, f'*{ADJACENCY_MATRIX_PATTERN}*.csv'))

    threshold, bold, head = set_graph_parameters()
    label_list = load_label_list(label_file_path=label_file)
    
    matrix_indices = range(len(matrix_files))
    print(f"Processing: {len(matrix_files)} adjacency matrices")
    if DEBUG:
        print(f"Matrix indices: {list(matrix_indices)}")
    
    for i in matrix_indices:
        adjacency_df = load_adjacency_matrix(i, matrix_dir, label_list)
        graph = create_graph_with_nodes(label_list)
        graph = add_edges_to_graph(graph, adjacency_df, label_list, threshold, bold, head)
        save_graph(graph, i, output_dir)
        
        print(f"✓ Graph {i}")
    
    print(f"\n✅ Complete: {len(matrix_indices)} causal graphs created")
    print(f"📁 Saved to: {output_dir}/")
