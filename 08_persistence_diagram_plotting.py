import matplotlib.pyplot as plt
import numpy as np
import pickle
import os

# Import configuration
from config import (
    DEBUG,
    PERSISTENCE_DIAGRAM_DIR,
    DIAGRAM_PLOTS_DIR,
    DIAGRAM_FIGURE_SIZE,
    DIAGRAM_DPI,
    DIAGRAM_FORMAT,
    DISTANCE_DISPLAY_DECIMALS_CONSOLE,
)

from config import DIAGRAM_PLOT_TYPE

if DIAGRAM_PLOT_TYPE == "plotly":
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("Plotly required. Install with: pip install plotly")

def load_persistence_diagram_for_plotting(data_directory=PERSISTENCE_DIAGRAM_DIR):
    """
    Load persistence diagrams for plotting.
    
    Parameters:
        data_directory (str): Directory containing persistence diagram file
        
    Returns:
        list: List of persistence diagrams
    """
    latest_file_path = os.path.join(data_directory, "latest_persistence_diagram.pkl")
    
    with open(latest_file_path, 'rb') as file:
        loaded_data = pickle.load(file)
    
    persistence_diagram_list = loaded_data['pdss']
    print(f"Loaded persistence diagrams: {len(persistence_diagram_list)}")
    
    return persistence_diagram_list

def prepare_start_end_data(persistence_diagram):
    """
    Extract and rescale start/end values from persistence diagram.
    
    Applies exponential transformation to convert filtration values
    back to original distance scale.
    
    Parameters:
        persistence_diagram (list): List of [interval, vertex_pair, weight]
        
    Returns:
        tuple: (starts, ends, vertex_pairs, weights) - Lists of rescaled values and metadata
    """
    starts = [np.exp(-p[0][0]) for p in persistence_diagram]
    ends = [np.exp(-p[0][1]) for p in persistence_diagram]
    vertex_pairs = [p[1] for p in persistence_diagram]
    weights = [p[2] for p in persistence_diagram]
    
    if DEBUG:
        print(f"Data prepared: {len(starts)} persistence pairs")
    return starts, ends, vertex_pairs, weights

def calculate_plot_range(starts, ends):
    """
    Calculate plot range for axes and diagonal line.
    
    Parameters:
        starts (list): Start values
        ends (list): End values
        
    Returns:
        tuple: (min_val, max_val) - Range for both axes
    """
    min_val = min(starts + ends)
    max_val = max(starts + ends)
    if DEBUG:
        print(f"Plot range: {min_val:.{DISTANCE_DISPLAY_DECIMALS_CONSOLE}f} ~ {max_val:.{DISTANCE_DISPLAY_DECIMALS_CONSOLE}f}")
    return min_val, max_val

def create_persistence_plot(starts, ends, min_val, max_val, persistence_diagram_index):
    """
    Create persistence diagram plot with scatter points and diagonal line.
    
    Parameters:
        starts (list): Start values for persistence pairs
        ends (list): End values for persistence pairs
        min_val (float): Minimum value for plot range
        max_val (float): Maximum value for plot range
        persistence_diagram_index (int): Index of the diagram being plotted
    """
    plt.figure(figsize=DIAGRAM_FIGURE_SIZE)    
    plt.scatter(starts, ends, label="Rescaled Persistence Pairs", color="green", s=10)
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="red", label="Diagonal")
    
    plt.xlabel("Start")
    plt.ylabel("End")
    plt.title(f"Persistence Diagram {persistence_diagram_index}")
    plt.legend()
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.grid(True)
    
    if DEBUG:
        print(f"Plot created: Persistence Diagram {persistence_diagram_index}")

def create_persistence_plot_plotly(starts, ends, vertex_pairs, weights, min_val, max_val, persistence_diagram_index):
    """
    Create interactive persistence diagram plot using Plotly.
    
    Parameters:
        starts (list): Start values for persistence pairs
        ends (list): End values for persistence pairs
        vertex_pairs (list): Vertex pairs (tuples)
        weights (list): Weights for each persistence pair
        min_val (float): Minimum value for plot range
        max_val (float): Maximum value for plot range
        persistence_diagram_index (int): Index of the diagram being plotted
        
    Returns:
        go.Figure: Plotly figure object
    """
    # Create hover text with vertex labels, coordinates, and weights
    hover_texts = [
        f"v{v[0]} → v{v[1]}<br>Start: {s:.4f}<br>End: {e:.4f}<br>Weight: {w:.4f}"
        for v, s, e, w in zip(vertex_pairs, starts, ends, weights)
    ]
    
    # Create scatter plot
    scatter = go.Scatter(
        x=starts,
        y=ends,
        mode='markers',
        marker=dict(
            size=8,
            color='green',
            line=dict(width=1, color='darkgreen')
        ),
        text=hover_texts,
        hoverinfo='text',
        name='Persistence Pairs'
    )
    
    # Create diagonal line
    diagonal = go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        line=dict(color='red', dash='dash'),
        name='Diagonal',
        hoverinfo='skip'
    )
    
    # Create figure
    fig = go.Figure(data=[scatter, diagonal])
    
    # Update layout
    fig.update_layout(
        title=f"Persistence Diagram {persistence_diagram_index}",
        xaxis_title="Start",
        yaxis_title="End",
        xaxis=dict(range=[min_val, max_val]),
        yaxis=dict(range=[min_val, max_val]),
        width=800,
        height=800,
        hovermode='closest',
        showlegend=True
    )
    
    # Add grid
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    
    if DEBUG:
        print(f"Plotly figure created: Persistence Diagram {persistence_diagram_index}")
    
    return fig        

def save_and_close_plot(persistence_diagram_index, output_directory=DIAGRAM_PLOTS_DIR, fig=None):
    """
    Save plot to file and close to free memory.
    
    Parameters:
        persistence_diagram_index (int): Index for output filename
        output_directory (str): Output directory path (default: from config)
        fig (go.Figure, optional): Plotly figure object (for plotly mode)
    """
    os.makedirs(output_directory, exist_ok=True)
    
    if DIAGRAM_PLOT_TYPE == "plotly" and fig is not None:
        filename = f"persistence_diagram_{persistence_diagram_index}.html"
        filepath = os.path.join(output_directory, filename)
        fig.write_html(filepath)
        if DEBUG:
            print(f"Saved: {filepath}")
    else:
        # Use jpg or configured format
        output_format = "jpg" if DIAGRAM_PLOT_TYPE == "jpg" else DIAGRAM_FORMAT
        filename = f"persistence_diagram_{persistence_diagram_index}.{output_format}"
        filepath = os.path.join(output_directory, filename)
        plt.savefig(filepath, format=output_format, dpi=DIAGRAM_DPI)    
        plt.close()
        if DEBUG:
            print(f"Saved: {filepath}")

def process_single_persistence_diagram(persistence_diagram_index, persistence_diagram):
    """
    Process and plot a single persistence diagram.
    
    Parameters:
        persistence_diagram_index (int): Index of the diagram
        persistence_diagram (list): Persistence diagram data [interval, vertex_pair, weight]
        
    Returns:
        tuple: (starts, ends, min_val, max_val) - Processed data and plot range
    """
    if DEBUG:
        print(f"Processing: Persistence Diagram {persistence_diagram_index}")

    if len(persistence_diagram) == 0:
        print(f"Skipping empty persistence diagram: {persistence_diagram_index}")
        return [], [], None, None
    
    starts, ends, vertex_pairs, weights = prepare_start_end_data(persistence_diagram)    
    min_val, max_val = calculate_plot_range(starts, ends)
    
    if DIAGRAM_PLOT_TYPE == "plotly":
        fig = create_persistence_plot_plotly(starts, ends, vertex_pairs, weights, min_val, max_val, persistence_diagram_index)
        save_and_close_plot(persistence_diagram_index, fig=fig)
    else:
        create_persistence_plot(starts, ends, min_val, max_val, persistence_diagram_index)
        save_and_close_plot(persistence_diagram_index)
    
    return starts, ends, min_val, max_val

if __name__ == "__main__":
    print("=== Persistence Diagram Plotting ===")
    print(f"Plot type: {DIAGRAM_PLOT_TYPE}")

    persistence_diagram_list = load_persistence_diagram_for_plotting()
    total_persistence_diagram = len(persistence_diagram_list)
    if DEBUG:
        print(f"Processing: {total_persistence_diagram} persistence diagrams")
    
    for i in range(total_persistence_diagram):
        starts, ends, min_val, max_val = process_single_persistence_diagram(i, persistence_diagram_list[i])
        print(f"✓ Diagram {i}")
        if DEBUG and starts and ends:
            print(f"  starts range: {min(starts):.{DISTANCE_DISPLAY_DECIMALS_CONSOLE}f} ~ {max(starts):.{DISTANCE_DISPLAY_DECIMALS_CONSOLE}f}")
            print(f"  ends range: {min(ends):.{DISTANCE_DISPLAY_DECIMALS_CONSOLE}f} ~ {max(ends):.{DISTANCE_DISPLAY_DECIMALS_CONSOLE}f}")
    
    print(f"\n✅ Complete: {total_persistence_diagram} plots created")
    print(f"📁 Saved to: {DIAGRAM_PLOTS_DIR}/")
