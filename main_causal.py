"""
Causal-graph wrapper for GCMag.

This wrapper starts from tabular datasets, estimates weighted causal graphs
with DirectLiNGAM, and then delegates clustering to the same iBMH graph
pipeline used by the weighted graph core.

Usage:
    python main_causal.py              # Run dataset-to-causal-graph clustering
    python main_causal.py --skip-plots # Skip visualization steps
    python main_causal.py --only 00 01 # Run selected wrapper steps only
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from config import (
    ADJACENCY_MATRIX_DIR,
    ADJACENCY_MATRIX_PATTERN,
    CAUSAL_GRAPH_WEIGHT_TRANSFORM,
    CAUSAL_SIMILARITY_DIR,
    SIMILARITY_MATRIX_DIR,
    SIMILARITY_MATRIX_PATH,
    STD_DATASET_DIR,
    PERSISTENCE_DIAGRAM_DIR,
    LABEL_PATH,
    PROJECT_NAME,
    PROJECT_SHORT_NAME,
    SIMPLEX_TREE_DIR,
)

from gcmag_similarity import find_shared_similarity, prepare_causal_similarities_from_cache


PIPELINE_STEPS = {
    "00": ["00_data_to_stddata.py"],
    "01": ["01_stddata_to_adjacency_matrix.py"],
    "02": ["02_adjacency_matrix_to_reachability_matrix.py"],
    "03": [
        "03_csv_to_simplex_tree.py",
        "--input-dir",
        ADJACENCY_MATRIX_DIR,
        "--pattern",
        ADJACENCY_MATRIX_PATTERN,
        "--output-dir",
        SIMPLEX_TREE_DIR,
        "--weight-transform",
        CAUSAL_GRAPH_WEIGHT_TRANSFORM,
        "--transpose-adjacency-matrix",
    ],
    "04": ["04_simplex_tree_to_persistence_diagram.py"],
    "05": ["05_persistence_diagram_to_OT_distance.py"],
    "06": ["06_OT_distance_to_clustering.py"],
    "07": ["07_cluster_profiles.py"],
    "08": ["08_persistence_diagram_plotting.py"],
    "09": ["09_causal_graph_plotting.py"],
}

STEP_DESCRIPTIONS = {
    "00": "Standardize datasets",
    "01": "Estimate weighted causal adjacency matrices",
    "02": "Estimate bootstrap reachability reliability matrices",
    "03": "Convert causal graphs to simplex trees",
    "04": "Compute persistence diagrams",
    "05": "Calculate OT distances",
    "06": "Perform clustering analysis",
    "07": "Generate cluster profiles",
    "08": "Plot persistence diagrams",
    "09": "Visualize causal graphs",
}


def check_script_exists(command):
    """Return True when the Python script referenced by a command exists."""
    return Path(command[0]).exists()


def run_command(command, step_num):
    """Execute one wrapper command and return success state with elapsed time."""
    print(f"\n{'=' * 70}")
    print(f"Step {step_num}: {STEP_DESCRIPTIONS[step_num]}")
    print(f"Running: {' '.join(command)}")
    print(f"{'=' * 70}")

    start_time = time.time()

    try:
        subprocess.run([sys.executable, *command], check=True, text=True)
        elapsed = time.time() - start_time
        print(f"\nStep {step_num} completed successfully in {elapsed:.2f}s")
        return True, elapsed
    except subprocess.CalledProcessError as exc:
        elapsed = time.time() - start_time
        print(f"\nError in Step {step_num} (exit code: {exc.returncode})")
        print(f"Failed after {elapsed:.2f}s")
        return False, elapsed
    except FileNotFoundError:
        print("\nError: Python interpreter not found")
        return False, 0.0


def parse_arguments():
    """Parse command-line options for the causal GCMag wrapper."""
    parser = argparse.ArgumentParser(
        description=f"Run the {PROJECT_SHORT_NAME} causal-graph wrapper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main_causal.py                  # Run the full causal wrapper
  python main_causal.py --skip-plots     # Skip visualization
  python main_causal.py --only 00 01 02  # Run preprocessing only
        """,
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip visualization steps",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=sorted(PIPELINE_STEPS.keys()),
        metavar="STEP",
        help="Run only selected wrapper steps",
    )
    parser.add_argument("--similarity-matrix", metavar="CSV",
                        help="use one shared similarity CSV for every graph pair instead of pair inputs/correlations")
    return parser.parse_args()


def get_steps_to_run(args):
    """Determine which causal wrapper steps should be executed."""
    if args.only:
        return sorted(args.only)
    if args.skip_plots:
        return ["00", "01", "02", "03", "04", "05", "06", "07"]
    return ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09"]


def print_summary(results, total_time):
    """Print a compact execution summary for the wrapper run."""
    print(f"\n{'=' * 70}")
    print(f"{PROJECT_SHORT_NAME} CAUSAL WRAPPER SUMMARY")
    print(f"{'=' * 70}")

    for step_num in sorted(results.keys()):
        success, elapsed = results[step_num]
        status = "SUCCESS" if success else "FAILED"
        print(f"Step {step_num}: {status:8} ({elapsed:6.2f}s) - {STEP_DESCRIPTIONS[step_num]}")

    print(f"{'-' * 70}")
    print(f"Total execution time: {total_time:.2f}s")

    failed_steps = [step for step, (success, _) in results.items() if not success]
    if failed_steps:
        print(f"\n{len(failed_steps)} step(s) failed: {', '.join(failed_steps)}")
    else:
        print("\nAll steps completed successfully.")
    print(f"{'=' * 70}\n")


def main():
    """Run the causal-graph wrapper pipeline."""
    print("\n" + "=" * 70)
    print(PROJECT_NAME)
    print(f"{PROJECT_SHORT_NAME}: causal-graph wrapper")
    print("=" * 70)

    args = parse_arguments()
    steps_to_run = get_steps_to_run(args)
    print(f"\nSteps to execute: {', '.join(steps_to_run)}")

    missing_scripts = [
        PIPELINE_STEPS[step_num][0]
        for step_num in steps_to_run
        if not check_script_exists(PIPELINE_STEPS[step_num])
    ]
    if missing_scripts:
        print("\nError: Missing required scripts:")
        for script in missing_scripts:
            print(f"  - {script}")
        sys.exit(1)

    pipeline_start_time = time.time()
    results = {}

    for step_num in steps_to_run:
        command = list(PIPELINE_STEPS[step_num])
        if step_num == "05":
            if args.similarity_matrix:
                command.extend(["--similarity-matrix", args.similarity_matrix])
            else:
                shared_path = find_shared_similarity(SIMILARITY_MATRIX_DIR, SIMILARITY_MATRIX_PATH)
                if shared_path is not None:
                    print(f"Using one shared similarity matrix for every graph pair: {shared_path}")
                    command.extend(["--similarity-matrix", str(shared_path)])
                else:
                    resolved_dir = prepare_causal_similarities_from_cache(
                        Path(PERSISTENCE_DIAGRAM_DIR) / "latest_persistence_diagram.pkl",
                        STD_DATASET_DIR, SIMILARITY_MATRIX_DIR, CAUSAL_SIMILARITY_DIR, LABEL_PATH)
                    command.extend(["--similarity-dir", str(resolved_dir)])
        success, elapsed = run_command(command, step_num)
        results[step_num] = (success, elapsed)
        if not success:
            print(f"\nWrapper stopped due to error in Step {step_num}")
            break

    total_time = time.time() - pipeline_start_time
    print_summary(results, total_time)
    sys.exit(0 if all(success for success, _ in results.values()) else 1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user (Ctrl+C)")
        sys.exit(130)
    except Exception as exc:
        print(f"\nFatal error: {exc}")
        sys.exit(1)
