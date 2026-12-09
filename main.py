"""
Core GCMag pipeline for weighted graph clustering.

Graph Clustering via internal Blurred Magnitude Homology (GCMag) starts
from a collection of weighted graph adjacency matrices and graph-pair similarity
matrices, then computes iBMH-based persistence diagrams, OT distances, and
clusters.

Usage:
    python main.py                  # Run the weighted graph core pipeline
    python main.py --skip-plots     # Skip persistence diagram plotting
    python main.py --only 03 04     # Run selected core steps only
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from config import PROJECT_NAME, PROJECT_SHORT_NAME


PIPELINE_STEPS = {
    "03": ["03_csv_to_simplex_tree.py"],
    "04": ["04_simplex_tree_to_persistence_diagram.py"],
    "05": ["05_persistence_diagram_to_OT_distance.py"],
    "06": ["06_OT_distance_to_clustering.py"],
    "07": ["07_cluster_profiles.py"],
    "08": ["08_persistence_diagram_plotting.py"],
}

STEP_DESCRIPTIONS = {
    "03": "Convert weighted graphs to simplex trees",
    "04": "Compute persistence diagrams",
    "05": "Calculate OT distances",
    "06": "Perform clustering analysis",
    "07": "Generate cluster profiles",
    "08": "Plot persistence diagrams",
}


def check_script_exists(command):
    """Return True when the Python script referenced by a command exists."""
    return Path(command[0]).exists()


def run_command(command, step_num):
    """Execute one pipeline command and return success state with elapsed time."""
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
    """Parse command-line options for the core GCMag pipeline."""
    parser = argparse.ArgumentParser(
        description=f"Run the {PROJECT_SHORT_NAME} weighted graph clustering pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                 # Run weighted graph clustering
  python main.py --skip-plots    # Skip persistence diagram plotting
  python main.py --only 03 04    # Run selected core steps only
        """,
    )

    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip persistence diagram plotting",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=sorted(PIPELINE_STEPS.keys()),
        metavar="STEP",
        help="Run only selected core steps",
    )

    parser.add_argument("--similarity-matrix", metavar="CSV",
                        help="use one shared similarity CSV for every graph pair in step 05")
    parser.add_argument('--shared-scores', action='store_true', help='export complete matches and rank endpoint features in steps 05 and 07')
    parser.add_argument('--tau', type=float, help='cost scale for --shared-scores')
    args = parser.parse_args()
    if args.tau is not None and not args.shared_scores:
        parser.error('--tau requires --shared-scores')
    return args


def get_steps_to_run(args):
    """Determine which core pipeline steps should be executed."""
    if args.only:
        return sorted(args.only)
    if args.skip_plots:
        return ["03", "04", "05", "06", "07"]
    return ["03", "04", "05", "06", "07", "08"]


def print_summary(results, total_time):
    """Print a compact execution summary for the pipeline run."""
    print(f"\n{'=' * 70}")
    print(f"{PROJECT_SHORT_NAME} EXECUTION SUMMARY")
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
    """Run the weighted graph core pipeline."""
    print("\n" + "=" * 70)
    print(PROJECT_NAME)
    print(f"{PROJECT_SHORT_NAME}: weighted graph core pipeline")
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
        if step_num == "05" and args.similarity_matrix:
            command.extend(["--similarity-matrix", args.similarity_matrix])
        if step_num in ('05', '07') and args.shared_scores:
            command.append('--shared-scores')
        if step_num == '07' and args.tau is not None:
            command.extend(['--tau', str(args.tau)])
        success, elapsed = run_command(command, step_num)
        results[step_num] = (success, elapsed)
        if not success:
            print(f"\nPipeline stopped due to error in Step {step_num}")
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
