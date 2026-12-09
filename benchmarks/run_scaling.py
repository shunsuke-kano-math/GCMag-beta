"""Scaling sweep for steps 03-05: how run time grows with vertices, graphs, and edge density.

Runs ``benchmarks/run_benchmark.py`` over a grid of synthetic inputs and collects
one CSV row per run. Each series varies one quantity:

- ``vertices``: number of vertices at fixed density and graph count
- ``graphs``:   number of graphs (OT pairs grow quadratically)
- ``density``:  edge probability at fixed size
- ``sparse``, ``sparse5``: number of vertices at a fixed expected degree of 3 or 5
                (sparse graphs, as produced by pruned causal discovery)

Every run has a wall-clock and a memory budget; a series stops at the first run
that exceeds either, so the sweep finishes even if a configuration is far too large.

    python benchmarks/run_scaling.py --out-dir benchmarks/scaling
    python benchmarks/run_scaling.py --series vertices graphs --n-jobs -1 --budget 300
    python benchmarks/run_scaling.py --series vertices --n-jobs 1 --steps 03 04 --coeff-field Q --dag-backend boundary
    python benchmarks/plot_scaling.py benchmarks/scaling/scaling.csv   # figure + tables
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCHMARK = HERE / "run_benchmark.py"

FIELDS = ["series", "n_vars", "n_graphs", "density", "expected_degree", "kind", "n_jobs", "seed",
          "coeff_field", "dag_backend", "steps", "status",
          "wall_s", "step03_s", "step04_s", "step05_s", "total_s", "ot_pairs", "paths_per_graph_mean",
          "diagram_points_mean", "diagram_points_max", "json_mb"]


def series_grid(name: str) -> list[dict]:
    if name == "vertices":
        return [dict(n_vars=n, n_graphs=30, density=0.6) for n in (8, 10, 12, 14, 16, 18, 20, 22, 24)]
    if name == "graphs":
        return [dict(n_vars=14, n_graphs=g, density=0.6) for g in (30, 60, 120, 240, 480, 960)]
    if name == "density":
        return [dict(n_vars=16, n_graphs=30, density=d) for d in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]
    if name in ("sparse", "sparse5"):
        # fixed expected (undirected) degree d: each of the n-1 possible partners is a neighbour with probability d/(n-1)
        degree = 3 if name == "sparse" else 5
        return [dict(n_vars=n, n_graphs=30, density=round(degree / (n - 1), 4), expected_degree=degree)
                for n in (10, 20, 30, 40, 50, 60, 80, 100)]
    raise ValueError(name)


def group_rss_bytes(pgid: int) -> int:
    """Resident memory of every process in a process group (the benchmark and its joblib workers)."""
    try:
        out = subprocess.run(["ps", "-axo", "pgid=,rss="], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return 0
    total = 0
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == str(pgid):
            total += int(parts[1]) * 1024
    return total


def run_one(config: dict, n_jobs: int, seed: int, budget: float, max_rss: float, work_root: Path, verbose: bool,
            steps: list[str], coeff_field: str | None, dag_backend: str | None) -> dict:
    tag = f"{config['series']}_n{config['n_vars']}_g{config['n_graphs']}_d{config['density']}_j{n_jobs}_s{seed}"
    if coeff_field is not None or dag_backend is not None:
        tag += f"_{dag_backend or 'config'}_{coeff_field or 'config'}"
    work = work_root / tag
    json_path = work_root / f"{tag}.json"
    cmd = [sys.executable, str(BENCHMARK), "--n-vars", str(config["n_vars"]), "--n-graphs", str(config["n_graphs"]),
           "--density", str(config["density"]), "--seed", str(seed), "--n-jobs", str(n_jobs),
           "--work-dir", str(work), "--json", str(json_path), "--steps", *steps]
    if coeff_field is not None:
        cmd += ["--coeff-field", coeff_field]
    if dag_backend is not None:
        cmd += ["--dag-backend", dag_backend]
    row = {k: config.get(k, "") for k in FIELDS}
    row.update(n_jobs=n_jobs, seed=seed, kind="dag", steps=",".join(steps),
               coeff_field=coeff_field or "", dag_backend=dag_backend or "")
    t0 = time.perf_counter()
    # The benchmark spawns joblib workers; run it in its own process group so a timeout kills them too.
    proc = subprocess.Popen(cmd, stdout=None if verbose else subprocess.DEVNULL, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    pgid = os.getpgid(proc.pid)
    status, err = None, ""
    while status is None:
        try:
            _, err = proc.communicate(timeout=2.0)
            status = "ok" if proc.returncode == 0 else "error"
        except subprocess.TimeoutExpired:
            if time.perf_counter() - t0 > budget:
                status = "timeout"
            elif group_rss_bytes(pgid) > max_rss:
                status = "memory"
            if status is not None:
                os.killpg(pgid, signal.SIGKILL)
                proc.wait()
    row["wall_s"] = round(time.perf_counter() - t0, 2)
    row["status"] = status
    if status == "ok":
        current = json.loads(json_path.read_text(encoding="utf-8"))["current"]
        for key in ("step03_s", "step04_s", "step05_s", "ot_pairs", "paths_per_graph_mean",
                    "diagram_points_mean", "diagram_points_max", "json_mb"):
            row[key] = current.get(key, "")
        row["coeff_field"] = current.get("coeff_field", row["coeff_field"])
        row["dag_backend"] = current.get("dag_backend", row["dag_backend"])
        row["total_s"] = sum(current.get(key, 0.0) for key in ("step03_s", "step04_s", "step05_s"))
        for key in ("step03_s", "step04_s", "step05_s", "total_s", "paths_per_graph_mean", "diagram_points_mean", "json_mb"):
            if row[key] != "":
                row[key] = round(float(row[key]), 3)
    elif status == "error":
        print(err.strip().splitlines()[-1] if err.strip() else "(no stderr)", file=sys.stderr)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", nargs="+", default=["vertices", "graphs", "density", "sparse"],
                        choices=["vertices", "graphs", "density", "sparse", "sparse5"])
    parser.add_argument("--n-jobs", nargs="+", type=int, default=[-1, 1], help="worker counts to sweep (joblib convention)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--budget", type=float, default=600.0, help="wall-clock seconds allowed per run")
    parser.add_argument("--max-rss-gb", type=float, default=24.0, help="kill a run whose processes exceed this much resident memory")
    parser.add_argument("--steps", nargs="+", default=["03", "04", "05"], choices=["03", "04", "05"])
    parser.add_argument("--coeff-field", default=None, help='step-04 coefficient field: a prime or "Q" (default: config)')
    parser.add_argument("--dag-backend", choices=["boundary", "gudhi"], default=None, help="step-04 DAG backend (default: config)")
    parser.add_argument("--out-dir", type=Path, default=HERE / "scaling")
    parser.add_argument("--csv", type=Path, default=None, help="results file (default: <out-dir>/scaling.csv)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = out_dir / "work"
    work_root.mkdir(exist_ok=True)
    csv_path = args.csv or out_dir / "scaling.csv"
    done = set()
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                done.add((row["series"], row["n_vars"], row["n_graphs"], row["density"], row["n_jobs"], row["seed"],
                          row.get("coeff_field", ""), row.get("dag_backend", ""), row.get("steps", "03,04,05")))
    else:
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=FIELDS).writeheader()

    env_path = out_dir / "environment.json"
    env_path.write_text(json.dumps({
        "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
        "cpu_count": os.cpu_count(), "python": sys.version.split()[0],
        "budget_s": args.budget, "max_rss_gb": args.max_rss_gb, "n_jobs": args.n_jobs, "seeds": args.seeds,
    }, indent=2), encoding="utf-8")

    print(f"cpu_count={os.cpu_count()} budget={args.budget:.0f}s per run -> {csv_path}", flush=True)
    for series in args.series:
        for n_jobs in args.n_jobs:
            for seed in args.seeds:
                for config in series_grid(series):
                    config = dict(config, series=series)
                    key = (series, str(config["n_vars"]), str(config["n_graphs"]), str(config["density"]), str(n_jobs), str(seed),
                           args.coeff_field or "", args.dag_backend or "", ",".join(args.steps))
                    if key in done:
                        continue
                    print(f"{series:<9} n_vars={config['n_vars']:<4} n_graphs={config['n_graphs']:<4} "
                          f"density={config['density']:<7} n_jobs={n_jobs:<3} seed={seed} ... ", end="", flush=True)
                    row = run_one(config, n_jobs, seed, args.budget, args.max_rss_gb * 1e9, work_root, args.verbose,
                                  args.steps, args.coeff_field, args.dag_backend)
                    with open(csv_path, "a", newline="", encoding="utf-8") as handle:
                        csv.DictWriter(handle, fieldnames=FIELDS).writerow(row)
                    if row["status"] == "ok":
                        step05 = f"{row['step05_s']:.1f}" if row['step05_s'] != "" else "-"
                        print(f"{row['total_s']:8.1f}s  (03 {row['step03_s']:.1f} / 04 {row['step04_s']:.1f} / 05 {step05}; "
                              f"paths/graph {row['paths_per_graph_mean']:.0f}, points {row['diagram_points_mean']:.0f})", flush=True)
                    else:
                        print(f"{row['status']} after {row['wall_s']:.0f}s -> stopping this series", flush=True)
                        break
    print("done")


if __name__ == "__main__":
    main()
