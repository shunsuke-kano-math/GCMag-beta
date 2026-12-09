"""Turn the CSV written by ``run_scaling.py`` into a figure and Markdown/LaTeX tables.

    python benchmarks/plot_scaling.py benchmarks/scaling/scaling.csv

writes ``scaling.pdf``/``.png`` (2x3 panels, for the README), ``scaling_portrait.pdf``/``.png``
(3x2 panels, for the manuscript), ``scaling_tables.md`` and ``scaling_tables.tex`` next to the CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colours (colour-blind safe): parallel run vs single worker
COLOR = {-1: "#0072B2", 1: "#E69F00"}
MARKER = {-1: "o", 1: "s"}
SERIES_TITLE = {
    "vertices": "vertices (density 0.6, 30 graphs)",
    "sparse": "vertices at expected degree 3 (30 graphs)",
    "sparse5": "vertices at expected degree 5 (30 graphs)",
    "graphs": "graphs (14 vertices, density 0.6)",
    "density": "edge density (16 vertices, 30 graphs)",
}
X_KEY = {"vertices": "n_vars", "sparse": "n_vars", "sparse5": "n_vars", "graphs": "n_graphs", "density": "density"}
LINESTYLE = {"sparse": "-", "sparse5": "--"}
SHORT = {"sparse": "degree 3", "sparse5": "degree 5"}


def load(csv_path: Path) -> list[dict]:
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for key in ("n_vars", "n_graphs", "n_jobs", "seed", "ot_pairs", "diagram_points_max"):
                row[key] = int(float(row[key])) if row[key] not in ("", None) else None
            for key in ("density", "wall_s", "step03_s", "step04_s", "step05_s", "total_s",
                        "paths_per_graph_mean", "diagram_points_mean", "json_mb"):
                row[key] = float(row[key]) if row[key] not in ("", None) else None
            row["coeff_field"] = row.get("coeff_field") or ""
            row["dag_backend"] = row.get("dag_backend") or ""
            row["steps"] = row.get("steps") or "03,04,05"
            rows.append(row)
    return rows


def backend_label(dag_backend: str, coeff_field: str) -> str:
    field = "Q" if coeff_field == "Q" else f"F_{coeff_field}"
    return f"{dag_backend}/{field}" if dag_backend else field


def plot_backends(rows: list[dict], out_stem: Path, budget: float) -> None:
    """Step-04 time per backend/field for the dense and sparse vertex sweeps (one worker)."""
    # One row per (series, backend, size): prefer a run that timed only steps 03-04 over a full 03-05 run.
    chosen = {}
    for r in rows:
        if r["n_jobs"] != 1 or r["series"] not in ("vertices", "sparse5") or "04" not in r["steps"]:
            continue
        key = (r["series"], r["dag_backend"], r["coeff_field"], r["n_vars"])
        if key not in chosen or len(r["steps"]) < len(chosen[key]["steps"]):
            chosen[key] = r
    data = list(chosen.values())
    backends = sorted({(r["dag_backend"], r["coeff_field"]) for r in data})
    if len(backends) < 2:
        return
    colors = {"gudhi": "#0072B2", "boundary": "#D55E00"}
    styles = {"11": "-", "46337": "-.", "Q": "--"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for series, ax in (("vertices", axes[0]), ("sparse5", axes[1])):
        for dag_backend, field in backends:
            sub = sorted([r for r in data if r["series"] == series and (r["dag_backend"], r["coeff_field"]) == (dag_backend, field)],
                         key=lambda r: r["n_vars"])
            ok = [r for r in sub if r["status"] == "ok" and r["step04_s"] is not None]
            if not ok:
                continue
            ax.plot([r["n_vars"] for r in ok], [r["step04_s"] for r in ok], color=colors.get(dag_backend, "0.3"),
                    ls=styles.get(field, ":"), marker="o", ms=4, lw=1.5, label=backend_label(dag_backend, field))
            bad = [r for r in sub if r["status"] != "ok"]
            if bad:
                ax.plot([r["n_vars"] for r in bad], [budget] * len(bad), linestyle="none", marker="x", ms=8,
                        color=colors.get(dag_backend, "0.3"))
        ax.axhline(budget, color="0.6", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_xlabel("vertices per graph")
        ax.set_ylabel("step 04 wall time [s], 1 worker")
        ax.set_title(SERIES_TITLE[series], fontsize=10)
        ax.grid(True, which="major", color="0.9", lw=0.6)
        ax.legend(fontsize=8, frameon=False)
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.12, 1.04, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_stem.with_name(out_stem.stem + "_backends.pdf"))
    fig.savefig(out_stem.with_name(out_stem.stem + "_backends.png"), dpi=160)
    plt.close(fig)


def label(n_jobs: int, cpu_count: int | None) -> str:
    if n_jobs == 1:
        return "1 worker"
    workers = cpu_count if (n_jobs == -1 and cpu_count) else (cpu_count + 1 + n_jobs if cpu_count and n_jobs < 0 else n_jobs)
    return f"{workers} workers"


def parallel_jobs(jobs: list[int]) -> int:
    """The multi-worker setting of the sweep: a negative joblib value if present, else the largest count."""
    negative = [j for j in jobs if j < 0]
    return min(negative) if negative else max(jobs)


def plot(rows: list[dict], out_stem: Path, budget: float, cpu_count: int | None, layout: str = "2x3") -> None:
    by = defaultdict(list)
    for row in rows:
        by[(row["series"], row["n_jobs"])].append(row)
    jobs = sorted({row["n_jobs"] for row in rows})
    par = parallel_jobs(jobs)

    n_rows, n_cols = (2, 3) if layout == "2x3" else (3, 2)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12.5, 7.4) if layout == "2x3" else (8.6, 11.0))
    flat = list(axes.flat)
    panels = [(["vertices"], flat[0], SERIES_TITLE["vertices"]),
              (["sparse", "sparse5"], flat[1], "vertices at fixed expected degree (30 graphs)"),
              (["graphs"], flat[2], SERIES_TITLE["graphs"]),
              (["density"], flat[3], SERIES_TITLE["density"])]
    for series_list, ax, title in panels:
        xkey = X_KEY[series_list[0]]
        for series in series_list:
            suffix = f", {SHORT[series]}" if len(series_list) > 1 else ""
            for n_jobs in jobs:
                data = sorted(by.get((series, n_jobs), []), key=lambda r: r[xkey])
                ok = [r for r in data if r["status"] == "ok"]
                if ok:
                    ax.plot([r[xkey] for r in ok], [r["total_s"] for r in ok], color=COLOR[n_jobs], marker=MARKER[n_jobs],
                            ls=LINESTYLE.get(series, "-"), ms=5, lw=1.6, label=label(n_jobs, cpu_count) + suffix)
                bad = [r for r in data if r["status"] != "ok"]
                if bad:
                    ax.plot([r[xkey] for r in bad], [budget] * len(bad), linestyle="none", marker="x", ms=8,
                            color=COLOR[n_jobs], label=f"{label(n_jobs, cpu_count)}{suffix}: over budget")
        ax.axhline(budget, color="0.6", lw=0.8, ls="--")
        ax.text(ax.get_xlim()[0], budget, f" {budget / 60:.0f} min budget", va="bottom", fontsize=8, color="0.4")
        ax.set_yscale("log")
        if series_list == ["graphs"]:
            ax.set_xscale("log")
            ok = [r for r in sorted(by.get(("graphs", par), []), key=lambda r: r["n_graphs"]) if r["status"] == "ok"]
            if len(ok) >= 2:
                x0, y0 = ok[-1]["n_graphs"], ok[-1]["total_s"]
                xs = [ok[0]["n_graphs"], ok[-1]["n_graphs"]]
                ax.plot(xs, [y0 * (x / x0) ** 2 for x in xs], color="0.5", lw=0.9, ls=":", label=r"$\propto$ graphs$^2$")
        if xkey == "n_vars":
            ax.set_xticks(sorted({r["n_vars"] for s_ in series_list for r in by.get((s_, par), []) + by.get((s_, 1), [])}))
            ax.tick_params(axis="x", labelsize=8)
        ax.set_xlabel({"n_vars": "vertices per graph", "n_graphs": "number of graphs", "density": "edge probability"}[xkey])
        ax.set_ylabel("steps 03-05 wall time [s]")
        ax.set_title(title, fontsize=10)
        ax.grid(True, which="major", color="0.9", lw=0.6)
        ax.legend(fontsize=8, frameon=False)

    # complex size: words (simple paths) per graph for the vertex sweeps
    ax = flat[4]
    for series, color, marker in (("vertices", "#009E73", "o"), ("sparse5", "#D55E00", "D"), ("sparse", "#CC79A7", "^")):
        data = sorted({r["n_vars"]: r for r in by.get((series, par), []) + by.get((series, 1), []) if r["status"] == "ok"}.values(),
                      key=lambda r: r["n_vars"])
        if data:
            ax.plot([r["n_vars"] for r in data], [r["paths_per_graph_mean"] for r in data], color=color, marker=marker, ms=5, lw=1.6,
                    label="density 0.6" if series == "vertices" else f"expected {SHORT[series]}")
    ax.set_yscale("log")
    ax.set_xlabel("vertices per graph")
    ax.set_ylabel("simple paths per graph (mean)")
    ax.set_title("size of the ordered complex", fontsize=10)
    ax.grid(True, which="major", color="0.9", lw=0.6)
    ax.legend(fontsize=8, frameon=False)

    # step breakdown for the dense vertex sweep, single worker
    ax = flat[5]
    data = sorted([r for r in by.get(("vertices", 1), []) if r["status"] == "ok"], key=lambda r: r["n_vars"])
    if not data:
        data = sorted([r for r in by.get(("vertices", par), []) if r["status"] == "ok"], key=lambda r: r["n_vars"])
        who = label(par, cpu_count)
    else:
        who = "1 worker"
    for key, name, color, marker in (("step03_s", "03 simplex tree", "#56B4E9", "v"), ("step04_s", "04 persistence", "#D55E00", "D"),
                                     ("step05_s", "05 OT distance", "#000000", "o")):
        ax.plot([r["n_vars"] for r in data], [r[key] for r in data], color=color, marker=marker, ms=5, lw=1.6, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("vertices per graph")
    ax.set_ylabel("wall time [s]")
    ax.set_title(f"per-step time (density 0.6, 30 graphs, {who})", fontsize=10)
    ax.grid(True, which="major", color="0.9", lw=0.6)
    ax.legend(fontsize=8, frameon=False)

    for ax, letter in zip(flat, "abcdef"):
        ax.text(-0.12, 1.04, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.tight_layout()
    suffix = "" if layout == "2x3" else "_portrait"
    fig.savefig(out_stem.with_name(out_stem.stem + suffix + ".pdf"))
    fig.savefig(out_stem.with_name(out_stem.stem + suffix + ".png"), dpi=160)
    plt.close(fig)


def fmt_time(value: float | None, status: str, budget: float) -> str:
    if status == "ok" and value is not None:
        return f"{value:.1f}" if value >= 10 else f"{value:.2f}"
    return {"timeout": f"> {budget / 60:.0f} min", "memory": "> memory budget"}.get(status, "error")


def tables(rows: list[dict], out_stem: Path, budget: float, cpu_count: int | None) -> None:
    jobs = sorted({row["n_jobs"] for row in rows})
    par, single = parallel_jobs(jobs), (1 if 1 in jobs else None)
    md, tex = [], []
    for series in ("vertices", "sparse", "sparse5", "graphs", "density"):
        data = [r for r in rows if r["series"] == series]
        if not data:
            continue
        xkey = X_KEY[series]
        configs = sorted({(r["n_vars"], r["n_graphs"], r["density"]) for r in data})
        md.append(f"**Varying {SERIES_TITLE[series]}**\n")
        md.append(f"| vertices | graphs | density | paths/graph | PD points (mean / max) | 03 | 04 | 05 | total, {label(par, cpu_count)} | total, 1 worker |")
        md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        if not tex:
            tex.append("\\begin{tabular}{rrrrrrrrrr}\n\\hline")
            tex.append(f"vertices & graphs & density & paths/graph & $|$PD$|$ mean / max & 03 & 04 & 05 & total ({label(par, cpu_count)}) & total (1 worker) \\\\")
            tex.append("\\hline")
        tex.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{Varying {SERIES_TITLE[series]}}}}} \\\\")
        for n_vars, n_graphs, density in configs:
            p = next((r for r in data if (r["n_vars"], r["n_graphs"], r["density"]) == (n_vars, n_graphs, density) and r["n_jobs"] == par), None)
            s = next((r for r in data if (r["n_vars"], r["n_graphs"], r["density"]) == (n_vars, n_graphs, density) and r["n_jobs"] == single), None)
            ref = p if (p and p["status"] == "ok") else (s if (s and s["status"] == "ok") else None)
            paths = f"{ref['paths_per_graph_mean']:,.0f}" if ref else "-"
            points = f"{ref['diagram_points_mean']:.0f} / {ref['diagram_points_max']}" if ref else "-"
            steps = [fmt_time(p[k], p["status"], budget) if p else "-" for k in ("step03_s", "step04_s", "step05_s")]
            tp = fmt_time(p["total_s"], p["status"], budget) if p else "-"
            ts = fmt_time(s["total_s"], s["status"], budget) if s else "-"
            md.append(f"| {n_vars} | {n_graphs} | {density:g} | {paths} | {points} | {steps[0]} | {steps[1]} | {steps[2]} | **{tp}** | {ts} |")
            tex.append(f"{n_vars} & {n_graphs} & {density:g} & {paths} & {points} & {steps[0]} & {steps[1]} & {steps[2]} & {tp} & {ts} \\\\"
                       .replace("> ", "$>$ "))
        md.append("")
        tex.append("\\hline")
    if tex:
        tex.append("\\end{tabular}")
    out_stem.with_name(out_stem.stem + "_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    out_stem.with_name(out_stem.stem + "_tables.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--budget", type=float, default=None, help="per-run budget used by run_scaling.py (default: environment.json)")
    args = parser.parse_args()
    all_rows = load(args.csv)
    # The main figure and tables describe full 03-05 runs of one backend/field: the most frequent one.
    full = [r for r in all_rows if r["steps"] == "03,04,05"]
    reference = max({(r["dag_backend"], r["coeff_field"]) for r in full},
                    key=lambda b: sum((r["dag_backend"], r["coeff_field"]) == b for r in full))
    # A run that was stopped before step 04 reported its backend carries an empty one.
    rows = [r for r in full if (r["dag_backend"], r["coeff_field"]) in (reference, ("", ""))]
    print(f"main figure: {backend_label(*reference)} ({len(rows)} runs)")
    env_path = args.csv.with_name("environment.json")
    env = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}
    budget = args.budget or env.get("budget_s", 600.0)
    cpu_count = env.get("cpu_count")
    out_stem = args.csv.with_suffix("")
    plot(rows, out_stem, budget, cpu_count, "2x3")   # wide: README
    plot(rows, out_stem, budget, cpu_count, "3x2")   # portrait: manuscript
    tables(rows, out_stem, budget, cpu_count)
    plot_backends(all_rows, out_stem, budget)
    print(f"wrote {out_stem}.pdf/.png, {out_stem.stem}_portrait.pdf/.png and {out_stem.stem}_tables.md/.tex")


if __name__ == "__main__":
    main()
