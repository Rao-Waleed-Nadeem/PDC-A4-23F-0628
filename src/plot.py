"""Automated performance visualization and dashboard generator for Q3 Part C."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "results" / "metrics.csv"
DEFAULT_OUTDIR = REPO_ROOT / "figures"
DPI = 150

REQUIRED_COLUMNS = (
    "workload",
    "n",
    "p",
    "T_S",
    "T_P",
    "speedup",
    "efficiency",
    "cost",
    "total_overhead",
    "serial_fraction",
)

FIGURE_NAMES = (
    "execution_time_vs_p",
    "speedup_vs_p",
    "efficiency_vs_p",
    "overhead_vs_p",
    "dashboard",
)

SERIES_COLORS = ("#1f77b4", "#d95f02", "#1b9e77", "#e7298a", "#7570b3", "#66a61e")
SERIES_MARKERS = ("o", "s", "^", "D", "v", "P")


@dataclass(frozen=True)
class MetricSeriesPoint:
    """Validated metric point for one (n, p) entry."""

    n: int
    p: int
    t_s: float
    t_p: float
    speedup: float
    efficiency: float
    cost: float
    total_overhead: float
    serial_fraction: float | None


@dataclass(frozen=True)
class PlotData:
    """Validated metrics grouped by problem size n and sorted by p."""

    sizes: tuple[int, ...]
    procs: tuple[int, ...]
    series_by_n: dict[int, tuple[MetricSeriesPoint, ...]]


def _parse_finite_float(raw: str, col: str, line_no: int) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid float in column '{col}' at line {line_no}: {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float in column '{col}' at line {line_no}: {raw!r}")
    return val


def load_metrics(path: Path) -> PlotData:
    """Load and validate results/metrics.csv for plotting."""
    if not path.is_file():
        raise FileNotFoundError(f"Metrics CSV not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in fieldnames]
        if missing_cols:
            raise ValueError(f"Missing required column(s) in {path}: {missing_cols}")

        points_map: dict[tuple[int, int], MetricSeriesPoint] = {}
        for line_no, row in enumerate(reader, start=2):
            if any(row.get(col) is None for col in REQUIRED_COLUMNS):
                raise ValueError(f"Malformed row at line {line_no} in {path}")
            if row["workload"].strip() != "pi_parallel":
                raise ValueError(
                    f"Unexpected workload {row['workload']!r} at line {line_no} in {path}"
                )
            try:
                n = int(row["n"])
                p = int(row["p"])
            except ValueError as exc:
                raise ValueError(f"Invalid n or p at line {line_no}: {row}") from exc
            if n < 1 or p < 1:
                raise ValueError(f"n and p must be >= 1 at line {line_no}: n={n}, p={p}")

            t_s = _parse_finite_float(row["T_S"], "T_S", line_no)
            t_p = _parse_finite_float(row["T_P"], "T_P", line_no)
            s_val = _parse_finite_float(row["speedup"], "speedup", line_no)
            e_val = _parse_finite_float(row["efficiency"], "efficiency", line_no)
            c_val = _parse_finite_float(row["cost"], "cost", line_no)
            to_val = _parse_finite_float(row["total_overhead"], "total_overhead", line_no)
            if t_s <= 0.0 or t_p <= 0.0 or s_val <= 0.0 or e_val <= 0.0 or c_val <= 0.0:
                raise ValueError(f"T_S, T_P, speedup, efficiency, cost must be > 0 at line {line_no}")

            sf_raw = row["serial_fraction"].strip()
            sf_val = None if sf_raw == "" else _parse_finite_float(sf_raw, "serial_fraction", line_no)
            key = (n, p)
            if key in points_map:
                raise ValueError(f"Duplicate (n, p) combination {key} at line {line_no}")
            points_map[key] = MetricSeriesPoint(
                n=n,
                p=p,
                t_s=t_s,
                t_p=t_p,
                speedup=s_val,
                efficiency=e_val,
                cost=c_val,
                total_overhead=to_val,
                serial_fraction=sf_val,
            )

    if not points_map:
        raise ValueError(f"No data rows found in {path}")

    sizes = tuple(sorted({n for n, _ in points_map}))
    procs = tuple(sorted({p for _, p in points_map}))
    series_by_n: dict[int, tuple[MetricSeriesPoint, ...]] = {}
    for n in sizes:
        pts: list[MetricSeriesPoint] = []
        for p in procs:
            if (n, p) not in points_map:
                raise ValueError(f"Missing (n={n}, p={p}) combination in {path}")
            pts.append(points_map[(n, p)])
        series_by_n[n] = tuple(pts)

    return PlotData(sizes=sizes, procs=procs, series_by_n=series_by_n)


def _format_n_label(n: int) -> str:
    if n >= 1000:
        exp = round(math.log10(n))
        if 10**exp == n:
            return f"n = 10^{exp}"
    return f"n = {n}"


def _style_axes(ax: Axes, procs: tuple[int, ...], title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=11, pad=8)
    ax.set_xlabel("Number of processes p (count)", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_xticks(list(procs))
    ax.set_xticklabels([str(p) for p in procs])
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    ax.legend(fontsize=8.5, frameon=True)


def draw_execution_time(ax: Axes, data: PlotData) -> None:
    """Plot parallel execution time T_P vs p (log scale) for each problem size n."""
    for idx, n in enumerate(data.sizes):
        pts = data.series_by_n[n]
        ax.plot(
            [pt.p for pt in pts],
            [pt.t_p for pt in pts],
            color=SERIES_COLORS[idx % len(SERIES_COLORS)],
            marker=SERIES_MARKERS[idx % len(SERIES_MARKERS)],
            linewidth=1.8,
            markersize=6,
            label=_format_n_label(n),
        )
    ax.set_yscale("log")
    _style_axes(
        ax,
        data.procs,
        "Execution Time vs Number of Processes",
        "Parallel execution time T_P (seconds, log scale)",
    )


def draw_speedup(ax: Axes, data: PlotData) -> None:
    """Plot speedup S vs p alongside ideal linear speedup S = p dashed reference."""
    for idx, n in enumerate(data.sizes):
        pts = data.series_by_n[n]
        ax.plot(
            [pt.p for pt in pts],
            [pt.speedup for pt in pts],
            color=SERIES_COLORS[idx % len(SERIES_COLORS)],
            marker=SERIES_MARKERS[idx % len(SERIES_MARKERS)],
            linewidth=1.8,
            markersize=6,
            label=_format_n_label(n),
        )
    ax.plot(
        list(data.procs),
        list(data.procs),
        linestyle="--",
        color="#222222",
        linewidth=1.5,
        label="Ideal linear speedup",
    )
    _style_axes(
        ax,
        data.procs,
        "Speedup vs Number of Processes",
        "Speedup S = T_S/T_P (dimensionless)",
    )


def draw_efficiency(ax: Axes, data: PlotData) -> None:
    """Plot parallel efficiency E vs p for each problem size n."""
    for idx, n in enumerate(data.sizes):
        pts = data.series_by_n[n]
        ax.plot(
            [pt.p for pt in pts],
            [pt.efficiency for pt in pts],
            color=SERIES_COLORS[idx % len(SERIES_COLORS)],
            marker=SERIES_MARKERS[idx % len(SERIES_MARKERS)],
            linewidth=1.8,
            markersize=6,
            label=_format_n_label(n),
        )
    _style_axes(
        ax,
        data.procs,
        "Efficiency vs Number of Processes",
        "Efficiency E = S/p (dimensionless)",
    )


def draw_overhead(ax: Axes, data: PlotData) -> None:
    """Plot total overhead T_o vs p using log scale when strictly positive, else symlog."""
    all_positive = all(
        pt.total_overhead > 0.0
        for pts in data.series_by_n.values()
        for pt in pts
    )
    for idx, n in enumerate(data.sizes):
        pts = data.series_by_n[n]
        ax.plot(
            [pt.p for pt in pts],
            [pt.total_overhead for pt in pts],
            color=SERIES_COLORS[idx % len(SERIES_COLORS)],
            marker=SERIES_MARKERS[idx % len(SERIES_MARKERS)],
            linewidth=1.8,
            markersize=6,
            label=_format_n_label(n),
        )
    if all_positive:
        ax.set_yscale("log")
        ylabel = "Total overhead T_o (seconds, log scale)"
    else:
        ax.set_yscale("symlog", linthresh=1e-4)
        ylabel = "Total overhead T_o (seconds, symlog scale)"
    _style_axes(ax, data.procs, "Total Overhead vs Number of Processes", ylabel)


def make_figures(data: PlotData) -> dict[str, Figure]:
    """Create the four standalone figures plus the 2x2 dashboard figure."""
    drawers = (
        ("execution_time_vs_p", draw_execution_time),
        ("speedup_vs_p", draw_speedup),
        ("efficiency_vs_p", draw_efficiency),
        ("overhead_vs_p", draw_overhead),
    )
    figs: dict[str, Figure] = {}
    for name, drawer in drawers:
        fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=DPI)
        drawer(ax, data)
        fig.tight_layout()
        figs[name] = fig

    dash_fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=DPI)
    draw_execution_time(axes[0, 0], data)
    draw_speedup(axes[0, 1], data)
    draw_efficiency(axes[1, 0], data)
    draw_overhead(axes[1, 1], data)
    dash_fig.suptitle("Parallel Performance Dashboard", fontsize=14, fontweight="bold")
    dash_fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    figs["dashboard"] = dash_fig

    return figs


def save_figures(figs: Mapping[str, Figure], outdir: Path) -> list[Path]:
    """Save all figures to PNGs in outdir and close them."""
    outdir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, fig in figs.items():
        out_path = outdir / f"{name}.png"
        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)
        written.append(out_path)
    return written


def run_plots(input_path: Path = DEFAULT_INPUT, outdir: Path = DEFAULT_OUTDIR) -> list[Path]:
    """Load metrics CSV, construct figures, and save PNGs."""
    data = load_metrics(input_path)
    figs = make_figures(data)
    return save_figures(figs, outdir)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate performance plots and dashboard from metrics.csv."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input metrics.csv path (default: results/metrics.csv).",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTDIR,
        help="Output figures directory (default: figures/).",
    )
    args = parser.parse_args(argv)
    try:
        written = run_plots(input_path=args.input, outdir=args.outdir)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
