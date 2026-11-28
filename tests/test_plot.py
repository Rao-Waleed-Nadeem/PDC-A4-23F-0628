"""Tests for src/plot.py and end-to-end figure generation."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

import plot

REPO_ROOT = Path(__file__).resolve().parent.parent
COMMITTED_METRICS = REPO_ROOT / "results" / "metrics.csv"
MAIN_PY = REPO_ROOT / "src" / "main.py"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
EXPECTED_FILES = (
    "execution_time_vs_p.png",
    "speedup_vs_p.png",
    "efficiency_vs_p.png",
    "overhead_vs_p.png",
    "dashboard.png",
)


def _close_all(figs: dict[str, plt.Figure]) -> None:
    for fig in figs.values():
        plt.close(fig)


def test_five_files(tmp_path: Path) -> None:
    """All five PNG figures are created in a temp directory with non-trivial sizes."""
    out_dir = tmp_path / "figures"
    written = plot.run_plots(input_path=COMMITTED_METRICS, outdir=out_dir)
    assert [p.name for p in written] == list(EXPECTED_FILES)
    for fname in EXPECTED_FILES:
        fpath = out_dir / fname
        assert fpath.is_file()
        raw = fpath.read_bytes()
        assert raw.startswith(PNG_MAGIC)
        assert len(raw) > 5_000


def test_titles_labels_legends() -> None:
    """Every axis across standalone figures and dashboard has title, units, and legend."""
    data = plot.load_metrics(COMMITTED_METRICS)
    figs = plot.make_figures(data)
    try:
        assert figs["dashboard"]._suptitle is not None
        assert "Dashboard" in figs["dashboard"]._suptitle.get_text()
        for name, fig in figs.items():
            assert fig.axes, f"No axes in {name}"
            for ax in fig.axes:
                assert ax.get_title().strip() != ""
                xlabel = ax.get_xlabel().lower()
                ylabel = ax.get_ylabel().lower()
                assert "count" in xlabel
                assert any(unit in ylabel for unit in ("seconds", "dimensionless"))
                leg = ax.get_legend()
                assert leg is not None
                texts = [t.get_text() for t in leg.get_texts()]
                assert "n = 10^6" in texts
                assert "n = 10^7" in texts
                assert "n = 10^8" in texts
    finally:
        _close_all(figs)


def test_line_data() -> None:
    """Plotted line x/y values match results/metrics.csv for every n."""
    data = plot.load_metrics(COMMITTED_METRICS)
    figs = plot.make_figures(data)
    try:
        field_by_fig = {
            "execution_time_vs_p": lambda pt: pt.t_p,
            "speedup_vs_p": lambda pt: pt.speedup,
            "efficiency_vs_p": lambda pt: pt.efficiency,
            "overhead_vs_p": lambda pt: pt.total_overhead,
        }
        for fig_name, getter in field_by_fig.items():
            ax = figs[fig_name].axes[0]
            lines_by_label = {ln.get_label(): ln for ln in ax.get_lines()}
            for n in data.sizes:
                label = plot._format_n_label(n)
                assert label in lines_by_label
                ln = lines_by_label[label]
                expected_x = [pt.p for pt in data.series_by_n[n]]
                expected_y = [getter(pt) for pt in data.series_by_n[n]]
                assert list(ln.get_xdata()) == expected_x
                assert list(ln.get_ydata()) == pytest.approx(expected_y, rel=1e-12)
    finally:
        _close_all(figs)


def test_ideal_line() -> None:
    """Speedup plot includes a dashed 'Ideal linear speedup' line y = x over p=1..8."""
    data = plot.load_metrics(COMMITTED_METRICS)
    figs = plot.make_figures(data)
    try:
        for ax in (figs["speedup_vs_p"].axes[0], figs["dashboard"].axes[1]):
            lines_by_label = {ln.get_label(): ln for ln in ax.get_lines()}
            assert "Ideal linear speedup" in lines_by_label
            ideal = lines_by_label["Ideal linear speedup"]
            assert ideal.get_linestyle() == "--"
            assert list(ideal.get_xdata()) == [1, 2, 4, 8]
            assert list(ideal.get_ydata()) == [1, 2, 4, 8]
    finally:
        _close_all(figs)


def test_dashboard() -> None:
    """Dashboard figure contains exactly four populated subplots."""
    data = plot.load_metrics(COMMITTED_METRICS)
    figs = plot.make_figures(data)
    try:
        dash = figs["dashboard"]
        assert len(dash.axes) == 4
        titles = [ax.get_title() for ax in dash.axes]
        assert titles == [
            "Execution Time vs Number of Processes",
            "Speedup vs Number of Processes",
            "Efficiency vs Number of Processes",
            "Total Overhead vs Number of Processes",
        ]
        for ax in dash.axes:
            assert len(ax.get_lines()) >= len(data.sizes)
    finally:
        _close_all(figs)


def test_regeneration(tmp_path: Path) -> None:
    """Modifying the input CSV changes plotted data and regenerated PNG bytes."""
    csv_a = tmp_path / "metrics_a.csv"
    csv_b = tmp_path / "metrics_b.csv"
    csv_a.write_text(COMMITTED_METRICS.read_text(encoding="utf-8"), encoding="utf-8")

    with COMMITTED_METRICS.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    for row in rows:
        row["speedup"] = repr(float(row["speedup"]) * 1.5)
        row["T_P"] = repr(float(row["T_P"]) * 0.5)
    with csv_b.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    out_dir = tmp_path / "figs"
    plot.run_plots(input_path=csv_a, outdir=out_dir)
    bytes_a = (out_dir / "speedup_vs_p.png").read_bytes()

    plot.run_plots(input_path=csv_b, outdir=out_dir)
    bytes_b = (out_dir / "speedup_vs_p.png").read_bytes()
    assert bytes_a != bytes_b

    data_b = plot.load_metrics(csv_b)
    figs_b = plot.make_figures(data_b)
    try:
        ax = figs_b["speedup_vs_p"].axes[0]
        ln = next(l for l in ax.get_lines() if l.get_label() == "n = 10^6")
        expected = [pt.speedup for pt in data_b.series_by_n[1_000_000]]
        assert list(ln.get_ydata()) == pytest.approx(expected, rel=1e-12)
    finally:
        _close_all(figs_b)


def test_bad_input(tmp_path: Path) -> None:
    """Missing required column or missing row raises ValueError and writes no figures."""
    bad_col = tmp_path / "bad_col.csv"
    bad_col.write_text(
        "workload,n,p,T_S,T_P,speedup,efficiency,cost,serial_fraction\n"
        "pi_parallel,1000,1,1.0,1.0,1.0,1.0,1.0,\n",
        encoding="utf-8",
    )
    out_1 = tmp_path / "out_1"
    with pytest.raises(ValueError):
        plot.run_plots(input_path=bad_col, outdir=out_1)
    assert not out_1.exists() or not any(out_1.iterdir())

    # Missing (n=2000, p=2) combination
    bad_row = tmp_path / "bad_row.csv"
    bad_row.write_text(
        "workload,n,p,T_S,T_P,speedup,efficiency,cost,total_overhead,serial_fraction\n"
        "pi_parallel,1000,1,1.0,1.0,1.0,1.0,1.0,0.0,\n"
        "pi_parallel,1000,2,1.0,0.6,1.6667,0.8333,1.2,0.2,0.2\n"
        "pi_parallel,2000,1,2.0,2.0,1.0,1.0,2.0,0.0,\n",
        encoding="utf-8",
    )
    out_2 = tmp_path / "out_2"
    with pytest.raises(ValueError):
        plot.run_plots(input_path=bad_row, outdir=out_2)
    assert not out_2.exists() or not any(out_2.iterdir())


def test_pipeline_quick(tmp_path: Path) -> None:
    """Quick end-to-end main.py run in temp dirs creates both CSVs, table, and 5 PNGs."""
    res_dir = tmp_path / "results"
    fig_dir = tmp_path / "figures"
    proc = subprocess.run(
        [
            sys.executable,
            str(MAIN_PY),
            "--sizes",
            "10000",
            "20000",
            "--procs",
            "1",
            "2",
            "--runs",
            "2",
            "--output-dir",
            str(res_dir),
            "--figures-dir",
            str(fig_dir),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (res_dir / "raw_timings.csv").is_file()
    assert (res_dir / "metrics.csv").is_file()
    assert "=== PERFORMANCE METRICS ===" in proc.stdout
    assert "=== END METRICS ===" in proc.stdout
    for fname in EXPECTED_FILES:
        fpath = fig_dir / fname
        assert fpath.is_file()
        assert fpath.read_bytes().startswith(PNG_MAGIC)
