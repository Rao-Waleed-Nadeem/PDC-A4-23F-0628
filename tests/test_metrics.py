"""Unit and integration tests for src/metrics.py and results/metrics.csv."""

from __future__ import annotations

import csv
import math
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

import metrics

REPO_ROOT = Path(__file__).resolve().parent.parent
COMMITTED_RAW_CSV = REPO_ROOT / "results" / "raw_timings.csv"
COMMITTED_METRICS_CSV = REPO_ROOT / "results" / "metrics.csv"
METRICS_PY = REPO_ROOT / "src" / "metrics.py"


def test_formulas_known() -> None:
    """Known values T_S=10, T_P=3, p=4 match hand-computed formulas."""
    s = metrics.speedup(10.0, 3.0)
    e = metrics.efficiency(s, 4)
    c = metrics.cost(4, 3.0)
    to = metrics.total_overhead(4, 3.0, 10.0)
    f = metrics.serial_fraction(s, 4)

    assert s == pytest.approx(10.0 / 3.0, rel=1e-12)
    assert e == pytest.approx(10.0 / 12.0, rel=1e-12)
    assert c == pytest.approx(12.0, rel=1e-12)
    assert to == pytest.approx(2.0, rel=1e-12)
    assert f == pytest.approx((0.3 - 0.25) / 0.75, rel=1e-12)


def test_ideal() -> None:
    """Ideal linear speedup S = p yields E = 1, T_o = 0, f = 0."""
    for p in (2, 4, 8):
        t_s = 8.0
        t_p = t_s / p
        s = metrics.speedup(t_s, t_p)
        e = metrics.efficiency(s, p)
        to = metrics.total_overhead(p, t_p, t_s)
        f = metrics.serial_fraction(s, p)
        assert s == pytest.approx(float(p), rel=1e-12)
        assert e == pytest.approx(1.0, rel=1e-12)
        assert to == pytest.approx(0.0, abs=1e-12)
        assert f == pytest.approx(0.0, abs=1e-12)


def test_p1(tmp_path: Path) -> None:
    """At p = 1, serial_fraction is None, CSV field is empty, and table prints N/A."""
    assert metrics.serial_fraction(1.0, 1) is None
    medians = {
        ("pi_serial", 1000, 1): 2.0,
        ("pi_parallel", 1000, 1): 2.5,
    }
    records = metrics.compute_metrics(medians)
    assert len(records) == 1
    assert records[0].serial_fraction is None

    out_csv = tmp_path / "metrics.csv"
    metrics.write_metrics(records, out_csv)
    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["serial_fraction"] == ""

    table = metrics.format_table(records)
    assert "N/A" in table
    assert "undefined at p = 1" in table


def test_unclamped() -> None:
    """S < 1 -> f > 1 and S > p -> f < 0 are preserved without clamping."""
    # S < 1: t_s = 1.0, t_p = 2.0, p = 2 -> S = 0.5 -> f = (2 - 0.5) / 0.5 = 3.0 > 1
    s_slow = metrics.speedup(1.0, 2.0)
    assert s_slow < 1.0
    f_slow = metrics.serial_fraction(s_slow, 2)
    assert f_slow is not None and f_slow > 1.0

    # S > p: t_s = 10.0, t_p = 2.0, p = 4 -> S = 5.0 -> f = (0.2 - 0.25) / 0.75 < 0
    s_super = metrics.speedup(10.0, 2.0)
    assert s_super > 4.0
    assert metrics.efficiency(s_super, 4) > 1.0
    assert metrics.total_overhead(4, 2.0, 10.0) < 0.0
    f_super = metrics.serial_fraction(s_super, 4)
    assert f_super is not None and f_super < 0.0


def test_median() -> None:
    """median_times selects median rather than mean when a large outlier is present."""
    rows = [
        metrics.TimingRow("pi_serial", 1000, 1, 1, 1.0),
        metrics.TimingRow("pi_serial", 1000, 1, 2, 1.1),
        metrics.TimingRow("pi_serial", 1000, 1, 3, 1.2),
        metrics.TimingRow("pi_serial", 1000, 1, 4, 1.3),
        metrics.TimingRow("pi_serial", 1000, 1, 5, 100.0),
    ]
    meds = metrics.median_times(rows)
    assert meds[("pi_serial", 1000, 1)] == pytest.approx(1.2, rel=1e-12)


def test_validation(tmp_path: Path) -> None:
    """Invalid inputs raise clear errors and write no output file."""
    bad_cases = [
        # Wrong header
        "wl,n,p,run,time_sec\npi_serial,100,1,1,1.0\n",
        # Non-positive time
        "workload,n,p,run,time_sec\npi_serial,100,1,1,0.0\npi_parallel,100,1,1,1.0\n",
        # Missing baseline pi_serial
        "workload,n,p,run,time_sec\npi_parallel,100,1,1,1.0\n",
        # Wrong run count (expected 2)
        "workload,n,p,run,time_sec\npi_serial,100,1,1,1.0\npi_parallel,100,1,1,1.0\n",
        # Missing combination (n=200 missing p=2)
        (
            "workload,n,p,run,time_sec\n"
            "pi_serial,100,1,1,1.0\npi_serial,100,1,2,1.0\n"
            "pi_parallel,100,1,1,1.0\npi_parallel,100,1,2,1.0\n"
            "pi_parallel,100,2,1,0.6\npi_parallel,100,2,2,0.6\n"
            "pi_serial,200,1,1,2.0\npi_serial,200,1,2,2.0\n"
            "pi_parallel,200,1,1,2.0\npi_parallel,200,1,2,2.0\n"
        ),
    ]
    for idx, content in enumerate(bad_cases):
        in_csv = tmp_path / f"bad_{idx}.csv"
        out_csv = tmp_path / f"out_{idx}.csv"
        in_csv.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            metrics.run_metrics(input_path=in_csv, output_path=out_csv, expected_runs=2)
        assert not out_csv.exists()

    with pytest.raises(ValueError):
        metrics.efficiency(1.0, 0)
    with pytest.raises(ValueError):
        metrics.speedup(-1.0, 1.0)


def test_model_estimate() -> None:
    """Isoefficiency model computes exact n* and detects unattainable regimes."""
    status, n_star, method = metrics.estimate_from_fitted_model(
        t_slope=1e-8, alpha=0.1, beta=1e-9, max_measured_n=1e7, target=0.6
    )
    assert method == "extrapolated"
    assert n_star == pytest.approx(17_647_058.82352941, rel=1e-9)
    assert "extrapolated" in status

    status_unatt, n_unatt, _ = metrics.estimate_from_fitted_model(
        t_slope=1e-8, alpha=0.1, beta=1e-8, max_measured_n=1e7, target=0.6
    )
    assert n_unatt is None
    assert status_unatt == "not attainable under fitted model"

    # Also test end-to-end through estimate_required_n with synthetic records obeying T_S=t*n, T_o=alpha+beta*n
    t_slope = 1e-8
    alpha = 0.1
    beta = 1e-9
    synth_records: list[metrics.MetricRecord] = []
    for n in (1_000_000, 10_000_000, 15_000_000):
        t_s = t_slope * n
        t_o = alpha + beta * n
        t_p = (t_s + t_o) / 4.0
        s = t_s / t_p
        e = s / 4.0
        synth_records.append(
            metrics.MetricRecord(
                workload="pi_parallel",
                n=n,
                p=4,
                t_s=t_s,
                t_p=t_p,
                speedup=s,
                efficiency=e,
                cost=4 * t_p,
                total_overhead=t_o,
                serial_fraction=metrics.serial_fraction(s, 4),
            )
        )
    report = metrics.estimate_required_n(synth_records, target=0.6)
    assert report.estimates[0].method == "extrapolated"
    assert report.estimates[0].n_star == pytest.approx(17_647_058.82352941, rel=1e-6)


def test_interpolation() -> None:
    """Linear interpolation in log10(n) gives ~3162278 for E=0.4@1e6, 0.8@1e7, 0.9@1e8."""
    eff_map = {1_000_000: 0.4, 10_000_000: 0.8, 100_000_000: 0.9}
    records: list[metrics.MetricRecord] = []
    p = 2
    for n, eff in eff_map.items():
        t_s = 1.0 * (n / 1_000_000)
        s = eff * p
        t_p = t_s / s
        records.append(
            metrics.MetricRecord(
                workload="pi_parallel",
                n=n,
                p=p,
                t_s=t_s,
                t_p=t_p,
                speedup=s,
                efficiency=eff,
                cost=p * t_p,
                total_overhead=p * t_p - t_s,
                serial_fraction=metrics.serial_fraction(s, p),
            )
        )
    report = metrics.estimate_required_n(records, target=0.6)
    est = report.estimates[0]
    assert est.method == "interpolated"
    assert est.n_star == pytest.approx(10**6.5, rel=1e-9)
    assert round(est.n_star) == 3_162_278
    assert "interpolated" in est.status


def test_table_format() -> None:
    """Table has markers, all columns, N/A at p=1, ASCII only, lines <= 110, deterministic."""
    records = metrics.compute_metrics(
        metrics.median_times(metrics.load_timings(COMMITTED_RAW_CSV, expected_runs=5))
    )
    t1 = metrics.format_table(records)
    t2 = metrics.format_table(list(reversed(records)))
    assert t1 == t2

    lines = t1.splitlines()
    assert lines[0] == "=== PERFORMANCE METRICS ==="
    assert lines[-1] == "=== END METRICS ==="
    for col in (
        "n",
        "p",
        "T_S (s)",
        "T_P (s)",
        "Speedup",
        "Efficiency",
        "Cost (s)",
        "Overhead (s)",
        "Serial frac f",
    ):
        assert col in lines[1]

    for line in lines:
        assert line.isascii(), f"Non-ASCII line: {line!r}"
        assert len(line) <= 110, f"Line exceeds 110 chars ({len(line)}): {line!r}"

    p1_rows = [ln for ln in lines if " |  1 | " in ln or " | 1 | " in ln]
    assert len(p1_rows) == 3
    for ln in p1_rows:
        assert ln.strip().endswith("N/A")
    assert "Bonus" in t1


def test_integration(tmp_path: Path) -> None:
    """Synthetic 75-row CSV computes 12 exact rows via CLI without touching repo files."""
    in_csv = tmp_path / "raw_timings.csv"
    out_csv = tmp_path / "metrics.csv"

    sizes = (1_000_000, 10_000_000, 100_000_000)
    procs = (1, 2, 4, 8)
    oracle: dict[tuple[int, int], tuple[float, float]] = {}

    with in_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["workload", "n", "p", "run", "time_sec"])
        for n in sizes:
            base_s = (n / 1_000_000) * 0.1
            oracle[(n, 1)] = (base_s, base_s * 1.1)
            mults = (0.8, 0.95, 1.0, 1.2, 4.0)
            for run_idx, mult in enumerate(mults, start=1):
                writer.writerow(["pi_serial", n, 1, run_idx, f"{base_s * mult:.6f}"])
                for p in procs:
                    t_p = (base_s / min(p, 4) + 0.01 * p) * mult
                    oracle[(n, p)] = (base_s, (base_s / min(p, 4) + 0.01 * p))
                    writer.writerow(["pi_parallel", n, p, run_idx, f"{t_p:.6f}"])

    proc = subprocess.run(
        [sys.executable, str(METRICS_PY), "--input", str(in_csv), "--output", str(out_csv)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "=== PERFORMANCE METRICS ===" in proc.stdout
    assert "=== END METRICS ===" in proc.stdout

    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12
    for row in rows:
        n = int(row["n"])
        p = int(row["p"])
        t_s, t_p = oracle[(n, p)]
        s = t_s / t_p
        e = s / p
        c = p * t_p
        to = p * t_p - t_s
        assert float(row["T_S"]) == pytest.approx(t_s, rel=1e-9)
        assert float(row["T_P"]) == pytest.approx(t_p, rel=1e-9)
        assert float(row["speedup"]) == pytest.approx(s, rel=1e-9)
        assert float(row["efficiency"]) == pytest.approx(e, rel=1e-9)
        assert float(row["cost"]) == pytest.approx(c, rel=1e-9)
        assert float(row["total_overhead"]) == pytest.approx(to, rel=1e-9)
        if p == 1:
            assert row["serial_fraction"] == ""
        else:
            f = (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)
            assert float(row["serial_fraction"]) == pytest.approx(f, rel=1e-9)


def test_committed_metrics() -> None:
    """Committed results/metrics.csv matches independent recomputation from raw_timings.csv."""
    assert COMMITTED_RAW_CSV.is_file()
    assert COMMITTED_METRICS_CSV.is_file()

    grouped: dict[tuple[str, int, int], list[float]] = {}
    with COMMITTED_RAW_CSV.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            grouped.setdefault((row["workload"], int(row["n"]), int(row["p"])), []).append(
                float(row["time_sec"])
            )

    with COMMITTED_METRICS_CSV.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == metrics.METRICS_HEADER
        m_rows = list(reader)

    assert len(m_rows) == 12
    seen: list[tuple[int, int]] = []
    for row in m_rows:
        assert row["workload"] == "pi_parallel"
        n = int(row["n"])
        p = int(row["p"])
        seen.append((n, p))
        t_s = statistics.median(grouped[("pi_serial", n, 1)])
        t_p = statistics.median(grouped[("pi_parallel", n, p)])
        s = t_s / t_p
        e = s / p
        c = p * t_p
        to = p * t_p - t_s

        assert float(row["T_S"]) == pytest.approx(t_s, rel=1e-9)
        assert float(row["T_P"]) == pytest.approx(t_p, rel=1e-9)
        assert float(row["speedup"]) == pytest.approx(s, rel=1e-9)
        assert float(row["efficiency"]) == pytest.approx(e, rel=1e-9)
        assert float(row["cost"]) == pytest.approx(c, rel=1e-9)
        assert float(row["total_overhead"]) == pytest.approx(to, rel=1e-9)
        if p == 1:
            assert row["serial_fraction"] == ""
        else:
            f = (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)
            assert float(row["serial_fraction"]) == pytest.approx(f, rel=1e-9)

    assert seen == sorted(seen)
