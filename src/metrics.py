"""Performance metrics engine and empirical isoefficiency estimator for Q3 Part B."""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "results" / "raw_timings.csv"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "metrics.csv"

RAW_HEADER = ["workload", "n", "p", "run", "time_sec"]
METRICS_HEADER = [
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
]


@dataclass(frozen=True)
class TimingRow:
    """Single validated timing observation from raw_timings.csv."""

    workload: str
    n: int
    p: int
    run: int
    time_sec: float


@dataclass(frozen=True)
class MetricRecord:
    """Computed performance metrics for one (n, p) configuration."""

    workload: str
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
class IsoefficiencyEstimate:
    """Empirical problem-size estimate for E >= target at a given process count p."""

    p: int
    status: str
    n_star: float | None
    method: str


@dataclass(frozen=True)
class IsoefficiencyReport:
    """Complete bonus report across process counts and doubling growth factors."""

    target: float
    estimates: tuple[IsoefficiencyEstimate, ...]
    growth_factors: dict[tuple[int, int], float | None]
    note: str


def _check_positive_float(val: float, name: str) -> float:
    if isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a positive finite float, got {val!r}")
    return float(val)


def _check_positive_int(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {val!r}")
    return val


def speedup(t_s: float, t_p: float) -> float:
    """Compute speedup S = T_S / T_P."""
    ts = _check_positive_float(t_s, "t_s")
    tp = _check_positive_float(t_p, "t_p")
    return ts / tp


def efficiency(s: float, p: int) -> float:
    """Compute parallel efficiency E = S / p."""
    s_val = _check_positive_float(s, "s")
    p_val = _check_positive_int(p, "p")
    return s_val / p_val


def cost(p: int, t_p: float) -> float:
    """Compute parallel cost C = p * T_P."""
    p_val = _check_positive_int(p, "p")
    tp = _check_positive_float(t_p, "t_p")
    return p_val * tp


def total_overhead(p: int, t_p: float, t_s: float) -> float:
    """Compute total overhead T_o = p * T_P - T_S."""
    p_val = _check_positive_int(p, "p")
    tp = _check_positive_float(t_p, "t_p")
    ts = _check_positive_float(t_s, "t_s")
    return p_val * tp - ts


def serial_fraction(s: float, p: int) -> float | None:
    """Compute Amdahl/Karp-Flatt serial fraction f = (1/S - 1/p)/(1 - 1/p); None for p=1."""
    s_val = _check_positive_float(s, "s")
    p_val = _check_positive_int(p, "p")
    if p_val == 1:
        return None
    return (1.0 / s_val - 1.0 / p_val) / (1.0 - 1.0 / p_val)


def load_timings(path: Path, expected_runs: int = 5) -> list[TimingRow]:
    """Load and strictly validate raw_timings.csv."""
    _check_positive_int(expected_runs, "expected_runs")
    if not path.is_file():
        raise FileNotFoundError(f"Timing CSV not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != RAW_HEADER:
            raise ValueError(
                f"Invalid header in {path}: expected {RAW_HEADER}, got {reader.fieldnames}"
            )
        rows: list[TimingRow] = []
        seen_keys: set[tuple[str, int, int, int]] = set()
        for line_no, raw in enumerate(reader, start=2):
            if any(k is None or raw.get(k) is None for k in RAW_HEADER):
                raise ValueError(f"Malformed CSV row at line {line_no} in {path}")
            wl = raw["workload"].strip()
            if wl not in ("pi_serial", "pi_parallel"):
                raise ValueError(f"Invalid workload {wl!r} at line {line_no}")
            try:
                n = int(raw["n"])
                p = int(raw["p"])
                run_idx = int(raw["run"])
                time_sec = float(raw["time_sec"])
            except ValueError as exc:
                raise ValueError(f"Invalid numeric field at line {line_no}: {raw}") from exc

            _check_positive_int(n, "n")
            _check_positive_int(p, "p")
            _check_positive_int(run_idx, "run")
            _check_positive_float(time_sec, "time_sec")
            if wl == "pi_serial" and p != 1:
                raise ValueError(f"pi_serial must have p=1, got p={p} at line {line_no}")

            key = (wl, n, p, run_idx)
            if key in seen_keys:
                raise ValueError(f"Duplicate measurement {key} at line {line_no}")
            seen_keys.add(key)
            rows.append(TimingRow(workload=wl, n=n, p=p, run=run_idx, time_sec=time_sec))

    if not rows:
        raise ValueError(f"No timing rows found in {path}")

    runs_by_group: dict[tuple[str, int, int], set[int]] = {}
    for r in rows:
        runs_by_group.setdefault((r.workload, r.n, r.p), set()).add(r.run)

    for group, run_set in runs_by_group.items():
        if len(run_set) != expected_runs:
            raise ValueError(
                f"Group {group} has {len(run_set)} unique run(s), expected {expected_runs}"
            )

    serial_ns = {n for (wl, n, _) in runs_by_group if wl == "pi_serial"}
    parallel_ns = {n for (wl, n, _) in runs_by_group if wl == "pi_parallel"}
    parallel_ps = {p for (wl, _, p) in runs_by_group if wl == "pi_parallel"}
    if not parallel_ns or not parallel_ps:
        raise ValueError("Missing pi_parallel rows in timing CSV")
    if serial_ns != parallel_ns:
        raise ValueError(
            f"Serial/parallel size mismatch: serial={sorted(serial_ns)}, parallel={sorted(parallel_ns)}"
        )
    for n in sorted(parallel_ns):
        for p in sorted(parallel_ps):
            if ("pi_parallel", n, p) not in runs_by_group:
                raise ValueError(f"Missing pi_parallel combination (n={n}, p={p})")

    return rows


def median_times(rows: Sequence[TimingRow]) -> dict[tuple[str, int, int], float]:
    """Compute median time_sec per (workload, n, p)."""
    if not rows:
        raise ValueError("Cannot compute medians from empty timing rows")
    grouped: dict[tuple[str, int, int], list[float]] = {}
    for row in rows:
        _check_positive_int(row.n, "n")
        _check_positive_int(row.p, "p")
        _check_positive_float(row.time_sec, "time_sec")
        grouped.setdefault((row.workload, row.n, row.p), []).append(row.time_sec)
    return {key: float(statistics.median(vals)) for key, vals in grouped.items()}


def compute_metrics(medians: Mapping[tuple[str, int, int], float]) -> list[MetricRecord]:
    """Compute all five performance metrics per parallel (n, p) pair."""
    parallel_keys = [(n, p) for (wl, n, p) in medians if wl == "pi_parallel"]
    if not parallel_keys:
        raise ValueError("No pi_parallel entries found in medians")

    sizes = sorted({n for n, _ in parallel_keys})
    procs = sorted({p for _, p in parallel_keys})

    records: list[MetricRecord] = []
    for n in sizes:
        serial_key = ("pi_serial", n, 1)
        if serial_key not in medians:
            raise ValueError(f"Missing pi_serial baseline for n={n}")
        t_s = _check_positive_float(medians[serial_key], f"T_S(n={n})")
        for p in procs:
            par_key = ("pi_parallel", n, p)
            if par_key not in medians:
                raise ValueError(f"Missing pi_parallel median for n={n}, p={p}")
            t_p = _check_positive_float(medians[par_key], f"T_P(n={n}, p={p})")
            s_val = speedup(t_s, t_p)
            e_val = efficiency(s_val, p)
            c_val = cost(p, t_p)
            to_val = total_overhead(p, t_p, t_s)
            f_val = serial_fraction(s_val, p)
            records.append(
                MetricRecord(
                    workload="pi_parallel",
                    n=n,
                    p=p,
                    t_s=t_s,
                    t_p=t_p,
                    speedup=s_val,
                    efficiency=e_val,
                    cost=c_val,
                    total_overhead=to_val,
                    serial_fraction=f_val,
                )
            )
    return records


def write_metrics(records: Sequence[MetricRecord], path: Path) -> None:
    """Atomically write computed MetricRecord rows to CSV at full float precision."""
    if not records:
        raise ValueError("Cannot write empty metrics list")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(METRICS_HEADER)
            for rec in sorted(records, key=lambda r: (r.n, r.p)):
                writer.writerow(
                    [
                        rec.workload,
                        rec.n,
                        rec.p,
                        repr(rec.t_s),
                        repr(rec.t_p),
                        repr(rec.speedup),
                        repr(rec.efficiency),
                        repr(rec.cost),
                        repr(rec.total_overhead),
                        "" if rec.serial_fraction is None else repr(rec.serial_fraction),
                    ]
                )
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _fit_origin_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    denom = sum(x * x for x in xs)
    if denom <= 0.0:
        raise ValueError("Cannot fit slope through origin with zero x norm")
    return sum(x * y for x, y in zip(xs, ys)) / denom


def _fit_linear_ols(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float]:
    n_pts = len(xs)
    mean_x = sum(xs) / n_pts
    mean_y = sum(ys) / n_pts
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx <= 0.0:
        return mean_y, 0.0
    beta = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sxx
    alpha = mean_y - beta * mean_x
    return alpha, beta


def estimate_from_fitted_model(
    t_slope: float,
    alpha: float,
    beta: float,
    max_measured_n: float,
    target: float = 0.6,
) -> tuple[str, float | None, str]:
    """Evaluate n* from T_S(n) = t*n and T_o(n) = alpha + beta*n for E >= target."""
    k_factor = target / (1.0 - target)
    if t_slope <= k_factor * beta:
        return "not attainable under fitted model", None, "model"
    n_star = (k_factor * alpha) / (t_slope - k_factor * beta)
    if n_star <= max_measured_n:
        return f"model inconclusive (> {_fmt_compact_n(max_measured_n)} from measurements)", None, "model"
    return f"~{round(n_star):,} (extrapolated)", n_star, "extrapolated"


def _fmt_compact_n(val: float) -> str:
    if val >= 1 and abs(val - round(val)) < 1e-6:
        iv = int(round(val))
        exp = int(round(math.log10(iv))) if iv > 0 else 0
        if iv > 0 and 10**exp == iv:
            return f"1e{exp}"
        return f"{iv:,}"
    return f"{val:.3g}"


def estimate_required_n(
    records: Sequence[MetricRecord],
    target: float = 0.6,
) -> IsoefficiencyReport:
    """Estimate required problem size n* for E >= target across process counts."""
    if not (0.0 < target < 1.0):
        raise ValueError(f"target efficiency must be in (0, 1), got {target!r}")
    if not records:
        raise ValueError("Cannot estimate required n from empty records")

    sizes = sorted({r.n for r in records})
    procs = sorted({r.p for r in records})
    note = (
        f"Empirical estimate from {len(sizes)} measured problem sizes on one machine."
    )

    if len(sizes) < 2:
        estimates = tuple(
            IsoefficiencyEstimate(p=p, status="n/a (< 2 problem sizes)", n_star=None, method="n/a")
            for p in procs
        )
        growth = {(p1, p2): None for p1, p2 in ((1, 2), (2, 4), (4, 8))}
        return IsoefficiencyReport(target=target, estimates=estimates, growth_factors=growth, note=note)

    # Fit T_S(n) = t * n through origin across unique (n, T_S) pairs.
    ts_by_n: dict[int, float] = {}
    for rec in records:
        ts_by_n[rec.n] = rec.t_s
    xs_ts = [float(n) for n in sizes]
    ys_ts = [ts_by_n[n] for n in sizes]
    t_slope = _fit_origin_slope(xs_ts, ys_ts)

    min_n = float(sizes[0])
    max_n = float(sizes[-1])
    by_p: dict[int, list[MetricRecord]] = {p: [] for p in procs}
    for rec in sorted(records, key=lambda r: (r.p, r.n)):
        by_p[rec.p].append(rec)

    estimates: list[IsoefficiencyEstimate] = []
    n_star_by_p: dict[int, float | None] = {}
    for p in procs:
        recs_p = by_p[p]
        effs = [r.efficiency for r in recs_p]
        if all(e >= target for e in effs):
            status = f"<= {_fmt_compact_n(min_n)} (met at smallest measured size)"
            estimates.append(IsoefficiencyEstimate(p=p, status=status, n_star=None, method="met"))
            n_star_by_p[p] = None
            continue

        # Check adjacent crossing where E crosses >= target and stays >= target above.
        interp_n: float | None = None
        for idx in range(len(recs_p) - 1):
            e_lo = recs_p[idx].efficiency
            e_hi = recs_p[idx + 1].efficiency
            if e_lo < target <= e_hi and all(r.efficiency >= target for r in recs_p[idx + 1 :]):
                n_lo = recs_p[idx].n
                n_hi = recs_p[idx + 1].n
                frac = (target - e_lo) / (e_hi - e_lo)
                log_n = math.log10(n_lo) + frac * (math.log10(n_hi) - math.log10(n_lo))
                interp_n = 10.0**log_n
                break

        if interp_n is not None:
            status = f"~{round(interp_n):,} (interpolated)"
            estimates.append(
                IsoefficiencyEstimate(p=p, status=status, n_star=interp_n, method="interpolated")
            )
            n_star_by_p[p] = interp_n
            continue

        xs = [float(r.n) for r in recs_p]
        ys_to = [r.total_overhead for r in recs_p]
        alpha, beta = _fit_linear_ols(xs, ys_to)
        if alpha < 0.0:
            alpha = 0.0
            beta = _fit_origin_slope(xs, ys_to)
        status, n_star, method = estimate_from_fitted_model(
            t_slope=t_slope,
            alpha=alpha,
            beta=beta,
            max_measured_n=max_n,
            target=target,
        )
        estimates.append(IsoefficiencyEstimate(p=p, status=status, n_star=n_star, method=method))
        n_star_by_p[p] = n_star

    growth_factors: dict[tuple[int, int], float | None] = {}
    for p1, p2 in ((1, 2), (2, 4), (4, 8)):
        n1 = n_star_by_p.get(p1)
        n2 = n_star_by_p.get(p2)
        if n1 is not None and n2 is not None and n1 > 0.0:
            growth_factors[(p1, p2)] = n2 / n1
        else:
            growth_factors[(p1, p2)] = None

    return IsoefficiencyReport(
        target=target,
        estimates=tuple(estimates),
        growth_factors=growth_factors,
        note=note,
    )


def format_table(records: Sequence[MetricRecord]) -> str:
    """Format metrics table, footnotes, and bonus estimate strictly in ASCII <= 110 chars."""
    if not records:
        raise ValueError("Cannot format empty metrics table")
    ordered = sorted(records, key=lambda r: (r.n, r.p))

    headers = [
        "n",
        "p",
        "T_S (s)",
        "T_P (s)",
        "Speedup",
        "Efficiency",
        "Cost (s)",
        "Overhead (s)",
        "Serial frac f",
    ]
    rows_str: list[list[str]] = []
    for rec in ordered:
        f_txt = "N/A" if rec.serial_fraction is None else f"{rec.serial_fraction:.4f}"
        rows_str.append(
            [
                str(rec.n),
                str(rec.p),
                f"{rec.t_s:.6f}",
                f"{rec.t_p:.6f}",
                f"{rec.speedup:.4f}",
                f"{rec.efficiency:.4f}",
                f"{rec.cost:.6f}",
                f"{rec.total_overhead:.6f}",
                f_txt,
            ]
        )

    widths = [max(len(headers[c]), *(len(r[c]) for r in rows_str)) for c in range(len(headers))]

    def _fmt_row(cols: list[str], left_first: bool = False) -> str:
        parts = []
        for idx, col in enumerate(cols):
            if left_first and idx == 0:
                parts.append(col.ljust(widths[idx]))
            else:
                parts.append(col.rjust(widths[idx]))
        return " | ".join(parts)

    lines: list[str] = [
        "=== PERFORMANCE METRICS ===",
        _fmt_row(headers, left_first=False),
        "-+-".join("-" * w for w in widths),
    ]

    prev_n: int | None = None
    for rec, cols in zip(ordered, rows_str):
        if prev_n is not None and rec.n != prev_n:
            lines.append("")
        lines.append(_fmt_row(cols))
        prev_n = rec.n

    lines.append("")
    lines.append("Notes:")
    lines.append("- Amdahl serial fraction f is undefined at p = 1 (shown as N/A).")

    anomalies: list[str] = []
    for rec in ordered:
        flags: list[str] = []
        if rec.speedup < 1.0:
            flags.append("S < 1")
        if rec.efficiency > 1.0:
            flags.append("E > 1")
        if rec.total_overhead < 0.0:
            flags.append("T_o < 0")
        if rec.serial_fraction is not None:
            if rec.serial_fraction < 0.0:
                flags.append("f < 0")
            elif rec.serial_fraction > 1.0:
                flags.append("f > 1")
        if flags:
            anomalies.append(f"(n={rec.n}, p={rec.p}: {', '.join(flags)})")

    if anomalies:
        anomaly_text = (
            "- Unclamped rows with overhead/noise anomalies: "
            + "; ".join(anomalies)
            + ". These arise when pool startup/IPC dominates small n, or from cache/OS jitter."
        )
        lines.extend(textwrap.wrap(anomaly_text, width=108, subsequent_indent="  "))

    report = estimate_required_n(ordered, target=0.6)
    lines.append("")
    lines.append(f"Bonus -- Isoefficiency estimate for E >= {report.target:.2f}:")
    for est in report.estimates:
        lines.append(f"  p={est.p}: n* = {est.status}")
    gf_parts = []
    for (p1, p2), gf in report.growth_factors.items():
        gf_str = "n/a" if gf is None else f"{gf:.2f}x"
        gf_parts.append(f"{p1}->{p2}: {gf_str}")
    lines.append("  Doubling growth n(2p)/n(p): " + ", ".join(gf_parts))
    lines.extend(textwrap.wrap(f"  {report.note}", width=108, subsequent_indent="  "))
    lines.append("=== END METRICS ===")

    return "\n".join(lines)


def run_metrics(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    expected_runs: int = 5,
) -> tuple[list[MetricRecord], str]:
    """Load raw timings, compute metrics, write metrics.csv, and print formatted table."""
    rows = load_timings(input_path, expected_runs=expected_runs)
    medians = median_times(rows)
    records = compute_metrics(medians)
    write_metrics(records, output_path)
    table = format_table(records)
    print(table)
    return records, table


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Compute parallel performance metrics and isoefficiency estimate."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input raw_timings.csv path (default: results/raw_timings.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output metrics.csv path (default: results/metrics.csv).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Expected run count per configuration (default: 5).",
    )
    args = parser.parse_args(argv)
    try:
        run_metrics(input_path=args.input, output_path=args.output, expected_runs=args.runs)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
