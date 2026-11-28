"""End-to-end Monte Carlo pi benchmark driver."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Sequence

# Ensure src/ imports succeed whether invoked from repo root or another directory.
SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import metrics  # noqa: E402
import plot  # noqa: E402
import workload  # noqa: E402

DEFAULT_SIZES = (1_000_000, 10_000_000, 100_000_000)
DEFAULT_PROCS = (1, 2, 4, 8)
DEFAULT_RUNS = 5
RAW_HEADER = ["workload", "n", "p", "run", "time_sec"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for the benchmark and downstream stages."""
    parser = argparse.ArgumentParser(
        description="Run serial and multiprocessing Monte Carlo pi benchmarks."
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_SIZES),
        help="Problem sizes n to benchmark (default: 1000000 10000000 100000000).",
    )
    parser.add_argument(
        "--procs",
        type=int,
        nargs="+",
        default=list(DEFAULT_PROCS),
        help="Worker counts p to benchmark (default: 1 2 4 8).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS,
        help="Repeated measurements per configuration (default: 5).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Directory for CSV outputs (default: <repo>/results).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=REPO_ROOT / "figures",
        help="Directory for generated figures (default: <repo>/figures).",
    )
    args = parser.parse_args(argv)

    if any(n < 1 for n in args.sizes):
        parser.error("all --sizes values must be >= 1")
    if any(p < 1 for p in args.procs):
        parser.error("all --procs values must be >= 1")
    if args.runs < 1:
        parser.error("--runs must be >= 1")

    is_non_default = (
        tuple(args.sizes) != DEFAULT_SIZES
        or tuple(args.procs) != DEFAULT_PROCS
        or args.runs != DEFAULT_RUNS
    )
    repo_results = (REPO_ROOT / "results").resolve()
    repo_figures = (REPO_ROOT / "figures").resolve()
    if is_non_default and (
        args.output_dir.resolve() == repo_results
        or args.figures_dir.resolve() == repo_figures
    ):
        parser.error(
            "refusing to write non-default benchmark settings into repository results/ or figures/; "
            "specify --output-dir and --figures-dir in a temporary directory"
        )
    return args


def write_raw_csv(rows: list[tuple[str, int, int, int, float]], out_path: Path) -> None:
    """Atomically write measured raw timings to CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.",
        suffix=".tmp",
        dir=str(out_path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(RAW_HEADER)
            for wl, n, p, run_idx, time_sec in rows:
                writer.writerow([wl, n, p, run_idx, f"{time_sec:.6f}"])
        os.replace(tmp_name, out_path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def run_benchmark(
    sizes: Sequence[int],
    procs: Sequence[int],
    runs: int,
    output_dir: Path,
) -> Path:
    """Execute warm-up, measured runs across (run, n, serial+procs), verify hits, and save CSV."""
    ctx, start_method = workload.get_mp_context()
    print(f"Starting benchmark (multiprocessing start_method={start_method})", file=sys.stderr, flush=True)

    # One unrecorded warm-up (serial and parallel, n = 10^6 for full runs).
    warmup_n = 1_000_000 if tuple(sizes) == DEFAULT_SIZES else min(sizes)
    warmup_p = 2 if 2 in procs else procs[0]
    warm_serial = workload.serial_hits(warmup_n)
    warm_parallel = workload.parallel_hits(warmup_n, warmup_p, context=ctx)
    if warm_parallel != warm_serial:
        raise RuntimeError(
            f"Warm-up verification failed: serial={warm_serial}, parallel(p={warmup_p})={warm_parallel}"
        )

    rows: list[tuple[str, int, int, int, float]] = []
    hits_by_n: dict[int, int] = {}
    config_times: dict[tuple[str, int, int], list[float]] = {}

    for run_idx in range(1, runs + 1):
        for n in sizes:
            t0 = time.perf_counter()
            s_hits = workload.serial_hits(n)
            t1 = time.perf_counter()
            s_elapsed = t1 - t0
            if not (math.isfinite(s_elapsed) and s_elapsed > 0.0):
                raise RuntimeError(f"Invalid serial elapsed time {s_elapsed} for n={n}, run={run_idx}")

            if n in hits_by_n and hits_by_n[n] != s_hits:
                raise RuntimeError(f"Non-deterministic serial hits for n={n}: {s_hits} != {hits_by_n[n]}")
            hits_by_n[n] = s_hits

            rows.append(("pi_serial", n, 1, run_idx, s_elapsed))
            config_times.setdefault(("pi_serial", n, 1), []).append(s_elapsed)
            print(
                f"[run {run_idx}/{runs}] pi_serial n={n} p=1 time={s_elapsed:.6f}s hits={s_hits}",
                file=sys.stderr,
                flush=True,
            )

            for p in procs:
                t0 = time.perf_counter()
                p_hits = workload.parallel_hits(n, p, context=ctx)
                t1 = time.perf_counter()
                p_elapsed = t1 - t0
                if not (math.isfinite(p_elapsed) and p_elapsed > 0.0):
                    raise RuntimeError(f"Invalid parallel elapsed time {p_elapsed} for n={n}, p={p}, run={run_idx}")
                if p_hits != s_hits:
                    raise RuntimeError(
                        f"Parallel/serial mismatch at n={n}, p={p}, run={run_idx}: {p_hits} != {s_hits}"
                    )

                rows.append(("pi_parallel", n, p, run_idx, p_elapsed))
                config_times.setdefault(("pi_parallel", n, p), []).append(p_elapsed)
                print(
                    f"[run {run_idx}/{runs}] pi_parallel n={n} p={p} time={p_elapsed:.6f}s hits={p_hits}",
                    file=sys.stderr,
                    flush=True,
                )

    for (wl, n, p), times in config_times.items():
        if len(times) >= 2:
            ratio = max(times) / min(times)
            if ratio > 1.5:
                print(
                    f"WARNING: spread max/min={ratio:.3f} > 1.5 for {wl} n={n} p={p} "
                    f"(min={min(times):.6f}s, max={max(times):.6f}s)",
                    file=sys.stderr,
                    flush=True,
                )

    raw_csv_path = output_dir / "raw_timings.csv"
    write_raw_csv(rows, raw_csv_path)

    for n in sizes:
        hits = hits_by_n[n]
        pi_est = workload.estimate_pi(hits, n)
        abs_err = abs(pi_est - math.pi)
        print(f"n={n}, hits={hits}, pi={pi_est:.6f}, abs_error={abs_err:.6f}")

    return raw_csv_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    raw_csv_path = run_benchmark(
        sizes=args.sizes,
        procs=args.procs,
        runs=args.runs,
        output_dir=args.output_dir,
    )
    metrics_csv_path = args.output_dir / "metrics.csv"
    metrics.run_metrics(
        input_path=raw_csv_path,
        output_path=metrics_csv_path,
        expected_runs=args.runs,
    )
    plot.run_plots(input_path=metrics_csv_path, outdir=args.figures_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
