"""Integration and CSV contract tests for src/main.py and results/raw_timings.csv."""

from __future__ import annotations

import csv
import math
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_PY = REPO_ROOT / "src" / "main.py"
COMMITTED_RAW_CSV = REPO_ROOT / "results" / "raw_timings.csv"


def _validate_raw_csv(
    csv_path: Path,
    expected_sizes: tuple[int, ...],
    expected_procs: tuple[int, ...],
    expected_runs: int,
) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["workload", "n", "p", "run", "time_sec"]
        rows = list(reader)

    expected_keys: set[tuple[str, int, int, int]] = set()
    for n in expected_sizes:
        for run_idx in range(1, expected_runs + 1):
            expected_keys.add(("pi_serial", n, 1, run_idx))
            for p in expected_procs:
                expected_keys.add(("pi_parallel", n, p, run_idx))

    assert len(rows) == len(expected_keys)
    seen_keys: set[tuple[str, int, int, int]] = set()
    for row in rows:
        wl = row["workload"]
        assert wl in ("pi_serial", "pi_parallel")
        assert re.fullmatch(r"\d+", row["n"]), f"Non-integer n: {row['n']!r}"
        assert re.fullmatch(r"\d+", row["p"]), f"Non-integer p: {row['p']!r}"
        assert re.fullmatch(r"\d+", row["run"]), f"Non-integer run: {row['run']!r}"
        assert re.fullmatch(r"\d+\.\d{6,}", row["time_sec"]), (
            f"time_sec must have >= 6 decimals: {row['time_sec']!r}"
        )
        t = float(row["time_sec"])
        assert math.isfinite(t) and t > 0.0
        key = (wl, int(row["n"]), int(row["p"]), int(row["run"]))
        assert key not in seen_keys, f"Duplicate combination: {key}"
        seen_keys.add(key)

    assert seen_keys == expected_keys
    return rows


def test_cli_quick_run(tmp_path: Path) -> None:
    """Running main.py with small sizes into a temp dir succeeds with valid schema."""
    out_dir = tmp_path / "results"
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
            str(out_dir),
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
    raw_csv = out_dir / "raw_timings.csv"
    assert raw_csv.is_file()
    _validate_raw_csv(raw_csv, expected_sizes=(10_000, 20_000), expected_procs=(1, 2), expected_runs=2)
    assert "n=10000" in proc.stdout
    assert "n=20000" in proc.stdout


def test_cli_protects_results() -> None:
    """Non-default sizes/procs/runs with default output directory are refused."""
    proc = subprocess.run(
        [
            sys.executable,
            str(MAIN_PY),
            "--sizes",
            "10000",
            "--procs",
            "1",
            "--runs",
            "1",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode != 0
    assert "refusing to write" in proc.stderr.lower()


def test_committed_csv() -> None:
    """Committed results/raw_timings.csv has 75 valid rows covering all required combinations."""
    assert COMMITTED_RAW_CSV.is_file(), f"Missing {COMMITTED_RAW_CSV}"
    _validate_raw_csv(
        COMMITTED_RAW_CSV,
        expected_sizes=(1_000_000, 10_000_000, 100_000_000),
        expected_procs=(1, 2, 4, 8),
        expected_runs=5,
    )
