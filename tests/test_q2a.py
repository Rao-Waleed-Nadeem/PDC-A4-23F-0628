"""Tests for Program 2A: Parallel Array Sum with Scatter & Reduce."""

from __future__ import annotations

import math
import re
from pathlib import Path

import mpi_helpers

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_FILE = REPO_ROOT / "src" / "mpi" / "q2a_array_sum.c"
N = 1_000_000

FORBIDDEN_P2P = (
    "MPI_Send",
    "MPI_Recv",
    "MPI_Ssend",
    "MPI_Bsend",
    "MPI_Rsend",
    "MPI_Isend",
    "MPI_Irecv",
    "MPI_Sendrecv",
    "MPI_Sendrecv_replace",
)


def _strip_comments_and_strings(source: str) -> str:
    """Remove C comments and string/char literals while preserving line structure."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "*":
            i += 2
            while i < n - 1 and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
        elif ch == '"' or ch == "'":
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                if source[i] == "\\":
                    i += 2
                    continue
                if source[i] == quote:
                    i += 1
                    break
                if source[i] == "\n":
                    out.append("\n")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _line_has_comment(line: str) -> bool:
    return bool(re.search(r"//\s*\S|/\*.*\S.*\*/", line))


def _check_all_mpi_calls_commented(source: str) -> list[str]:
    raw_lines = source.splitlines()
    stripped_lines = _strip_comments_and_strings(source).splitlines()
    missing: list[str] = []
    for idx, stripped in enumerate(stripped_lines):
        for match in re.finditer(r"\b(MPI_[A-Za-z0-9_]+)\s*\(", stripped):
            name = match.group(1)
            if name == "MPI_CHECK":
                continue
            has_same = _line_has_comment(raw_lines[idx])
            has_above = idx > 0 and _line_has_comment(raw_lines[idx - 1])
            if not (has_same or has_above):
                missing.append(f"line {idx + 1}: {name}")
    return missing


def _parse_output(stdout: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        assert ":" in line, f"Unexpected line format: {line!r}"
        key, val = line.split(":", 1)
        fields[key.strip()] = val.strip()
    return fields


def _assert_pass_run(stdout: str, p: int) -> dict[str, str]:
    fields = _parse_output(stdout)
    assert fields["Processes"] == str(p)
    assert fields["Elements per process"] == str(N // p)
    assert fields["Global sum"] == "500000500000"
    assert fields["Expected sum"] == "500000500000"
    assert fields["Verification"] == "PASS"
    m = re.fullmatch(r"([0-9]+\.[0-9]{6}) seconds", fields["Elapsed time"])
    assert m is not None, f"Bad elapsed time format: {fields['Elapsed time']!r}"
    elapsed = float(m.group(1))
    assert math.isfinite(elapsed) and elapsed >= 0.0
    return fields


def test_compile() -> None:
    """q2a_array_sum builds cleanly with zero compiler warnings."""
    exe = mpi_helpers.build("q2a_array_sum")
    assert exe.is_file()


def test_required_p() -> None:
    """Required process counts p = 1, 2, 4 pass with exact outputs and finite timing."""
    exe = mpi_helpers.build("q2a_array_sum")
    for p in (1, 2, 4):
        res = mpi_helpers.run_mpi(p, exe, timeout=30.0)
        assert res.returncode == 0, f"p={p} failed: {res.stderr}"
        _assert_pass_run(res.stdout, p)


def test_extra_p() -> None:
    """Additional divisible counts p = 5, 8 also pass."""
    exe = mpi_helpers.build("q2a_array_sum")
    for p in (5, 8):
        res = mpi_helpers.run_mpi(p, exe, timeout=30.0)
        assert res.returncode == 0, f"p={p} failed: {res.stderr}"
        _assert_pass_run(res.stdout, p)


def test_indivisible_p() -> None:
    """Indivisible counts p = 3, 6 fail cleanly without hanging."""
    exe = mpi_helpers.build("q2a_array_sum")
    for p in (3, 6):
        res = mpi_helpers.run_mpi(p, exe, timeout=30.0)
        assert res.returncode != 0
        assert "divisible" in res.stderr.lower()
        assert res.stdout.strip() == ""


def test_oracle() -> None:
    """Independent Python oracle matches the printed global sum."""
    oracle = sum(range(1, N + 1))
    exe = mpi_helpers.build("q2a_array_sum")
    res = mpi_helpers.run_mpi(4, exe, timeout=30.0)
    assert res.returncode == 0, res.stderr
    fields = _assert_pass_run(res.stdout, 4)
    assert int(fields["Global sum"]) == oracle


def test_fail_path() -> None:
    """Corrupting the reduce result via PDC_CORRUPT_REDUCE=1 triggers FAIL and non-zero exit."""
    shim_exe = mpi_helpers.build_shim_variant("q2a_array_sum")
    res = mpi_helpers.run_mpi(4, shim_exe, env={"PDC_CORRUPT_REDUCE": "1"}, timeout=30.0)
    assert res.returncode != 0
    fields = _parse_output(res.stdout)
    assert fields["Verification"] == "FAIL"
    assert fields["Global sum"] == "500000500001"
    assert fields["Expected sum"] == "500000500000"


def test_trace() -> None:
    """PMPI trace confirms one SCATTER (250000, root 0) and one REDUCE per rank, no P2P."""
    shim_exe = mpi_helpers.build_shim_variant("q2a_array_sum")
    res = mpi_helpers.run_mpi(4, shim_exe, env={"PDC_TRACE": "1"}, timeout=30.0)
    assert res.returncode == 0, res.stderr
    records = mpi_helpers.parse_pmpi_trace(res.stderr)
    assert not [r for r in records if r["op"] in ("SEND", "RECV", "ISEND", "IRECV")]

    scatters = [r for r in records if r["op"] == "SCATTER"]
    reduces = [r for r in records if r["op"] == "REDUCE"]
    assert len(scatters) == 4
    assert len(reduces) == 4
    assert {int(r["rank"]) for r in scatters} == {0, 1, 2, 3}
    assert {int(r["rank"]) for r in reduces} == {0, 1, 2, 3}
    for rec in scatters:
        assert int(rec["count"]) == 250_000
        assert int(rec["root"]) == 0
    for rec in reduces:
        assert int(rec["count"]) == 1
        assert int(rec["root"]) == 0


def test_source_rules() -> None:
    """Static checks verify collectives, Wtime, no P2P calls, and comments."""
    source = SRC_FILE.read_text(encoding="utf-8")
    stripped = _strip_comments_and_strings(source)

    for required in (
        "MPI_Init",
        "MPI_Comm_set_errhandler",
        "MPI_Barrier",
        "MPI_Wtime",
        "MPI_Scatter",
        "MPI_Reduce",
        "MPI_SUM",
        "MPI_LONG_LONG",
        "MPI_Finalize",
    ):
        assert re.search(rf"\b{required}\b", stripped), f"Missing {required}"

    for forbidden in FORBIDDEN_P2P:
        assert not re.search(rf"\b{forbidden}\b", stripped), f"Forbidden P2P API: {forbidden}"

    assert "root" in source.lower() and "time" in source.lower()
    uncommented = _check_all_mpi_calls_commented(source)
    assert not uncommented, f"Uncommented MPI calls: {uncommented}"
