"""Tests for Program 2C: Matrix-Vector Multiplication with Scatter & Gather."""

from __future__ import annotations

import re
from pathlib import Path

import mpi_helpers

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_FILE = REPO_ROOT / "src" / "mpi" / "q2c_matvec.c"
M = 8
EXPECTED_Y = [168, 204, 240, 276, 312, 348, 384, 420]

FORBIDDEN_P2P = (
    "MPI_Send",
    "MPI_Recv",
    "MPI_Ssend",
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


def _parse_output(stdout: str, p: int) -> tuple[list[int], list[int]]:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    assert len(lines) == 4, f"Expected 4 lines, got {len(lines)}: {lines}"
    assert lines[0] == f"Processes: {p}, rows per process: {M // p}"
    m_y = re.fullmatch(r"y = \[([^\]]+)\]", lines[1])
    m_sy = re.fullmatch(r"serial y = \[([^\]]+)\]", lines[2])
    assert m_y is not None, f"Bad y line: {lines[1]!r}"
    assert m_sy is not None, f"Bad serial y line: {lines[2]!r}"
    assert lines[3] == "Verification: PASS"
    y_vals = [int(v.strip()) for v in m_y.group(1).split(",")]
    sy_vals = [int(v.strip()) for v in m_sy.group(1).split(",")]
    return y_vals, sy_vals


def test_compile() -> None:
    """q2c_matvec builds cleanly with zero warnings."""
    exe = mpi_helpers.build("q2c_matvec")
    assert exe.is_file()


def test_required_p() -> None:
    """Required process counts p = 2, 4 produce exact y, serial y, and PASS."""
    exe = mpi_helpers.build("q2c_matvec")
    for p in (2, 4):
        res = mpi_helpers.run_mpi(p, exe, timeout=30.0)
        assert res.returncode == 0, f"p={p} failed: {res.stderr}"
        y_vals, sy_vals = _parse_output(res.stdout, p)
        assert y_vals == EXPECTED_Y
        assert sy_vals == EXPECTED_Y


def test_extra_p() -> None:
    """Divisible counts p = 1, 8 also produce exact y and PASS."""
    exe = mpi_helpers.build("q2c_matvec")
    for p in (1, 8):
        res = mpi_helpers.run_mpi(p, exe, timeout=30.0)
        assert res.returncode == 0, f"p={p} failed: {res.stderr}"
        y_vals, sy_vals = _parse_output(res.stdout, p)
        assert y_vals == EXPECTED_Y
        assert sy_vals == EXPECTED_Y


def test_all_eight_independent() -> None:
    """Independent Python definition and closed form both match all 8 elements of y."""
    by_def = [sum((i + j) * (j + 1) for j in range(M)) for i in range(M)]
    by_closed = [36 * i + 168 for i in range(M)]
    assert by_def == by_closed == EXPECTED_Y

    exe = mpi_helpers.build("q2c_matvec")
    for p in (1, 2, 4, 8):
        res = mpi_helpers.run_mpi(p, exe, timeout=30.0)
        assert res.returncode == 0, res.stderr
        y_vals, sy_vals = _parse_output(res.stdout, p)
        for idx in range(M):
            assert y_vals[idx] == by_def[idx] == by_closed[idx]
            assert sy_vals[idx] == by_def[idx] == by_closed[idx]


def test_indivisible_p() -> None:
    """Indivisible counts p = 3, 5, 6 fail cleanly without hanging."""
    exe = mpi_helpers.build("q2c_matvec")
    for p in (3, 5, 6):
        res = mpi_helpers.run_mpi(p, exe, timeout=30.0)
        assert res.returncode != 0
        assert "divisible" in res.stderr.lower()
        assert res.stdout.strip() == ""


def test_trace() -> None:
    """PMPI trace confirms BCAST(8), SCATTER(32/16), GATHER(4/2) per rank, no P2P."""
    shim_exe = mpi_helpers.build_shim_variant("q2c_matvec")
    for p in (2, 4):
        res = mpi_helpers.run_mpi(p, shim_exe, env={"PDC_TRACE": "1"}, timeout=30.0)
        assert res.returncode == 0, res.stderr
        records = mpi_helpers.parse_pmpi_trace(res.stderr)
        assert not [r for r in records if r["op"] in ("SEND", "RECV", "ISEND", "IRECV")]

        bcasts = [r for r in records if r["op"] == "BCAST"]
        scatters = [r for r in records if r["op"] == "SCATTER"]
        gathers = [r for r in records if r["op"] == "GATHER"]
        assert len(bcasts) == p
        assert len(scatters) == p
        assert len(gathers) == p
        expected_ranks = set(range(p))
        assert {int(r["rank"]) for r in bcasts} == expected_ranks
        assert {int(r["rank"]) for r in scatters} == expected_ranks
        assert {int(r["rank"]) for r in gathers} == expected_ranks

        rows_per_proc = M // p
        for rec in bcasts:
            assert int(rec["count"]) == M
            assert int(rec["root"]) == 0
        for rec in scatters:
            assert int(rec["count"]) == rows_per_proc * M
            assert int(rec["root"]) == 0
        for rec in gathers:
            assert int(rec["count"]) == rows_per_proc
            assert int(rec["root"]) == 0


def test_source_rules() -> None:
    """Static checks verify required collectives, no P2P calls, and comments on all MPI calls."""
    source = SRC_FILE.read_text(encoding="utf-8")
    stripped = _strip_comments_and_strings(source)

    for required in (
        "MPI_Init",
        "MPI_Comm_set_errhandler",
        "MPI_Bcast",
        "MPI_Scatter",
        "MPI_Gather",
        "MPI_Finalize",
    ):
        assert re.search(rf"\b{required}\b", stripped), f"Missing {required}"

    for forbidden in FORBIDDEN_P2P:
        assert not re.search(rf"\b{forbidden}\b", stripped), f"Forbidden P2P API: {forbidden}"

    uncommented = _check_all_mpi_calls_commented(source)
    assert not uncommented, f"Uncommented MPI calls: {uncommented}"
