"""Tests for Program 1C: Bidirectional Exchange (All-to-All)."""

from __future__ import annotations

import re
from pathlib import Path

import mpi_helpers

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_FILE = REPO_ROOT / "src" / "mpi" / "q1c_all_to_all.c"

LINE_RE = re.compile(r"^Process (\d+): recv_buf = \[([^\]]+)\]$")

EXPECTED_P3_LINES = {
    "Process 0: recv_buf = [0, 10, 20]",
    "Process 1: recv_buf = [1, 11, 21]",
    "Process 2: recv_buf = [2, 12, 22]",
}

FORBIDDEN_APIS = (
    "MPI_Isend",
    "MPI_Irecv",
    "MPI_Sendrecv",
    "MPI_Sendrecv_replace",
    "MPI_Wait",
    "MPI_Waitall",
    "MPI_Bcast",
    "MPI_Scatter",
    "MPI_Scatterv",
    "MPI_Gather",
    "MPI_Gatherv",
    "MPI_Allgather",
    "MPI_Allgatherv",
    "MPI_Alltoall",
    "MPI_Alltoallv",
    "MPI_Reduce",
    "MPI_Allreduce",
    "MPI_Barrier",
    "MPI_ANY_SOURCE",
    "MPI_ANY_TAG",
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


def _parse_and_verify_output(stdout: str, p: int) -> None:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    assert len(lines) == p, f"Expected {p} lines, got {len(lines)}: {lines}"
    seen_ranks: set[int] = set()
    for line in lines:
        m = LINE_RE.match(line)
        assert m is not None, f"Unexpected output line format: {line!r}"
        rank = int(m.group(1))
        vals = [int(v.strip()) for v in m.group(2).split(",")]
        expected = [j * 10 + rank for j in range(p)]
        assert vals == expected, f"Rank {rank} got {vals}, expected {expected}"
        seen_ranks.add(rank)
    assert seen_ranks == set(range(p))


def test_compile() -> None:
    """q1c_all_to_all builds cleanly with zero compiler warnings."""
    exe = mpi_helpers.build("q1c_all_to_all")
    assert exe.is_file()


def test_p3_exact() -> None:
    """np=3 produces the exact expected three lines."""
    exe = mpi_helpers.build("q1c_all_to_all")
    res = mpi_helpers.run_mpi(3, exe, timeout=30.0)
    assert res.returncode == 0, res.stderr
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    assert len(lines) == 3
    assert set(lines) == EXPECTED_P3_LINES


def test_formula() -> None:
    """All-to-all exchange matches recv_buf[j] == j*10 + i for p = 1, 2, 4, 5, 8, 12."""
    exe = mpi_helpers.build("q1c_all_to_all")
    for p in (1, 2, 4, 5, 8, 12):
        res = mpi_helpers.run_mpi(p, exe, timeout=30.0)
        assert res.returncode == 0, f"p={p} failed: {res.stderr}"
        _parse_and_verify_output(res.stdout, p)


def test_no_deadlock_repeated() -> None:
    """20 consecutive runs with np=3 complete without deadlock."""
    exe = mpi_helpers.build("q1c_all_to_all")
    for run_idx in range(20):
        res = mpi_helpers.run_mpi(3, exe, timeout=30.0)
        assert res.returncode == 0, f"Run {run_idx + 1} failed: {res.stderr}"
        lines = {line.strip() for line in res.stdout.splitlines() if line.strip()}
        assert lines == EXPECTED_P3_LINES


def test_synchronous_mode() -> None:
    """Synchronous-send mode (PDC_SSEND=1) completes cleanly for p=2..8."""
    shim_exe = mpi_helpers.build_shim_variant("q1c_all_to_all")
    for p in range(2, 9):
        res = mpi_helpers.run_mpi(p, shim_exe, env={"PDC_SSEND": "1"}, timeout=30.0)
        assert res.returncode == 0, f"PDC_SSEND p={p} failed: {res.stderr}"
        _parse_and_verify_output(res.stdout, p)


def test_trace() -> None:
    """PMPI trace confirms p-1 SEND/RECV per rank, no self-messages, and pair ordering."""
    shim_exe = mpi_helpers.build_shim_variant("q1c_all_to_all")
    for p in (3, 5):
        res = mpi_helpers.run_mpi(p, shim_exe, env={"PDC_TRACE": "1"}, timeout=30.0)
        assert res.returncode == 0, res.stderr
        records = mpi_helpers.parse_pmpi_trace(res.stderr)
        assert len(records) == 2 * p * (p - 1)

        for r in range(p):
            rank_recs = [rec for rec in records if int(rec["rank"]) == r]
            sends = [rec for rec in rank_recs if rec["op"] == "SEND"]
            recvs = [rec for rec in rank_recs if rec["op"] == "RECV"]
            assert len(sends) == p - 1
            assert len(recvs) == p - 1
            assert len(rank_recs) == 2 * (p - 1)

            # Verify no self-messages and exact peers/values.
            assert {int(rec["peer"]) for rec in sends} == {j for j in range(p) if j != r}
            assert {int(rec["peer"]) for rec in recvs} == {j for j in range(p) if j != r}
            for rec in sends:
                peer = int(rec["peer"])
                assert int(rec["count"]) == 1
                assert int(rec["value"]) == r * 10 + peer
            for rec in recvs:
                peer = int(rec["peer"])
                assert int(rec["count"]) == 1
                assert int(rec["value"]) == peer * 10 + r

            # Verify lexicographic pair ordering: lower rank sends first, higher receives first.
            expected_seq = [
                (op, peer)
                for peer in range(p)
                if peer != r
                for op in (("SEND", "RECV") if r < peer else ("RECV", "SEND"))
            ]
            actual_seq = [(rec["op"], int(rec["peer"])) for rec in rank_recs]
            assert actual_seq == expected_seq, f"p={p} rank={r} seq={actual_seq}"


def test_source_rules() -> None:
    """Static source checks: only Send/Recv move data, forbidden APIs absent, comments present."""
    source = SRC_FILE.read_text(encoding="utf-8")
    stripped = _strip_comments_and_strings(source)

    for required in (
        "MPI_Init",
        "MPI_Comm_set_errhandler",
        "MPI_Send",
        "MPI_Recv",
        "MPI_Finalize",
    ):
        assert re.search(rf"\b{required}\b", stripped), f"Missing {required}"

    for forbidden in FORBIDDEN_APIS:
        assert not re.search(rf"\b{forbidden}\b", stripped), f"Forbidden API found: {forbidden}"

    lower_src = source.lower()
    assert "deadlock" in lower_src and "lexicographic" in lower_src
    assert "local assignment" in lower_src or "local copy" in lower_src

    uncommented = _check_all_mpi_calls_commented(source)
    assert not uncommented, f"Uncommented MPI calls: {uncommented}"
