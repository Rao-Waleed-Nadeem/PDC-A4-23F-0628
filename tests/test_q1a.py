"""Tests for Program 1A: Point-to-Point Message Chain."""

from __future__ import annotations

import re
from pathlib import Path

import mpi_helpers

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_FILE = REPO_ROOT / "src" / "mpi" / "q1a_message_chain.c"

EXPECTED_LINES = {
    "Process 0: initialized x = 42, sent 42 to P1",
    "Process 1: received 42 from P0, sent 84 to P2",
    "Process 2: received 84 from P1, sent 94 to P3",
    "Process 3: received 94 from P2, final value = 94",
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
    "MPI_Alltoall",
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
    """Return list of lines where an MPI_<Name>( call lacks a comment on/above its line."""
    raw_lines = source.splitlines()
    stripped_lines = _strip_comments_and_strings(source).splitlines()
    missing: list[str] = []
    for idx, stripped in enumerate(stripped_lines):
        for match in re.finditer(r"\b(MPI_[A-Za-z0-9_]+)\s*\(", stripped):
            name = match.group(1)
            if name == "MPI_CHECK":
                continue
            has_same_line = _line_has_comment(raw_lines[idx])
            has_above = idx > 0 and _line_has_comment(raw_lines[idx - 1])
            if not (has_same_line or has_above):
                missing.append(f"line {idx + 1}: {name}")
    return missing


def test_compile() -> None:
    """q1a_message_chain builds cleanly with zero warnings."""
    exe = mpi_helpers.build("q1a_message_chain")
    assert exe.is_file()


def test_output_np4() -> None:
    """Running with np=4 exits 0 and prints the exact 4 expected lines."""
    exe = mpi_helpers.build("q1a_message_chain")
    res = mpi_helpers.run_mpi(4, exe, timeout=30.0)
    assert res.returncode == 0, res.stderr
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    assert len(lines) == 4
    assert set(lines) == EXPECTED_LINES


def test_no_deadlock_repeated() -> None:
    """20 consecutive runs with np=4 complete without deadlock."""
    exe = mpi_helpers.build("q1a_message_chain")
    for run_idx in range(20):
        res = mpi_helpers.run_mpi(4, exe, timeout=30.0)
        assert res.returncode == 0, f"Run {run_idx + 1} failed: {res.stderr}"
        lines = {line.strip() for line in res.stdout.splitlines() if line.strip()}
        assert lines == EXPECTED_LINES


def test_synchronous_mode() -> None:
    """Synchronous-send shim run (PDC_SSEND=1) completes with identical output."""
    shim_exe = mpi_helpers.build_shim_variant("q1a_message_chain")
    res = mpi_helpers.run_mpi(4, shim_exe, env={"PDC_SSEND": "1"}, timeout=30.0)
    assert res.returncode == 0, res.stderr
    lines = {line.strip() for line in res.stdout.splitlines() if line.strip()}
    assert lines == EXPECTED_LINES


def test_trace_sequence() -> None:
    """PMPI trace shows exact chain 0->1 (42, tag 10), 1->2 (84, tag 11), 2->3 (94, tag 12)."""
    shim_exe = mpi_helpers.build_shim_variant("q1a_message_chain")
    res = mpi_helpers.run_mpi(4, shim_exe, env={"PDC_TRACE": "1"}, timeout=30.0)
    assert res.returncode == 0, res.stderr
    records = mpi_helpers.parse_pmpi_trace(res.stderr)

    sends = [r for r in records if r["op"] == "SEND"]
    recvs = [r for r in records if r["op"] == "RECV"]
    assert len(sends) == 3
    assert len(recvs) == 3
    assert len(records) == 6

    send_tuples = {
        (int(r["rank"]), int(r["peer"]), int(r["tag"]), int(r["count"]), int(r["value"]))
        for r in sends
    }
    recv_tuples = {
        (int(r["rank"]), int(r["peer"]), int(r["tag"]), int(r["count"]), int(r["value"]))
        for r in recvs
    }
    assert send_tuples == {
        (0, 1, 10, 1, 42),
        (1, 2, 11, 1, 84),
        (2, 3, 12, 1, 94),
    }
    assert recv_tuples == {
        (1, 0, 10, 1, 42),
        (2, 1, 11, 1, 84),
        (3, 2, 12, 1, 94),
    }

    for relay_rank in ("1", "2"):
        rank_ops = [r["op"] for r in records if r["rank"] == relay_rank]
        assert rank_ops == ["RECV", "SEND"], f"Rank {relay_rank} order wrong: {rank_ops}"


def test_wrong_process_count() -> None:
    """Process counts != 4 exit non-zero cleanly with an error message."""
    exe = mpi_helpers.build("q1a_message_chain")
    for np in (1, 2, 3, 5):
        res = mpi_helpers.run_mpi(np, exe, timeout=30.0)
        assert res.returncode != 0, f"Expected failure for np={np}"
        assert f"Error: this program requires exactly 4 processes (got {np})." in res.stderr
        assert res.stdout.strip() == ""


def test_source_rules() -> None:
    """Static source checks: required APIs, forbidden APIs absent, comments on all MPI calls."""
    source = SRC_FILE.read_text(encoding="utf-8")
    stripped = _strip_comments_and_strings(source)

    for required in (
        "MPI_Init",
        "MPI_Comm_set_errhandler",
        "MPI_Send",
        "MPI_Recv",
        "MPI_Finalize",
    ):
        assert re.search(rf"\b{required}\b", stripped), f"Missing required API: {required}"

    for forbidden in FORBIDDEN_APIS:
        assert not re.search(rf"\b{forbidden}\b", stripped), f"Forbidden API found: {forbidden}"

    uncommented = _check_all_mpi_calls_commented(source)
    assert not uncommented, f"Uncommented MPI calls: {uncommented}"
