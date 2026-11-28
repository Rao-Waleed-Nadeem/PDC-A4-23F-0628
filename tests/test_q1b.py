"""Tests for Program 1B: Ring Communication (Blocking and Non-Blocking)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import mpi_helpers

REPO_ROOT = Path(__file__).resolve().parent.parent
MPI_SRC_DIR = REPO_ROOT / "src" / "mpi"

RING_VERSIONS = [
    pytest.param("blocking", "q1b_ring_blocking", id="blocking"),
    pytest.param("nonblocking", "q1b_ring_nonblocking", id="nonblocking"),
]

COMMON_FORBIDDEN_APIS = (
    "MPI_Sendrecv",
    "MPI_Sendrecv_replace",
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


def _expected_ring_lines(p: int) -> set[str]:
    return {
        f"Process {r}: sent {r} to P{(r + 1) % p}, received {(r - 1 + p) % p} from P{(r - 1 + p) % p}"
        for r in range(p)
    }


@pytest.mark.parametrize("mode,target", RING_VERSIONS)
def test_compile(mode: str, target: str) -> None:
    """Target builds cleanly with zero compiler warnings."""
    exe = mpi_helpers.build(target)
    assert exe.is_file()


@pytest.mark.parametrize("mode,target", RING_VERSIONS)
def test_ring_output(mode: str, target: str) -> None:
    """Required sizes p=4 and p=6 produce exact ring lines."""
    exe = mpi_helpers.build(target)
    for p in (4, 6):
        res = mpi_helpers.run_mpi(p, exe, timeout=30.0)
        assert res.returncode == 0, res.stderr
        lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        assert len(lines) == p
        assert set(lines) == _expected_ring_lines(p)


@pytest.mark.parametrize("mode,target", RING_VERSIONS)
def test_extra_sizes(mode: str, target: str) -> None:
    """Additional even and odd ring sizes p=2, 3, 5, 8 produce exact output."""
    exe = mpi_helpers.build(target)
    for p in (2, 3, 5, 8):
        res = mpi_helpers.run_mpi(p, exe, timeout=30.0)
        assert res.returncode == 0, res.stderr
        lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        assert len(lines) == p
        assert set(lines) == _expected_ring_lines(p)


def test_versions_identical() -> None:
    """Blocking and non-blocking ring programs produce identical sorted output at p=4 and p=6."""
    exe_block = mpi_helpers.build("q1b_ring_blocking")
    exe_nonblock = mpi_helpers.build("q1b_ring_nonblocking")
    for p in (4, 6):
        res_block = mpi_helpers.run_mpi(p, exe_block, timeout=30.0)
        res_nonblock = mpi_helpers.run_mpi(p, exe_nonblock, timeout=30.0)
        assert res_block.returncode == 0, res_block.stderr
        assert res_nonblock.returncode == 0, res_nonblock.stderr
        lines_block = sorted(line.strip() for line in res_block.stdout.splitlines() if line.strip())
        lines_nonblock = sorted(line.strip() for line in res_nonblock.stdout.splitlines() if line.strip())
        assert lines_block == lines_nonblock
        assert set(lines_block) == _expected_ring_lines(p)


@pytest.mark.parametrize("mode,target", RING_VERSIONS)
def test_no_deadlock_repeated(mode: str, target: str) -> None:
    """20 repeated runs at p=4 and p=6 complete without deadlock."""
    exe = mpi_helpers.build(target)
    for p in (4, 6):
        expected = _expected_ring_lines(p)
        for run_idx in range(20):
            res = mpi_helpers.run_mpi(p, exe, timeout=30.0)
            assert res.returncode == 0, f"{target} p={p} run {run_idx + 1} failed: {res.stderr}"
            lines = {line.strip() for line in res.stdout.splitlines() if line.strip()}
            assert lines == expected


@pytest.mark.parametrize("mode,target", RING_VERSIONS)
def test_synchronous_mode(mode: str, target: str) -> None:
    """Synchronous-send mode (PDC_SSEND=1) completes cleanly for p=2..6, 8."""
    shim_exe = mpi_helpers.build_shim_variant(target)
    for p in (2, 3, 4, 5, 6, 8):
        res = mpi_helpers.run_mpi(p, shim_exe, env={"PDC_SSEND": "1"}, timeout=30.0)
        assert res.returncode == 0, f"{target} PDC_SSEND p={p} failed: {res.stderr}"
        lines = {line.strip() for line in res.stdout.splitlines() if line.strip()}
        assert lines == _expected_ring_lines(p)


@pytest.mark.parametrize("mode,target", RING_VERSIONS)
def test_trace(mode: str, target: str) -> None:
    """PMPI trace confirms exact ring communication protocol for blocking and non-blocking."""
    shim_exe = mpi_helpers.build_shim_variant(target)
    for p in (4, 5):
        res = mpi_helpers.run_mpi(p, shim_exe, env={"PDC_TRACE": "1"}, timeout=30.0)
        assert res.returncode == 0, res.stderr
        records = mpi_helpers.parse_pmpi_trace(res.stderr)
        for r in range(p):
            rank_recs = [rec for rec in records if int(rec["rank"]) == r]
            nxt = (r + 1) % p
            prv = (r - 1 + p) % p
            if mode == "blocking":
                expected_ops = ["SEND", "RECV"] if r % 2 == 0 else ["RECV", "SEND"]
                assert [rec["op"] for rec in rank_recs] == expected_ops
                send_rec = next(rec for rec in rank_recs if rec["op"] == "SEND")
                recv_rec = next(rec for rec in rank_recs if rec["op"] == "RECV")
                assert (int(send_rec["peer"]), int(send_rec["count"]), int(send_rec["value"])) == (nxt, 1, r)
                assert (int(recv_rec["peer"]), int(recv_rec["count"]), int(recv_rec["value"])) == (prv, 1, prv)
                assert send_rec["tag"] == recv_rec["tag"]
            else:
                assert [rec["op"] for rec in rank_recs] == ["IRECV", "ISEND", "WAITALL"]
                irecv_rec, isend_rec, wait_rec = rank_recs
                assert (int(irecv_rec["peer"]), int(irecv_rec["count"])) == (prv, 1)
                assert (int(isend_rec["peer"]), int(isend_rec["count"]), int(isend_rec["value"])) == (nxt, 1, r)
                assert irecv_rec["tag"] == isend_rec["tag"]
                assert int(wait_rec["count"]) == 2


@pytest.mark.parametrize("mode,target", RING_VERSIONS)
def test_rejects_p1(mode: str, target: str) -> None:
    """Single-process run exits non-zero cleanly without hanging."""
    exe = mpi_helpers.build(target)
    res = mpi_helpers.run_mpi(1, exe, timeout=30.0)
    assert res.returncode != 0
    assert "requires at least 2 processes" in res.stderr
    assert res.stdout.strip() == ""


@pytest.mark.parametrize("mode,target", RING_VERSIONS)
def test_source_rules(mode: str, target: str) -> None:
    """Static checks verify required/forbidden APIs, comments, and deadlock explanation."""
    source = (MPI_SRC_DIR / f"{target}.c").read_text(encoding="utf-8")
    stripped = _strip_comments_and_strings(source)

    for required in ("MPI_Init", "MPI_Comm_set_errhandler", "MPI_Finalize", "TAG_RING"):
        assert re.search(rf"\b{required}\b", stripped), f"Missing {required} in {target}.c"

    if mode == "blocking":
        for req in ("MPI_Send", "MPI_Recv"):
            assert re.search(rf"\b{req}\b", stripped)
        forbidden = (*COMMON_FORBIDDEN_APIS, "MPI_Isend", "MPI_Irecv", "MPI_Wait", "MPI_Waitall")
    else:
        for req in ("MPI_Isend", "MPI_Irecv", "MPI_Waitall"):
            assert re.search(rf"\b{req}\b", stripped)
        forbidden = (*COMMON_FORBIDDEN_APIS, "MPI_Send", "MPI_Recv", "MPI_Wait")

    for api in forbidden:
        assert not re.search(rf"\b{api}\b", stripped), f"Forbidden API {api} in {target}.c"

    assert "deadlock" in source.lower(), f"Missing deadlock-freedom comment in {target}.c"
    uncommented = _check_all_mpi_calls_commented(source)
    assert not uncommented, f"Uncommented MPI calls in {target}.c: {uncommented}"
