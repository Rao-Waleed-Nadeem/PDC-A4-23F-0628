"""Tests for Program 2B: Distributed Prime Counter (Bcast + Gather)."""

from __future__ import annotations

import random
import re
from pathlib import Path

import mpi_helpers

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_FILE = REPO_ROOT / "src" / "mpi" / "q2b_prime_counter.c"

PROC_RANGE_RE = re.compile(
    r"^Process (\d+): range \[(\d+), (\d+)\], local prime count = (\d+)$"
)
PROC_EMPTY_RE = re.compile(
    r"^Process (\d+): range empty, local prime count = (\d+)$"
)
TOTAL_RE = re.compile(r"^Total primes between (\d+) and (\d+): (\d+)$")

REFERENCE_CASES = (
    (2, 100000, 4, [2762, 2371, 2260, 2199], 9592),
    (2, 100000, 6, [1928, 1641, 1564, 1512, 1489, 1458], 9592),
    (2, 99991, 4, [2762, 2370, 2261, 2199], 9592),
    (2, 3, 4, [1, 1, 0, 0], 2),
    (10, 10, 4, [0, 0, 0, 0], 0),
    (0, 10, 4, [1, 2, 1, 0], 4),
    (24, 28, 4, [0, 0, 0, 0], 0),
    (1, 1, 2, [0, 0], 0),
)

FORBIDDEN_APIS = (
    "MPI_Send",
    "MPI_Recv",
    "MPI_Ssend",
    "MPI_Isend",
    "MPI_Irecv",
    "MPI_Sendrecv",
    "MPI_Sendrecv_replace",
    "MPI_Reduce",
    "MPI_Allreduce",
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


def _sieve_flags(limit: int) -> bytearray:
    """Independent Sieve of Eratosthenes returning is_prime[0..limit]."""
    flags = bytearray([1]) * (limit + 1)
    if limit >= 0:
        flags[0] = 0
    if limit >= 1:
        flags[1] = 0
    d = 2
    while d * d <= limit:
        if flags[d]:
            flags[d * d : limit + 1 : d] = bytearray(len(range(d * d, limit + 1, d)))
        d += 1
    return flags


def _parse_output(stdout: str, a: int, b: int, p: int) -> tuple[list[tuple[int, int] | None], list[int], int]:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    assert len(lines) == p + 1, f"Expected {p + 1} lines, got {len(lines)}: {lines}"

    ranges: list[tuple[int, int] | None] = []
    counts: list[int] = []
    for r in range(p):
        line = lines[r]
        m_range = PROC_RANGE_RE.match(line)
        m_empty = PROC_EMPTY_RE.match(line)
        if m_range:
            assert int(m_range.group(1)) == r
            ranges.append((int(m_range.group(2)), int(m_range.group(3))))
            counts.append(int(m_range.group(4)))
        elif m_empty:
            assert int(m_empty.group(1)) == r
            ranges.append(None)
            counts.append(int(m_empty.group(2)))
        else:
            raise AssertionError(f"Unexpected process output line: {line!r}")

    m_total = TOTAL_RE.match(lines[p])
    assert m_total is not None, f"Unexpected total line: {lines[p]!r}"
    assert int(m_total.group(1)) == a
    assert int(m_total.group(2)) == b
    return ranges, counts, int(m_total.group(3))


def test_compile() -> None:
    """q2b_prime_counter builds cleanly with zero warnings."""
    exe = mpi_helpers.build("q2b_prime_counter")
    assert exe.is_file()


def test_reference_table() -> None:
    """Every reference row in TASK_02B matches exact per-rank counts and total."""
    exe = mpi_helpers.build("q2b_prime_counter")
    for a, b, p, expected_counts, expected_total in REFERENCE_CASES:
        res = mpi_helpers.run_mpi(p, exe, args=[str(a), str(b)], timeout=30.0)
        assert res.returncode == 0, f"({a},{b},p={p}) failed: {res.stderr}"
        _, counts, total = _parse_output(res.stdout, a, b, p)
        assert counts == expected_counts, f"({a},{b},p={p}) counts={counts}"
        assert total == expected_total, f"({a},{b},p={p}) total={total}"


def test_oracle_sieve() -> None:
    """Independent sieve matches local counts and totals across seeded random ranges and p=1..8."""
    exe = mpi_helpers.build("q2b_prime_counter")
    rng = random.Random(202604)
    cases = [(rng.randint(0, 5000), rng.randint(5000, 25000), p) for p in range(1, 9)]
    cases.extend([(0, 127, 7), (199, 199, 3), (1000, 1005, 8)])
    max_b = max(b for _, b, _ in cases)
    is_prime = _sieve_flags(max_b)

    for a, b, p in cases:
        res = mpi_helpers.run_mpi(p, exe, args=[str(a), str(b)], timeout=30.0)
        assert res.returncode == 0, f"({a},{b},p={p}) failed: {res.stderr}"
        ranges, counts, total = _parse_output(res.stdout, a, b, p)
        for idx, sub in enumerate(ranges):
            if sub is None:
                assert counts[idx] == 0
            else:
                lo, hi = sub
                expected_local = sum(is_prime[lo : hi + 1])
                assert counts[idx] == expected_local
        assert total == sum(is_prime[a : b + 1])


def test_coverage() -> None:
    """Sub-ranges are contiguous, non-overlapping, and their union is exactly [a, b]."""
    exe = mpi_helpers.build("q2b_prime_counter")
    for a, b, p in ((2, 100000, 4), (2, 100000, 6), (2, 99991, 4), (2, 3, 4), (0, 10, 4), (10, 10, 4)):
        res = mpi_helpers.run_mpi(p, exe, args=[str(a), str(b)], timeout=30.0)
        assert res.returncode == 0, res.stderr
        ranges, counts, _ = _parse_output(res.stdout, a, b, p)

        non_empty = [r for r in ranges if r is not None]
        for idx, r_val in enumerate(ranges):
            if r_val is None:
                assert counts[idx] == 0
        assert non_empty, f"Expected at least one non-empty range for [{a}, {b}]"
        assert non_empty[0][0] == a
        assert non_empty[-1][1] == b
        for idx in range(len(non_empty) - 1):
            assert non_empty[idx][1] + 1 == non_empty[idx + 1][0]
        # Once an empty tail begins, no non-empty range may follow.
        seen_empty = False
        for r_val in ranges:
            if r_val is None:
                seen_empty = True
            else:
                assert not seen_empty


def test_bad_arguments() -> None:
    """Invalid argument counts, non-numeric text, reversed bounds, negative, or overflow abort cleanly."""
    exe = mpi_helpers.build("q2b_prime_counter")
    bad_arg_lists = (
        [],
        ["2"],
        ["2", "10", "99"],
        ["x", "5"],
        ["5x", "9"],
        ["5", "9y"],
        ["10", "2"],
        ["-1", "10"],
        ["0", "2147483647"],
    )
    for bad_args in bad_arg_lists:
        res = mpi_helpers.run_mpi(4, exe, args=bad_args, timeout=30.0)
        assert res.returncode != 0, f"Expected failure for args={bad_args}"
        assert "usage:" in res.stderr.lower()


def test_trace() -> None:
    """PMPI trace shows exactly one BCAST (count 2, root 0) and one GATHER per rank, no P2P."""
    shim_exe = mpi_helpers.build_shim_variant("q2b_prime_counter")
    res = mpi_helpers.run_mpi(4, shim_exe, args=["2", "100000"], env={"PDC_TRACE": "1"}, timeout=30.0)
    assert res.returncode == 0, res.stderr
    records = mpi_helpers.parse_pmpi_trace(res.stderr)
    assert not [r for r in records if r["op"] in ("SEND", "RECV", "ISEND", "IRECV", "REDUCE")]

    bcasts = [r for r in records if r["op"] == "BCAST"]
    gathers = [r for r in records if r["op"] == "GATHER"]
    assert len(bcasts) == 4
    assert len(gathers) == 4
    assert {int(r["rank"]) for r in bcasts} == {0, 1, 2, 3}
    assert {int(r["rank"]) for r in gathers} == {0, 1, 2, 3}
    for rec in bcasts:
        assert int(rec["count"]) == 2
        assert int(rec["root"]) == 0
        assert int(rec["value"]) == 2
    for rec in gathers:
        assert int(rec["count"]) == 1
        assert int(rec["root"]) == 0


def test_source_rules() -> None:
    """Static checks: single MPI_Bcast call site, MPI_Gather, no P2P/Reduce, all MPI calls commented."""
    source = SRC_FILE.read_text(encoding="utf-8")
    stripped = _strip_comments_and_strings(source)

    for required in ("MPI_Init", "MPI_Comm_set_errhandler", "MPI_Bcast", "MPI_Gather", "MPI_Finalize"):
        assert re.search(rf"\b{required}\b", stripped), f"Missing {required}"

    bcast_calls = re.findall(r"\bMPI_Bcast\s*\(", stripped)
    assert len(bcast_calls) == 1, f"Expected 1 MPI_Bcast call site, found {len(bcast_calls)}"

    for forbidden in FORBIDDEN_APIS:
        assert not re.search(rf"\b{forbidden}\b", stripped), f"Forbidden API found: {forbidden}"

    uncommented = _check_all_mpi_calls_commented(source)
    assert not uncommented, f"Uncommented MPI calls: {uncommented}"
