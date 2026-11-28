"""Unit and correctness tests for src/workload.py."""

from __future__ import annotations

import math

import numpy as np
import pytest

import workload

REPO_ROOT_LOG_1E7_BOUND = 0.00260


def test_block_partition() -> None:
    """block_length sums exactly to n across edge and 10^6 sizes."""
    for n in (1, 124_999, 125_000, 125_001, 1_000_000):
        total_blocks = workload.num_blocks(n)
        assert total_blocks == math.ceil(n / workload.BLOCK_SIZE)
        lengths = [workload.block_length(n, k) for k in range(total_blocks)]
        assert sum(lengths) == n
        assert all(1 <= length <= workload.BLOCK_SIZE for length in lengths)
        if total_blocks > 1:
            assert all(length == workload.BLOCK_SIZE for length in lengths[:-1])


def test_split_blocks() -> None:
    """split_blocks yields complete, disjoint, balanced ranges including p > total."""
    for total in (0, 1, 3, 8, 17, 800):
        for p in (1, 2, 4, 8, 16):
            slices = workload.split_blocks(total, p)
            assert len(slices) == p
            assert slices[0][0] == 0
            assert slices[-1][1] == total
            lengths = []
            for idx, (start, stop) in enumerate(slices):
                assert 0 <= start <= stop <= total
                lengths.append(stop - start)
                if idx > 0:
                    assert slices[idx - 1][1] == start
            assert max(lengths) - min(lengths) <= 1


def test_deterministic() -> None:
    """Repeated serial and parallel calls produce identical hit counts."""
    n = 250_003
    ctx, _ = workload.get_mp_context()
    s1 = workload.serial_hits(n)
    s2 = workload.serial_hits(n)
    p1 = workload.parallel_hits(n, 4, context=ctx)
    p2 = workload.parallel_hits(n, 4, context=ctx)
    assert s1 == s2 == p1 == p2


def test_parallel_equals_serial() -> None:
    """Parallel hit count matches serial exactly across p = 1, 2, 4, 8."""
    ctx, _ = workload.get_mp_context()
    for n in (1_000_000, 1_000_001):
        expected = workload.serial_hits(n)
        for p in (1, 2, 4, 8):
            assert workload.parallel_hits(n, p, context=ctx) == expected


def test_kernel_against_reference() -> None:
    """Fast NumPy kernel matches a pure-Python loop over the same draws within float32 tolerance."""
    for k, length in ((0, workload.BLOCK_SIZE), (3, 10_000)):
        kernel_hits = workload.count_hits_block(k, length)

        rng = np.random.Generator(
            np.random.SFC64(np.random.SeedSequence(workload.BASE_SEED, spawn_key=(k,)))
        )
        xs = rng.random(length, dtype=np.float32)
        ys = rng.random(length, dtype=np.float32)
        py_hits = 0
        for i in range(length):
            x = float(xs[i])
            y = float(ys[i])
            if x * x + y * y <= 1.0:
                py_hits += 1

        assert abs(kernel_hits - py_hits) <= 2


def test_pi_accuracy() -> None:
    """Estimated pi lies within 5 sigma for n=1e6 (and 1e7 kernel evidence)."""
    n = 1_000_000
    hits = workload.serial_hits(n)
    pi_hat = workload.estimate_pi(hits, n)
    bound_1e6 = 5.0 * math.sqrt(math.pi * (4.0 - math.pi) / n)
    assert abs(pi_hat - math.pi) <= min(bound_1e6, 0.00822)

    # Also verify n = 10^7 accuracy matches the 0.00260 bound.
    n2 = 10_000_000
    pi_1e7 = workload.estimate_pi(workload.serial_hits(n2), n2)
    bound_1e7 = 5.0 * math.sqrt(math.pi * (4.0 - math.pi) / n2)
    assert abs(pi_1e7 - math.pi) <= min(bound_1e7, REPO_ROOT_LOG_1E7_BOUND)


def test_invalid_arguments() -> None:
    """Invalid n or p inputs raise ValueError."""
    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            workload.num_blocks(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            workload.serial_hits(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            workload.parallel_hits(100, bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            workload.parallel_hits(bad, 2)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            workload.split_blocks(10, bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        workload.estimate_pi(-1, 10)
    with pytest.raises(ValueError):
        workload.estimate_pi(11, 10)
