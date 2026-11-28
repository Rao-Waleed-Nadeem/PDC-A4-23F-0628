"""Serial and multiprocessing Monte Carlo estimation of pi (Option 3)."""

from __future__ import annotations

import os
import sys

# Force single-threaded BLAS/OpenMP execution per Python process before importing NumPy.
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_var] = "1"

import multiprocessing
from multiprocessing.context import BaseContext

import numpy as np

BASE_SEED = 230628
BLOCK_SIZE = 125_000


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return value


def num_blocks(n: int) -> int:
    """Return the ceiling number of fixed-size blocks needed to cover n samples."""
    _validate_positive_int(n, "n")
    return (n + BLOCK_SIZE - 1) // BLOCK_SIZE


def block_length(n: int, k: int) -> int:
    """Return the sample count for 0-based block index k out of num_blocks(n)."""
    total_blocks = num_blocks(n)
    if isinstance(k, bool) or not isinstance(k, int) or k < 0 or k >= total_blocks:
        raise ValueError(f"block index k must be in 0..{total_blocks - 1}, got {k!r}")
    if k < total_blocks - 1:
        return BLOCK_SIZE
    remainder = n - k * BLOCK_SIZE
    return remainder


def make_rng(k: int) -> np.random.Generator:
    """Create the deterministic SFC64 generator for block k."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError(f"block index k must be >= 0, got {k!r}")
    seq = np.random.SeedSequence(BASE_SEED, spawn_key=(k,))
    return np.random.Generator(np.random.SFC64(seq))


def count_hits_block(
    k: int,
    length: int,
    x_buf: np.ndarray | None = None,
    y_buf: np.ndarray | None = None,
) -> int:
    """Count unit-quarter-circle hits in block k using SFC64 float32 in-place buffers."""
    _validate_positive_int(length, "length")
    if length > BLOCK_SIZE:
        raise ValueError(f"length must be <= {BLOCK_SIZE}, got {length}")
    rng = make_rng(k)
    xv = np.empty(length, dtype=np.float32) if x_buf is None else x_buf[:length]
    yv = np.empty(length, dtype=np.float32) if y_buf is None else y_buf[:length]
    rng.random(length, dtype=np.float32, out=xv)
    rng.random(length, dtype=np.float32, out=yv)
    xv *= xv
    yv *= yv
    xv += yv
    return int(np.count_nonzero(xv <= 1.0))


def count_hits_range(n: int, start: int, stop: int) -> int:
    """Count hits across contiguous block indices [start, stop), reusing buffers."""
    total_blocks = num_blocks(n)
    if (
        isinstance(start, bool)
        or isinstance(stop, bool)
        or not isinstance(start, int)
        or not isinstance(stop, int)
        or start < 0
        or stop < start
        or stop > total_blocks
    ):
        raise ValueError(f"invalid block range [{start!r}, {stop!r}) for total_blocks={total_blocks}")
    if start == stop:
        return 0
    x_buf = np.empty(BLOCK_SIZE, dtype=np.float32)
    y_buf = np.empty(BLOCK_SIZE, dtype=np.float32)
    hits = 0
    for k in range(start, stop):
        hits += count_hits_block(k, block_length(n, k), x_buf=x_buf, y_buf=y_buf)
    return hits


def serial_hits(n: int) -> int:
    """Run the single-threaded baseline hit count for n samples."""
    total_blocks = num_blocks(n)
    return count_hits_range(n, 0, total_blocks)


def split_blocks(total: int, p: int) -> list[tuple[int, int]]:
    """Split total blocks into p contiguous balanced [start, stop) slices."""
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        raise ValueError(f"total must be an integer >= 0, got {total!r}")
    _validate_positive_int(p, "p")
    base, rem = divmod(total, p)
    ranges: list[tuple[int, int]] = []
    pos = 0
    for rank in range(p):
        size = base + (1 if rank < rem else 0)
        ranges.append((pos, pos + size))
        pos += size
    return ranges


def get_mp_context(method: str | None = None) -> tuple[BaseContext, str]:
    """Return an explicit multiprocessing context ('fork' on Linux, 'spawn' elsewhere)."""
    chosen = method if method is not None else ("fork" if sys.platform.startswith("linux") else "spawn")
    return multiprocessing.get_context(chosen), chosen


def _worker_hits(task: tuple[int, int, int]) -> int:
    """Top-level picklable worker evaluating one contiguous block slice."""
    n, start, stop = task
    return count_hits_range(n, start, stop)


def parallel_hits(n: int, p: int, context: BaseContext | None = None) -> int:
    """Compute hits across a multiprocessing Pool of exactly p workers."""
    _validate_positive_int(n, "n")
    _validate_positive_int(p, "p")
    ctx = context if context is not None else get_mp_context()[0]
    slices = split_blocks(num_blocks(n), p)
    tasks = [(n, start, stop) for start, stop in slices]
    pool = ctx.Pool(processes=p)
    try:
        counts = pool.map(_worker_hits, tasks)
    except BaseException:
        pool.terminate()
        pool.join()
        raise
    pool.close()
    pool.join()
    return sum(counts)


def estimate_pi(hits: int, n: int) -> float:
    """Compute pi estimate 4 * hits / n."""
    _validate_positive_int(n, "n")
    if isinstance(hits, bool) or not isinstance(hits, int) or hits < 0 or hits > n:
        raise ValueError(f"hits must be in 0..{n}, got {hits!r}")
    return 4.0 * hits / n
