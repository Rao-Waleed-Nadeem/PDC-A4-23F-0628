"""MPI build, execution, deadlock-detection, and trace-parsing helpers."""

from __future__ import annotations

import functools
import os
import re
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
MPI_SRC_DIR = REPO_ROOT / "src" / "mpi"
BUILD_DIR = REPO_ROOT / "build"
BUILD_TEST_DIR = BUILD_DIR / "test"
PMPI_SHIM_C = Path(__file__).resolve().parent / "pmpi_shim.c"

STRICT_CFLAGS = ["-std=c11", "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-O2"]


class MPITimeoutError(TimeoutError):
    """Raised when an MPI command exceeds its timeout (possible deadlock)."""


@dataclass(frozen=True)
class MPIResult:
    """Captured result from running an MPI executable."""

    returncode: int
    stdout: str
    stderr: str
    cmd: list[str]


def _assert_clean_compile(proc: subprocess.CompletedProcess[str], label: str) -> None:
    combined = f"{proc.stdout}\n{proc.stderr}".strip()
    if proc.returncode != 0:
        raise RuntimeError(f"Compilation failed for {label} (exit {proc.returncode}):\n{combined}")
    if re.search(r"\bwarning\s*:", combined, re.IGNORECASE):
        raise RuntimeError(f"Compiler warnings detected for {label}:\n{combined}")


def build(target: str) -> Path:
    """Build a Makefile target in src/mpi and fail on any error or warning."""
    proc = subprocess.run(
        ["make", "-C", str(MPI_SRC_DIR), target],
        capture_output=True,
        text=True,
        check=False,
    )
    _assert_clean_compile(proc, f"make target '{target}'")
    exe = BUILD_DIR / target
    if not exe.exists():
        raise FileNotFoundError(f"Expected built executable not found: {exe}")
    return exe


def compile_shim(out_path: Path) -> Path:
    """Compile tests/pmpi_shim.c with strict warnings-as-errors flags."""
    cc = os.environ.get("CC", "mpicc")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [cc, *STRICT_CFLAGS, "-c", str(PMPI_SHIM_C), "-o", str(out_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    _assert_clean_compile(proc, str(PMPI_SHIM_C))
    return out_path


def build_shim_variant(
    target: str,
    src_path: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    """Compile an MPI C source together with tests/pmpi_shim.c."""
    cc = os.environ.get("CC", "mpicc")
    source = src_path if src_path is not None else MPI_SRC_DIR / f"{target}.c"
    output = out_path if out_path is not None else BUILD_TEST_DIR / f"{target}_shim"
    output.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            cc,
            *STRICT_CFLAGS,
            f"-I{MPI_SRC_DIR}",
            str(source),
            str(PMPI_SHIM_C),
            "-o",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    _assert_clean_compile(proc, f"{source.name} + pmpi_shim.c")
    return output


@functools.lru_cache(maxsize=1)
def detect_mpi_impl() -> str:
    """Detect the MPI implementation from 'mpirun --version'."""
    try:
        proc = subprocess.run(
            ["mpirun", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("mpirun not found in PATH; MPI environment is missing") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"mpirun --version failed: {proc.stdout}\n{proc.stderr}")
    text = f"{proc.stdout}\n{proc.stderr}".lower()
    if "open mpi" in text or "open-mpi" in text or "ompi" in text:
        return "openmpi"
    if "mpich" in text or "hydra" in text:
        return "mpich"
    raise RuntimeError(f"Unrecognized MPI implementation from 'mpirun --version':\n{text}")


def mpi_command(
    np: int,
    exe: Path | str,
    args: Sequence[str] | None = None,
    env_vars: Iterable[str] | None = None,
) -> list[str]:
    """Construct the mpirun command for the detected MPI implementation."""
    impl = detect_mpi_impl()
    cmd = ["mpirun"]
    if impl == "openmpi":
        cmd.append("--oversubscribe")
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            cmd.append("--allow-run-as-root")
        for var in sorted(set(env_vars or ())):
            cmd.extend(["-x", var])
    cmd.extend(["-np", str(np), str(exe)])
    if args:
        cmd.extend(str(a) for a in args)
    return cmd


def _decode_partial(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def _kill_process_group(pid: int) -> None:
    """Terminate and reap the spawned process group."""
    if os.name == "posix":
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            check=False,
        )


def run_mpi(
    np: int,
    exe: Path | str,
    args: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = 30.0,
) -> MPIResult:
    """Execute an MPI program in a fresh process group with deadlock timeout handling."""
    merged_env = os.environ.copy()
    forward_vars: set[str] = {k for k in merged_env if k.startswith("PDC_")}
    if env:
        for key, val in env.items():
            merged_env[str(key)] = str(val)
            forward_vars.add(str(key))

    cmd = mpi_command(np, exe, args=args, env_vars=forward_vars)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=merged_env,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        _kill_process_group(proc.pid)
        try:
            rem_out, rem_err = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            _kill_process_group(proc.pid)
            rem_out, rem_err = "", ""
        partial_out = _decode_partial(exc.stdout) + _decode_partial(rem_out)
        partial_err = _decode_partial(exc.stderr) + _decode_partial(rem_err)
        raise MPITimeoutError(
            f"MPI command timed out after {timeout}s (possible deadlock): "
            f"{' '.join(cmd)}\nstdout:\n{partial_out}\nstderr:\n{partial_err}"
        ) from exc

    return MPIResult(
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
        cmd=cmd,
    )


def parse_pmpi_trace(stderr: str) -> list[dict[str, str]]:
    """Parse PMPI trace lines emitted by tests/pmpi_shim.c."""
    records: list[dict[str, str]] = []
    expected_keys = ("rank", "op", "peer", "root", "tag", "count", "value")
    for line in stderr.splitlines():
        if not line.startswith("PMPI|"):
            continue
        parts = line.split("|")[1:]
        record: dict[str, str] = {}
        for part in parts:
            if "=" not in part:
                raise ValueError(f"Malformed PMPI trace segment '{part}' in line: {line}")
            key, value = part.split("=", 1)
            record[key] = value
        missing = [k for k in expected_keys if k not in record]
        if missing:
            raise ValueError(f"Missing fields {missing} in PMPI trace line: {line}")
        records.append(record)
    return records
