"""Repository structure, gitignore, remote, and MPI test-harness self-tests."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import mpi_helpers

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_T00_FILES = (
    ".gitignore",
    "requirements.txt",
    "pytest.ini",
    "README.md",
    "src/mpi/Makefile",
    "src/mpi/mpi_check.h",
    "results/.gitkeep",
    "figures/.gitkeep",
    "tests/conftest.py",
    "tests/mpi_helpers.py",
    "tests/pmpi_shim.c",
    "tests/test_repository.py",
    "scripts/capture_output.py",
    "scripts/check_history.py",
)


def test_required_scaffold() -> None:
    """All T00 scaffold deliverables exist."""
    missing = [rel for rel in REQUIRED_T00_FILES if not (REPO_ROOT / rel).is_file()]
    assert not missing, f"Missing required T00 files: {missing}"


def test_gitignore_keeps_deliverables() -> None:
    """Deliverable paths are not ignored while build and venv paths are ignored."""
    must_keep = (
        "results/raw_timings.csv",
        "results/metrics.csv",
        "figures/x.png",
        "docs/screenshots/x.png",
    )
    for rel in must_keep:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "check-ignore", rel],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1, (
            f"Deliverable path '{rel}' should NOT be ignored, "
            f"but git check-ignore returned {proc.returncode}: {proc.stdout}"
        )

    must_ignore = ("build/x", ".venv/x")
    for rel in must_ignore:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "check-ignore", rel],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Generated path '{rel}' SHOULD be ignored, "
            f"but git check-ignore returned {proc.returncode}: {proc.stderr}"
        )


def test_remote_url() -> None:
    """Origin URL points to Rao-Waleed-Nadeem/PDC-A4-23F-0628 with no embedded credentials."""
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "remote", "get-url", "origin"],
        capture_output=True,
        text=True,
        check=True,
    )
    url = proc.stdout.strip()
    assert "@" not in url.split("://", 1)[-1].split("/", 1)[0], (
        f"Remote URL must not embed credentials: {url}"
    )
    assert re.search(
        r"rao-waleed-nadeem/pdc-a4-23f-0628(?:\.git)?$",
        url,
        re.IGNORECASE,
    ), f"Unexpected origin URL: {url}"


def test_shim_compiles(tmp_path: Path) -> None:
    """PMPI shim compiles cleanly with warnings treated as errors."""
    obj = mpi_helpers.compile_shim(tmp_path / "pmpi_shim.o")
    assert obj.is_file()


def test_harness_detects_deadlock(tmp_path: Path) -> None:
    """Unsafe bidirectional send-before-recv times out under PDC_SSEND=1 and leaves no orphans."""
    unsafe_src = tmp_path / "unsafe_deadlock_probe.c"
    unsafe_src.write_text(
        """#include <mpi.h>
#include <stdio.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int peer = 1 - rank;
    int send_val = rank + 1;
    int recv_val = 0;
    MPI_Send(&send_val, 1, MPI_INT, peer, 0, MPI_COMM_WORLD);
    MPI_Recv(&recv_val, 1, MPI_INT, peer, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    printf("rank %d got %d\\n", rank, recv_val);
    MPI_Finalize();
    return 0;
}
""",
        encoding="utf-8",
    )
    exe_name = f"unsafe_deadlock_probe_{os.getpid()}"
    exe = mpi_helpers.build_shim_variant(
        "unsafe_deadlock_probe",
        src_path=unsafe_src,
        out_path=tmp_path / exe_name,
    )

    with pytest.raises(TimeoutError, match="possible deadlock"):
        mpi_helpers.run_mpi(2, exe, env={"PDC_SSEND": "1"}, timeout=2.0)

    if os.name == "posix":
        ps_proc = subprocess.run(
            ["ps", "-eo", "pid=,args="],
            capture_output=True,
            text=True,
            check=True,
        )
        leftovers = [
            line.strip()
            for line in ps_proc.stdout.splitlines()
            if str(exe) in line or exe_name in line
        ]
        assert not leftovers, f"Orphaned MPI processes remained after timeout: {leftovers}"


def test_harness_runs_hello(tmp_path: Path) -> None:
    """Temporary MPI hello program compiles and runs cleanly with np = 1, 4, 8."""
    hello_src = tmp_path / "hello_mpi.c"
    hello_src.write_text(
        """#include <mpi.h>
#include <stdio.h>
#include "mpi_check.h"

int main(int argc, char **argv) {
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        return 1;
    }
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    int rank = 0;
    int size = 0;
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));
    printf("hello from %d of %d\\n", rank, size);
    fflush(stdout);
    MPI_CHECK(MPI_Finalize());
    return 0;
}
""",
        encoding="utf-8",
    )
    cc = os.environ.get("CC", "mpicc")
    exe = tmp_path / "hello_mpi"
    compile_proc = subprocess.run(
        [
            cc,
            *mpi_helpers.STRICT_CFLAGS,
            f"-I{mpi_helpers.MPI_SRC_DIR}",
            str(hello_src),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compile_proc.returncode == 0, compile_proc.stderr

    for np in (1, 4, 8):
        res = mpi_helpers.run_mpi(np, exe, timeout=30.0)
        assert res.returncode == 0, res.stderr
        lines = sorted(line.strip() for line in res.stdout.splitlines() if line.strip())
        expected = sorted(f"hello from {r} of {np}" for r in range(np))
        assert lines == expected


def test_capture_preserves_exit_code(tmp_path: Path) -> None:
    """capture_output.py preserves non-zero exit codes and logs metadata plus output."""
    log_path = tmp_path / "failing_cmd.log"
    script = REPO_ROOT / "scripts" / "capture_output.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--out",
            str(log_path),
            "--",
            sys.executable,
            "-c",
            "import sys; print('stdout line'); print('stderr line', file=sys.stderr); sys.exit(7)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 7
    assert "stdout line" in proc.stdout
    assert "stderr line" in proc.stdout

    logged = log_path.read_text(encoding="utf-8")
    assert "Exit code: 7" in logged
    assert re.search(r"Timestamp:\s+\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}", logged)
    assert "stdout line" in logged
    assert "stderr line" in logged


@pytest.mark.final
def test_final_repo_clean_and_not_shallow() -> None:
    """Final repository state is non-shallow, clean, stash-free, and tracks origin cleanly."""
    shallow = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--is-shallow-repository"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert shallow == "false"

    stashes = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "stash", "list"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert stashes == ""

    status = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert status == "", f"Uncommitted/untracked files remain:\n{status}"


@pytest.mark.final
def test_final_all_deliverables_tracked() -> None:
    """All required Q1-Q3, documentation, evidence, and T99 deliverables are git-tracked."""
    tracked = set(
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
    )
    expected = (
        "scripts/build_submission.py",
        "tests/test_submission.py",
        "tests/test_readme.py",
        "docs/evidence/T99/traceability.md",
        "docs/evidence/T99/fresh_clone_verify.log",
        "docs/evidence/T99/screenshots_check.log",
        "docs/evidence/final_run.log",
        "docs/evidence/environment.json",
        "results/raw_timings.csv",
        "results/metrics.csv",
        "figures/execution_time_vs_p.png",
        "figures/speedup_vs_p.png",
        "figures/efficiency_vs_p.png",
        "figures/overhead_vs_p.png",
        "figures/dashboard.png",
        "README.md",
    )
    missing = [rel for rel in expected if rel not in tracked]
    assert not missing, f"Required files not tracked in git: {missing}"
