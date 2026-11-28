"""Collect execution environment and physical host specifications into JSON."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "docs" / "evidence" / "environment.json"


def _run_cmd(cmd: list[str], timeout: float = 10.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _detect_wsl_and_os() -> tuple[str, str, bool]:
    os_pretty = f"{platform.system()} {platform.release()}"
    os_release_path = Path("/etc/os-release")
    if os_release_path.is_file():
        for line in os_release_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("PRETTY_NAME="):
                os_pretty = line.split("=", 1)[1].strip().strip('"')
                break
    kernel = platform.release()
    is_wsl = "microsoft" in kernel.lower() or "wsl" in kernel.lower()
    if not is_wsl and Path("/proc/version").is_file():
        proc_ver = Path("/proc/version").read_text(encoding="utf-8", errors="replace").lower()
        is_wsl = "microsoft" in proc_ver
    return os_pretty, kernel, is_wsl


def _detect_cpu_linux() -> tuple[str, int | str, int | str]:
    cpu_model: str = "unknown"
    physical_cores: int | str = "unknown"
    logical_threads: int | str = os.cpu_count() or "unknown"

    lscpu_out = _run_cmd(["lscpu"])
    if lscpu_out:
        kv: dict[str, str] = {}
        for line in lscpu_out.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                kv[k.strip()] = v.strip()
        if "Model name" in kv:
            cpu_model = kv["Model name"]
        if "CPU(s)" in kv and kv["CPU(s)"].isdigit():
            logical_threads = int(kv["CPU(s)"])
        if "Core(s) per socket" in kv and "Socket(s)" in kv:
            try:
                physical_cores = int(kv["Core(s) per socket"]) * int(kv["Socket(s)"])
            except ValueError:
                pass
    elif Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    return cpu_model, physical_cores, logical_threads


def _detect_ram_linux() -> tuple[int | str, float | str]:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    ram_bytes = int(parts[1]) * 1024
                    return ram_bytes, round(ram_bytes / (1024**3), 2)
    return "unknown", "unknown"


def _detect_mpi_version() -> str:
    out = _run_cmd(["mpirun", "--version"])
    if out:
        for line in out.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
    return "unknown"


def _detect_windows_host() -> dict[str, Any] | str:
    ps_script = (
        "$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors; "
        "$cs = Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory; "
        "$os = Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version; "
        "[PSCustomObject]@{cpu_model=$cpu.Name; physical_cores=$cpu.NumberOfCores; "
        "logical_threads=$cpu.NumberOfLogicalProcessors; "
        "total_ram_bytes=[int64]$cs.TotalPhysicalMemory; "
        "os_name=$os.Caption; os_version=$os.Version} | ConvertTo-Json -Compress"
    )
    out = _run_cmd(["powershell.exe", "-NoProfile", "-Command", ps_script], timeout=15.0)
    if not out:
        return "unknown"
    try:
        data = json.loads(out)
        if isinstance(data, dict) and isinstance(data.get("total_ram_bytes"), int):
            data["total_ram_gb"] = round(data["total_ram_bytes"] / (1024**3), 2)
        return data
    except json.JSONDecodeError:
        return "unknown"


def collect_environment_specs() -> dict[str, Any]:
    """Gather OS, CPU, RAM, Python, NumPy, MPI, and multiprocessing specs."""
    os_pretty, kernel, is_wsl = _detect_wsl_and_os()
    if sys.platform.startswith("linux"):
        cpu_model, physical_cores, logical_threads = _detect_cpu_linux()
        total_ram_bytes, total_ram_gb = _detect_ram_linux()
    else:
        cpu_model = platform.processor() or "unknown"
        physical_cores = "unknown"
        logical_threads = os.cpu_count() or "unknown"
        total_ram_bytes, total_ram_gb = "unknown", "unknown"

    start_method = "fork" if sys.platform.startswith("linux") else "spawn"
    # Verify requested start method is actually available.
    multiprocessing.get_context(start_method)

    specs: dict[str, Any] = {
        "os": os_pretty,
        "kernel": kernel,
        "platform": platform.platform(),
        "virtualization_wsl": is_wsl,
        "cpu_model": cpu_model,
        "physical_cores": physical_cores,
        "logical_threads": logical_threads,
        "total_ram_bytes": total_ram_bytes,
        "total_ram_gb": total_ram_gb,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "mpi_version": _detect_mpi_version(),
        "multiprocessing_start_method": start_method,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    if is_wsl:
        specs["wsl_host"] = _detect_windows_host()
    return specs


def main(argv: list[str] | None = None) -> int:
    """Write environment specifications to JSON."""
    parser = argparse.ArgumentParser(description="Collect machine and toolchain specs.")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Destination JSON path (defaults to docs/evidence/environment.json).",
    )
    args = parser.parse_args(argv)
    specs = collect_environment_specs()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote environment specs to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
