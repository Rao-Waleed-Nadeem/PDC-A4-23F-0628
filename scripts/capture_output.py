"""Run a command, echo combined stdout/stderr, and save output with a header."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> tuple[Path, list[str]]:
    """Parse CLI arguments, stripping any leading '--' from the wrapped command."""
    parser = argparse.ArgumentParser(
        description="Run a command and capture unmodified output with metadata header."
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Destination file path for the captured log.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command to execute (prefix with '--').",
    )
    ns = parser.parse_args(argv)
    cmd = list(ns.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("no command provided after '--'")
    return ns.out, cmd


def run_and_capture(out_path: Path, cmd: list[str]) -> int:
    """Execute cmd, echo combined output, write header + unmodified output, return exit code."""
    chunks: list[bytes] = []
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            chunks.append(chunk)
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
        exit_code = proc.wait()
    except OSError as exc:
        err_bytes = f"capture_output.py: failed to execute {cmd[0]}: {exc}\n".encode("utf-8")
        chunks.append(err_bytes)
        sys.stderr.buffer.write(err_bytes)
        sys.stderr.buffer.flush()
        exit_code = 127

    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    cmd_str = " ".join(shlex.quote(arg) for arg in cmd)
    header = (
        f"Command: {cmd_str}\n"
        f"Timestamp: {timestamp}\n"
        f"Exit code: {exit_code}\n"
        f"{'-' * 60}\n"
    ).encode("utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.",
        suffix=".tmp",
        dir=str(out_path.parent),
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(header)
            for chunk in chunks:
                handle.write(chunk)
        os.replace(tmp_name, out_path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return exit_code


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    out_path, cmd = parse_args(argv)
    return run_and_capture(out_path, cmd)


if __name__ == "__main__":
    sys.exit(main())
