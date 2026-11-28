"""Report and validate Git commit history per GITHUB_COMMIT_STRATEGY.md."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SESSION_GAP_SEC = 2 * 3600
MIN_SPAN_SEC = 3600
MAX_AUTHOR_COMMITTER_SKEW_SEC = 10 * 60
MIN_COMMITS = 10
MIN_SESSIONS = 3
PLANNED_TASK_IDS = (
    "T00",
    "T01A",
    "T01B",
    "T01C",
    "T02A",
    "T02B",
    "T02C",
    "T03A",
    "T03B",
    "T03C",
    "T03D",
    "T99",
)
GENERIC_SUBJECTS = frozenset(
    {
        "update",
        "fix",
        "upload",
        "final",
        "add files via upload",
    }
)
TASK_TRAILER_RE = re.compile(r"^Task:\s*(\S+)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class CommitInfo:
    """Metadata extracted for a single git commit."""

    short_hash: str
    author_ts: int
    committer_ts: int
    committer_iso: str
    subject: str
    task_id: str | None


def read_commits(repo: Path) -> list[CommitInfo]:
    """Read commits from HEAD in chronological order; return empty list if unborn."""
    head_check = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if head_check.returncode != 0:
        return []

    fmt = "%h%x1f%at%x1f%ct%x1f%cI%x1f%s%x1f%b%x1e"
    proc = subprocess.run(
        ["git", "-C", str(repo), "log", "--reverse", f"--format={fmt}"],
        capture_output=True,
        text=True,
        check=True,
    )
    commits: list[CommitInfo] = []
    for raw_rec in proc.stdout.split("\x1e"):
        rec = raw_rec.strip("\r\n")
        if not rec:
            continue
        fields = rec.split("\x1f", 5)
        if len(fields) != 6:
            raise ValueError(f"Unexpected git log record format: {fields!r}")
        short_hash, at_str, ct_str, ct_iso, subject, body = fields
        match = TASK_TRAILER_RE.search(body)
        task_id = match.group(1) if match else None
        commits.append(
            CommitInfo(
                short_hash=short_hash,
                author_ts=int(at_str),
                committer_ts=int(ct_str),
                committer_iso=ct_iso,
                subject=subject.strip(),
                task_id=task_id,
            )
        )
    return commits


def compute_sessions(commits: list[CommitInfo]) -> list[list[CommitInfo]]:
    """Group chronologically ordered commits into sessions separated by >= 2 hours."""
    if not commits:
        return []
    ordered = sorted(commits, key=lambda c: c.committer_ts)
    sessions: list[list[CommitInfo]] = [[ordered[0]]]
    for commit in ordered[1:]:
        if commit.committer_ts - sessions[-1][-1].committer_ts >= SESSION_GAP_SEC:
            sessions.append([commit])
        else:
            sessions[-1].append(commit)
    return sessions


def validate_final(commits: list[CommitInfo], sessions: list[list[CommitInfo]]) -> list[str]:
    """Return a list of failure descriptions for --final checks."""
    failures: list[str] = []
    if len(commits) < MIN_COMMITS:
        failures.append(f"Commit count {len(commits)} < {MIN_COMMITS}")

    if len(commits) < 2:
        span_sec = 0
    else:
        timestamps = [c.committer_ts for c in commits]
        span_sec = max(timestamps) - min(timestamps)
    if span_sec <= MIN_SPAN_SEC:
        failures.append(
            f"First-to-last span {timedelta(seconds=span_sec)} is not > 1 hour"
        )

    if len(sessions) < MIN_SESSIONS:
        failures.append(f"Session count {len(sessions)} < {MIN_SESSIONS}")

    for commit in commits:
        words = commit.subject.split()
        if len(words) < 3:
            failures.append(
                f"Commit {commit.short_hash} subject has < 3 words: {commit.subject!r}"
            )
        if commit.subject.lower() in GENERIC_SUBJECTS:
            failures.append(
                f"Commit {commit.short_hash} has generic subject: {commit.subject!r}"
            )
        skew = abs(commit.committer_ts - commit.author_ts)
        if skew > MAX_AUTHOR_COMMITTER_SKEW_SEC:
            failures.append(
                f"Commit {commit.short_hash} author/committer skew {skew}s > 600s"
            )

    seen_tasks = {c.task_id for c in commits if c.task_id is not None}
    missing_tasks = [t for t in PLANNED_TASK_IDS if t not in seen_tasks]
    if missing_tasks:
        failures.append(f"Missing planned task IDs: {', '.join(missing_tasks)}")

    return failures


def format_report(commits: list[CommitInfo], sessions: list[list[CommitInfo]]) -> str:
    """Format the commit history summary report."""
    lines: list[str] = []
    lines.append(f"Commits ({len(commits)}):")
    if not commits:
        lines.append("  (none)")
    else:
        for commit in commits:
            task = commit.task_id if commit.task_id is not None else "-"
            lines.append(
                f"  {commit.short_hash}  {commit.committer_iso}  [{task}]  {commit.subject}"
            )

    span_sec = (
        max(c.committer_ts for c in commits) - min(c.committer_ts for c in commits)
        if len(commits) >= 2
        else 0
    )
    lines.append(f"Span: {timedelta(seconds=span_sec)}")
    lines.append(f"Sessions (2h gap rule): {len(sessions)}")
    for idx, sess in enumerate(sessions, start=1):
        tasks_in_sess = sorted({c.task_id for c in sess if c.task_id})
        lines.append(
            f"  Session {idx}: {len(sess)} commit(s), "
            f"{sess[0].committer_iso} .. {sess[-1].committer_iso}, "
            f"tasks={tasks_in_sess or ['-']}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Inspect and validate git commit history.")
    parser.add_argument(
        "--repo",
        type=Path,
        default=REPO_ROOT,
        help="Path to the git repository (defaults to repo root).",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Enforce all final submission history requirements.",
    )
    args = parser.parse_args(argv)

    commits = read_commits(args.repo)
    sessions = compute_sessions(commits)
    print(format_report(commits, sessions))

    if args.final:
        failures = validate_final(commits, sessions)
        if failures:
            print("\nFINAL HISTORY CHECK FAILED:", file=sys.stderr)
            for reason in failures:
                print(f"  - {reason}", file=sys.stderr)
            return 1
        print("\nFINAL HISTORY CHECK PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
