"""Final verification tests for submission PDF, ZIP archive, git sync, and history (T99)."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_submission  # noqa: E402
import check_history  # noqa: E402

pytestmark = pytest.mark.final

REQUIRED_SCREENSHOTS = tuple(rel for _, _, _, rels in build_submission.MPI_SECTIONS for rel in rels)
REQUIRED_FIGURES = tuple(rel for _, rel in build_submission.FIGURES)


def _submission_dir() -> Path:
    override = os.environ.get("PDC_SUBMISSION_DIR")
    return Path(override).resolve() if override else build_submission.DEFAULT_OUT_DIR


def _pdf_path() -> Path:
    return _submission_dir() / build_submission.PDF_FILENAME


def _zip_path() -> Path:
    return _submission_dir() / build_submission.ZIP_FILENAME


def _git_out(repo: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def test_pdf_link_first() -> None:
    """Page 1 extracted text starts with the repository URL and carries a clickable link."""
    pdf_path = _pdf_path()
    assert pdf_path.is_file(), f"Missing submission PDF: {pdf_path}"

    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) >= 1, "Submission PDF has zero pages"

    page1 = reader.pages[0]
    first_text = (page1.extract_text() or "").lstrip()
    assert first_text.startswith(build_submission.REPO_URL), (
        f"Page 1 extracted text must start with {build_submission.REPO_URL!r}, got prefix {first_text[:120]!r}"
    )

    annots = page1.get("/Annots") or []
    uris = []
    for ref in annots:
        obj = ref.get_object()
        action = obj.get("/A")
        if action and "/URI" in action:
            uris.append(str(action["/URI"]))
    assert build_submission.REPO_URL in uris, f"Clickable repository link missing from Page 1 annotations: {uris}"


def test_pdf_images() -> None:
    """Submission PDF embeds all required screenshots, all five figures, metrics table, and analysis."""
    pdf_path = _pdf_path()
    assert pdf_path.is_file(), f"Missing submission PDF: {pdf_path}"

    reader = PdfReader(str(pdf_path))
    total_images = sum(len(page.images) for page in reader.pages)
    expected_image_count = len(REQUIRED_SCREENSHOTS) + len(REQUIRED_FIGURES)
    assert total_images == expected_image_count, (
        f"Expected {expected_image_count} embedded images (12 screenshots + 5 figures), found {total_images}"
    )

    full_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    norm_text = re.sub(r"\s+", " ", full_text)
    for rel in (*REQUIRED_SCREENSHOTS, "=== PERFORMANCE METRICS ===", "=== END METRICS ===", build_submission.ROLL_NUMBER):
        assert rel in full_text, f"Expected reference {rel!r} missing from PDF text"
    for para in build_submission._extract_readme_analysis_paragraphs(REPO_ROOT):
        snippet = para[:80]
        assert snippet in norm_text, f"Analysis snippet {snippet!r} missing from PDF"


def test_zip_name_and_git() -> None:
    """ZIP archive has exact name and wraps working tree + .git/HEAD under PDC-A4-23F-0628/."""
    zip_path = _zip_path()
    assert zip_path.is_file(), f"Missing submission ZIP: {zip_path}"
    assert zip_path.name == "PDCA4-23F-0628.zip"

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
    assert names, "Submission ZIP is empty"
    assert all(name.startswith("PDC-A4-23F-0628/") for name in names), (
        "Every ZIP entry must live under top-level PDC-A4-23F-0628/"
    )
    assert "PDC-A4-23F-0628/.git/HEAD" in names, "Missing PDC-A4-23F-0628/.git/HEAD in ZIP"


def test_zip_integrity(tmp_path: Path) -> None:
    """Extracted ZIP repository passes git fsck, matches source HEAD and commit count, and is clean."""
    zip_path = _zip_path()
    assert zip_path.is_file(), f"Missing submission ZIP: {zip_path}"

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_path)

    extracted_repo = tmp_path / "PDC-A4-23F-0628"
    assert (extracted_repo / ".git").is_dir()

    fsck = subprocess.run(
        ["git", "-C", str(extracted_repo), "fsck", "--full"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fsck.returncode == 0, f"git fsck failed on extracted ZIP repo:\n{fsck.stdout}\n{fsck.stderr}"

    src_head = _git_out(REPO_ROOT, ["rev-parse", "HEAD"])
    zip_head = _git_out(extracted_repo, ["rev-parse", "HEAD"])
    assert zip_head == src_head

    src_count = _git_out(REPO_ROOT, ["rev-list", "--count", "HEAD"])
    zip_count = _git_out(extracted_repo, ["rev-list", "--count", "HEAD"])
    assert zip_count == src_count

    zip_status = _git_out(extracted_repo, ["status", "--porcelain"])
    assert zip_status == "", f"Extracted ZIP repository is not clean:\n{zip_status}"


def test_zip_clean() -> None:
    """ZIP archive excludes virtualenvs, build outputs, caches, temp files, and credentials."""
    zip_path = _zip_path()
    assert zip_path.is_file(), f"Missing submission ZIP: {zip_path}"

    forbidden_segments = ("/.venv/", "/build/", "/__pycache__/", "/.pytest_cache/")
    forbidden_suffixes = (".tmp", ".pyc", ".pyo", ".o")

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        for name in names:
            assert not any(seg in name for seg in forbidden_segments), f"Excluded dir in ZIP: {name}"
            assert not name.endswith(forbidden_suffixes), f"Excluded file type in ZIP: {name}"

        cfg_data = zf.read("PDC-A4-23F-0628/.git/config").decode("utf-8", errors="replace")
        for pat in build_submission.SECRET_PATTERNS:
            assert pat.search(cfg_data) is None, "Credential/secret found in ZIP .git/config"


def test_history_final() -> None:
    """Commit history satisfies all --final assignment rules (count, span, sessions >= 3, trailers)."""
    commits = check_history.read_commits(REPO_ROOT)
    sessions = check_history.compute_sessions(commits)
    failures = check_history.validate_final(commits, sessions)
    assert not failures, "check_history --final failed:\n" + "\n".join(f"- {f}" for f in failures)


def test_synced() -> None:
    """Local HEAD equals origin/main and working tree has zero uncommitted changes."""
    subprocess.run(
        ["git", "-C", str(REPO_ROOT), "fetch", "origin"],
        capture_output=True,
        text=True,
        check=True,
    )
    head = _git_out(REPO_ROOT, ["rev-parse", "HEAD"])
    remote = _git_out(REPO_ROOT, ["rev-parse", "origin/main"])
    assert head == remote, f"Local HEAD {head} does not match origin/main {remote}"

    status = _git_out(REPO_ROOT, ["status", "--porcelain"])
    assert status == "", f"Working tree must be clean:\n{status}"
