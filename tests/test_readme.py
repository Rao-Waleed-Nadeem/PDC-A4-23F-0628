"""Documentation and repository layout verification tests for README.md (T03D)."""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import metrics  # noqa: E402

pytestmark = pytest.mark.docs

EXPECTED_FIGURES = (
    "figures/execution_time_vs_p.png",
    "figures/speedup_vs_p.png",
    "figures/efficiency_vs_p.png",
    "figures/overhead_vs_p.png",
    "figures/dashboard.png",
)

EXPECTED_SCREENSHOTS = (
    "docs/screenshots/q1a_p4_rendered.png",
    "docs/screenshots/q1b_p4_blocking_rendered.png",
    "docs/screenshots/q1b_p4_nonblocking_rendered.png",
    "docs/screenshots/q1b_p6_blocking_rendered.png",
    "docs/screenshots/q1b_p6_nonblocking_rendered.png",
    "docs/screenshots/q1c_p3_rendered.png",
    "docs/screenshots/q2a_p1_rendered.png",
    "docs/screenshots/q2a_p2_rendered.png",
    "docs/screenshots/q2a_p4_rendered.png",
    "docs/screenshots/q2b_p4_rendered.png",
    "docs/screenshots/q2c_p2_rendered.png",
    "docs/screenshots/q2c_p4_rendered.png",
)

REQUIRED_PROJECT_ITEMS = (
    "src/main.py",
    "src/metrics.py",
    "src/plot.py",
    "src/workload.py",
    "src/mpi/Makefile",
    "src/mpi/mpi_check.h",
    "src/mpi/q1a_message_chain.c",
    "src/mpi/q1b_ring_blocking.c",
    "src/mpi/q1b_ring_nonblocking.c",
    "src/mpi/q1c_all_to_all.c",
    "src/mpi/q2a_array_sum.c",
    "src/mpi/q2b_prime_counter.c",
    "src/mpi/q2c_matvec.c",
    "results/raw_timings.csv",
    "results/metrics.csv",
    "README.md",
    "requirements.txt",
    ".gitignore",
    "pytest.ini",
    "tests/conftest.py",
    "tests/mpi_helpers.py",
    "tests/pmpi_shim.c",
    "tests/test_readme.py",
    "scripts/capture_output.py",
    "scripts/collect_specs.py",
    "scripts/check_history.py",
    "docs/evidence/environment.json",
    "docs/evidence/final_run.log",
) + EXPECTED_FIGURES + EXPECTED_SCREENSHOTS


def _read_readme() -> str:
    path = REPO_ROOT / "README.md"
    assert path.is_file(), "README.md does not exist"
    return path.read_text(encoding="utf-8")


def _extract_metrics_block(text: str) -> str:
    match = re.search(
        r"=== PERFORMANCE METRICS ===.*?=== END METRICS ===",
        text,
        flags=re.DOTALL,
    )
    assert match is not None, "Could not locate PERFORMANCE METRICS .. END METRICS block"
    return match.group(0)


def _extract_readme_results_fence(readme_text: str) -> str:
    match = re.search(
        r"## Results Table.*?```text\n(.*?)\n```",
        readme_text,
        flags=re.DOTALL,
    )
    assert match is not None, "Missing ```text fenced results table under ## Results Table"
    return match.group(1)


def _extract_analysis_prose(readme_text: str) -> str:
    match = re.search(
        r"^## Analysis\s*\n(.*?)(?=^## |\Z)",
        readme_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match is not None, "Missing ## Analysis section"
    body = re.sub(r"```.*?```", " ", match.group(1), flags=re.DOTALL)
    lines = [
        line
        for line in body.splitlines()
        if line.strip() and not line.strip().startswith("#") and not line.strip().startswith("|")
    ]
    return "\n".join(lines)


def _git_tracked_files() -> set[str]:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    )
    return set(proc.stdout.splitlines())


def test_sections() -> None:
    """README includes required title, description, workload option, install, run, specs, results, figures, and analysis."""
    text = _read_readme()
    assert text.startswith("# PDC Assignment 4"), "Missing main title"
    for required_substring in (
        "Option 3: Monte-Carlo estimation of",
        "pip install -r requirements.txt",
        "python src/main.py",
        "make -C src/mpi all",
        "## Chosen Workload",
        "## Machine Specifications",
        "## Installation",
        "## Quick Start",
        "## MPI Programs",
        "## Benchmark Method",
        "## Results Table",
        "## Figures",
        "## Analysis",
        "## Repository Structure",
        "## Testing",
        "## Limitations",
    ):
        assert required_substring in text, f"Missing required section/content: {required_substring}"


def test_specs_match() -> None:
    """Machine specifications reported in README match docs/evidence/environment.json."""
    env = json.loads((REPO_ROOT / "docs" / "evidence" / "environment.json").read_text(encoding="utf-8"))
    text = _read_readme()
    specs_match = re.search(
        r"^## Machine Specifications\s*\n(.*?)(?=^## |\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert specs_match is not None, "Missing ## Machine Specifications section"
    section = specs_match.group(1)

    for expected in (
        str(env["cpu_model"]),
        str(env["physical_cores"]),
        str(env["logical_threads"]),
        str(env["total_ram_gb"]),
        str(env["os"]),
        str(env["python_version"]),
        str(env["numpy_version"]),
        str(env["mpi_version"]),
        str(env["multiprocessing_start_method"]),
    ):
        assert expected in section, f"Spec {expected!r} missing from README Machine Specifications"

    if env.get("virtualization_wsl") and isinstance(env.get("wsl_host"), dict):
        host = env["wsl_host"]
        for expected_host in (
            str(host["os_name"]),
            str(host["os_version"]),
            str(host["total_ram_gb"]),
        ):
            assert expected_host in section, f"WSL host spec {expected_host!r} missing from README"


def test_results_table_verbatim() -> None:
    """Fenced Results Table block in README matches docs/evidence/final_run.log byte for byte."""
    log_text = (REPO_ROOT / "docs" / "evidence" / "final_run.log").read_text(encoding="utf-8")
    readme_text = _read_readme()
    log_block = _extract_metrics_block(log_text)
    readme_block = _extract_readme_results_fence(readme_text)
    assert readme_block == log_block, "README Results Table does not match final_run.log byte for byte"


def test_table_matches_csv() -> None:
    """metrics.format_table() computed from committed CSVs matches the README table byte for byte."""
    readme_block = _extract_readme_results_fence(_read_readme())
    rows = metrics.load_timings(REPO_ROOT / "results" / "raw_timings.csv", expected_runs=5)
    computed_records = metrics.compute_metrics(metrics.median_times(rows))
    assert metrics.format_table(computed_records) == readme_block

    with (REPO_ROOT / "results" / "metrics.csv").open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == len(computed_records) == 12
    csv_records: list[metrics.MetricRecord] = []
    for row in csv_rows:
        sf = None if row["serial_fraction"] == "" else float(row["serial_fraction"])
        csv_records.append(
            metrics.MetricRecord(
                workload=row["workload"],
                n=int(row["n"]),
                p=int(row["p"]),
                t_s=float(row["T_S"]),
                t_p=float(row["T_P"]),
                speedup=float(row["speedup"]),
                efficiency=float(row["efficiency"]),
                cost=float(row["cost"]),
                total_overhead=float(row["total_overhead"]),
                serial_fraction=sf,
            )
        )
    assert metrics.format_table(csv_records) == readme_block


def test_figures_embedded() -> None:
    """All five figures (and MPI screenshots) are embedded via exact-case existing relative links."""
    text = _read_readme()
    tracked = _git_tracked_files()

    img_links = re.findall(r"!\[[^\]]+\]\(([^)]+)\)", text)
    assert set(EXPECTED_FIGURES).issubset(set(img_links)), (
        f"Missing embedded figure links: {set(EXPECTED_FIGURES) - set(img_links)}"
    )
    for fig_rel in EXPECTED_FIGURES:
        assert (REPO_ROOT / fig_rel).is_file(), f"Figure file missing on disk: {fig_rel}"
        assert fig_rel in tracked, f"Figure file is not git-tracked: {fig_rel}"

    for shot_rel in EXPECTED_SCREENSHOTS:
        assert f"({shot_rel})" in text, f"Screenshot link missing from README: {shot_rel}"
        assert (REPO_ROOT / shot_rel).is_file(), f"Screenshot missing on disk: {shot_rel}"
        assert shot_rel in tracked, f"Screenshot is not git-tracked: {shot_rel}"


def test_analysis_length() -> None:
    """Analysis section contains at least 250 words of prose excluding headings, tables, and code."""
    prose = _extract_analysis_prose(_read_readme())
    words = prose.split()
    assert len(words) >= 250, f"Analysis prose too short: {len(words)} words (< 250)"


def test_analysis_terms() -> None:
    """Analysis section covers required PDC scalability and performance terminology."""
    prose = _extract_analysis_prose(_read_readme())
    prose_lower = prose.lower()
    for term in (
        "overhead",
        "efficiency",
        "speedup",
        "scalab",
        "parallel fraction",
        "serial fraction",
        "amdahl",
    ):
        assert term in prose_lower, f"Required PDC term {term!r} missing from ## Analysis"


def test_no_placeholders() -> None:
    """README contains no unresolved placeholders, filler text, or stub markers."""
    text = _read_readme()
    for pattern in (
        r"\bTODO\b",
        r"\bTBD\b",
        r"\bFIXME\b",
        r"\blorem\b",
        r"Work in progress:",
        r"<(?:\.\.\.|[A-Za-z_][^>\n]{0,40})>",
    ):
        match = re.search(pattern, text, flags=re.IGNORECASE)
        assert match is None, f"Found placeholder/template match {match.group(0)!r} in README.md"


def test_required_layout() -> None:
    """Repository contains all required PROJECT_STRUCTURE.md files and documents layout in README."""
    text = _read_readme()
    assert "## Repository Structure" in text
    for name in ("main.py", "metrics.py", "plot.py", "raw_timings.csv", "metrics.csv", "figures/", "README.md", "requirements.txt"):
        assert name in text, f"{name} missing from README Repository Structure"
    missing = [rel for rel in REQUIRED_PROJECT_ITEMS if not (REPO_ROOT / rel).is_file()]
    assert not missing, f"Missing required repository items: {missing}"
