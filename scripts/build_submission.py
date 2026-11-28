"""Build verified submission PDF and repository ZIP deliverables for T99."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT.parent / "submission"
REPO_URL = "https://github.com/Rao-Waleed-Nadeem/PDC-A4-23F-0628"
PDF_FILENAME = "PDC-A4-23F-0628_Submission.pdf"
ZIP_FILENAME = "PDCA4-23F-0628.zip"
ROLL_NUMBER = "23F-0628"
STUDENT_NAME = "Rao Waleed Nadeem"

EXCLUDED_TOP_AND_DIR_NAMES = frozenset({".venv", "build", "__pycache__", ".pytest_cache"})
EXCLUDED_FILE_SUFFIXES = (".pyc", ".pyo", ".o", ".tmp")

MPI_SECTIONS = (
    (
        "Program 1A — Point-to-Point Message Chain",
        "Four MPI processes form a sequential tagged message pipeline using MPI_Send and MPI_Recv: "
        "P0 initializes x = 42, P1 doubles it (84), P2 adds 10 (94), and P3 prints the final result.",
        "mpirun --oversubscribe -np 4 build/q1a_message_chain",
        ("docs/screenshots/q1a_p4_rendered.png",),
    ),
    (
        "Program 1B (Version 1) — Ring Communication with Blocking Sends",
        "Each rank r sends its rank to (r + 1) % p and receives from (r - 1 + p) % p using blocking "
        "MPI_Send and MPI_Recv with even/odd parity ordering to prevent circular wait deadlock.",
        "mpirun --oversubscribe -np 4 build/q1b_ring_blocking ; mpirun --oversubscribe -np 6 build/q1b_ring_blocking",
        (
            "docs/screenshots/q1b_p4_blocking_rendered.png",
            "docs/screenshots/q1b_p6_blocking_rendered.png",
        ),
    ),
    (
        "Program 1B (Version 2) — Ring Communication with Non-Blocking Calls",
        "Implements the identical ring topology using posted MPI_Irecv and MPI_Isend requests "
        "completed together via MPI_Waitall, producing output matching Version 1.",
        "mpirun --oversubscribe -np 4 build/q1b_ring_nonblocking ; mpirun --oversubscribe -np 6 build/q1b_ring_nonblocking",
        (
            "docs/screenshots/q1b_p4_nonblocking_rendered.png",
            "docs/screenshots/q1b_p6_nonblocking_rendered.png",
        ),
    ),
    (
        "Program 1C — Bidirectional All-to-All Exchange",
        "Every process initializes local_data[i] = rank * 10 + i and exchanges elements with every "
        "other rank j using lexicographic rank-pair ordering on MPI_Send and MPI_Recv.",
        "mpirun --oversubscribe -np 3 build/q1c_all_to_all",
        ("docs/screenshots/q1c_p3_rendered.png",),
    ),
    (
        "Program 2A — Parallel Array Sum with MPI_Scatter and MPI_Reduce",
        "Root initializes N = 1,000,000 integers (1..N), distributes equal chunks via MPI_Scatter, "
        "reduces partial sums with MPI_Reduce (MPI_SUM), verifies against N(N+1)/2, and times via MPI_Wtime().",
        "mpirun --oversubscribe -np 1|2|4 build/q2a_array_sum",
        (
            "docs/screenshots/q2a_p1_rendered.png",
            "docs/screenshots/q2a_p2_rendered.png",
            "docs/screenshots/q2a_p4_rendered.png",
        ),
    ),
    (
        "Program 2B — Distributed Prime Counter with Packed MPI_Bcast and MPI_Gather",
        "Root broadcasts [a, b] in a single 2-element MPI_Bcast, ranks count primes across balanced "
        "sub-ranges, and MPI_Gather collects per-process counts back to root for final summation.",
        "mpirun --oversubscribe -np 4 build/q2b_prime_counter 2 100000",
        ("docs/screenshots/q2b_p4_rendered.png",),
    ),
    (
        "Program 2C — Matrix-Vector Multiplication with MPI_Bcast, MPI_Scatter, and MPI_Gather",
        "Root broadcasts vector x (M = 8) via MPI_Bcast and scatters M/p rows of matrix A via MPI_Scatter; "
        "each rank computes local dot products, gathers y into root, and compares against serial multiplication.",
        "mpirun --oversubscribe -np 2 build/q2c_matvec ; mpirun --oversubscribe -np 4 build/q2c_matvec",
        (
            "docs/screenshots/q2c_p2_rendered.png",
            "docs/screenshots/q2c_p4_rendered.png",
        ),
    ),
)

FIGURES = (
    ("Figure 1: Execution Time vs Number of Processes", "figures/execution_time_vs_p.png"),
    ("Figure 2: Speedup vs Number of Processes (with Ideal Linear Reference)", "figures/speedup_vs_p.png"),
    ("Figure 3: Parallel Efficiency vs Number of Processes", "figures/efficiency_vs_p.png"),
    ("Figure 4: Total Overhead vs Number of Processes", "figures/overhead_vs_p.png"),
    ("Figure 5: Parallel Performance 2x2 Dashboard", "figures/dashboard.png"),
)

SECRET_PATTERNS = (
    re.compile(r"ghp" + r"_[A-Za-z0-9]{20,}"),
    re.compile(r"github" + r"_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA" + r"[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----"),
    re.compile(r"https?://[^/\s:@]+:[^/\s@]+@"),
)


def _git_stdout(repo: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def verify_repo_safe(repo: Path) -> None:
    """Validate non-shallow clean repository state with zero embedded secrets or credentials."""
    remote_url = _git_stdout(repo, ["remote", "get-url", "origin"]).strip()
    authority = remote_url.split("://", 1)[-1].split("/", 1)[0]
    if "@" in authority:
        raise RuntimeError(f"Origin remote URL must not embed credentials: {remote_url}")

    git_cfg_path = repo / ".git" / "config"
    if git_cfg_path.is_file():
        cfg_text = git_cfg_path.read_text(encoding="utf-8", errors="replace")
        for pat in SECRET_PATTERNS:
            if pat.search(cfg_text):
                raise RuntimeError("Credential or secret pattern detected inside .git/config")

    shallow = _git_stdout(repo, ["rev-parse", "--is-shallow-repository"]).strip()
    if shallow != "false":
        raise RuntimeError(f"Repository must not be shallow, got is-shallow={shallow!r}")

    stashes = _git_stdout(repo, ["stash", "list"]).strip()
    if stashes:
        raise RuntimeError(f"Repository must not contain stashes before packaging: {stashes}")

    tracked = _git_stdout(repo, ["ls-files"]).splitlines()
    for rel in tracked:
        fpath = repo / rel
        if not fpath.is_file():
            continue
        data = fpath.read_bytes()
        if b"\x00" in data[:4096]:
            continue
        text = data.decode("utf-8", errors="replace")
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                raise RuntimeError(f"Potential secret detected in tracked file {rel}")

    history_text = _git_stdout(repo, ["log", "-p"])
    for pat in SECRET_PATTERNS:
        if pat.search(history_text):
            raise RuntimeError("Potential secret detected in git commit history")


def _extract_metrics_block(repo: Path) -> str:
    log_text = (repo / "docs" / "evidence" / "final_run.log").read_text(encoding="utf-8")
    match = re.search(
        r"=== PERFORMANCE METRICS ===.*?=== END METRICS ===",
        log_text,
        flags=re.DOTALL,
    )
    if match is None:
        raise ValueError("Could not find PERFORMANCE METRICS block in docs/evidence/final_run.log")
    return match.group(0)


def _extract_readme_analysis_paragraphs(repo: Path) -> list[str]:
    readme_text = (repo / "README.md").read_text(encoding="utf-8")
    match = re.search(
        r"^## Analysis\s*\n(.*?)(?=^## |\Z)",
        readme_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    if match is None:
        raise ValueError("Could not find ## Analysis section in README.md")
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", match.group(1).strip()) if p.strip()]
    clean_paras: list[str] = []
    for para in raw_paras:
        if para.startswith("#") or para.startswith("|") or para.startswith("```"):
            continue
        # Flatten single newlines cleanly and normalize inline backticks for readable PDF prose.
        flat = re.sub(r"\s+", " ", para).replace("`", "")
        clean_paras.append(flat)
    if not clean_paras:
        raise ValueError("No analysis prose paragraphs extracted from README.md")
    return clean_paras


def _scaled_image(path: Path, max_w: float, max_h: float) -> RLImage:
    if not path.is_file():
        raise FileNotFoundError(f"Required image not found: {path}")
    with PILImage.open(path) as img:
        px_w, px_h = img.size
    if px_w <= 0 or px_h <= 0:
        raise ValueError(f"Invalid image dimensions {px_w}x{px_h} for {path}")
    scale = min(max_w / px_w, max_h / px_h)
    return RLImage(str(path), width=px_w * scale, height=px_h * scale)


def _draw_page_footer(canvas, doc) -> None:
    if doc.page == 1:
        return
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(doc.leftMargin, 0.4 * inch, "PDC Assignment 4 (23F-0628) — Submission Report")
    canvas.drawRightString(
        letter[0] - doc.rightMargin,
        0.4 * inch,
        f"Page {doc.page}",
    )
    canvas.restoreState()


def build_pdf(repo: Path, out_pdf: Path) -> Path:
    """Generate the submission PDF into out_pdf atomically."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".sub_", suffix=".pdf", dir=str(out_pdf.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        styles = getSampleStyleSheet()
        url_style = ParagraphStyle(
            "RepoLink",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#0366d6"),
            spaceAfter=10,
        )
        title_style = ParagraphStyle(
            "DocTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=21,
            alignment=0,
            textColor=colors.HexColor("#111827"),
            spaceAfter=6,
        )
        h2_style = ParagraphStyle(
            "SectionH2",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=colors.HexColor("#1f2937"),
            spaceBefore=12,
            spaceAfter=5,
            keepWithNext=True,
        )
        h3_style = ParagraphStyle(
            "ProgramH3",
            parent=styles["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#0f4c81"),
            spaceBefore=8,
            spaceAfter=3,
            keepWithNext=True,
        )
        body_style = ParagraphStyle(
            "BodyTextClean",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#1f2937"),
            spaceAfter=6,
        )
        cmd_style = ParagraphStyle(
            "CommandMono",
            parent=styles["Normal"],
            fontName="Courier",
            fontSize=8.3,
            leading=11,
            textColor=colors.HexColor("#111827"),
            backColor=colors.HexColor("#f3f4f6"),
            leftIndent=4,
            rightIndent=4,
            spaceAfter=5,
            keepWithNext=True,
        )
        caption_style = ParagraphStyle(
            "Caption",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.3,
            leading=11,
            textColor=colors.HexColor("#4b5563"),
            spaceAfter=6,
        )
        pre_style = ParagraphStyle(
            "MetricsMono",
            parent=styles["Code"],
            fontName="Courier",
            fontSize=7.1,
            leading=9.1,
            textColor=colors.HexColor("#111827"),
            backColor=colors.HexColor("#f9fafb"),
            borderPadding=6,
            borderColor=colors.HexColor("#d1d5db"),
            borderWidth=0.5,
        )

        margin = 0.6 * inch
        doc = SimpleDocTemplate(
            str(tmp_path),
            pagesize=letter,
            leftMargin=margin,
            rightMargin=margin,
            topMargin=0.6 * inch,
            bottomMargin=0.65 * inch,
            title=f"PDC Assignment 4 Submission ({ROLL_NUMBER})",
            author=STUDENT_NAME,
        )
        avail_w = doc.width

        story: list = []

        # Page 1, first element MUST be the clickable repository URL.
        story.append(
            Paragraph(
                f'<link href="{escape(REPO_URL)}" color="#0366d6"><u>{escape(REPO_URL)}</u></link>',
                url_style,
            )
        )
        story.append(
            Paragraph(
                "PDC Assignment 4 — Programming Using the Message-Passing Paradigm (Chapter 6)",
                title_style,
            )
        )
        story.append(Spacer(1, 4))

        meta_table = Table(
            [
                ["Student Name", STUDENT_NAME, "Roll Number", ROLL_NUMBER],
                ["Repository", "PDC-A4-23F-0628 (public)", "Marks Breakdown", "75 (3 x 25) + 1 Bonus"],
            ],
            colWidths=[1.1 * inch, 2.55 * inch, 1.25 * inch, avail_w - 4.9 * inch],
        )
        meta_table.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(meta_table)
        story.append(Spacer(1, 10))

        story.append(Paragraph("Question 1 & Question 2 — MPI C Programs & Output Captures", h2_style))
        story.append(
            Paragraph(
                "All seven C11 MPI programs build cleanly under Open MPI 4.1.6 with "
                "-std=c11 -Wall -Wextra -Wpedantic -Werror -O2 and pass PMPI trace, synchronous-send "
                "deadlock detection, and oracle checks. Because execution ran in headless WSL2 without "
                "interactive GUI screen capture, output images below carry the explicit rendered-output banner.",
                body_style,
            )
        )

        for title_txt, desc_txt, cmd_txt, shot_rels in MPI_SECTIONS:
            block = [
                Paragraph(escape(title_txt), h3_style),
                Paragraph(escape(desc_txt), body_style),
                Paragraph(escape(f"$ {cmd_txt}"), cmd_style),
            ]
            for idx, rel in enumerate(shot_rels):
                img = _scaled_image(repo / rel, max_w=avail_w, max_h=1.9 * inch)
                block.append(img)
                block.append(Paragraph(escape(f"Output capture: {rel}"), caption_style))
                if idx == 0 and len(block) > 4:
                    story.append(KeepTogether(block))
                    block = []
            if block:
                story.append(KeepTogether(block))

        story.append(PageBreak())
        story.append(Paragraph("Question 3 — Parallel Performance Analyzer (Option 3: Monte Carlo pi)", h2_style))
        story.append(
            Paragraph(
                "Selected workload: Option 3 (Monte Carlo estimation of pi with n samples in [0, 1)^2, "
                "BLOCK_SIZE = 125,000, SeedSequence base seed 230628). Three single-threaded pure-NumPy "
                "kernels were benchmarked at n = 10^7; Candidate B (SFC64, float32, preallocated in-place "
                "buffers) achieved the fastest median (0.047370s) and is used identically by both serial and "
                "multiprocessing workers.",
                body_style,
            )
        )

        env = json.loads((repo / "docs" / "evidence" / "environment.json").read_text(encoding="utf-8"))
        host = env.get("wsl_host", {}) if isinstance(env.get("wsl_host"), dict) else {}
        specs_rows = [
            ["Component", "WSL2 Execution Environment", "Windows Host"],
            [
                "OS",
                str(env.get("os", "unknown")),
                f"{host.get('os_name', 'N/A')} ({host.get('os_version', 'N/A')})".strip(),
            ],
            ["CPU Model", str(env.get("cpu_model", "unknown")), str(host.get("cpu_model", "unknown"))],
            [
                "Cores / Threads",
                f"{env.get('physical_cores')} physical / {env.get('logical_threads')} logical",
                f"{host.get('physical_cores', 'N/A')} physical / {host.get('logical_threads', 'N/A')} logical",
            ],
            [
                "Total RAM",
                f"{env.get('total_ram_gb')} GiB",
                f"{host.get('total_ram_gb', 'N/A')} GiB",
            ],
            [
                "Toolchain",
                f"Python {env.get('python_version')}, NumPy {env.get('numpy_version')}, {env.get('mpi_version')}",
                f"start_method = {env.get('multiprocessing_start_method')}",
            ],
        ]
        specs_tbl = Table(specs_rows, colWidths=[1.15 * inch, 3.35 * inch, avail_w - 4.5 * inch])
        specs_tbl.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                    ("FONTNAME", (1, 1), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(specs_tbl)
        story.append(Spacer(1, 10))

        story.append(Paragraph("Canonical Results Table & Bonus Isoefficiency Estimate", h3_style))
        metrics_block = _extract_metrics_block(repo)
        story.append(Preformatted(metrics_block, pre_style))
        story.append(Spacer(1, 10))

        fig_heading = Paragraph("Automated Performance Figures", h3_style)
        for idx, (cap_txt, fig_rel) in enumerate(FIGURES):
            max_h = 3.5 * inch if "dashboard" in fig_rel else 2.9 * inch
            fig_img = _scaled_image(repo / fig_rel, max_w=avail_w, max_h=max_h)
            group = [fig_img, Paragraph(escape(cap_txt), caption_style)]
            if idx == 0:
                group.insert(0, fig_heading)
            story.append(KeepTogether(group))

        story.append(Paragraph("Performance & Scalability Analysis (from README.md)", h2_style))
        for para_txt in _extract_readme_analysis_paragraphs(repo):
            story.append(Paragraph(escape(para_txt), body_style))

        doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)
        os.replace(tmp_path, out_pdf)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return out_pdf


def _iter_clean_repo_files(repo: Path) -> Iterable[tuple[Path, str]]:
    for dirpath, dirnames, filenames in os.walk(repo, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(repo)
        in_git = bool(rel_dir.parts and rel_dir.parts[0] == ".git")

        if not in_git:
            dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_TOP_AND_DIR_NAMES)
        else:
            dirnames[:] = sorted(dirnames)

        for fname in sorted(filenames):
            fpath = cur / fname
            if fpath.is_symlink():
                continue
            if not in_git and fname.endswith(EXCLUDED_FILE_SUFFIXES):
                continue
            if in_git and fname.endswith(".lock"):
                continue
            rel_posix = fpath.relative_to(repo).as_posix()
            yield fpath, rel_posix


def build_zip(repo: Path, out_zip: Path) -> Path:
    """Package the clean working tree plus complete .git history under PDC-A4-23F-0628/."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".sub_", suffix=".zip", dir=str(out_zip.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for fpath, rel_posix in _iter_clean_repo_files(repo):
                arcname = f"PDC-A4-23F-0628/{rel_posix}"
                zinfo = zipfile.ZipInfo.from_file(fpath, arcname=arcname)
                zinfo.compress_type = zipfile.ZIP_DEFLATED
                with fpath.open("rb") as src_handle:
                    zf.writestr(zinfo, src_handle.read())
        os.replace(tmp_path, out_zip)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return out_zip


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for building submission PDF and ZIP deliverables."""
    parser = argparse.ArgumentParser(description="Build submission PDF and ZIP archive.")
    parser.add_argument(
        "--repo",
        type=Path,
        default=REPO_ROOT,
        help="Path to the source repository (defaults to repo root).",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for deliverables (defaults to <workspace>/submission).",
    )
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    out_dir = args.dir.resolve()
    verify_repo_safe(repo)

    pdf_path = build_pdf(repo, out_dir / PDF_FILENAME)
    zip_path = build_zip(repo, out_dir / ZIP_FILENAME)
    print(f"Built PDF: {pdf_path} ({pdf_path.stat().st_size} bytes)")
    print(f"Built ZIP: {zip_path} ({zip_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
