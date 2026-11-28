"""Render captured terminal logs to legible PNG images when screen capture is unavailable."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BANNER = "RENDERED FROM CAPTURED OUTPUT — NOT A SCREEN CAPTURE"
MONO_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in MONO_FONT_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def render_log_to_png(log_path: Path, out_path: Path, display_cmd: str | None = None) -> None:
    """Render a captured log file as a crisp dark-terminal PNG image."""
    raw_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    cmd_line = display_cmd or ""
    body_lines = raw_lines
    for idx, line in enumerate(raw_lines):
        if line.startswith("Command:") and not cmd_line:
            cmd_line = line.split(":", 1)[1].strip()
        if set(line.strip()) == {"-"} and len(line.strip()) >= 10:
            body_lines = raw_lines[idx + 1 :]
            break

    lines: list[str] = [
        f"[{BANNER}]",
        "",
    ]
    if cmd_line:
        lines.append(f"$ {cmd_line}")
    lines.extend(body_lines)

    font = _load_font(18)
    bold_font = _load_font(16)
    padding_x = 24
    padding_y = 20
    line_gap = 8

    dummy_img = Image.new("RGB", (10, 10))
    dummy_draw = ImageDraw.Draw(dummy_img)
    widths: list[int] = []
    heights: list[int] = []
    for idx, text in enumerate(lines):
        use_font = bold_font if idx == 0 else font
        bbox = dummy_draw.textbbox((0, 0), text if text else " ", font=use_font)
        widths.append(bbox[2] - bbox[0])
        heights.append(bbox[3] - bbox[1])

    img_w = max(920, max(widths, default=400) + 2 * padding_x)
    img_h = sum(heights) + max(0, len(lines) - 1) * line_gap + 2 * padding_y

    img = Image.new("RGB", (img_w, img_h), color=(24, 26, 31))
    draw = ImageDraw.Draw(img)

    y = padding_y
    for idx, text in enumerate(lines):
        if idx == 0:
            color = (255, 204, 102)
            use_font = bold_font
        elif text.startswith("$ "):
            color = (128, 212, 255)
            use_font = font
        else:
            color = (230, 234, 240)
            use_font = font
        draw.text((padding_x, y), text, font=use_font, fill=color)
        y += heights[idx] + line_gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Render captured output log to PNG.")
    parser.add_argument("--log", required=True, type=Path, help="Captured log file.")
    parser.add_argument("--out", required=True, type=Path, help="Output PNG path.")
    parser.add_argument("--cmd", default=None, help="Display command line at top.")
    args = parser.parse_args(argv)
    render_log_to_png(args.log, args.out, display_cmd=args.cmd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
