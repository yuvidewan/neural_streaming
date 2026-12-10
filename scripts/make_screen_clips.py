"""The four generated screen-sharing TEST clips of docs/PLAN_fair_eval.md, amendment 1, check C.

Test material only: never trained on, never used for a choice. docs/PLAN_hybrid.md amendment 1b
requires this script to be committed before the training generator (make_screen_train.py), so
the training clips can be kept apart from these sources.

Each clip is 1920x1080, 30 frames/s, 96 frames, rendered in RGB, then converted to 8-bit 4:2:0
BT.709 limited range with ffmpeg ('scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+
accurate_rnd+full_chroma_int'):
  1. paper_scroll:  the pages of this project's paper PDF, scrolling down at 12 pixels per frame;
  2. code_scroll:   a source file of this repository with syntax colouring, scrolling at 8 pixels
                    per frame;
  3. slides:        slides made from the paper's figures and tables, changing every 60 frames;
  4. typing:        text typed onto a blank editor-like page at 6 characters per frame.
The inputs are pinned: the PDF by its SHA-256, the source file by a git commit, the fonts by
their SHA-256 (all written to the manifest).

    python scripts/make_screen_clips.py --out C:/fair_scratch/screen_test
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
W, H, FPS, FRAMES = 1920, 1080, 30, 96
PDF = REPO / "docs/research_paper/Research_Paper_NCC2027_camera_ready.pdf"
PDF_SHA256 = "5cf6086663d85c7121687b8047877652cafcb913ccffb26a41134a5eca12271c"
CODE_COMMIT, CODE_PATH = "3916fea", "src/nvc/evaluation/fair.py"
FONTS = Path("C:/Windows/Fonts")
CODE_FONT, TEXT_FONT, TITLE_FONT = FONTS / "consola.ttf", FONTS / "calibri.ttf", FONTS / "calibrib.ttf"
TO_YUV = "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def to_yuv(frames: list[np.ndarray], out: Path) -> str:
    raw = b"".join(np.ascontiguousarray(f, dtype=np.uint8).tobytes() for f in frames)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                    "-vf", TO_YUV, "-pix_fmt", "yuv420p", "-f", "rawvideo", str(out)],
                   input=raw, check=True)
    return sha256(out)


def pdf_document():
    if sha256(PDF) != PDF_SHA256:
        raise SystemExit(f"{PDF} is not the pinned version")
    import pymupdf
    return pymupdf.open(PDF)


def paper_scroll() -> list[np.ndarray]:
    """Pages at 150 dpi, centred on a grey viewer background, 16 px apart."""
    doc = pdf_document()
    pages = [np.array(Image.open(io.BytesIO(p.get_pixmap(dpi=150).tobytes("png"))).convert("RGB"))
             for p in doc]
    gap = 16
    width = max(p.shape[1] for p in pages)
    height = gap + sum(p.shape[0] + gap for p in pages)
    canvas = np.full((max(height, H + 12 * FRAMES), W, 3), 128, np.uint8)
    y = gap
    for p in pages:
        x = (W - p.shape[1]) // 2
        canvas[y:y + p.shape[0], x:x + p.shape[1]] = p
        y += p.shape[0] + gap
    del width
    return [canvas[12 * f:12 * f + H] for f in range(FRAMES)]


def code_scroll() -> list[np.ndarray]:
    """The pinned source file, coloured by pygments (monokai), Consolas 20 px, line numbers."""
    from pygments import highlight
    from pygments.formatters import ImageFormatter
    from pygments.lexers import PythonLexer
    code = subprocess.run(["git", "-C", str(REPO), "show", f"{CODE_COMMIT}:{CODE_PATH}"],
                          capture_output=True, check=True).stdout.decode("utf-8")
    png = highlight(code, PythonLexer(), ImageFormatter(
        style="monokai", font_name=str(CODE_FONT), font_size=20, line_numbers=True,
        line_pad=4, image_pad=24))
    page = np.array(Image.open(io.BytesIO(png)).convert("RGB"))
    canvas = np.zeros((max(page.shape[0], H + 8 * FRAMES), W, 3), np.uint8)
    canvas[:] = page[0, 0]                       # the theme's background
    w = min(W, page.shape[1])
    canvas[:page.shape[0], :w] = page[:, :w]
    return [canvas[8 * f:8 * f + H] for f in range(FRAMES)]


def slides() -> list[np.ndarray]:
    """Figures (embedded images) and tables of the PDF in document order, one per slide."""
    doc = pdf_document()
    items = []
    for number, page in enumerate(doc):
        for image in page.get_images(full=True):
            for rect in page.get_image_rects(image[0]):
                items.append((number, rect.y0, rect.x0, "Figure", page, rect))
        for table in page.find_tables().tables:
            r = table.bbox
            items.append((number, r[1], r[0], "Table", page, r))
    items.sort(key=lambda t: t[:3])
    title_font = ImageFont.truetype(str(TITLE_FONT), 56)
    rendered, counts = [], {"Figure": 0, "Table": 0}
    for _, _, _, kind, page, rect in items:
        counts[kind] += 1
        import pymupdf
        pix = page.get_pixmap(dpi=300, clip=pymupdf.Rect(rect))
        content = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        slide = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(slide)
        draw.rectangle([0, 0, W, 120], fill=(31, 56, 100))
        draw.text((64, 30), f"{kind} {counts[kind]}", font=title_font, fill=(255, 255, 255))
        scale = min((W - 160) / content.width, (H - 220) / content.height)
        size = (round(content.width * scale), round(content.height * scale))
        content = content.resize(size, Image.Resampling.LANCZOS)
        slide.paste(content, ((W - size[0]) // 2, 120 + (H - 120 - size[1]) // 2))
        rendered.append(np.array(slide))
    return [rendered[(f // 60) % len(rendered)] for f in range(FRAMES)]


def abstract_text() -> str:
    text = pdf_document()[0].get_text()
    start = text.index("Abstract") + len("Abstract")
    while not text[start].isalpha():
        start += 1
    return " ".join(text[start:].split())


def typing() -> list[np.ndarray]:
    """The paper's abstract typed at 6 characters per frame, Calibri 30 px, a caret at the end."""
    text = abstract_text()[:6 * FRAMES]
    font = ImageFont.truetype(str(TEXT_FONT), 30)
    left, top, width, line = 160, 140, W - 320, 42
    frames = []
    for f in range(FRAMES):
        shown = text[:6 * (f + 1)]
        img = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, W, 64], fill=(240, 240, 240))
        draw.line([0, 64, W, 64], fill=(200, 200, 200), width=2)
        lines, current = [], ""
        for word in shown.split(" "):
            trial = (current + " " + word).strip()
            if draw.textlength(trial, font=font) > width and current:
                lines.append(current)
                current = word
            else:
                current = trial
        lines.append(current)
        for i, t in enumerate(lines):
            draw.text((left, top + i * line), t, font=font, fill=(20, 20, 20))
        x = left + draw.textlength(lines[-1], font=font) + 2
        y = top + (len(lines) - 1) * line
        draw.line([x, y + 4, x, y + 36], fill=(20, 20, 20), width=2)
        frames.append(np.array(img))
    return frames


CLIPS = {"paper_scroll": paper_scroll, "code_scroll": code_scroll, "slides": slides,
         "typing": typing}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    videos = []
    for name, make in CLIPS.items():
        frames = make()
        assert len(frames) == FRAMES and all(f.shape == (H, W, 3) for f in frames), name
        path = f"{name}_{W}x{H}_{FPS}fps_{FRAMES}f.yuv"
        digest = to_yuv(frames, args.out / path)
        videos.append({"name": name, "path": path, "width": W, "height": H, "fps": float(FPS),
                       "frames": FRAMES, "sha256": digest})
        print(f"{name}: {digest[:16]}", flush=True)
    manifest = {"set": "screen_test", "plan": "docs/PLAN_fair_eval.md amendment 1, check C",
                "use": "final test only; never trained on, never used for a choice",
                "preparation": f"rendered in RGB, then '{TO_YUV}' to yuv420p",
                "inputs": {"pdf": {"path": str(PDF.relative_to(REPO)), "sha256": PDF_SHA256},
                           "code": {"commit": CODE_COMMIT, "path": CODE_PATH},
                           "fonts": {p.name: sha256(p) for p in (CODE_FONT, TEXT_FONT, TITLE_FONT)}},
                "videos": videos}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
