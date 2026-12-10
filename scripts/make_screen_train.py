"""Screen-content TRAINING clips and the screen DEVELOPMENT clips (docs/PLAN_hybrid.md, amendment 1b).

Written after the test generator (make_screen_clips.py, commit 3557e76) and kept apart from its
sources: no paper, no file of this repository, no paper figure. Text comes from Python's own
standard library (the `Lib` folder of the Python install, PSF licence). The sorted list of its
top-level .py files is split by index: every tenth file (index % 10 == 0) is kept for the
development clips only. The pygments theme of the test clips (monokai) is not used.

Scenes, one per clip by seed (seed % 9), everything else drawn from that seed: a code editor, a document, typing, a terminal,
a spreadsheet, slides with charts and shapes, a web-style page, a window being dragged, and a still
screen with only the cursor moving. Motion: scrolling at 2-24 pixels per frame, typing at 2-10
characters per frame, drags, slide cuts; a mouse cursor on most clips. Several fonts, sizes and
colour themes.

Training: 80 clips of 32 frames at 30 frames/s, 40 at 1920x1080 and 40 at 1280x720, seeds 0..79;
every tenth clip (index % 10 == 0) is held out for checkpoint choice, never trained on.
Development: 4 clips of 96 frames at 1920x1080, seeds 1001..1004, from the reserved files.
RGB -> 8-bit 4:2:0 BT.709 limited range exactly like the test clips.

    python scripts/make_screen_train.py --out C:/hybrid_scratch/screen
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sysconfig
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from make_screen_clips import TO_YUV  # the test clips' exact conversion

FPS = 30
FONTS = Path("C:/Windows/Fonts")
MONO = ["consola.ttf", "cour.ttf", "lucon.ttf"]
SANS = ["arial.ttf", "segoeui.ttf", "verdana.ttf", "tahoma.ttf", "trebuc.ttf", "calibri.ttf",
        "candara.ttf", "corbel.ttf"]
SERIF = ["times.ttf", "georgia.ttf", "pala.ttf", "constan.ttf", "cambria.ttc"]
THEMES = ["default", "friendly", "vs", "xcode", "solarized-light", "solarized-dark", "github-dark",
          "one-dark", "dracula", "nord", "gruvbox-dark", "gruvbox-light", "native", "tango",
          "material", "zenburn"]
SCENES = ["code", "document", "typing", "terminal", "spreadsheet", "slides", "web", "drag",
          "cursor"]
LIB = Path(sysconfig.get_paths()["stdlib"])


def library_files(dev: bool) -> list[Path]:
    files = sorted(LIB.glob("*.py"), key=lambda p: p.name)
    return [p for i, p in enumerate(files) if (i % 10 == 0) == dev]


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), size)


def prose(rng: random.Random, files: list[Path], chars: int) -> str:
    """Docstrings and comments of random library files, as running text."""
    import ast
    out = []
    while sum(len(t) for t in out) < chars:
        source = rng.choice(files).read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        docs = [ast.get_docstring(n) for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef))]
        docs = [" ".join(d.split()) for d in docs if d and len(d) > 40]
        rng.shuffle(docs)
        out += docs[:6]
    return " ".join(out)


def wrap(draw, text: str, fnt, width: int) -> list[str]:
    lines, current = [], ""
    for word in text.split(" "):
        trial = (current + " " + word).strip()
        if draw.textlength(trial, font=fnt) > width and current:
            lines.append(current)
            current = word
        else:
            current = trial
    return lines + [current]


def colour(rng: random.Random, light: bool) -> tuple[int, int, int]:
    base = 200 if light else 20
    return tuple(min(255, max(0, base + rng.randint(-25, 40 if light else 30))) for _ in range(3))


def cursor_sprite() -> Image.Image:
    img = Image.new("RGBA", (20, 28), (0, 0, 0, 0))
    ImageDraw.Draw(img).polygon([(0, 0), (0, 22), (6, 17), (10, 26), (13, 25), (9, 16), (16, 16)],
                                fill=(255, 255, 255, 255), outline=(0, 0, 0, 255))
    return img


class Cursor:
    def __init__(self, rng: random.Random, w: int, h: int):
        self.on = rng.random() < 0.7
        self.x, self.y = rng.uniform(0, w - 20), rng.uniform(0, h - 28)
        self.vx, self.vy = rng.uniform(-14, 14), rng.uniform(-10, 10)
        self.w, self.h, self.rng, self.sprite = w, h, rng, cursor_sprite()

    def draw(self, frame: Image.Image) -> None:
        if not self.on:
            return
        if self.rng.random() < 0.1:
            self.vx, self.vy = self.rng.uniform(-14, 14), self.rng.uniform(-10, 10)
        self.x = min(max(self.x + self.vx, 0), self.w - 20)
        self.y = min(max(self.y + self.vy, 0), self.h - 28)
        frame.paste(self.sprite, (int(self.x), int(self.y)), self.sprite)


def chrome(draw, w: int, title: str, dark: bool, rng: random.Random) -> int:
    """A window title bar; returns its height."""
    bar = rng.choice([32, 36, 40])
    draw.rectangle([0, 0, w, bar], fill=(45, 45, 48) if dark else (225, 225, 228))
    draw.text((14, bar // 2 - 9), title, font=font(rng.choice(SANS), 16),
              fill=(220, 220, 220) if dark else (30, 30, 30))
    return bar


def scroll_frames(page: np.ndarray, w: int, h: int, n: int, speed: int, top: int,
                  head: np.ndarray | None) -> list[Image.Image]:
    need = top + speed * n + h
    if page.shape[0] < need:
        reps = -(-need // page.shape[0])
        page = np.concatenate([page] * reps, 0)
    frames = []
    for f in range(n):
        view = page[speed * f:speed * f + h - top]
        img = np.zeros((h, w, 3), np.uint8)
        if head is not None:
            img[:top] = head
        img[top:top + view.shape[0], :view.shape[1]] = view[:, :w]
        frames.append(Image.fromarray(img))
    return frames


def scene_code(rng, files, w, h, n):
    from pygments import highlight
    from pygments.formatters import ImageFormatter
    from pygments.lexers import PythonLexer
    theme = rng.choice(THEMES)
    code = rng.choice(files).read_text(encoding="utf-8", errors="replace")
    png = highlight(code, PythonLexer(), ImageFormatter(
        style=theme, font_name=str(FONTS / rng.choice(MONO)), font_size=rng.randint(13, 24),
        line_numbers=rng.random() < 0.8, line_pad=rng.randint(2, 6), image_pad=rng.randint(8, 30)))
    page = np.array(Image.open(io.BytesIO(png)).convert("RGB"))
    bg = page[0, 0]
    canvas = np.zeros((page.shape[0], w, 3), np.uint8)
    canvas[:] = bg
    canvas[:, :min(w, page.shape[1])] = page[:, :w]
    head = Image.new("RGB", (w, 60))
    top = chrome(ImageDraw.Draw(head), w, "editor", int(bg.mean()) < 128, rng)
    return scroll_frames(canvas, w, h, n, rng.randint(2, 24), top, np.array(head)[:top])


def scene_document(rng, files, w, h, n):
    light = rng.random() < 0.85
    paper = colour(rng, True) if light else (30, 30, 34)
    ink = (20, 20, 20) if light else (220, 220, 220)
    fnt = font(rng.choice(SERIF + SANS), rng.randint(16, 30))
    margin = rng.randint(w // 10, w // 4)
    text = prose(rng, files, 6000)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    lines = wrap(probe, text, fnt, w - 2 * margin)
    step = int(fnt.size * rng.uniform(1.3, 1.8))
    page = Image.new("RGB", (w, step * len(lines) + 200), paper)
    draw = ImageDraw.Draw(page)
    for i, t in enumerate(lines):
        draw.text((margin, 100 + i * step), t, font=fnt, fill=ink)
    return scroll_frames(np.array(page), w, h, n, rng.randint(2, 24), 0, None)


def scene_typing(rng, files, w, h, n):
    code = rng.random() < 0.5
    fnt = font(rng.choice(MONO if code else SANS + SERIF), rng.randint(16, 30))
    dark = rng.random() < 0.4
    bg, ink = ((30, 30, 30), (230, 230, 230)) if dark else (colour(rng, True), (15, 15, 15))
    text = (rng.choice(files).read_text(encoding="utf-8", errors="replace") if code
            else prose(rng, files, 3000))
    start = rng.randint(0, max(0, len(text) - 2000))
    text = text[start:start + 2000]
    speed = rng.randint(2, 10)
    blank = Image.new("RGB", (w, h), bg)
    top = chrome(ImageDraw.Draw(blank), w, "untitled", dark, rng)
    frames = []
    for f in range(n):
        img = blank.copy()
        draw = ImageDraw.Draw(img)
        shown = text[:speed * (f + 1)]
        lines = shown.split("\n") if code else wrap(draw, shown.replace("\n", " "), fnt, w - 200)
        step = int(fnt.size * 1.5)
        lines = lines[-max(1, (h - top - 80) // step):]
        for i, t in enumerate(lines):
            draw.text((100, top + 40 + i * step), t.expandtabs(4), font=fnt, fill=ink)
        frames.append(img)
    return frames


def scene_terminal(rng, files, w, h, n):
    fnt = font(rng.choice(MONO), rng.randint(14, 22))
    bg = rng.choice([(12, 12, 12), (1, 36, 86), (40, 0, 40), (0, 0, 0), (250, 250, 250)])
    ink = (20, 20, 20) if bg[0] > 128 else rng.choice([(204, 204, 204), (0, 255, 0), (255, 255, 255)])
    names = [p.stem for p in files]
    lines: list[str] = []
    frames, step = [], int(fnt.size * 1.35)
    per_frame = rng.randint(1, 4)
    for f in range(n):
        for _ in range(per_frame):
            kind = rng.random()
            if kind < 0.2:
                lines.append(f"PS C:\\work> python -m {rng.choice(names)} --{rng.choice(names)}")
            elif kind < 0.6:
                lines.append(f"{rng.randint(0, 99999):>6}  {rng.choice(names):<24} "
                             f"{rng.uniform(0, 1e4):10.3f}  {rng.choice(['ok', 'skip', 'FAIL', 'done'])}")
            else:
                lines.append(" ".join(rng.choice(names) for _ in range(rng.randint(2, 12))))
        img = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(img)
        visible = lines[-max(1, (h - 20) // step):]
        for i, t in enumerate(visible):
            draw.text((12, 10 + i * step), t, font=fnt, fill=ink)
        frames.append(img)
    return frames


def scene_spreadsheet(rng, files, w, h, n):
    fnt = font(rng.choice(SANS), rng.randint(13, 18))
    cw, ch = rng.randint(90, 160), int(fnt.size * 1.7)
    cols, rows = w // cw + 2, (h + 40 * n) // ch + 2
    page = Image.new("RGB", (w, rows * ch), (255, 255, 255))
    draw = ImageDraw.Draw(page)
    for r in range(rows):
        for c in range(cols):
            x, y = c * cw, r * ch
            draw.rectangle([x, y, x + cw, y + ch], outline=(210, 210, 210))
            if r == 0 or c == 0:
                draw.rectangle([x + 1, y + 1, x + cw - 1, y + ch - 1], fill=(235, 235, 235))
                label = chr(65 + (c - 1) % 26) if r == 0 and c else (str(r) if c == 0 and r else "")
                draw.text((x + 6, y + 3), label, font=fnt, fill=(60, 60, 60))
            elif rng.random() < 0.8:
                draw.text((x + 6, y + 3), f"{rng.uniform(-1e4, 1e5):,.2f}", font=fnt,
                          fill=(0, 0, 0) if rng.random() < 0.9 else (200, 0, 0))
    base = np.array(page)
    speed = rng.choice([0, 0, rng.randint(2, 24)])
    frames = []
    sel_r, sel_c = rng.randint(1, 10), rng.randint(1, 6)
    for f in range(n):
        img = Image.fromarray(base[speed * f:speed * f + h].copy())
        if rng.random() < 0.3:
            sel_r, sel_c = max(1, sel_r + rng.randint(-1, 1)), max(1, sel_c + rng.randint(-1, 1))
        ImageDraw.Draw(img).rectangle([sel_c * cw, sel_r * ch - speed * f, (sel_c + 1) * cw,
                                       (sel_r + 1) * ch - speed * f], outline=(16, 124, 16), width=3)
        frames.append(img)
    return frames


def random_slide(rng, files, w, h):
    bg = colour(rng, rng.random() < 0.7)
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    dark = sum(bg) < 384
    ink = (240, 240, 240) if dark else (25, 25, 25)
    title = " ".join(p.stem for p in rng.sample(files, 3)).replace("_", " ").title()
    draw.text((w // 16, h // 16), title, font=font(rng.choice(SANS), rng.randint(36, 64)), fill=ink)
    x0, y0, x1, y1 = w // 10, h // 4, w - w // 10, h - h // 8
    kind = rng.choice(["bars", "lines", "pie", "shapes", "bullets"])
    palette = [tuple(rng.randint(30, 230) for _ in range(3)) for _ in range(6)]
    if kind == "bars":
        k = rng.randint(3, 12)
        for i in range(k):
            top = rng.uniform(y0, y1 - 10)
            bw = (x1 - x0) / k
            draw.rectangle([x0 + i * bw + 4, top, x0 + (i + 1) * bw - 4, y1], fill=palette[i % 6])
        draw.line([x0, y1, x1, y1], fill=ink, width=3)
    elif kind == "lines":
        for s in range(rng.randint(1, 4)):
            pts = [(x0 + i * (x1 - x0) / 20, rng.uniform(y0, y1)) for i in range(21)]
            draw.line(pts, fill=palette[s], width=rng.randint(2, 6))
        draw.line([x0, y1, x1, y1], fill=ink, width=2)
        draw.line([x0, y0, x0, y1], fill=ink, width=2)
    elif kind == "pie":
        start = 0.0
        for i in range(rng.randint(2, 6)):
            end = start + rng.uniform(20, 120)
            draw.pieslice([w // 3, y0, w // 3 + (y1 - y0), y1], start, min(end, 360), fill=palette[i])
            start = end
    elif kind == "shapes":
        for i in range(rng.randint(3, 10)):
            a, b = rng.uniform(x0, x1), rng.uniform(y0, y1)
            box = [a, b, a + rng.uniform(40, 300), b + rng.uniform(40, 200)]
            (draw.ellipse if rng.random() < 0.5 else draw.rectangle)(box, fill=palette[i % 6])
    else:
        fnt = font(rng.choice(SANS + SERIF), rng.randint(24, 40))
        for i, t in enumerate(wrap(draw, prose(rng, files, 400), fnt, x1 - x0 - 60)[:8]):
            draw.text((x0, y0 + i * fnt.size * 1.6), "\u2022 " + t, font=fnt, fill=ink)
    return img


def scene_slides(rng, files, w, h, n):
    frames, current, left = [], None, 0
    for _ in range(n):
        if left == 0:
            current, left = random_slide(rng, files, w, h), rng.randint(8, 24)
        frames.append(current.copy())
        left -= 1
    return frames


def scene_web(rng, files, w, h, n):
    page_h = h * 4
    page = Image.new("RGB", (w, page_h), colour(rng, True))
    draw = ImageDraw.Draw(page)
    head = tuple(rng.randint(0, 120) for _ in range(3))
    draw.rectangle([0, 0, w, 70], fill=head)
    draw.text((30, 18), " ".join(p.stem for p in rng.sample(files, 2)),
              font=font(rng.choice(SANS), 30), fill=(255, 255, 255))
    fnt = font(rng.choice(SANS + SERIF), rng.randint(15, 22))
    y = 110
    while y < page_h - 300:
        if rng.random() < 0.35:
            bw, bh = rng.randint(w // 4, w // 2), rng.randint(150, 400)
            x = rng.randint(40, w - bw - 40)
            c0, c1 = np.array(colour(rng, False)), np.array(colour(rng, True))
            grad = np.linspace(0, 1, bw)[None, :, None]
            block = (c0 * (1 - grad) + c1 * grad).astype(np.uint8).repeat(bh, 0)
            page.paste(Image.fromarray(block), (x, y))
            y += bh + 30
        else:
            cols = rng.choice([1, 2, 3])
            cwid = (w - 80) // cols
            lines = 0
            for c in range(cols):
                ls = wrap(draw, prose(rng, files, 500), fnt, cwid - 40)[:12]
                for i, t in enumerate(ls):
                    draw.text((40 + c * cwid, y + i * fnt.size * 1.5), t, font=fnt, fill=(30, 30, 30))
                lines = max(lines, len(ls))
            y += int(lines * fnt.size * 1.5) + 40
    return scroll_frames(np.array(page), w, h, n, rng.randint(2, 24), 0, None)


def scene_drag(rng, files, w, h, n):
    c0, c1 = np.array(colour(rng, False)), np.array(colour(rng, rng.random() < 0.5))
    grad = np.linspace(0, 1, h)[:, None, None]
    desk = Image.fromarray((c0 * (1 - grad) + c1 * grad).astype(np.uint8).repeat(w, 1))
    ww, wh = rng.randint(w // 3, w * 2 // 3), rng.randint(h // 3, h * 2 // 3)
    inner = rng.choice([scene_document, scene_code, scene_spreadsheet])(rng, files, ww, wh, 1)[0]
    x, y = rng.uniform(0, w - ww), rng.uniform(0, h - wh)
    vx, vy = rng.uniform(-30, 30), rng.uniform(-20, 20)
    frames = []
    for _ in range(n):
        img = desk.copy()
        ImageDraw.Draw(img).rectangle([int(x) + 6, int(y) + 6, int(x) + ww + 6, int(y) + wh + 6],
                                      fill=(0, 0, 0))
        img.paste(inner, (int(x), int(y)))
        frames.append(img)
        x, y = min(max(x + vx, 0), w - ww), min(max(y + vy, 0), h - wh)
    return frames


def scene_cursor(rng, files, w, h, n):
    still = rng.choice([scene_document, scene_code, scene_web, scene_spreadsheet])(rng, files, w, h, 1)[0]
    return [still.copy() for _ in range(n)]


SCENE_FUNCS = {"code": scene_code, "document": scene_document, "typing": scene_typing,
               "terminal": scene_terminal, "spreadsheet": scene_spreadsheet,
               "slides": scene_slides, "web": scene_web, "drag": scene_drag, "cursor": scene_cursor}


def make_clip(seed: int, w: int, h: int, n: int, dev: bool) -> tuple[str, list[np.ndarray]]:
    rng = random.Random(seed)
    scene = SCENES[seed % len(SCENES)]
    frames = SCENE_FUNCS[scene](rng, library_files(dev), w, h, n)
    cursor = Cursor(rng, w, h)
    if scene == "cursor":
        cursor.on = True
    out = []
    for f in frames:
        f = f.convert("RGB")
        cursor.draw(f)
        out.append(np.array(f))
    return scene, out


def to_yuv(frames: list[np.ndarray], w: int, h: int, out: Path) -> str:
    import subprocess
    raw = b"".join(np.ascontiguousarray(f, dtype=np.uint8).tobytes() for f in frames)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                    "-vf", TO_YUV, "-pix_fmt", "yuv420p", "-f", "rawvideo", str(out)],
                   input=raw, check=True)
    return hashlib.sha256(out.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    plan = [("train", s, 1920, 1080, 32, False) for s in range(0, 40)]
    plan += [("train", s, 1280, 720, 32, False) for s in range(40, 80)]
    plan += [("dev", s, 1920, 1080, 96, True) for s in range(1001, 1005)]
    sets: dict[str, list] = {"train": [], "dev": []}
    for part, seed, w, h, n, dev in plan:
        folder = args.out / part
        folder.mkdir(parents=True, exist_ok=True)
        scene, frames = make_clip(seed, w, h, n, dev)
        name = f"screen{seed:04d}_{scene}"
        path = f"{name}_{w}x{h}_{FPS}fps_{n}f.yuv"
        digest = to_yuv(frames, w, h, folder / path)
        sets[part].append({"name": name, "path": path, "width": w, "height": h, "fps": float(FPS),
                           "frames": n, "scene": scene, "seed": seed, "sha256": digest,
                           "held_out": part == "train" and seed % 10 == 0})
        print(f"{part} {name} {w}x{h}", flush=True)
    for part, videos in sets.items():
        (args.out / part / "manifest.json").write_text(json.dumps({
            "set": f"screen_{part}", "plan": "docs/PLAN_hybrid.md amendment 1b",
            "use": ("training (held_out clips: checkpoint choice only)" if part == "train"
                    else "development only; never trained on, never in the final test"),
            "library": str(LIB), "videos": videos}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
