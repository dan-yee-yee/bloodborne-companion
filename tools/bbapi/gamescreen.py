#!/usr/bin/env python3
"""Canonical game picture: the game's 16:9 image only, scaled to exactly 1920x1080, whatever the window size.
Why: window shadow, title bar and letterbox move when the window is resized, so fixed pixel coordinates break.
shot() captures the window (tools/game_shot.sh --game) and crops it to that picture. UI coordinates in the other
modules (prompts.py, menu code) are in this 1920x1080 space.
CLI: python3 gamescreen.py rect PX_W PX_H WIN_W_PT FULLSCREEN(0|1)  -> "x y w h"
"""
import os
import subprocess
import sys
import tempfile

W, H = 1920, 1080
TITLE_PT = 28  # macOS title bar height in points
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SHOT = os.path.join(ROOT, "tools", "game_shot.sh")


def picture_rect(px_w, px_h, win_w_pt, fullscreen=False):
    """(x, y, w, h) in pixels of the largest centred 16:9 area below the title bar."""
    scale = px_w / win_w_pt
    title = 0 if fullscreen else round(TITLE_PT * scale)
    avail = px_h - title
    if px_w * H <= avail * W:  # box narrower than 16:9: width is the limit (letterbox)
        w = px_w
        h = min(avail, round(px_w * H / W))
    else:  # box wider than 16:9: height is the limit (pillarbox)
        h = avail
        w = min(px_w, round(avail * W / H))
    return (px_w - w) // 2, title + (avail - h) // 2, w, h


def shot(path=None):
    """Capture the game picture (no shadow, cropped to 16:9, 1920x1080). Returns the PNG path."""
    path = path or os.path.join(tempfile.gettempdir(),
                                f"bb_game_{os.environ.get('BB_INSTANCE', '0')}_{os.environ.get('BB_API_PORT', 'main')}.png")
    if os.path.exists(path):
        os.remove(path)
    try:
        r = subprocess.run([SHOT, path, "--game"], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError("screenshot failed: timeout") from e
    if r.returncode != 0 or not os.path.exists(path):
        raise RuntimeError("screenshot failed: " + (r.stderr or r.stdout).strip())
    return path


def ocr_bin():
    p = os.path.join(ROOT, "tools", "bin", "bb_ocr")
    if os.path.exists(p):
        return p
    try:  # worktrees do not carry untracked binaries: use the main checkout's copy
        common = subprocess.run(["git", "-C", HERE, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, timeout=5).stdout.strip()
        alt = os.path.join(os.path.dirname(common), "tools", "bin", "bb_ocr")
        if common and os.path.exists(alt):
            return alt
    except Exception:  # noqa: BLE001
        pass
    return p


def _ocr(args):
    try:
        r = subprocess.run([ocr_bin(), *args], capture_output=True, text=True, timeout=30)
    except OSError as e:
        raise RuntimeError(f"bb_ocr missing or not runnable: {e}") from e
    if r.returncode != 0:
        raise RuntimeError("bb_ocr failed: " + (r.stderr or r.stdout).strip())
    return r.stdout


def boxes(path):
    """OCR text boxes: [{"x","y","w","h","text"}]."""
    res = []
    for line in _ocr([path]).splitlines():
        p = line.split(" ", 4)
        if len(p) == 5:
            x, y, w, h = (int(v) for v in p[:4])
            res.append({"x": x, "y": y, "w": w, "h": h, "text": p[4].strip()})
    return res


def lum(path, rects):
    """Mean luminance per rect (x, y, w, h), one float each."""
    args = [f"{round(x)},{round(y)},{max(1, round(w))},{max(1, round(h))}" for x, y, w, h in rects]
    vals = [float(v) for v in _ocr([path, "--lum", *args]).split()]
    if len(vals) != len(rects):
        raise RuntimeError(f"bb_ocr --lum returned {len(vals)} values for {len(rects)} rects")
    return vals


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "rect":
        print(*picture_rect(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5] == "1"))
    else:
        sys.exit("usage: gamescreen.py rect PX_W PX_H WIN_W_PT FULLSCREEN(0|1)")
