"""POST /press_button: raw pad input fallback. Taps one button or a short sequence (<= 8) via BB_PAD_FILE.
Body: {"buttons": "cross down"} or {"buttons": ["cross", "down"]}. Names are validated against menu.BUTTONS.
Timing matches tools/pad.sh (0.15 s hold / 0.35 s gap, stretched on a slow game via BB_FRAME_LOG fps).
Holds MENU_LOCK so it never interleaves with menu/interact taps. ok=True means every press was written to the pad
file AND the game's menu state was read back afterwards; it does not claim the game reacted (check a screenshot)."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # tools/bbapi
sys.path.insert(0, HERE)
import menu  # noqa: E402  (Pad, MENU_LOCK, BUTTONS)
import menu_screen  # noqa: E402

MAX_PRESSES = 8
HOLD, GAP = 0.15, 0.35
MAX_TIME = 1.0


def _timing():
    """Same rule as tools/pad.sh: a tap spans >= 2.5 frames at the game's fps (BB_FRAME_LOG perf.jsonl)."""
    hold, gap = HOLD, GAP
    path = os.environ.get("BB_FRAME_LOG")
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 2048))
            lines = f.read().decode("utf-8", "replace").splitlines()
        fps = None
        for line in reversed(lines):
            if '"sec"' in line:
                fps = float(json.loads(line).get("fps", 0) or 0)
                break
        if fps and fps > 0:
            hold = min(MAX_TIME, max(HOLD, 2.5 / fps))
            gap = min(MAX_TIME, max(GAP, 2.5 / fps))
    except (OSError, ValueError, TypeError):
        pass
    return hold, gap


def _parse(raw):
    if isinstance(raw, str):  # server.py stringifies JSON body values: '["a", "b"]' arrives as "['a', 'b']"
        return raw.translate(str.maketrans("[]'\",", "     ")).split()
    if isinstance(raw, list) and all(isinstance(b, str) for b in raw):
        return list(raw)
    return None


def press_button(q, srv):
    seq = _parse(q.get("buttons"))
    if seq is None or not seq:
        return {"ok": False, "error": "buttons must be a non-empty string or list of names",
                "valid": sorted(menu.BUTTONS)}
    if len(seq) > MAX_PRESSES:
        return {"ok": False, "error": f"too many presses: {len(seq)} > {MAX_PRESSES}"}
    bad = [b for b in seq if b not in menu.BUTTONS]
    if bad:
        return {"ok": False, "error": "invalid button", "bad": bad, "valid": sorted(menu.BUTTONS)}
    if not menu.MENU_LOCK.acquire(blocking=False):
        return {"ok": False, "error": "busy: another menu or button tool is running"}
    try:
        hold, gap = _timing()
        pad = menu.Pad()
        for b in seq:
            pad.tap(b, hold=hold, gap=gap)
        base = srv.S.get("base")
        after = menu_screen.menu_open(base) if base else None
        return {"ok": True, "sent": seq, "menu_open": after}
    except (OSError, ValueError) as e:
        return {"ok": False, "error": f"pad write failed: {e}"}
    finally:
        menu.MENU_LOCK.release()


def _mock(q):
    seq = _parse(q.get("buttons")) or []
    bad = [b for b in seq if b not in menu.BUTTONS]
    if not seq or bad or len(seq) > MAX_PRESSES:
        return {"ok": False, "error": "invalid button or sequence", "bad": bad, "valid": sorted(menu.BUTTONS)}
    return {"ok": True, "sent": seq, "menu_open": False}


ROUTES = {("POST", "/press_button"): press_button}
MOCK = {("POST", "/press_button"): _mock}
