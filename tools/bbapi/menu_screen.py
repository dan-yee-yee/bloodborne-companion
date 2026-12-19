"""Menu state reader: memory (is a menu open) + screenshot (which screen, cursor, highlighted item). Read-only.

Sources / confidence:
- Menu root `[image+0x5562870]`, `+0xA88` = active menu step (0 = no menu open). bb-tools `RemoteMenus.cs`;
  OURS-VERIFIED 2026-12-05 (0 in the world, non-zero with the Options menu open; new step object per open;
  step vtable image+0x539CAD0 for the whole Options menu incl. its lists).
- Cursor / highlighted item: NOT found in memory. Both come from the screenshot: gold highlight luminance + Apple
  Vision OCR (tools/bin/bb_ocr, via gamescreen). All coordinates are in the 1920x1080 game picture (gamescreen.shot).
  Measured 2026-12-14 on the sample PNGs (grid_*, list_*, cmd_*, opt_*). OURS-VERIFIED on those samples.
"""
import os
import re
import sys
import time
import difflib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import bbmem  # noqa: E402
import gamescreen  # noqa: E402

IMAGE = 0x800000000
MENU_ROOT = 0x5562870
STEP_OFF = 0xA88
OCR_BIN = gamescreen.ocr_bin()

# Options grid: cell centres (x per column, y per row). Cells are 84 px squares; the frame is a bright ring at radius
# 39-43 from the centre. Row 0 has 3 cells, row 3 has 6 (Quick items).
GRID_X = (480, 569, 658, 747, 835, 924)
GRID_Y = (462, 567, 673, 778)
GRID = (("inventory", "status", "system"),
        ("R1", "R2", "L1", "L2"),
        ("head", "body", "hands", "legs"),
        ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6"))
GRID_RINGS = ((39, 43), (44, 48))  # frame, outside: radii from the cell centre (the gap between cells)
GRID_SHIFTS = [(dx, dy) for dx in (-4, -2, 0, 2, 4) for dy in (-4, -2, 0, 2, 4)]  # the panel moves a few px while opening
GRID_MIN, GRID_GAP = 35, 15  # best cell score (frame minus outside, mean of 4 sides) and margin over the next cell

# Item lists (Equipment / Quick Items / Inventory): row k item text top = LIST_ROW0 + LIST_PITCH * k, 7 rows.
LIST_ROW0, LIST_PITCH, LIST_ROWS = 272, 94, 7
LIST_HI_Y = 262  # gold top border of row k: y 262 + 94k .. +4 (lit ~150-220, unlit <= 65)
LIST_HI_X = (560, 900)  # text-free part of the row border
LIST_HI_MIN, LIST_HI_GAP = 90, 40

# Option box and item command box (Use / Discard): option k text top y = CMD_Y0 + CMD_PITCH * k, centred on x 960.
CMD_Y0, CMD_PITCH, CMD_X = 354, 74, 960
CMD_HI_MIN, CMD_HI_GAP = 20, 8  # lit strip 26-37, unlit 5-14


def menu_open(base=IMAGE):
    """True if a game menu is open (memory), None if unreadable."""
    root = bbmem.q(base + MENU_ROOT)
    if not root:
        return None
    step = bbmem.q(root + STEP_OFF)
    return None if step is None else step != 0


def shot(path=None):
    return gamescreen.shot(path)


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def similar(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def _state(opened, screen):
    return {"menu_open": opened, "screen": screen, "title": None, "subtitle": None, "cursor": None, "slot": None,
            "item": None, "rows": []}


def _text_in(boxes, x0, x1, y0, y1):
    """Text of the first box whose top-left is in the band, or None."""
    t = [b["text"].strip() for b in boxes if x0 <= b["x"] < x1 and y0 <= b["y"] < y1 and b["text"].strip()]
    return t[0] if t else None


def _grid_rects(x, y):
    """Ring pieces (x, y, w, h) for one cell, every shift: per ring 4 pieces (top, bottom, left, right)."""
    out = []
    for dx, dy in GRID_SHIFTS:
        cx, cy = x + dx, y + dy
        for a, b in GRID_RINGS:
            t = b - a
            out += [(cx - b, cy - b, 2 * b, t), (cx - b, cy + a, 2 * b, t),
                    (cx - b, cy - a, t, 2 * a), (cx + a, cy - a, t, 2 * a)]
    return out


def grid_scores(lum):
    """Score per grid cell, sorted high to low: [(score, row, col)]. lum: fn(rects) -> [float].
    Score = mean over the 4 sides of (frame ring - outside ring), best over the small shift search. Measured margins
    on the samples: highlighted cell 50-100, next cell <= 30 (the inside ring is bright on every cell's top edge, so
    it is not used)."""
    cells = [(r, c, GRID_X[c], GRID_Y[r]) for r, row in enumerate(GRID) for c in range(len(row))]
    rects = [p for _, _, x, y in cells for p in _grid_rects(x, y)]
    L = lum(rects)
    if len(L) != len(rects):
        raise RuntimeError(f"lum returned {len(L)} values for {len(rects)} rects")
    per_shift = 4 * len(GRID_RINGS)
    per_cell = per_shift * len(GRID_SHIFTS)
    res = []
    for ci, (r, c, _, _) in enumerate(cells):
        best = -1e9
        for si in range(len(GRID_SHIFTS)):
            base = ci * per_cell + si * per_shift
            frame, outer = L[base:base + 4], L[base + 4:base + 8]
            best = max(best, sum(frame[s] - outer[s] for s in range(4)) / 4)
        res.append((best, r, c))
    return sorted(res, reverse=True)


def _cmd_options(boxes):
    """{k: text} for option lines centred on x 960 (the Use / Discard box or an NPC option box)."""
    opts = {}
    for b in boxes:
        text = b["text"].strip()
        if not text or abs(b["x"] + b["w"] / 2 - CMD_X) >= 15:
            continue
        k = round((b["y"] - CMD_Y0) / CMD_PITCH)
        if 0 <= k < 4 and abs(b["y"] - (CMD_Y0 + CMD_PITCH * k)) <= 12:
            opts.setdefault(k, text)
    return opts


def _classify_command(boxes, lum, title, st):
    opts = _cmd_options(boxes)
    if not opts:
        return False
    n = max(2, max(opts) + 1)  # need two strips to tell lit from unlit
    L = lum([(880, CMD_Y0 - 8 + CMD_PITCH * k, 160, 7) for k in range(n)])
    hi = max(range(n), key=lambda i: L[i])
    second = sorted(L)[-2]
    st.update(screen="command", title=title, rows=[opts.get(k) for k in range(n)])
    if L[hi] >= CMD_HI_MIN and L[hi] - second > CMD_HI_GAP:
        st.update(cursor=hi, item=opts.get(hi))
    return True


def _classify_list(boxes, lum, title, st):
    subtitle = _text_in(boxes, 110, 150, 100, 130)
    names = {}
    for b in boxes:
        if 200 <= b["x"] < 230 and b["text"].strip():
            k = round((b["y"] - LIST_ROW0) / LIST_PITCH)
            if 0 <= k < LIST_ROWS and abs(b["y"] - (LIST_ROW0 + LIST_PITCH * k)) <= 12:
                names.setdefault(k, b["text"].strip())
    if not names and not subtitle:  # a titled page with no item list (e.g. Level Up): not a list
        return False
    rows = [names.get(k) for k in range(LIST_ROWS)]
    L = lum([(LIST_HI_X[0], LIST_HI_Y + LIST_PITCH * k, LIST_HI_X[1] - LIST_HI_X[0], 4) for k in range(LIST_ROWS)])
    hi = max(range(LIST_ROWS), key=lambda i: L[i])
    second = sorted(L)[-2]
    st.update(screen="list", title=title, subtitle=subtitle, rows=rows)
    if L[hi] >= LIST_HI_MIN and L[hi] - second > LIST_HI_GAP:
        st.update(cursor=hi, item=rows[hi])
    return True


HINT_WORDS = (": Select", ": OK", ": Return")  # the grid's hint bar; OCR adds junk glyphs before them
GRID_LABELS = ("Inventory", "Status", "System", "Arms", "Attire", "Quick Items")  # label left of the grid, per row


def _classify_grid(boxes, lum, st):
    """Grid with a confident highlight -> cursor + slot. The grid page (hint bar or label) without a confident
    highlight (the frame pulses, so single shots can be dim) -> cursor None, slot None. Never a guessed cell."""
    title = _text_in(boxes, 240, 420, 450, 830)
    scores = grid_scores(lum)
    best, r, c = scores[0]
    if best >= GRID_MIN and best - scores[1][0] >= GRID_GAP:
        st.update(screen="grid", cursor=[r, c], slot=GRID[r][c], title=title)
        st["grid_score"], st["grid_second"] = round(best), round(scores[1][0])
        return True
    hint = any(w in b["text"] for b in boxes if 825 <= b["y"] < 860 for w in HINT_WORDS)
    label = title is not None and any(similar(title, g) >= 0.8 for g in GRID_LABELS)  # the hint bar may be unread
    if label or hint:  # either alone: OCR misses the hint bar or the label ("Arms" on R1, 2026-12-14)
        st.update(screen="grid", title=title)
        st["grid_score"], st["grid_second"] = round(best), round(scores[1][0])
        return True
    return False


def classify(boxes, lum, opened):
    """Classify a screen from OCR boxes [{x,y,w,h,text}] and lum(rects) -> [float]. Returns the state dict.
    Order: command box (over a titled list) > list > grid > unknown. A page title (top-left) marks a full page."""
    if opened is False:
        return _state(False, "world")
    st = _state(opened, "unknown")
    if opened is not True:
        return st
    title = _text_in(boxes, 110, 150, 55, 85)
    if title is not None and _classify_command(boxes, lum, title, st):
        return st
    if title is not None and _classify_list(boxes, lum, title, st):
        return st
    if _classify_grid(boxes, lum, st):
        return st
    return st


def parse_screen(path, opened):
    """Classify a screenshot (1920x1080 picture). Returns the state dict (see read_menu_state)."""
    if opened is False or opened is None:
        return _state(opened, "world" if opened is False else "unknown")
    return classify(gamescreen.boxes(path), lambda rects: gamescreen.lum(path, rects), opened)


RETRY_GRID, RETRY_LIST = 6, 3  # extra shots when the page is known but its cursor is not (highlights pulse / fade)
RETRY_GAP = 0.15


def read_menu_state(base=IMAGE, screenshot=True, path=None, sleep=time.sleep):
    """{menu_open, screen: world|grid|list|command|unknown, title, subtitle, cursor, slot, item, rows}.
    menu_open from memory; the rest from a screenshot (screenshot=False -> memory only). A page with no cursor is
    re-shot (grid up to RETRY_GRID times, list/command up to RETRY_LIST) and the last state is returned."""
    opened = menu_open(base)
    if not screenshot or opened is False:
        return {"menu_open": opened, "screen": "world" if opened is False else "unknown"}
    st = parse_screen(shot(path), opened)
    tries = RETRY_GRID if st["screen"] == "grid" else RETRY_LIST
    for _ in range(tries if st["screen"] in ("grid", "list", "command") else 0):
        if st["cursor"] is not None:
            break
        sleep(RETRY_GAP)
        st = parse_screen(shot(path), opened)
    return st


if __name__ == "__main__":
    import json
    print(json.dumps(read_menu_state(), indent=1))
