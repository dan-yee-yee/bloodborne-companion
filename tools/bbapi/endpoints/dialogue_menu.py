"""NPC dialogue + option menus: read the screen, advance lines, choose an option by pad input.

Read-only except for pad taps. Coordinates: the fixed 1920x1080 game picture (gamescreen.shot), no scaling.
- Option box (talk/shop/gift choices, item command box): row k text top y 354 + 74*k (k 0..4), centred on x 960;
  hint bar ": Select / : OK / : Return" at y 700-760. Full-page menus put their hint bar at y ~842 or ~990: not a box.
- Highlight: mean luminance of the text-free strip just above each row, (880, 346 + 74*k, 160, 7): lit 26-37, unlit 6-14.
- Subtitle: one line, text top y 940-1010, centred on x 960, only while no option box is open.
Choose = advance subtitles with cross until the option box shows, move with up/down to the target, check the
highlight once more, cross. ok=True only when the box closes or the options/subtitle change after the cross (observed).
"""
import os
import time

import gamescreen  # tools/bbapi on sys.path via server

from menu import MENU_LOCK, Pad  # noqa: E402 (tools/bbapi on sys.path via server)

HINT_WORDS = ("Select", "OK", "Return")
ROW_Y, ROW_STEP, ROWS = 354, 74, 5
ROW_TOL_Y = 14
CX = 960
CX_TOL_OPT, CX_TOL_SUB = 25, 60
HINT_Y = (700, 760)
SUB_Y = (940, 1010)
STRIP = (880, 346, 160, 7)  # row k: y + 74*k
LIT_SINGLE = 20  # one option: lit if strip luminance above this
LIT_RATIO = 1.5  # several options: brightest must be >= 1.5x the second brightest
MAX_ADVANCE = 10
GAP_S = 0.8  # wait before the re-read that tells a gap between two lines from the end
SETTLE_S, SETTLE_STEP = 1.5, 0.3  # poll for a press to move the highlight
READ_RETRY = 3  # re-reads of an unreadable highlight before giving up
AFTER_CROSS_S, AFTER_POLL_S = 4.0, 0.5  # poll after the final cross
DIALOGUE_WAIT_S, DIALOGUE_POLL_S = 4.0, 0.5  # a subtitle or box may appear late after talking to an NPC


def _boxes(srv, path):
    """OCR boxes in the 1920x1080 space: dicts x,y,w,h,text,cx (centre x)."""
    return [dict(b, cx=b["x"] + b["w"] / 2) for b in gamescreen.boxes(path)]


def _lum(srv, path, rects):
    """Mean luminance per (x, y, w, h) rect."""
    return gamescreen.lum(path, rects)


def _shot(srv):
    return srv.menu_screen.shot()


def _letters(s):
    return sum(c.isalpha() for c in s)


def _lit(L):
    """Index of the lit row among the read rows' luminances, or None."""
    if len(L) == 1:
        return 0 if L[0] > LIT_SINGLE else None
    order = sorted(range(len(L)), key=lambda i: L[i], reverse=True)
    a, b = L[order[0]], L[order[1]]
    return order[0] if a > b and a >= LIT_RATIO * b else None


def _parse(srv, path):
    boxes = _boxes(srv, path)
    hint = any(w in b["text"] for b in boxes if HINT_Y[0] <= b["y"] <= HINT_Y[1] for w in HINT_WORDS)
    rows = {}  # row index -> widest option text box in that row
    for b in boxes:
        if _letters(b["text"]) < 2 or abs(b["cx"] - CX) > CX_TOL_OPT:
            continue
        for k in range(ROWS):
            if abs(b["y"] - (ROW_Y + ROW_STEP * k)) <= ROW_TOL_Y:
                if k not in rows or b["w"] > rows[k]["w"]:
                    rows[k] = b
                break
    is_open = hint and bool(rows)
    ks = sorted(rows) if is_open else []
    st = {"options": [rows[k]["text"] for k in ks], "highlighted": None, "subtitle": None,
          "open": is_open, "hint": hint}
    if is_open:
        x, y, w, h = STRIP
        L = _lum(srv, path, [(x, y + ROW_STEP * k, w, h) for k in ks])
        i = _lit(L)
        st["highlighted"] = None if i is None else st["options"][i]
    else:
        sub = [b for b in boxes if SUB_Y[0] <= b["y"] <= SUB_Y[1] and abs(b["cx"] - CX) <= CX_TOL_SUB
               and _letters(b["text"]) >= 2 and ":" not in b["text"]]  # ":" = a hint bar (": Controls") at y 990
        st["subtitle"] = " ".join(b["text"] for b in sorted(sub, key=lambda b: b["x"])) or None
    st["speaking"] = bool(st["subtitle"])
    return st


def read_state(srv):
    return _parse(srv, _shot(srv))


def _norm(s):
    return "".join(c for c in s.lower() if c.isalnum())


def _hl_row(st):
    """Row index of the highlighted option, or None (box closed or highlight unreadable)."""
    if not st["open"] or st["highlighted"] not in st["options"]:
        return None
    return st["options"].index(st["highlighted"])


def _choose(srv, option, pad=None):
    if not srv.S["base"] or not srv.S["state"].get("in_world"):
        return {"ok": False, "error": "not in the game world"}
    if not MENU_LOCK.acquire(blocking=False):
        return {"ok": False, "error": "busy"}
    try:
        return _choose_locked(srv, option, pad)
    finally:
        MENU_LOCK.release()


def _wait_dialogue(srv):
    """First read; while neither a box nor a subtitle shows, poll up to DIALOGUE_WAIT_S."""
    t0 = time.monotonic()
    while True:
        st = read_state(srv)
        if st["open"] or st["subtitle"] or time.monotonic() - t0 >= DIALOGUE_WAIT_S:
            return st
        time.sleep(DIALOGUE_POLL_S)


def _settle(srv, row):
    """Poll up to SETTLE_S for the highlight to leave `row`; a press that did not register leaves it there."""
    t0 = time.monotonic()
    while True:
        st = read_state(srv)
        cur = _hl_row(st)
        if (cur is not None and cur != row) or time.monotonic() - t0 >= SETTLE_S:
            return st
        time.sleep(SETTLE_STEP)


def _move(srv, pad, st, t, trace):
    """Press up/down until the highlight is on row t. Returns (state, error or None)."""
    for _ in range(2 * len(st["options"]) + 1):  # bound: at most 2 presses per option
        cur = _hl_row(st)
        for _ in range(READ_RETRY):
            if cur is not None:
                break
            st = read_state(srv)
            cur = _hl_row(st)
        if cur is None:
            return st, "highlight unreadable"
        if cur == t:
            return st, None
        d = "down" if t > cur else "up"
        pad.tap(d); trace.append(d)
        st = _settle(srv, cur)
    return st, "could not reach option"


def _after_cross(srv, st, leave):
    """Poll after the final cross. Returns (last state, changed, came_back). Leave polls the whole window."""
    t0 = time.monotonic()
    closed = changed = back = False
    while True:
        time.sleep(AFTER_POLL_S)
        after = read_state(srv)
        closed = closed or not after["open"]
        changed = changed or not after["open"] or after["options"] != st["options"] or after["subtitle"] != st["subtitle"]
        back = back or (closed and after["open"] and after["options"] == st["options"])
        if (changed and not leave) or time.monotonic() - t0 >= AFTER_CROSS_S:
            return after, changed, back


def _choose_locked(srv, option, pad=None):
    """_choose for callers that already hold MENU_LOCK (e.g. level_up_buy)."""
    pad = pad or Pad(os.environ.get("BB_PAD_FILE"))
    trace = []
    st = _wait_dialogue(srv)
    if not st["open"] and not st["subtitle"]:
        if st["hint"]:
            return {"ok": False, "error": "option box on screen but not readable (no cross pressed)", "seen": st,
                    "trace": trace}
        return {"ok": False, "error": "no dialogue on screen: talk to the NPC first (interact)", "seen": st,
                "trace": trace}
    spoken = empty = False
    n = 0
    while not st["open"] and n < MAX_ADVANCE:  # advance subtitle lines until the option box shows
        if st["hint"] and not st["subtitle"]:  # a menu is up but its options were not read: never cross blindly
            return {"ok": False, "error": "option box on screen but not readable (no cross pressed)", "seen": st,
                    "trace": trace}
        if not st["subtitle"]:  # a gap between two lines: tolerate one empty read, then there is no more dialogue
            if not spoken or empty:
                break
            empty = True
            time.sleep(GAP_S)
            st = read_state(srv)
            continue
        empty = False
        spoken = True
        pad.tap("cross"); trace.append("cross")
        time.sleep(1.5)
        st = read_state(srv)
        n += 1
    if not st["open"]:
        return {"ok": False, "error": "no option box after advancing", "seen": st, "trace": trace}
    target = [i for i, o in enumerate(st["options"]) if _norm(o) == _norm(option)]
    if not target:  # tolerate extra words ("Pick Talk.") when exactly one option name is inside the text
        target = [i for i, o in enumerate(st["options"]) if _norm(o) and _norm(o) in _norm(option)]
    if len(target) != 1:
        return {"ok": False, "error": "option not found", "valid_options": st["options"], "seen": st}
    t = target[0]
    name = st["options"][t]
    st, err = _move(srv, pad, st, t, trace)
    if err:
        return {"ok": False, "error": err, "seen": st, "trace": trace}
    fresh = read_state(srv)  # one fresh read: the highlight must still be on the target before the cross
    if not fresh["open"] or fresh["highlighted"] != name:
        return {"ok": False, "error": "highlight not on target before cross (not pressed)", "seen": fresh,
                "trace": trace}
    pad.tap("cross"); trace.append("cross")
    leave = _norm(name) == "leave"
    after, changed, back = _after_cross(srv, st, leave)
    out = {"chosen": name, "options": st["options"],
           "after": {"open": after["open"], "subtitle": after["subtitle"], "options": after["options"]},
           "trace": trace}
    if back:  # Leave plays a farewell line: the same box coming back means the talk did not end
        return dict(out, ok=False, error="option box came back after Leave (conversation not ended)")
    if not changed:
        return dict(out, ok=False, error="no change after cross")
    return dict(out, ok=True)


def _get(q, srv):
    if not srv.S["base"] or not srv.S["state"].get("in_world"):
        return {"ok": False, "error": "not in the game world"}
    with srv.TP_LOCK:
        st = read_state(srv)
    return dict(ok=True, **st)


def _post(q, srv):
    opt = q.get("option")
    if not opt:
        return {"ok": False, "error": "option required"}
    with srv.TP_LOCK:
        return _choose(srv, opt)


ROUTES = {("GET", "/dialogue"): _get, ("POST", "/dialogue/choose"): _post}
MOCK = {
    ("GET", "/dialogue"): lambda q: {"ok": True, "open": True, "options": ["Channel Blood Echoes", "Talk", "Leave"],
                                      "highlighted": "Channel Blood Echoes", "subtitle": None, "speaking": False},
    ("POST", "/dialogue/choose"): lambda q: {"ok": True, "chosen": q.get("option"),
                                             "options": ["Channel Blood Echoes", "Talk", "Leave"]},
}
