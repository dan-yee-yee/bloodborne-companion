"""POST /interact: press the action button (cross) once in the world and report what changed.
Cross = interact/confirm (proj_history: keyboard map, Cross = Interact). Interact = door, item pickup, talk, ladder, lift.
Writes only pad input (BB_PAD_FILE). ok=True only when an observed state changed after the press:
position moved, map changed, held-item count changed, the menu opened, the on-screen action prompt
("Light lamp", "Open", "Talk" ...) changed or vanished (screenshot OCR; lighting a lamp changes only that, 2026-12-10),
or a subtitle line appeared or changed (dialogue started). A vanished prompt counts only after two reads in a row
without it (one OCR miss is not a change); a failed screen read is ignored for that poll. Refuses in menus and outside the world."""
import difflib
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # tools/bbapi
sys.path.insert(0, HERE)
import menu  # noqa: E402  (Pad, MENU_LOCK)
import menu_screen  # noqa: E402
import prompts  # noqa: E402
import reader  # noqa: E402

MOVE_M = 0.5        # metres: position change that counts as moved
WINDOW_S = 4.0      # seconds to watch for a change after the press (lifts/ladders move over time)
POLL_S = 0.5
GONE_POLLS = 2      # reads in a row without the prompt before "vanished" counts
SAME_RATIO = 0.8    # fuzzy text match: "Talk" vs "Ta1k" (OCR noise) is the same prompt


def _screen():
    """One screenshot: (action prompt text, subtitle text), both from the same OCR boxes. Raises on a failed read."""
    path = prompts.shot()
    bx = prompts.boxes(path)
    return prompts.action_prompt(path, bx), prompts.subtitle(path, bx)


def _same(a, b):
    na = "".join(c for c in a.lower() if c.isalpha())
    nb = "".join(c for c in b.lower() if c.isalpha())
    return difflib.SequenceMatcher(None, na, nb).ratio() >= SAME_RATIO


def _snap(srv):
    st = srv.S["state"]
    p = st.get("pos") or {}
    base = srv.S.get("base")
    inv = reader.read_inventory(base) if base else None
    out = {
        "in_world": bool(st.get("in_world")),
        "pos": (p.get("x"), p.get("y"), p.get("z")),
        "map": (st.get("map") or {}).get("packed"),
        "menu": menu_screen.menu_open(base) if base else None,
        "items": None if inv is None else sum(r.get("count", 0) for r in inv),
    }
    try:
        out["prompt"], out["subtitle"] = _screen()
    except Exception as e:  # a failed read is not "prompt vanished": marked and ignored
        out.update(prompt=None, subtitle=None, read_error=str(e)[:200])
    return out


def _changes(a, b):
    """Observed changes from snap a to snap b. A vanished prompt is not here: interact() needs GONE_POLLS for it."""
    out = []
    if a["pos"][0] is not None and b["pos"][0] is not None:
        if math.dist(a["pos"], b["pos"]) > MOVE_M:
            out.append("pos")
    if a["map"] != b["map"]:
        out.append("map")
    if a["items"] is not None and b["items"] is not None and a["items"] != b["items"]:
        out.append("items")
    if a["menu"] is False and b["menu"] is True:
        out.append("menu")
    if a.get("read_error") or b.get("read_error"):
        return out
    pa, pb = a.get("prompt"), b.get("prompt")
    if pa and pb and not _same(pa, pb):
        out.append("prompt")
    sa, sb = a.get("subtitle"), b.get("subtitle")
    if sb and (not sa or not _same(sa, sb)):  # appeared or changed; one that merely vanishes does not count
        out.append("subtitle")
    return out


def interact(q, srv):
    if not srv.S["state"].get("in_world"):
        return {"ok": False, "error": "not in world"}
    if not menu.MENU_LOCK.acquire(blocking=False):
        return {"ok": False, "error": "busy"}
    try:
        before = _snap(srv)
        if not before["in_world"]:
            return {"ok": False, "error": "not in world"}
        if before["menu"]:
            return {"ok": False, "error": "menu open: close it first (circle)"}
        if before.get("read_error"):
            return {"ok": False, "error": "screen read failed before the press: " + before["read_error"]}
        menu.Pad().tap("cross")
        end = time.monotonic() + WINDOW_S
        seen, after, gone, failed = [], before, 0, 0
        while time.monotonic() < end:
            time.sleep(POLL_S)
            snap = _snap(srv)
            if snap.get("read_error"):
                failed += 1
                continue
            after = snap
            gone = gone + 1 if before.get("prompt") and not snap.get("prompt") else 0
            seen = _changes(before, snap)
            if not seen and gone >= GONE_POLLS:
                seen = ["prompt"]
            if seen:
                break
        out = {"ok": bool(seen), "changed": seen, "prompt_before": before.get("prompt"), "prompt_after": after.get("prompt"),
               "pos": [round(v, 1) for v in after["pos"]] if after["pos"][0] is not None else None}
        if after.get("subtitle"):
            out["subtitle"] = after["subtitle"]
        if failed:
            out["read_errors"] = failed
        if not seen:
            out["note"] = ("no action prompt on screen: nothing in reach" if not before.get("prompt") else
                           "prompt unchanged: the press did nothing visible (check screenshot)")
        return out
    finally:
        menu.MENU_LOCK.release()


def _mock(q):
    return {"ok": True, "changed": ["prompt"], "prompt_before": "Light lamp",
            "prompt_after": "Return to the Hunter's Dream", "pos": [-3.8, 34.0, -187.1]}


ROUTES = {("POST", "/interact"): interact}
MOCK = {("POST", "/interact"): _mock}
