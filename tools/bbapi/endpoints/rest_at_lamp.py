"""POST /rest_at_lamp: walk to the nearest lamp on this map, use it, answer YES to "Return to the Hunter's Dream?".
Lamp object positions: data/lamp_objects.json (tools/export_lamp_objects.py, MSB model o009900; 1-5 m from the
lamp's warp point). Walk = tools/walk_point.py (closed-loop stick pulses). Prompts = tools/bbapi/prompts.py.
OURS-VERIFIED 2026-12-09 (Central Yharnam lamp, instance 1): prompt "Return to the Hunter's Dream" within ~1 m,
cross -> YES/NO box (default NO), left + cross -> map Hunter's Dream ~5 s later.
ok=True only when /player's map is the Hunter's Dream afterwards (observed). Writes only pad input."""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BBAPI = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(BBAPI, "..", ".."))
sys.path[:0] = [BBAPI, os.path.join(ROOT, "tools")]
import menu  # noqa: E402
import prompts  # noqa: E402
import walk_point  # noqa: E402

DREAM_PACKED = 0x15000000
LAMP_FILE = os.path.join(ROOT, "data", "lamp_objects.json")
MAX_REACH_M = 40.0      # farther than this: say "teleport to a lamp first" instead of walking
APPROACH_M = 1.0        # stand this far from the lamp object (prompt shows within ~1.5 m)
DREAM_WAIT_S = 25.0
_LAMPS = None


def lamps():
    global _LAMPS
    if _LAMPS is None:
        _LAMPS = json.load(open(LAMP_FILE))["lamps"]
    return _LAMPS


def _area_block(packed):
    return (int(packed, 16) if isinstance(packed, str) else int(packed)) >> 16


def nearest_lamp(packed, x, z):
    same = [l for l in lamps() if _area_block(l["packed_map"]) == _area_block(packed)]
    if not same:
        return None, None
    l = min(same, key=lambda l: math.hypot(l["lamp"][0] - x, l["lamp"][2] - z))
    return l, math.hypot(l["lamp"][0] - x, l["lamp"][2] - z)


def approach_points(l, x, z):
    """1 m short of the lamp: from our side first, then from the warp-point side."""
    lx, lz = l["lamp"][0], l["lamp"][2]
    out = []
    for fx, fz in ((x, z), (l["spawn"][0], l["spawn"][2])):
        d = math.hypot(fx - lx, fz - lz)
        if d > 1e-3:
            out.append((lx + (fx - lx) / d * APPROACH_M, lz + (fz - lz) / d * APPROACH_M))
    return out


def _pos(srv):
    p = srv.S["state"].get("pos") or {}
    return (p["x"], p["z"]) if p.get("x") is not None else None


def _map(srv):
    return (srv.S["state"].get("map") or {}).get("packed")


def _has_lamp_prompt():
    t = prompts.action_prompt() or ""
    return "hunter" in t.lower() and "dream" in t.lower(), t


def _light_if_unlit(pad, text, steps):
    """Unlit lamp shows "Light lamp": cross lights it (permanent, like a player would), then the Dream prompt shows."""
    if "light" not in (text or "").lower():
        return False, text
    pad.tap("cross")
    steps["lit"] = True
    for _ in range(8):  # lighting animation + "Lamp lit" banner, ~5 s
        time.sleep(1.0)
        seen, text = _has_lamp_prompt()
        if seen:
            return True, text
    return False, text


def rest(srv, pad=None, wait=DREAM_WAIT_S):
    st = srv.S["state"]
    if not st.get("in_world") or _pos(srv) is None:
        return {"ok": False, "error": "not in world"}
    if _map(srv) == DREAM_PACKED:
        return {"ok": False, "error": "already in the Hunter's Dream"}
    x, z = _pos(srv)
    l, d = nearest_lamp(_map(srv), x, z)
    if l is None or d > MAX_REACH_M:
        return {"ok": False, "error": "no lamp nearby on this map: teleport to a lamp first",
                "nearest_m": None if d is None else round(d, 1)}
    pad = pad or menu.Pad()
    steps = {"lamp": l["name"], "lamp_m": round(d, 1)}
    seen, text = _has_lamp_prompt()
    if not seen:
        seen, text = _light_if_unlit(pad, text, steps)
    if not seen:
        for tx, tz in approach_points(l, x, z):
            w = walk_point.walk_to((tx, tz), lambda: _pos(srv), pad._write, arrive=0.5, face=(l["lamp"][0], l["lamp"][2]),
                                   get_cam=lambda: walk_point.camera_heading(srv.S["state"]),
                                   get_yaw=lambda: walk_point.player_yaw(srv.S["state"]))
            steps["walk"] = {k: w.get(k) for k in ("ok", "dist", "pulses", "secs", "error") if k in w}
            time.sleep(0.5)
            seen, text = _has_lamp_prompt()
            if not seen:
                seen, text = _light_if_unlit(pad, text, steps)
            if seen:
                break
            x, z = _pos(srv)
    if not seen:
        return {"ok": False, "error": "lamp prompt not shown after walking", "prompt_seen": text, **steps}
    pad.tap("cross")
    time.sleep(2.0)
    a = prompts.answer_yes_no(True, pad)
    steps["answer"] = a
    if not a.get("ok"):
        return {"ok": False, "error": "YES/NO: " + a.get("error", "failed"), **steps}
    end = time.monotonic() + wait
    while time.monotonic() < end:
        if _map(srv) == DREAM_PACKED and srv.S["state"].get("in_world"):
            return {"ok": True, "now": "Hunter's Dream", "done": "the player is now in the Hunter's Dream; nothing else to do", **steps}
        time.sleep(0.5)
    return {"ok": False, "error": "answered YES but map did not change to the Hunter's Dream", **steps}


def _post(q, srv):
    if not menu.MENU_LOCK.acquire(blocking=False):
        return {"ok": False, "error": "busy"}
    try:
        with srv.TP_LOCK:
            return rest(srv)
    finally:
        menu.MENU_LOCK.release()


ROUTES = {("POST", "/rest_at_lamp"): _post}
MOCK = {("POST", "/rest_at_lamp"): lambda q: {"ok": True, "now": "Hunter's Dream", "lamp": "Central Yharnam",
                                              "lamp_m": 4.6}}
