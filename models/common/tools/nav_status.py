"""Live walk status (read-only). Two position samples WAIT s apart tell walking from stuck."""
import time
import urllib.parse

import tools_api

SPEC = {"type": "function", "function": {
    "name": "nav_status",
    "description": "Check the live walk started by start_nav: is it walking, stuck, arrived, or not running? Use when asked am I there yet, is the walk still going, am I stuck. Read-only; does not start or stop it.",
    "parameters": {"type": "object", "properties": {}, "required": []}}}

WAIT = 3.0    # s between the two position samples
MOVED_M = 1.0  # less movement than this in WAIT s = stuck


def _sample(target):
    return tools_api._get("/nav/status?target=" + urllib.parse.quote(target))


def run():
    st = tools_api._nav_state()
    stop, thread, target = st.get("stop"), st.get("thread"), st.get("target")
    if stop is None or stop.is_set() or thread is None or not thread.is_alive():
        return {"state": "idle", "note": "no live walk; start_nav starts one"}
    a = _sample(target)
    if "error" in a:
        return {"state": "error", "target": target, "error": a["error"]}
    if a["arrived"]:
        return {"state": "arrived", "target": target, "distance_m": a["goal_distance"]}
    time.sleep(WAIT)
    b = _sample(target)
    if "error" in b:
        return {"state": "error", "target": target, "error": b["error"]}
    if b["arrived"]:
        return {"state": "arrived", "target": target, "distance_m": b["goal_distance"]}
    moved = ((b["pos"][0] - a["pos"][0]) ** 2 + (b["pos"][1] - a["pos"][1]) ** 2) ** 0.5
    return {"state": "walking" if moved >= MOVED_M else "stuck", "target": target,
            "distance_m": b["goal_distance"], "direction": b["direction"], "moved_m": round(moved, 1)}
