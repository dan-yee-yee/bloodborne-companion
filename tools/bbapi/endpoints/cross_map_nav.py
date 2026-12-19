"""POST /cross_map_nav {lamp|item}: the target is on ANOTHER map -> warp to the lamp nearest the target on that map
(the port's lamp warp, same code as /teleport lamp=) and return once the player is settled there. Same map: no move
(ok, same_map=true). Warp targets are LAMPS only, never raw coordinates (a past coordinate teleport into the void lost
16,836 echoes). The caller starts the live directions afterwards (start_nav)."""
import math
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # tools/bbapi
sys.path.insert(0, HERE)
import data  # noqa: E402  (static lamp / item data)
import quests  # noqa: E402  (quest step guide targets)


def _target(q, flag_reader=None):
    """(target dict with name, packed_map, pos; None) or (None, error dict). Exact name first, else a single substring match.
    q["quest"] (+ optional q["step"]): the quest's NEXT open step (read live via flag_reader) or that step's guide target."""
    if q.get("quest"):
        t = quests.goal_target(q["quest"], flag_reader, q.get("step"))
        return (None, t) if "error" in t else (t, None)
    if q.get("lamp"):
        hits = data.search_lamps(q["lamp"], limit=10 ** 6)
        exact = [h for h in hits if data._norm(h["name"]) == data._norm(q["lamp"])]
        hits = exact or hits
        if len(hits) != 1:
            return None, {"error": "lamp name not found" if not hits else "lamp name is ambiguous",
                          "matches": [h["name"] for h in hits][:5]}
        return hits[0], None
    hits = data.search_items(q.get("item", ""), 500)
    exact = [h for h in hits if (h["name"] or "").lower() == (q.get("item") or "").lower()]
    hits = exact or hits
    if not hits:
        return None, {"error": "item not found"}
    return hits[0], None  # first pickup of that name (the agent's start_nav then picks the nearest on the new map)


def _nearest_lamp(area, pos):
    """Named lamp on map AREA (packed >> 16) closest to POS in the horizontal plane, or None."""
    cands = [l for l in data.search_lamps("", limit=10 ** 6) if int(l["packed_map"], 16) >> 16 == area]
    if not cands:
        return None
    return min(cands, key=lambda l: math.hypot(l["pos"][0] - pos[0], l["pos"][2] - pos[2]))


def plan(q, here, flag_reader=None):
    """Pure planning (no game I/O): {'same_map': bool, 'target', 'warp_to'} or {'error': ...}. here = current area id.
    flag_reader: live flags, only needed for a quest goal (q["quest"])."""
    tgt, err = _target(q, flag_reader)
    if err:
        return err
    area = int(tgt["packed_map"], 16) >> 16
    if area == here:
        return {"same_map": True, "target": tgt["name"]}
    if tgt.get("kind") == "lamp":
        lamp = tgt  # a goal lamp is its own warp point
    elif tgt.get("warp_lamp"):  # the quest names the lamp to start from (the nearest one can be past the boss)
        lamp = next(l for l in data.search_lamps(tgt["warp_lamp"], limit=10 ** 6) if data._norm(l["name"]) == data._norm(tgt["warp_lamp"]))
    else:
        lamp = _nearest_lamp(area, tgt["pos"])
    if lamp is None:
        return {"error": "no named lamp on the target's map to warp to", "target": tgt["name"]}
    return {"same_map": False, "target": tgt["name"], "warp": lamp, "area": area}


def cross_map_nav(q, srv):
    st = srv.S["state"]
    if not st.get("in_world"):
        return {"ok": False, "error": "not in world"}
    here = st["map"]["packed"] >> 16
    p = plan(q, here, srv.flag_reader())
    if "error" in p:
        return dict(p, ok=False)
    if p["same_map"]:
        return {"ok": True, "same_map": True, "target": p["target"]}
    lamp = p["warp"]
    r = srv._warp_teleport(lamp, here)  # waits for the map load and for the player to settle at the lamp
    arrived = bool(r.get("ok")) and (srv.S["state"].get("map") or {}).get("packed", 0) >> 16 == p["area"]
    out = {"ok": arrived, "same_map": arrived, "target": p["target"], "warp_to": lamp["name"]}
    if not arrived:
        out["error"] = r.get("error") or "warp did not reach the target map"
    return out


ROUTES = {("POST", "/cross_map_nav"): cross_map_nav}


def _mock(q):
    """Mock: plans the same way; reports the warp as done (the mock player does not move map)."""
    m = sys.modules.get("mock_api")
    here = m._here() if m else 0
    p = plan(q, here, m._rd() if m else None)
    if "error" in p:
        return dict(p, ok=False)
    if p["same_map"]:
        return {"ok": True, "same_map": True, "target": p["target"]}
    return {"ok": True, "same_map": True, "target": p["target"], "warp_to": p["warp"]["name"]}


MOCK = {("POST", "/cross_map_nav"): _mock}
