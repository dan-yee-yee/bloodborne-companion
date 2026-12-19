"""GET /nav/status?target=NAME: one-shot walk status for the live nav target (read-only; no stream).
target = a lamp name, else an item name (same as start_nav). Arrived = goal within 3 m (as /nav/stream)."""


def _status(q, srv):
    t = (q.get("target") or "").strip()
    if not t:
        return {"error": "target required"}
    r = srv.nav(t, 0, lamp=t)  # lamp first
    if "error" in r:
        r = srv.nav(t, 0)  # then item
    if "error" in r:
        return {"error": r["error"], "target": t}
    if not r.get("same_map"):
        return {"error": "target is on another map", "target": r["target"].get("name")}
    me = r["me"]
    return {"target": r["target"].get("name"), "same_map": True, "distance": r["distance"],
            "direction": r["direction"], "goal_distance": r["goal_distance"],
            "arrived": r["goal_distance"] < 3, "pos": [round(me["x"], 2), round(me["z"], 2)]}


def _mock(q):
    t = q.get("target") or ""
    return {"target": t, "same_map": True, "distance": 42.0, "direction": "forward", "goal_distance": 42.0,
            "arrived": False, "pos": [0.0, 0.0]}


ROUTES = {("GET", "/nav/status"): _status}
MOCK = {("GET", "/nav/status"): _mock}
