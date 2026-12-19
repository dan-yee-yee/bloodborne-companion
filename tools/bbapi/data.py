"""Static world data lookups (item pickups, area names)."""
import json, os

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data")
_t = json.load(open(os.path.join(ROOT, "item_locations.json")))["treasures"]
_areas = json.load(open(os.path.join(ROOT, "area_names.json")))["areas"]


def area_name(packed):
    return _areas.get(f"0x{(packed >> 16):04X}")


def _area(t):
    """Treasure area name; item_locations.json leaves the raw map id ('m26_00_00_00') for some maps: use area_names.json (same packed map)."""
    a = t["area"]
    return (area_name(int(t["packed_map"], 16)) or a) if (not a or (a[0] == "m" and a[1:3].isdigit())) else a


def search_items(q, limit=25):
    q = q.lower()
    out, seen = [], set()
    for t in _t:
        for it in t["items"]:
            key = (it.get("tagged_id"), t["packed_map"], tuple(t["pos"]))
            if q in (it.get("name") or "").lower() and key not in seen:
                seen.add(key)
                out.append({"name": it["name"], "tagged_id": it["tagged_id"], "count": it["count"],
                            "chance": it.get("chance"), "map": t["map"], "packed_map": t["packed_map"],
                            "area": _area(t), "pos": t["pos"], "in_chest": t["in_chest"],
                            "hidden": t["hidden"], "pickup_flag": t["pickup_flag"]})
    return out[:limit]


_lamps = {}
for _l in json.load(open(os.path.join(ROOT, "lamp_positions.json")))["lamps"]:
    if _l.get("name") and (_l["entity_id"] not in _lamps or _l["map"] < _lamps[_l["entity_id"]]["map"]):
        _lamps[_l["entity_id"]] = _l
for _l in _lamps.values():  # lamp_positions.json leaves `area` empty on some maps (Mensis, Forbidden Woods, Yahar'gul): fill from area_names.json
    if not _l.get("area"):
        _l["area"] = area_name(int(_l["packed_map"], 16))


def _norm(s):
    return "".join(c for c in s.lower() if c.isalnum())


def lamp_names():
    return sorted({l["name"] for l in _lamps.values()})


def search_lamps(q="", limit=100):
    """Case/space/punctuation-insensitive substring match ('Sick Room' finds '1st Floor Sickroom')."""
    q = _norm(q)
    return [{"name": l["name"], "lamp_id": l["entity_id"], "map": l["map"], "packed_map": l["packed_map"],
             "area": l["area"], "pos": l["pos"]} for l in _lamps.values() if q in _norm(l["name"])][:limit]


def map_names():
    """Names of the maps that have at least one named lamp (the 'area' field of a lamp)."""
    return sorted({l["area"] for l in _lamps.values() if l.get("area")})


def resolve_map(name):
    """Map name (case/space/punctuation-insensitive, exact then substring) -> area id (packed >> 16) or None.
    Only maps with a lamp are known (lamp-only maps are also the only ones we can warp to)."""
    n = _norm(name or "")
    if not n:
        return None
    by = {}
    for l in _lamps.values():
        if l.get("area"):
            by[_norm(l["area"])] = int(l["packed_map"], 16) >> 16
    if n in by:
        return by[n]
    hits = {v for k, v in by.items() if n in k}
    return hits.pop() if len(hits) == 1 else None


def locations_for(tagged_id):
    """Map treasures containing this exact tagged id: [{map, area, pos, in_chest, hidden, pickup_flag, count, chance}]."""
    out, seen = [], set()
    for t in _t:
        for it in t["items"]:
            if it.get("tagged_id") == tagged_id and (t["pickup_flag"], tuple(t["pos"])) not in seen:  # same treasure repeats in map layers
                seen.add((t["pickup_flag"], tuple(t["pos"])))
                out.append({"kind": "map_treasure", "map": t["map"], "area": _area(t), "pos": t["pos"], "in_chest": t["in_chest"],
                            "hidden": t["hidden"], "pickup_flag": t["pickup_flag"], "count": it["count"], "chance": it.get("chance")})
    return out
