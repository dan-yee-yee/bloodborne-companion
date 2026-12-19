import contextlib
import difflib
import contextvars
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request

TOOL_TIMEOUT = float(os.environ.get("BB_TOOL_TIMEOUT", "60"))  # seconds, every API call a tool makes
API = os.environ.get("BB_API") or os.environ.get("BB_API_URL") or "http://127.0.0.1:8765"  # BB_API: the benchmark points this at a mock server (default base)
_BASE = contextvars.ContextVar("bb_api_base", default=None)  # per-thread override: parallel eval jobs each use their own mock session


def base():
    """API base URL for the calling thread/context: its api_base() override, else the module default API."""
    return _BASE.get() or API


@contextlib.contextmanager
def api_base(url):
    """Point every tool call made inside this block (in this thread) at `url`; the real API path is unchanged."""
    tok = _BASE.set(url)
    try:
        yield
    finally:
        _BASE.reset(tok)


def _get(path, timeout=None):
    with urllib.request.urlopen(base() + path, timeout=timeout or TOOL_TIMEOUT) as r:
        return json.load(r)


def _post(path, body=None, timeout=None):
    req = urllib.request.Request(base() + path, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout or TOOL_TIMEOUT) as r:
        return json.load(r)


def get_player():
    return _get("/player")


def get_stats():
    return _get("/stats")


def _lamp_names():
    try:
        return sorted({m["name"] for m in _get("/lamp")["matches"]})
    except Exception:
        return []  # API down at import: no enum, the API still validates


def _map_names():
    try:
        return sorted({m["area"] for m in _get("/lamp")["matches"] if m.get("area")})
    except Exception:
        return []


LAMPS = _lamp_names()
MAPS = _map_names()

# Spoken/typed names -> exact names ("First Floor Sick Room" -> "1st Floor Sickroom"). The model copies what the
# user said (Whisper text), and the API only takes exact names.
_NUM_WORDS = {"first": "1st", "second": "2nd", "third": "3rd", "fourth": "4th", "one": "1", "two": "2", "three": "3"}
_FILLER = {"the", "lamp", "to", "of", "dlc"}


def _norm(name):
    """Lowercase, drop [DLC] / punctuation / filler words, number words -> digits, then no spaces."""
    words = re.sub(r"\[.*?\]", " ", name.lower()).replace("'", "")
    words = re.sub(r"[^a-z0-9]+", " ", words).split()
    return "".join(_NUM_WORDS.get(w, w) for w in words if w not in _FILLER)


def resolve_name(name, choices, accept=0.75, margin=0.08):
    """(exact choice, None) or (None, [up to 3 closest choices]). Exact after _norm, else a unique substring,
    else the closest by similarity when clearly ahead of the runner-up."""
    if name in choices:
        return name, None
    q = _norm(name or "")
    if not q:
        return None, []
    normed = {c: _norm(c) for c in choices}
    exact = [c for c, n in normed.items() if n == q]
    if len(exact) == 1:
        return exact[0], None
    contains = [c for c, n in normed.items() if q in n]
    if len(contains) == 1 and len(q) >= 4:
        return contains[0], None
    scored = sorted(((difflib.SequenceMatcher(None, q, n).ratio(), c) for c, n in normed.items()), reverse=True)
    if scored and scored[0][0] >= accept and (len(scored) == 1 or scored[0][0] - scored[1][0] >= margin):
        return scored[0][1], None
    return None, (contains or [c for r, c in scored if r >= 0.6])[:3]  # nothing close: [] (not unrelated names)


def _item_names():
    """Base item names (no '+N' levels, no unnamed rows) from data/item_names.json: the option set for fuzzy items."""
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "item_names.json")
        names = {v["name"] for v in json.load(open(path)).values()}
    except Exception:
        return []
    return sorted(n for n in names if n and n != "*" and not re.search(r" \+\d+$", n))


ITEMS = _item_names()


def fix_item(name):
    """(exact item name, None) or (None, [closest]): 'Amygdala Arm' -> 'Amygdalan Arm'."""
    if not ITEMS or not name:
        return None, []
    return resolve_name(name, ITEMS)


def _resolve(kind, name, choices):
    """(exact name, None) or (None, error dict for the model)."""
    if not choices:
        return name, None  # API down at import: no list, the API still validates
    exact, close = resolve_name(name, choices)
    if exact:
        return exact, None
    if close:
        return None, {"error": f"unknown {kind} {name!r}: ask the user which one they mean", "closest": close}
    err = {"error": f"{name!r} is not a {kind}"}
    if kind == "lamp":  # teleport turns an item name into start_nav itself (the model ignored hints)
        err["next_call"] = {"name": "start_nav", "arguments": {"item": name}}
    return None, err


TELEPORT_TIMEOUT = max(TOOL_TIMEOUT, 120.0)  # a cross-map teleport waits for the game to load the map (up to 90 s)


def teleport(lamp=None, x=None, y=None, z=None, map=None):
    if lamp:
        asked = lamp
        lamp, err = _resolve("lamp", lamp, LAMPS)
        if err:
            if "next_call" in err:  # not a lamp: an item? ('take me to the Saw Spear') -> guide there instead
                asked = fix_item(asked)[0] or asked
                items = _get("/item?q=" + urllib.parse.quote(asked)).get("matches", [])
                if items:
                    r = start_nav(item=asked)
                    if "started" in r:
                        r["note"] = (f"{asked!r} is an item, not a lamp: the player was NOT moved; live directions "
                                     "to it started instead. Reply: 'Directions to <item> are on screen.'")
                    return r
            return err
        body = {"lamp": lamp}
    elif None not in (x, y, z):
        if not map:
            return {"error": "coordinates need a map: give map (the map the coordinates are on), or a lamp name", "valid_maps": MAPS}
        map, err = _resolve("map", map, MAPS)
        if err:
            return err
        body = {"x": x, "y": y, "z": z, "map": map}
    else:
        return {"error": "give a lamp name, or all of x, y, z with map"}
    req = urllib.request.Request(
        base() + "/teleport",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=TELEPORT_TIMEOUT) as r:
        return json.load(r)


def kill_nearest():
    req = urllib.request.Request(base() + "/kill_nearest", data=b"{}", headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=TOOL_TIMEOUT) as r:
        return json.load(r)


def set_speed(scale):
    """Set the player's movement speed multiplier (0.1-5, 1 = normal). WRITES game state; reset with scale=1."""
    req = urllib.request.Request(base() + "/speed", data=json.dumps({"scale": scale}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=TOOL_TIMEOUT) as r:
        return json.load(r)


def _menu_trim(d):
    """Small-model view of a /menu/equip or /menu/use result: ok, slot, item, what changed, error. No trace."""
    out = {"ok": d.get("ok")}
    for k in ("slot", "item", "dry_run", "note", "error", "valid_slots"):
        if d.get(k) is not None:
            out[k] = d[k]
    b, a = d.get("before"), d.get("after")
    if isinstance(b, dict) and isinstance(a, dict):  # equip: slot -> item names
        out["changed"] = {s: f"{b.get(s) or 'empty'} -> {a.get(s) or 'empty'}" for s in a if b.get(s) != a.get(s)}
    elif isinstance(b, int) and isinstance(a, int):  # use: item count
        out["count"] = f"{b} -> {a}"
    return out


def equip(slot, item=None):
    """Equip an item into a slot, or unequip the slot (item omitted). WRITES game state via the in-game menu."""
    body = {"slot": slot} | ({"item": item} if item else {})
    req = urllib.request.Request(base() + "/menu/equip", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=TOOL_TIMEOUT) as r:
        return _menu_trim(json.load(r))


def use_item(item, confirm=False):
    """Use one consumable. confirm=False = dry run (nothing consumed). confirm=True CONSUMES one (irreversible)."""
    req = urllib.request.Request(base() + "/menu/use", data=json.dumps({"item": item, "confirm": bool(confirm)}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=TOOL_TIMEOUT) as r:
        return _menu_trim(json.load(r))


def get_enemies():
    """Nearby living hostile enemies, trimmed for the small model: type, HP, distance, boss flag."""
    d = _get("/enemies?n=5")
    return d if "error" in d else {"count": d["count"], "nearest": [
        {"hp": e["hp"], "max_hp": e["max_hp"], "distance_m": e["distance"], "boss": e["boss"]} for e in d["enemies"]]}


def find_lamp(query):
    """Search lamps by name (any map). Trimmed for the small model: name + area only."""
    d = _get("/lamp?q=" + urllib.parse.quote(query or ""))
    ms = d.get("matches", [])
    return {"total": len(ms), "lamps": [{"name": m["name"], "area": m["area"]} for m in ms[:10]]}


def find_item(query):
    """Search item pickup locations by item name (any map). Trimmed: first 5 pickups."""
    if not query:
        return {"error": "give an item name"}
    d = _get("/item?q=" + urllib.parse.quote(query))
    ms = d.get("matches", [])
    out = {}
    if not ms:  # misspelled / misheard name: retry with the closest real item name
        fixed, close = fix_item(query)
        if fixed and fixed != query:
            ms = _get("/item?q=" + urllib.parse.quote(fixed)).get("matches", [])
            out["matched_name"] = fixed
        elif close:
            return {"total": 0, "error": f"no item named {query!r}: ask the user which one they mean", "closest": close}
        if not ms and fixed:
            out["note"] = "real item, but no map pickup is mapped for it (shop, drop, gift or boss reward: not in our data)"
    return {**out, "total": len(ms), "pickups": [{"name": m["name"], "area": m["area"], "count": m["count"],
                                           "in_chest": m["in_chest"], "hidden": m["hidden"]} for m in ms[:5]]}


def list_quests():
    """All quests for the small model (see _list_trim). Server output is the full index."""
    return _list_trim(_get("/quests"))


def _list_trim(d):
    """Small-model view of GET /quests: names grouped by status. in_progress: name + next step + area; failed: name + why;
    others: names only. Empty groups are dropped."""
    if "quests" not in d:
        return d
    out = {}
    for q in d["quests"]:
        s = q["status"]
        if s == "in_progress":
            nxt = q.get("next") or {}
            item = {"name": q["name"], "next_step": nxt.get("step"), "area": nxt.get("area")}
        elif s == "failed":
            item = {"name": q["name"], "why": q.get("failed_reason")}
        else:
            item = q["name"]
        out.setdefault(s, []).append({k: v for k, v in item.items() if v} if isinstance(item, dict) else item)
    return out


def _quest_trim(d):
    """Small-model view of GET /quest, < 2600 chars for any quest: name, status (failed: why, no next step), the NEXT open
    step (substep, location hint, tips, guide call), the step list with done steps only counted, failure rules, rewards."""
    if "error" in d:
        return d
    steps = d.get("steps", [])
    done, failed = d.get("done"), d.get("failed") is True
    any_done = any(s["done"] is True or any(x["done"] is True for x in s["substeps"]) for s in steps)
    status = ("failed" if failed else "unknown" if done is None else "done" if done else
              "in_progress" if any_done else "not_started")
    out = {"name": d["name"], "status": status}  # summary dropped: it repeats the step list, rewards and warnings
    if failed:
        out["why"] = d.get("failed_reason")
    if d.get("controls") and status == "not_started":  # button layout: only for a new player
        out["controls"] = d["controls"]
    nxt = d.get("next")
    if nxt and done is not True and not failed:
        i = next(k for k, s in enumerate(steps) if s["id"] == nxt["step_id"])
        st = steps[i]
        todo = [x["text"] for x in st["substeps"] if x["done"] is not True and x["text"] != nxt["substep"]]
        out["next"] = {k: v for k, v in {
            "step": nxt["step"], "area": nxt["area"], "substep": nxt["substep"], "location_hint": st["text"][:700],
            "missable": st.get("missable") or None, "deadline": st.get("deadline"),
            "then": todo or None, "tips": (st.get("tips") or [])[:3] or None, "optional": nxt.get("optional") or None,
            "guide": ({"to": nxt["goal"]["name"], "call": {"name": "start_nav", "arguments": {"quest": d["name"]}}}
                      if nxt.get("goal") else None)}.items() if v}
    # done steps are only counted (no names); the next 6 open steps as strings, the rest counted; MISSED = can't be done any more
    open_ = [(k, s) for k, s in enumerate(steps) if s["done"] is not True]
    out["done_steps"] = len(steps) - len(open_)
    out["steps"] = [f"{k + 1}. {s['name']} ({s['area']})" + (" MISSED" if s.get("missed") is True else "") for k, s in open_[:6]]
    if len(open_) > 6:
        out["later_steps"] = len(open_) - 6
    if d.get("reward"):
        out["reward"] = d["reward"]
    if d.get("failure_rules"):
        out["failure_rules"] = [r[:160] for r in d["failure_rules"][:4]]
    return {k: v for k, v in out.items() if v is not None and v != []}


def get_quest(query):
    """One quest, trimmed for the small model (see _quest_trim)."""
    if not query:
        return {"error": "give a quest name"}
    return _quest_trim(_get("/quest?q=" + urllib.parse.quote(query)))


def get_info(query):
    """Everything known about ONE thing in one object (item / boss / flag key), read live; trimmed for a small model."""
    if not query:
        return {"error": "give an item, boss or flag name"}
    d = _get("/info?q=" + urllib.parse.quote(query))
    exact = d.get("kind") == "item" or (d.get("name") and _norm(d["name"]) == _norm(query))
    if not exact:  # nothing, or only a partial boss/flag hit ('Amygdala Arm' -> boss Amygdala): try the item names
        fixed, close = fix_item(query)
        if fixed:
            d = _get("/info?q=" + urllib.parse.quote(fixed))
        elif close and d.get("error"):
            d["closest"] = close
    st = d.get("curr_level_stats")
    if isinstance(st, dict):
        d["curr_level_stats"] = {k: v for k, v in st.items() if k not in ("cat", "row", "name", "sell_value", "display_type", "upgrade_origin", "upgrade_material", "physical", "magic", "fire", "lightning")}  # attack lines are in "attack"
    for k in ("stats_id", "level_source", "stored"):
        d.pop(k, None)
    desc = d.get("description")
    if isinstance(desc, dict):  # first paragraph only: captions run 300-600 chars
        d["description"] = (desc.get("info") or (desc.get("caption") or "").split("\n\n")[0]).replace("\n", " ") or None
    ar = d.get("attack_rating")
    if isinstance(ar, dict) and isinstance(ar.get("computed"), dict):  # one number per menu line: live (equipped) else computed
        d["attack_rating"] = {k: v.get("total") for k, v in ar["computed"].items()}
        if ar.get("live") is not None:
            d["attack_rating"]["in_game_now"] = ar["live"]
    if isinstance(d.get("attack"), dict):
        d["attack"] = {k: v for k, v in d["attack"].items() if v}
    src = d.get("sources")
    if isinstance(src, dict):
        d["sources"] = src.get("shown", [])[:3]
    loc = d.get("locations")
    if isinstance(loc, dict):
        d["locations"] = {"total": loc["total"], "shown": [{k: l[k] for k in ("area", "in_chest", "hidden", "picked_up")} for l in loc["shown"][:3]]}
    return d


def get_inventory(category=None):
    """Every item held right now (ids, names, counts, equipped slots), read live; optional category filter."""
    return _get("/inventory" + ("?category=" + urllib.parse.quote(category) if category else ""))


def check_flag(key=None):
    """LIVE read of one catalogue flag (exact key or a few words) with its meaning; no key = short help."""
    if not key:
        return _get("/flag")
    return _get("/flag?key=" + urllib.parse.quote(key))



# --- in-game chat output (shared by main.py's chat loop and the nav thread) -------------------------
CHAT_DIR = None
_chat_lock = threading.Lock()


def set_chat_dir(path):
    global CHAT_DIR
    CHAT_DIR = path


def write_chat(role, text):
    """One JSON line to <chat dir>/chat_out.jsonl (role 'assistant' = a chat message, 'nav' = the live
    nav status line, empty text clears it). Without a chat dir: printed."""
    if not CHAT_DIR:
        if text:
            print(f"[{role}] {text}", flush=True)
        return
    with _chat_lock, open(os.path.join(CHAT_DIR, "chat_out.jsonl"), "a") as f:
        f.write(json.dumps({"role": role, "text": text}, ensure_ascii=False) + "\n")


# --- live navigation ----------------------------------------------------------------------------
_navs = {}  # base URL -> state dict: one live nav per API (parallel eval sessions must not stop each other's)


def _nav_state(b=None):
    return _navs.setdefault(b or base(), {"stop": None, "resp": None, "thread": None, "target": None})


def _nav_text(d):
    if d.get("error"):
        return f"nav: {d['error']}"
    if d.get("arrived"):
        return "ARRIVED (nav still running)"
    dist = d.get("distance", 0)
    far = f"{dist:.0f}" if dist >= 10 else f"{dist:.1f}"
    s = f"{str(d.get('direction', '?')).upper()} {far} m"
    if abs(d.get("goal_distance", dist) - dist) > 2:
        s += f"  (goal {d['goal_distance']:.0f} m)"
    return s


def _nav_worker(query, stop, target, b):
    last_key, last_t = None, 0.0
    resp = None
    _nav = _nav_state(b)  # this worker runs in its own thread: it carries its base URL explicitly
    try:
        resp = urllib.request.urlopen(b + "/nav/stream?" + query, timeout=TOOL_TIMEOUT)
        _nav["resp"] = resp
        for raw in resp:
            if stop.is_set():
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            d = json.loads(line[5:])
            if "error" in d or d.get("same_map") is False:
                write_chat("nav", _nav_text(d) if "error" in d else "nav: target is on another map")
                return
            key = (d.get("direction"), round(d.get("distance", 0)), bool(d.get("arrived")))
            now = time.time()
            # Changed (at most 2/s) or a 2 s heartbeat: the game dims a status that stops refreshing.
            if (key != last_key and now - last_t >= 0.5) or now - last_t >= 2.0:
                write_chat("nav", _nav_text(d))
                last_key, last_t = key, now
    except Exception as e:
        if not stop.is_set():
            write_chat("nav", f"nav: stream lost ({type(e).__name__})")
    finally:
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        if _nav["stop"] is stop:
            _nav.update(stop=None, resp=None, thread=None, target=None)


def stop_nav():
    _nav = _nav_state()
    stop = _nav["stop"]
    if stop is None:
        write_chat("nav", "")
        return {"stopped": False, "note": "no navigation was running"}
    target = _nav["target"]
    stop.set()
    resp = _nav["resp"]
    if resp is not None:
        try:
            resp.close()
        except Exception:
            pass
    write_chat("nav", "")
    return {"stopped": True, "target": target}


def start_nav(lamp=None, item=None, quest=None):
    if sum(bool(x) for x in (lamp, item, quest)) != 1:
        return {"error": "give exactly one of lamp, item or quest"}
    if item and LAMPS:
        as_lamp, _ = resolve_name(item, LAMPS)  # a lamp name passed as item ('guide me to Great Bridge')
        if as_lamp:
            lamp, item = as_lamp, None
    if item:
        item = fix_item(item)[0] or item
    if quest:  # the quest's next open step: its guide target (the server reads the live flags)
        query = "quest=" + urllib.parse.quote(quest)
    elif lamp:
        lamp, err = _resolve("lamp", lamp, LAMPS)
        if err:
            return err
        query = "lamp=" + urllib.parse.quote(lamp)
    else:
        query = "item=" + urllib.parse.quote(item)
    first = _get("/nav?" + query)  # validates the target and gives the route summary
    if "error" in first:
        return first
    if not first.get("same_map"):
        args = {"quest": quest} if quest else {"lamp": lamp} if lamp else {"item": item}
        if "cross_map_nav" in FUNCTIONS:  # plugin: warp to a lamp on the target's map, then guide (moves the player)
            return {"error": "target is on another map: call cross_map_nav to warp there and start directions",
                    "target": (first.get("target") or {}).get("name"), "next_call": {"name": "cross_map_nav", "arguments": args}}
        return {"error": "target is on another map: navigation only works within the current map",
                "target": first.get("target")}
    stop_nav()
    _nav = _nav_state()
    stop = threading.Event()
    name = (first.get("target") or {}).get("name") or lamp or item or quest
    _nav.update(stop=stop, target=name)
    th = threading.Thread(target=_nav_worker, args=(query, stop, name, base()), daemon=True)
    _nav["thread"] = th
    th.start()
    return dict({"started": name, "goal_distance": first.get("goal_distance"),
                 "route": (first.get("route") or {}).get("length"),
                 "note": "live directions now appear in the in-game chat; they keep running until stop_nav"},
                **({"step": (first.get("target") or {}).get("step")} if quest else {}))


ALL_FUNCTIONS = {
    "get_player": get_player,
    "get_stats": get_stats,
    "teleport": teleport,
    "kill_nearest": kill_nearest,
    "get_enemies": get_enemies,
    "set_speed": set_speed,
    "start_nav": start_nav,
    "stop_nav": stop_nav,
    "find_lamp": find_lamp,
    "find_item": find_item,
    "list_quests": list_quests,
    "get_quest": get_quest,
    "check_flag": check_flag,
    "get_info": get_info,
    "get_inventory": get_inventory,
    "equip": equip,
    "use_item": use_item,
}

ALL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_player",
            "description": "Get the player's LIVE STATE: where they are and their current HP and stamina. "
                           "Returns: in_world, pos (x, y, z), yaw (facing), map (name of the current area, e.g. 'Central Yharnam'), "
                           "hp and max_hp, stamina and max_stamina. "
                           "USE THIS for: where am I, what map/area am I in, my HP / health / hp, max HP, stamina, which way I am facing. "
                           "DO NOT USE for level, blood echoes, or attributes (vigor, endurance, strength, skill, bloodtinge, arcane): use get_stats for those. "
                           "Returns in_world=false at the title screen or while loading.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stats",
            "description": "Get the player's CHARACTER STATS (not location, not HP): level, blood echoes, and the six attributes. "
                           "Returns: level, echoes (blood echoes), vigor, endurance, strength, skill, bloodtinge, arcane. "
                           "USE THIS for: level, my level, blood echoes / echoes / souls, attributes (vigor, endurance, strength, skill, bloodtinge, arcane). "
                           "DO NOT USE for HP, max HP, stamina, position, or map: use get_player for those.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "teleport",
            "description": "Move the player to a lamp (by name) or to x, y, z coordinates. WRITES game state. "
                           "Use for 'take me to / go to / teleport me to <lamp>'. "
                           "A lamp can be on ANY map: if it is on another map the game loads that map first (can take up to a minute) and the player arrives at the lamp. "
                           "x, y, z coordinates need `map` (the map they are on) and only work on the player's CURRENT map; to go to another map give a lamp instead. "
                           "Call get_player first to check the current map. Only use when the user asks to be teleported.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lamp": dict({"type": "string", "description": "Exact lamp name, on any map."}, **({"enum": LAMPS} if LAMPS else {})),
                    "map": dict({"type": "string", "description": "Map the coordinates are on (required with x, y, z; the current map)."}, **({"enum": MAPS} if MAPS else {})),
                    "x": {"type": "number", "description": "X coordinate (use with y, z and map)"},
                    "y": {"type": "number", "description": "Y coordinate"},
                    "z": {"type": "number", "description": "Z coordinate"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kill_nearest",
            "description": "Instantly KILL the single nearest enemy (within 25 m; bosses refused). WRITES game state. "
                           "Only call when the user explicitly asks to kill / destroy / get rid of the nearest enemy. "
                           "For questions about nearby enemies use get_enemies instead. Returns ok, distance, hp_before, hp_after.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_speed",
            "description": "Set the player's MOVEMENT SPEED multiplier. WRITES game state. Only call when the user explicitly asks to "
                           "run/move faster or slower, or to reset speed (scale 1 = normal). Not for position (use get_player). "
                           "Returns ok, requested, confirmed. Resets to normal when the game restarts.",
            "parameters": {"type": "object", "properties": {
                "scale": {"type": "number", "description": "Multiplier from 0.1 to 5; 1 = normal, 2 = twice as fast."}},
                "required": ["scale"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_enemies",
            "description": "List the nearest living enemies: count, and for each its HP, max HP, distance in metres and whether it is a boss. "
                           "Read-only; kills nothing. Use for 'any enemies nearby', 'how many enemies', 'how far is the nearest enemy'.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "start_nav",
            "description": "Start LIVE navigation: the player's direction + distance to a lamp or item update continuously in the in-game chat until stop_nav is called. Use when asked for directions / guide me / how do I get to X, or 'take me to <item>'. NOT for 'take me to <lamp>': that is teleport. Same map only. Give exactly one of lamp, item or quest. 'guide me there' / 'take me there' after a quest step -> quest=<that quest>. Does not move the player.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lamp": dict({"type": "string", "description": "Exact lamp name."}, **({"enum": LAMPS} if LAMPS else {})),
                    "item": {"type": "string", "description": "Item name to find, e.g. 'Hunter Hat'."},
                    "quest": {"type": "string", "description": "Quest name, e.g. 'main path': guide to the NEXT step of that quest (its lamp, boss door or NPC)"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stop_nav",
            "description": "Stop the live navigation started by start_nav and clear it from the chat. Use when the user asks to stop or cancel navigation.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_lamp",
            "description": "Search lamps (checkpoints) by name on any map. Returns each match's name and area. Read-only; does not move the player. Use when asked whether a lamp exists, which area a lamp is in, or to list lamps.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Part of the lamp name, e.g. 'bridge'. Empty string lists all."}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_item",
            "description": "Look up where an item can be picked up in the world (area, chest or hidden). Read-only; does not start navigation. Use when asked where an item is found. Map pickups only: if it returns nothing the item may come from a boss, NPC or quest (use get_quest). Use start_nav instead when asked for directions to it.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Item name, e.g. 'Hunter Hat'."}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_quests",
            "description": "List all quests/questlines/item hunts/endings (e.g. Eileen the Crow, Alfred and Queen Annalise, the Umbilical Cord hunt) with status (not_started, in_progress, done, failed, unknown = game not readable), substeps done, and the NEXT step to do. Short. Read-only. Use for: what quests do I have, what should I do next, quest progress, and to see which quest covers a thing the user asks about. Includes the 'Main Path' guide (route and order of areas, bosses, gates). Then ALWAYS call get_quest for the details of the one that fits before answering.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_quest",
            "description": "Get ONE quest in full: official steps, each with substeps and done flags, the area, deadlines/missable warnings, failure rules, rewards, and the next substep. Read-only. Use when asked how to do a quest, where a quest step is, what is left, or how/where to get a quest-related item (e.g. umbilical cords, Queenly Flesh), revive an NPC, or reach an ending. ALSO use it for route/progression questions: where do I go next, how do I open or reach a gate/area, what comes after a boss (query 'main path'). Check this when find_item/get_info have no pickup location. For 'what do I do next?' / 'I'm new, where do I start?' use query 'main path'.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Quest, NPC, quest item or ending name, e.g. 'Eileen', 'Annalise', 'umbilical cord'."}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_info",
            "description": "Everything known about ONE thing by name, in one object, read live from the game. Item (weapon, armor, consumable): stats, where it is found (map pickups, already picked up?), whether I hold it, how many, which slot it is equipped in. Boss: defeated or not + where it is. Read-only. Use for: do I have X, am I using X, X stats, where to find X, did I beat the boss. Not for directions (find_item/start_nav), not for quest steps (get_quest).",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Item or boss name, e.g. 'Saw Cleaver', 'Black Hood', 'Cleric Beast'."}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_inventory",
            "description": "List EVERYTHING I hold right now, read live: each item's id, name, category (weapon/armor/goods), count, and where it is equipped (equipped_in: right hand, left hand, head, ...). Also counts per category and totals. Read-only. Use for: what weapons/armor/items do I have, how many items, what am I wearing/using, compare my gear. For ONE named item use get_info.",
            "parameters": {
                "type": "object",
                "properties": {"category": {"type": "string", "enum": ["all", "weapon", "armor", "goods"], "description": "Only list this category; 'all' or omit = everything."}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_flag",
            "description": "Read ONE game-state flag LIVE from the running game: is a boss defeated, did an NPC talk/gift happen, is an item held or bought, was an area reached. Read-only. key = an exact key or a few words, e.g. 'boss_rom', 'eileen_gift_bold_marks', 'gascoigne dead'. Several matches come back as a short list: call again with one key. Omit key for a short help. For quest steps use get_quest instead.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string", "description": "Flag key or a few words, e.g. 'boss_rom'."}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "equip",
            "description": "Equip an item into a slot, or UNEQUIP a slot (omit item). WRITES game state via the in-game menu (takes ~5-15 s). "
                           "WHEN: the user asks to equip, unequip, take off, swap, or put an item in a slot. "
                           "Slots: R1, R2 = right-hand weapons; L1, L2 = left-hand weapons; head, body, hands, legs = armor; Q1-Q5 = quick item slots. "
                           "Item = exact item name (e.g. 'Hunter Pistol'); a weapon only goes in a hand slot, armor only in its armor slot. "
                           "Returns ok, slot, item, changed (slot: before -> after), error. "
                           "WHEN NOT: questions about gear ('what is in my right hand', 'what am I wearing') -> get_inventory or get_info.",
            "parameters": {"type": "object", "properties": {
                "slot": {"type": "string", "enum": ["R1", "R2", "L1", "L2", "head", "body", "hands", "legs", "Q1", "Q2", "Q3", "Q4", "Q5"],
                         "description": "Slot to equip into or clear."},
                "item": {"type": "string", "description": "Item name to equip. Omit to unequip the slot."}},
                "required": ["slot"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "use_item",
            "description": "Use one consumable item (e.g. Molotov Cocktail) from the inventory. IRREVERSIBLE when confirm=true (consumes one). "
                           "Only when the user explicitly asks to use it now. Default confirm=false = DRY RUN (opens the Use box, cancels; nothing consumed). "
                           "Set confirm=true only after the user clearly asked. Takes ~5-15 s. "
                           "Returns ok, dry_run, item, count (before -> after), error. "
                           "WHEN NOT: questions about items -> get_inventory or get_info; putting an item in a quick slot -> equip.",
            "parameters": {"type": "object", "properties": {
                "item": {"type": "string", "description": "Exact item name, e.g. 'Molotov Cocktail'."},
                "confirm": {"type": "boolean", "description": "false (default) = dry run; true = really use one (consumes it)."}},
                "required": ["item"]},
        },
    },
]


def _load_plugins():
    """Register models/common/tools/<name>.py plugins (SPEC + run) into ALL_TOOLS / ALL_FUNCTIONS. Broken plugin = skipped."""
    import importlib.util
    import sys
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools")
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not f.endswith(".py") or f.startswith(("_", "test_")):
            continue
        try:
            spec = importlib.util.spec_from_file_location("bb_tool_" + f[:-3], os.path.join(d, f))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            name = mod.SPEC["function"]["name"]
        except Exception as e:
            print(f"tool plugin {f} failed to load: {e!r}", file=sys.stderr, flush=True)
            continue
        if name in ALL_FUNCTIONS:
            continue
        ALL_TOOLS.append(mod.SPEC)
        ALL_FUNCTIONS[name] = mod.run


_load_plugins()

# Tools the agent sees. ALL_* hold every tool; TOOLS / FUNCTIONS are the enabled subset, filtered IN PLACE by set_enabled()
# (other modules did `from tools_api import TOOLS`, so the list objects must stay the same). Default = DEFAULT_ENABLED;
# a bench config (models/bench/configs/*.json "tools") or env BB_TOOLS=a,b,c changes it without code edits.
DEFAULT_ENABLED = list(ALL_FUNCTIONS)  # every tool on by default
TOOLS = []
FUNCTIONS = {}


def tool_name(t):
    return t["function"]["name"]


def set_enabled(names):
    """Enable exactly these tools (None = DEFAULT_ENABLED, "all" = every tool). Unknown names are an error. Returns the names."""
    if names is None:
        names = DEFAULT_ENABLED
    elif names == "all" or names == ["all"]:
        names = [tool_name(t) for t in ALL_TOOLS]
    names = list(names)
    unknown = sorted(set(names) - set(ALL_FUNCTIONS))
    if unknown:
        raise ValueError(f"unknown tools {unknown}; known: {sorted(ALL_FUNCTIONS)}")
    TOOLS[:] = [t for t in ALL_TOOLS if tool_name(t) in names]
    FUNCTIONS.clear()
    FUNCTIONS.update({n: f for n, f in ALL_FUNCTIONS.items() if n in names})
    return [tool_name(t) for t in TOOLS]


set_enabled(os.environ["BB_TOOLS"].split(",") if os.environ.get("BB_TOOLS") else None)


def call_tool(name, arguments=None):
    if name not in FUNCTIONS:
        return {"error": f"unknown tool: {name}"}
    try:
        return FUNCTIONS[name](**(arguments or {}))
    except Exception as e:
        return {"error": str(e)}
