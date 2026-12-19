"""ONE read for 'everything about X': get(query, game) -> one fixed-shape object per kind, parts fetched together.
Kinds (resolvers, tried in order): item (weapon/armor/goods by name or tagged id), boss (name), flag (catalogue key).
Each object = {kind, query, id, name, ...parts}. A part that cannot be read is {"error": ...} or null, never a guess; the other
parts still come back. `game` = {"base": image base | None, "flag": callable(flag id) -> bool | None} (+ optional "read_inventory"/"read_equipped" overrides).
Read types behind it (each generic, parameterised by id): param row (data/item_params.json), flag bit (flags.py),
inventory scan + equipped slots (reader.py), static maps (data.py). Per-item data = ids in data/*.json only, no per-item code."""
import json, os
import math
import attack, catalogue, data, reader, scaling

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data")
_names = json.load(open(os.path.join(ROOT, "item_names.json")))
_params = json.load(open(os.path.join(ROOT, "item_params.json")))["items"]
_owned = json.load(open(os.path.join(ROOT, "weapon_owned_flags.json")))["weapons"]
_bosses = {b["name"]: b for b in json.load(open(os.path.join(ROOT, "boss_standpoints.json")))["bosses"]}
SKIP_NAMES = {"*", ""}


def _load(name, key=None):
    """Optional static file (data/<name>.json); missing -> {} so the part says 'error' instead of crashing get()."""
    try:
        d = json.load(open(os.path.join(ROOT, name + ".json")))
        return d[key] if key else d
    except (OSError, KeyError, ValueError):
        return {}


_text = _load("item_text")              # tools/build_item_text.py: item.msgbnd FMG 20/21 info, 24/25/26 caption
_sources = _load("item_sources", "items")  # tools/export_item_sources.py: ShopLineupParam + NpcParam/ItemLotParam
_upgrades = _load("upgrade_costs", "weapons")  # tools/export_upgrade_costs.py: EquipMtrlSetParam (row 100N = cost to reach +N)
_curves = _load("ar_curves")            # tools/export_ar_curves.py: CalcCorrectGraph  # item_names.json uses '*' for unnamed rows


SLOT_NAMES = {"R1": "right hand (R1)", "R2": "right hand, 2nd (R2)", "L1": "left hand (L1)", "L2": "left hand, 2nd (L2)",
              "head": "head", "body": "body", "hands": "hands", "legs": "legs"}  # plain words: the 4B misread bare "R1"


def _where(slots):
    return [SLOT_NAMES.get(x, x) for x in slots]


def _norm(s):
    return "".join(c for c in (s or "").lower() if c.isalnum())


# ---- item ----------------------------------------------------------------------------------------------
def _family(tid, cat):
    """Weapons: all upgrade levels of one weapon share id // 10000 (+N = id + 100*N; Uncanny/Lost = other families). Others: exact id."""
    return ("w", tid // 10000) if cat == "weapon" else ("x", tid)


def _resolve_item(q):
    """-> (tagged id, [alternative names]) or (None, []). Exact name/id first, then base items (no '+N') containing the text."""
    s = str(q).strip()
    if s.isdigit() and s in _names:
        return int(s), []
    n = _norm(s)
    if not n:
        return None, []
    named = [(k, v) for k, v in _names.items() if v["name"] not in SKIP_NAMES]
    exact = [int(k) for k, v in named if _norm(v["name"]) == n]
    if exact:
        return exact[0], []
    base = [(int(k), v["name"]) for k, v in named if n in _norm(v["name"]) and "+" not in v["name"]]
    base.sort(key=lambda x: (len(x[1]), x[0]))
    if not base:
        return None, []
    return base[0][0], [name for _, name in base[1:6]]


def _item(q, game):
    tid, alts = _resolve_item(q)
    if tid is None:
        return None
    meta = _names[str(tid)]
    cat, name = meta["cat"], meta["name"]
    out = {"kind": "item", "query": q, "id": tid, "name": name, "category": cat}
    if alts:
        out["alternatives"] = alts
    locs = data.locations_for(tid if cat != "weapon" else (tid // 10000) * 10000)
    base = (tid // 10000) * 10000
    flag = game.get("flag")
    shown = []
    for loc in locs[:5]:
        v = None
        if flag and loc.get("pickup_flag"):
            try:
                v = bool(flag(loc["pickup_flag"]))
            except Exception:
                v = None
        shown.append(dict(loc, picked_up=v))
    out["locations"] = {"total": len(locs), "shown": shown,
                        "note": "map treasures only (no shop, drop, gift or boss sources mapped); picked_up = lot flag ON (community meaning, unverified)"}
    ow = _owned.get(str(base)) if cat == "weapon" else None
    if ow:
        on = None
        if flag:
            try:
                on = bool(flag(ow["flag"]))
            except Exception:
                on = None
        out["owned_flag"] = {"flag": ow["flag"], "on": on, "verified": "community"}
    else:
        out["owned_flag"] = None
    out["inventory"] = inv = _inventory(tid, cat, game)
    # Stats of the level the player HOLDS (equipped copy first, else the highest held level); not held / game off:
    # the asked id's level. Every level has its own param row (+N = base + 100*N).
    sid, source = tid, {False: "asked (not held)", None: "asked (inventory not read)"}.get(inv.get("held"), "asked (exact id)")
    if cat == "weapon" and inv.get("held"):
        held = inv.pop("_held_ids")
        sid, source = held[0], "held"
    inv.pop("_held_ids", None)
    if cat == "weapon":
        out["upgrade"] = (sid % 10000) // 100
    out["level_source"] = source
    out["stats_id"] = sid
    out["curr_level_stats"] = st = _params.get(str(sid)) or {"error": "no param row exported for this id"}
    recs = inv.pop("_records", None)
    out["location"] = ("carried" if inv.get("held") else "not carried") if inv.get("held") is not None else None
    out["stored"] = _stored(tid, cat, game)
    if out["location"] == "not carried" and (out["stored"].get("count") or 0) > 0:
        out["location"] = "stored"
    elif out["location"] == "carried" and (out["stored"].get("count") or 0) > 0:
        out["location"] = "carried + stored"
    out["description"] = _description(sid)
    out["sources"] = _item_sources(base if cat == "weapon" else tid)
    if cat == "weapon":
        stats = _stats(game)
        out["scaling_letters"] = {k: scaling.letter(st.get("scaling_" + k) or 0) for k in STATS} if "error" not in st else st
        out["attack"] = _attack_static(st)
        out["meets_requirements"] = _meets(st, stats)
        out["attack_rating"] = _attack_rating(st, stats, inv, game)
        out["upgrade_cost"] = _upgrade_cost(sid, game)
        obj = _weapon_object(sid, recs, inv, game)
        out["durability"] = ({"current": obj["durability"], "max": st.get("max_durability")} if obj and "error" not in obj
                             else {"current": None, "max": st.get("max_durability"), "error": (obj or {}).get("error", "not held")})
        out["gems"] = obj["gems"] if obj and "error" not in obj else None
    if cat == "goods":
        out["quick_slot"] = _quick_slots(tid, recs, game)
        out["rune_slot"] = None  # runes are goods 1600-1612; equipped-rune slots not mapped (no rune owned to test)
    return out


STATS = ("strength", "skill", "bloodtinge", "arcane")


def _stored(tid, cat, game):
    """Count in the Hunter's Dream storage box (weapons: any upgrade level). Unreadable -> count null + error."""
    if game.get("base") is None:
        return {"count": None, "error": "game not running / not in world"}
    try:
        st = game.get("read_storage", reader.read_storage)(game["base"])
    except Exception:
        st = None
    if st is None:
        return {"count": None, "error": "storage unreadable"}
    fam = _family(tid, cat)
    return {"count": sum(e["count"] for e in st if _names.get(str(e["id"]), {}).get("cat") == cat and _family(e["id"], cat) == fam)}


def _description(sid):
    """Game text for the id; upgrade levels without own text fall back to the base id."""
    for k in (sid, (sid // 10000) * 10000 if sid < 0x10000000 else sid):
        t = _text.get(str(k))
        if t and (t.get("caption") or t.get("info")):
            return {"info": t.get("info"), "caption": t.get("caption")}
    return {"info": None, "caption": None, "error": "no text in item.msgbnd for this id"}


def _item_sources(key):
    """Shops / drops / boss lots (map pickups are in 'locations'). Duplicate shop tiers collapsed to the cheapest."""
    rows = _sources.get(str(key))
    if not rows:
        return {"total": 0, "shown": []}
    seen, shown = {}, []
    for r in rows:
        k = (r.get("kind"), r.get("where"))
        if k in seen:
            continue
        seen[k] = 1
        shown.append({x: r.get(x) for x in ("kind", "where", "cost", "chance") if r.get(x) is not None})
    return {"total": len(rows), "shown": shown[:4]}


def _stats(game):
    base = game.get("base")
    if base is None:
        return None
    try:
        return game.get("read_stats", reader.read_stats)(base)
    except Exception:
        return None


def _attack_static(st):
    """Menu attack lines from the param row. Blood ATK has no field: display_type (row +0x106) picks the label for the
    one base value (1 Physical, 2 Blood, 0 both; getters 0x15EDA69 / 0x1A95BB0, OURS-VERIFIED disassembly)."""
    if "error" in st or st.get("display_type") is None:
        return {"error": "no param row / display_type"}
    dt, b = st["display_type"], st.get("physical") or 0
    return {"physical": b if dt != 2 else 0, "blood": b if dt != 1 else 0, "arcane": st.get("magic") or 0,
            "fire": st.get("fire") or 0, "bolt": st.get("lightning") or 0}


def _meets(st, stats):
    if "error" in st:
        return {"ok": None, "error": "no param row"}
    if not stats:
        return {"ok": None, "error": "stats not read (game off)"}
    short = {k: st.get("req_" + k) for k in STATS if (st.get("req_" + k) or 0) > (stats.get(k) or 0)}
    return {"ok": not short, "missing": short}


def _attack_rating(st, stats, inv, game):
    """With the player's stats. Live: the game's own per-slot total (equipped copy; trusted for display type 1 only:
    Hunter Pistol slot word 70 vs screen 70 +1). Computed: base + floor(sum base*scaling*curve(stat)) (CalcCorrectGraph);
    matches Saw Cleaver +4 (STR 12/SKL 10) and Hunter Pistol +1 (BT 9); elemental/Arcane terms unverified."""
    out = {"live": None, "computed": None}
    atk = _attack_static(st)
    if "error" in atk:
        return dict(out, error=atk["error"])
    if not stats:
        return dict(out, error="stats not read (game off)")
    dt = st["display_type"]
    comp = {}
    for line, stat_set in (("physical", ("strength", "skill") if dt == 0 else STATS[:3]), ("blood", ("bloodtinge",) if dt == 0 else STATS[:3])):
        b = atk[line]
        if b:
            ex = attack.bonus_split(st, stats, _curves, b, stat_set) if _curves else None
            comp[line] = {"base": b, "bonus": None if ex is None else int(math.floor(ex + 1e-9)),
                          "total": None if ex is None else b + int(math.floor(ex + 1e-9))}
    for line, field in (("arcane", "magic"), ("fire", "fire"), ("bolt", "lightning")):
        b = st.get(field) or 0
        if b:
            ex = attack.bonus_split(st, stats, _curves, b, ("arcane",)) if _curves else None
            comp[line] = {"base": b, "bonus": None if ex is None else int(math.floor(ex)), "total": None if ex is None else b + int(math.floor(ex)),
                          "verified": False}
    out["computed"] = comp
    out["stats_used"] = {k: stats.get(k) for k in STATS}
    slots = inv.get("equipped") or []
    if slots and dt == 1 and game.get("base") is not None:
        try:
            live = game.get("read_attack", reader.read_attack)(game["base"]) or {}
            out["live"] = live.get(slots[0])
        except Exception:
            pass
    if dt != 1:
        out["live_note"] = "game slot value not used for Blood ATK weapons (does not match the screen)"
    return out


def _upgrade_cost(sid, game):
    """Materials to reach the next level (EquipMtrlSetParam), with how many the player carries. Echo cost not in params."""
    u = _upgrades.get(str(sid))
    if not u:
        return {"next_level": None, "note": "max level or not upgradable"}
    have = {}
    if game.get("base") is not None:
        try:
            for e in game.get("read_inventory", reader.read_inventory)(game["base"]) or []:
                have[e["id"]] = have.get(e["id"], 0) + e["count"]
        except Exception:
            have = None
    mats = [{"name": m["name"], "count": m["count"], "have": (have or {}).get(m["id"], 0) if have is not None and game.get("base") is not None else None}
            for m in u["materials"]]
    return {"next_level": (u["next_id"] % 10000) // 100, "materials": mats,
            "enough": all(m["have"] is not None and m["have"] >= m["count"] for m in mats) if mats and mats[0]["have"] is not None else None}


def _weapon_object(sid, recs, inv, game):
    """Live weapon instance (durability, gems) of the held copy with id sid. Error dict when not readable."""
    if game.get("base") is None:
        return {"error": "game not running"}
    if not inv.get("held"):
        return {"error": "not held"}
    rec = next((r for r in recs or [] if r["id"] == sid and r.get("handle")), None)
    if not rec:
        return {"error": "no inventory record with a handle"}
    try:
        obj = game.get("read_weapon_object", reader.read_weapon_object)(game["base"], rec["handle"])
    except Exception as e:
        return {"error": repr(e)[:100]}
    if not obj or obj.get("id") != sid:
        return {"error": "weapon object unreadable or stale handle"}
    return obj


def _quick_slots(tid, recs, game):
    """Quick item slot numbers (1-6) holding this goods item; [] none; null + error unreadable."""
    if game.get("base") is None:
        return None
    try:
        q = game.get("read_quick_items", reader.read_quick_items)(game["base"])
    except Exception:
        q = None
    if q is None:
        return None
    idx = {r.get("index") for r in recs or [] if r["id"] == tid and r.get("index") is not None}
    return [i + 1 for i, v in enumerate(q) if v is not None and v in idx]


def _inventory(tid, cat, game):
    base = game.get("base")
    if base is None:
        return {"error": "game not running / not in world", "held": None}
    inv = game.get("read_inventory", reader.read_inventory)(base)  # injectable for tests / the bench mock
    eq = game.get("read_equipped", reader.read_equipped)(base)
    if inv is None:
        return {"error": "inventory unreadable", "held": None}
    fam = _family(tid, cat)
    mine = [e for e in inv if _names.get(str(e["id"]), {}).get("cat") == cat and _family(e["id"], cat) == fam]
    on = [v for _, v in sorted((eq or {}).items()) if v is not None and _family(v, cat) == fam
          and _names.get(str(v), {}).get("cat") == cat]
    held_ids = sorted({e["id"] for e in mine}, key=lambda i: (i not in on, -i))  # equipped first, then highest level
    return {"_held_ids": held_ids, "_records": mine, "held": bool(mine), "count": sum(e["count"] for e in mine),
            "entries": [{"id": e["id"], "name": _names[str(e["id"])]["name"], "count": e["count"]} for e in mine],
            "equipped": (on_slots := sorted(s for s, v in (eq or {}).items() if v is not None and _names.get(str(v), {}).get("cat") == cat
                                            and _family(v, cat) == fam)),
            "equipped_in": _where(on_slots)}


# ---- boss ----------------------------------------------------------------------------------------------
def _boss(q, game):
    n = _norm(q)
    hit = next((b for b in _bosses.values() if n and (n in _norm(b["name"]) or _norm(b["name"]) in n)), None)
    if not hit:
        return None
    key = next((k for k, e in catalogue.FLAGS.items() if e["kind"] == "boss_defeated" and _norm(hit["name"].split(",")[0]) in _norm(e["desc"])), None)
    out = {"kind": "boss", "query": q, "id": key, "name": hit["name"],
           "standpoint": {"map": hit["packed_map"], "x": hit["x"], "y": hit["y"], "z": hit["z"], "source": "bb-tools BossDestinations.cs"}}
    out["defeated"] = catalogue.read(key, game.get("flag")) if key else {"error": "no flag key in the catalogue"}
    return out


# ---- flag key --------------------------------------------------------------------------------------------
def _flag(q, game):
    k = str(q).strip().lower().replace(" ", "_")
    if k not in catalogue.FLAGS:
        return None
    return dict(catalogue.read(k, game.get("flag")), kind="flag", query=q, name=k, id=catalogue.FLAGS[k]["flag"])


RESOLVERS = (_flag, _item, _boss)  # exact catalogue key first, then item names, then bosses


def get(query, game):
    """-> info object, or {"error": "nothing matches", ...}. Never raises on a missing part."""
    if not str(query or "").strip():
        return {"error": "give a name, item id or flag key"}
    for r in RESOLVERS:
        try:
            obj = r(query, game)
        except Exception as e:  # a broken part must not hide the others
            obj = {"kind": r.__name__.strip("_"), "query": query, "error": repr(e)[:200]}
        if obj:
            return obj
    return {"error": "nothing matches", "query": query, "tried": [r.__name__.strip("_") for r in RESOLVERS]}


# ---- whole inventory -----------------------------------------------------------------------------------
PLACEHOLDER_IDS = {1000, 1000000}  # '*' row + Bare Fists: the game keeps empty-hand placeholder rows in the table (live, 2026-12-05)
CATEGORIES = ("weapon", "armor", "goods")


def _cat_of(tid):
    """Category from data/item_names.json; unknown id -> from the tag bits (0x2.. = gem/rune, not in our name table)."""
    c = _names.get(str(tid), {}).get("cat")
    return c or {0: "weapon", 1: "armor", 2: "gem_or_rune", 4: "goods"}.get(tid >> 28, "unknown")


def inventory(game, category=None):
    """Everything held right now: {equipped_now{slot words: name}, held, counts{cat: kinds}, total_kinds, total_count, items[{id,name,cat,count,equipped}]}.
    category = weapon|armor|goods filters `items` (counts stay complete). Game off / unreadable -> {error, held: None}."""
    if category == "all":
        category = None
    if category and category not in CATEGORIES:
        return {"error": f"bad category {category!r}", "valid_categories": list(CATEGORIES) + ["all"]}
    base = game.get("base")
    if base is None:
        return {"error": "game not running / not in world", "held": None}
    inv = game.get("read_inventory", reader.read_inventory)(base)
    eq = game.get("read_equipped", reader.read_equipped)(base) or {}
    if inv is None:
        return {"error": "inventory unreadable", "held": None}
    slots = {}
    for s, v in eq.items():
        if v is not None:
            slots.setdefault(v, []).append(s)
    items = {}
    for e in inv:
        tid = e["id"]
        if tid in PLACEHOLDER_IDS:
            continue
        it = items.get(tid)
        if it:
            it["count"] += e["count"]  # same id in two rows (e.g. two copies of a weapon)
            continue
        nm = _names.get(str(tid), {}).get("name")
        items[tid] = {"id": tid, "name": nm if nm not in SKIP_NAMES else None, "cat": _cat_of(tid), "count": e["count"],
                      "equipped": sorted(slots.get(tid, [])), "equipped_in": _where(sorted(slots.get(tid, [])))}
    allv = list(items.values())
    counts = {}
    for it in allv:
        counts[it["cat"]] = counts.get(it["cat"], 0) + 1
    shown = [it for it in allv if not category or it["cat"] == category]
    now = {SLOT_NAMES.get(sl, sl): (_names.get(str(v), {}).get("name") if v is not None else None) for sl, v in eq.items()
           if v is not None or sl in ("R1", "L1")}  # empty main hands shown as null; empty 2nd slots / armor left out
    return {"equipped_now": now, "held": True, "category": category or "all", "counts": counts, "total_kinds": len(allv),
            "total_count": sum(it["count"] for it in allv), "items": shown}
