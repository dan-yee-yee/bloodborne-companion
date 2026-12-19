"""Quest model. Quest -> Step (official step) -> Substep (marker). Quest files: data/quests/*.json (global, read-only).
SOURCE OF TRUTH = the running game: every status is computed LIVE from event flags (catalogue: data/flags.json), nothing
about progress is stored. A substep has either
  `flag`        key in the flag catalogue (resolved here to the id), done = that flag is ON; or
  `any_flag`    list of catalogue keys: done = ANY of them is ON (e.g. which starting weapon was picked); or
  `implied_by`  substep id: the game has no flag for it, so it counts as done when that substep is done.
Substep `optional: true`: shown, but not needed for its step to be done, and never the step's next substep while a
required one is open. Quest `linear: true` (a route, e.g. the main path): a step also counts as done ("passed") once any
LATER required step is done, so a skipped optional step never stays "next". Step `optional: true`: not needed for the quest to be done.
Step `missed: {"any_flag": [keys]}`: a flag says the step can no longer be done. When ON and the step is not done it shows
`missed`, is never `next`, and does not block the quest from being done. Nothing left to do but the last required step was
missed -> the quest is `failed` ("Missed: ...").
Quest `failed: [{"any_flag": [keys], "text": why}]`: when the quest is not done and a rule is ON, the quest is `failed`
(first matching rule in list order gives failed_reason), with no next step.
Quest `category`: "main" | "npc" | "dlc" (passed through for the UI).
Step `goal` = the "guide me there" target the nav API uses: {"lamp": name} | {"item": name} | {"place", "map", "packed_map",
"pos"} (positions from our MSB-derived data files); resolved by goal_target(). Optional `warp_lamp`: the lamp a cross-map
warp should use for this goal (default: the nearest lamp, which can be PAST a boss, e.g. Great Bridge behind the Cleric Beast).
Game not readable -> done is None (unknown), never a guess. Step done = all required substeps done; quest done = all steps done
(a missed step does not count against it)."""
import glob, json, os, re, threading

import catalogue
import data

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data")
_lock = threading.Lock()
CATEGORIES = ("main", "npc", "dlc")
RESET_KINDS = ("npc_talk", "gift", "gesture")  # what /quest/reset may clear by default: never bosses, pickups, lamps, world state


def _norm(s):
    return "".join(c for c in s.lower() if c.isalnum())


def _resolve(path, where, keys):
    """Catalogue keys -> flag ids. Empty or unknown key -> ValueError: a data error, fail loudly at load."""
    es = [catalogue.get(k) for k in keys]
    if not keys or not all(es):
        raise ValueError(f"{path}: {where}: keys {list(keys)!r} empty or not all in data/flags.json")
    return [e["flag"] for e in es]


def load_quests(root=None):
    """Load quest files and resolve flag keys (substep `flag`/`any_flag`, step `missed`, quest `failed`, quest `reset_flags`)
    to ids via the catalogue. A key missing from the catalogue is a data error: fail loudly at load."""
    out = {}
    for p in sorted(glob.glob(os.path.join(root or ROOT, "quests", "*.json"))):
        q = json.load(open(p))
        if "category" in q and q["category"] not in CATEGORIES:
            raise ValueError(f"{p}: category {q['category']!r} not in {CATEGORIES}")
        for st in q["steps"]:
            for sb in st["substeps"]:
                if "flag" in sb:
                    e = catalogue.get(sb["flag"])
                    if not e:
                        raise ValueError(f"{p}: substep {sb['id']}: flag key {sb['flag']!r} not in data/flags.json")
                    sb.update(flag_key=sb["flag"], flag=e["flag"], flag_verified=e["verified"],
                              reset_game=sb.get("reset_game", e["kind"] in RESET_KINDS))
                elif "any_flag" in sb:
                    es = [catalogue.get(k) for k in sb["any_flag"]]
                    if not es or not all(es):
                        raise ValueError(f"{p}: substep {sb['id']}: any_flag keys {sb['any_flag']!r} empty or not all in data/flags.json")
                    sb.update(any_flag_keys=list(sb["any_flag"]), any_flag=[e["flag"] for e in es])
                elif "implied_by" not in sb:
                    raise ValueError(f"{p}: substep {sb['id']} has neither `flag`, `any_flag` nor `implied_by` (nothing in the game can report it)")
            if "missed" in st:
                ks = st["missed"].get("any_flag", [])
                st.update(missed_keys=list(ks), missed_flags=_resolve(p, f"step {st['id']} missed", ks))
            if "goal" in st:
                _check_goal(p, st)
        keys = q.get("reset_flags", [])
        for k in keys:
            if not catalogue.get(k):
                raise ValueError(f"{p}: reset flag key {k!r} not in data/flags.json")
        q["reset_flags"] = [catalogue.get(k)["flag"] for k in keys]
        sets = q.get("reset_set", {})
        for k in sets:
            if not catalogue.get(k):
                raise ValueError(f"{p}: reset_set key {k!r} not in data/flags.json")
        q["reset_set"] = {catalogue.get(k)["flag"]: bool(v) for k, v in sets.items()}  # {flag id: value the reset forces}
        q["failed"] = [{"keys": list(r["any_flag"]), "flags": _resolve(p, "failed rule", r["any_flag"]), "text": r["text"]}
                       for r in q.get("failed", [])]
        out[q["id"]] = q
    return dict(sorted(out.items(), key=lambda kv: (CATEGORIES.index(kv[1].get("category", "npc")), kv[0])))  # main path first


def _check_goal(path, st):
    """A step goal must name something the nav API can find: an existing lamp / item pickup, or a place with map + pos."""
    g = st["goal"]
    kinds = [k for k in ("lamp", "item", "place") if k in g]
    if len(kinds) != 1:
        raise ValueError(f"{path}: step {st['id']}: goal needs exactly one of lamp, item, place")
    if "lamp" in g and not [h for h in data.search_lamps(g["lamp"]) if data._norm(h["name"]) == data._norm(g["lamp"])]:
        raise ValueError(f"{path}: step {st['id']}: goal lamp {g['lamp']!r} not in the lamp data")
    if "item" in g and not data.search_items(g["item"], 1):
        raise ValueError(f"{path}: step {st['id']}: goal item {g['item']!r} has no map pickup")
    if "warp_lamp" in g and not [h for h in data.search_lamps(g["warp_lamp"]) if data._norm(h["name"]) == data._norm(g["warp_lamp"])]:
        raise ValueError(f"{path}: step {st['id']}: goal warp_lamp {g['warp_lamp']!r} not in the lamp data")
    if "place" in g and not (g.get("map") and g.get("packed_map") and len(g.get("pos") or []) == 3):
        raise ValueError(f"{path}: step {st['id']}: goal place needs map, packed_map and pos [x, y, z]")


QUESTS = load_quests()
NOTIFY = None  # set by the server: callable(dict) for "step completed" / "quest completed" popups


def _words(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower().replace("'s", "").replace("\u2019s", "")) if w not in ("the", "a", "an", "of", "quest", "questline")]


def find(q):
    """Quest by id, name or alias: exact first, else by whole words (a substring rule picks wrong quests once there are many:
    "nope" is inside "unopened"). Best = most words in common; every word of the query or of the alias must match."""
    n = _norm(q or "")
    if not n:
        return None
    named = [(quest, [quest["id"], quest["name"], *quest.get("aliases", [])]) for quest in QUESTS.values()]
    for quest, names in named:
        if any(n == _norm(x) for x in names):
            return quest
    qw, best = set(_words(q)), (0, None)
    same = lambda a, b: a == b or (min(len(a), len(b)) >= 5 and (a.startswith(b) or b.startswith(a)))  # plurals, cut-off names
    for quest, names in named:
        for x in names:
            xw = set(_words(x))
            hit = sum(any(same(a, b) for b in xw) for a in qw)
            if hit and (hit == len(qw) or sum(any(same(a, b) for a in qw) for b in xw) == len(xw)):
                score = hit + hit / len(xw)  # more words first, then the tighter alias
                if score > best[0]:
                    best = (score, quest)
    return best[1]


def _live(flag_reader, flag):
    """True/False from the game, None if unreadable."""
    if flag_reader is None:
        return None
    try:
        v = flag_reader(flag)
        return None if v is None else bool(v)  # a reader that says None means unknown: never turned into False
    except (LookupError, OSError, ValueError, TypeError):
        return None


def _prefetch(flag_reader, ids, cache):
    """Batch-read the flags not in cache when the reader can batch (the live reader has .many -> flags.read_many).
    Plain callables (tests) skip this and are read one flag at a time."""
    many = getattr(flag_reader, "many", None)
    need = sorted({f for f in ids if f not in cache})
    if many and need:
        try:
            cache.update(many(need))
        except (LookupError, OSError, ValueError, TypeError):
            pass  # the per-flag reads still answer each flag


def _refs(quest):
    """(flag id, catalogue key) for every flag the quest reads: substeps, missed rules, failed rules."""
    for st in quest["steps"]:
        for sb in st["substeps"]:
            if "flag" in sb:
                yield sb["flag"], sb["flag_key"]
            yield from zip(sb.get("any_flag", []), sb.get("any_flag_keys", []))
        yield from zip(st.get("missed_flags", []), st.get("missed_keys", []))
    for r in quest.get("failed", []):
        yield from zip(r["flags"], r["keys"])


def _read_fn(quest, flag_reader, cache):
    """read(flag id) -> True | False | None for this quest. `cache` ({flag id: value}) is shared across quests in one request."""
    cache = {} if cache is None else cache
    _prefetch(flag_reader, [f for f, _ in _refs(quest)], cache)

    def read(f):
        if f not in cache:
            cache[f] = _live(flag_reader, f)
        return cache[f]
    return read


def _all(vals):
    """Three-valued AND: any False -> False; else any None -> None; else True."""
    vals = list(vals)
    return False if any(v is False for v in vals) else None if any(v is None for v in vals) else True


def _any(vals):
    """Three-valued OR: any True -> True; else any None -> None; else False (no vals -> False)."""
    vals = list(vals)
    return True if any(v is True for v in vals) else None if any(v is None for v in vals) else False


def _states(quest, read):
    """{substep id: True | False | None (unknown)} for the whole quest, from live flags + implied_by."""
    subs = {sb["id"]: sb for st in quest["steps"] for sb in st["substeps"]}
    state = {i: read(sb["flag"]) for i, sb in subs.items() if "flag" in sb}
    for i, sb in subs.items():
        if "any_flag" in sb:
            state[i] = _any(read(f) for f in sb["any_flag"])
    for i, sb in subs.items():  # implied: follows the substep it names (chains allowed)
        seen, cur = set(), i
        while "implied_by" in subs[cur] and cur not in seen:
            seen.add(cur)
            cur = subs[cur]["implied_by"]
        if i not in state:
            state[i] = state.get(cur)
    return state


def _blocks(step):
    """Does this step still stand between the quest and done? True (no) / False (yes, still to do) / None (unknown).
    A missed step never blocks."""
    if step["done"] is True or step["missed"] is True:
        return True
    return step["done"] if step["missed"] is False else None


def _goal_view(g):
    """Short description of a step goal for the agent: kind + name (+ area). No coordinates."""
    if not g:
        return None
    if "lamp" in g:
        return {"kind": "lamp", "name": g["lamp"]}
    if "item" in g:
        return {"kind": "item", "name": g["item"]}
    return {"kind": "place", "name": g["place"], "area": data.area_name(int(g["packed_map"], 16))}


def _view(quest, flag_reader, cache=None):
    read = _read_fn(quest, flag_reader, cache)
    state = _states(quest, read)
    steps, missed_raw = [], []
    for st in quest["steps"]:
        subs = []
        for sb in st["substeps"]:
            how = "flag" if "flag" in sb else "any_flag" if "any_flag" in sb else "implied"
            subs.append({"id": sb["id"], "text": sb["text"], "done": state[sb["id"]], "source": how,
                         **({"flag": sb["flag_key"]} if "flag" in sb else {}),
                         **({"any_flag": sb["any_flag_keys"]} if "any_flag" in sb else {}),
                         **({"optional": True} if sb.get("optional") else {})})
        req = [x["done"] for x in subs if not x.get("optional")] or [x["done"] for x in subs]  # optional ones never decide
        steps.append({"id": st["id"], "name": st["name"], "area": st.get("area"), "missable": st.get("missable", False),
                      "optional": st.get("optional", False), "deadline": st.get("deadline"), "text": st["text"],
                      "tips": st.get("tips", []), "goal": _goal_view(st.get("goal")),
                      "done": _all(req), "substeps": subs})
        missed_raw.append(_any(read(f) for f in st.get("missed_flags", [])))
    if quest.get("linear"):  # a route: any later step done -> this one is passed (skipped optional steps never stay "next")
        later = False
        for s in reversed(steps):
            if later and s["done"] is not True:
                s.update(done=True, passed=True)
            later = later or (s["done"] is True and not s["optional"])  # an optional step done early passes nothing
    for s, m in zip(steps, missed_raw):
        s["missed"] = False if s["done"] is True else m
    qdone = _all(_blocks(s) for s in steps if not s["optional"])
    required = [s for s in steps if not s["optional"]]
    lost = [s["name"] for s in required if s["missed"] is True]
    dead_end = qdone is True and bool(lost) and required[-1]["done"] is not True  # nothing left to do, but the end was not reached
    if dead_end:
        qdone = False
    rules = quest.get("failed", [])
    rule_vals = [_any(read(f) for f in r["flags"]) for r in rules]
    hit = next((r for r, v in zip(rules, rule_vals) if v is True), None)
    failed = False if qdone is True else True if hit or dead_end else None if any(v is None for v in rule_vals) else False
    open_steps = [s for s in steps if s["done"] is not True and s["missed"] is not True]
    nxt = open_steps[0] if qdone is False and failed is not True and open_steps else None  # a failed quest has no next step
    nxt_sub = None
    if nxt:
        opn = [x for x in nxt["substeps"] if x["done"] is not True]
        nxt_sub = next((x for x in opn if not x.get("optional")), opn[0] if opn else None)
    return {"id": quest["id"], "name": quest["name"], "category": quest.get("category"), "summary": quest["summary"],
            "reward": quest.get("reward", []), "failure_rules": quest.get("failure_rules", []), "controls": quest.get("controls"),
            "game_readable": flag_reader is not None, "done": qdone, "failed": failed,
            "failed_reason": (hit["text"] if hit else "Missed: " + "; ".join(lost)) if failed is True else None, "steps": steps,
            "next": {"step": nxt["name"], "step_id": nxt["id"], "area": nxt["area"], "substep": nxt_sub["text"],
                     "substep_id": nxt_sub["id"], "optional": nxt["optional"], "goal": nxt["goal"]}
            if nxt and nxt_sub and qdone is False else None}


def index(flag_reader=None):
    """One line per quest (no steps). status: done | failed | unknown (game not readable) | in_progress | not_started."""
    cache = {}
    _prefetch(flag_reader, list(flag_ids()), cache)  # every quest's flags in one batched read
    out = []
    for q in QUESTS.values():
        v = _view(q, flag_reader, cache)
        subs = [x for s in v["steps"] for x in s["substeps"]]
        n_done = sum(x["done"] is True or s.get("passed", False) for s in v["steps"] for x in s["substeps"])
        status = ("done" if v["done"] else "failed" if v["failed"] else "unknown" if v["done"] is None else
                  "in_progress" if n_done else "not_started")
        out.append({"id": q["id"], "name": q["name"], "category": q.get("category"), "status": status,
                    "substeps_done": f"{n_done}/{len(subs)}", "next": v["next"], "failed_reason": v["failed_reason"]})
    return {"quests": out, "game_readable": flag_reader is not None}


def get(q, flag_reader=None):
    quest = find(q)
    if not quest:
        return {"error": "no quest match", "valid": [x["name"] for x in QUESTS.values()]}
    return _view(quest, flag_reader)


def done_steps(flag_reader, passed=None, finished=None):
    """(done, unknown): sets of (quest id, step id) fully done / not determinable right now. One batched read per sweep
    (or one read per distinct flag). done includes steps only PASSED on a linear quest (a later step is done); pass a set
    as `passed` to also collect those, and one as `finished` for the ids of the quests that are done."""
    cache, done, unknown = {}, set(), set()
    _prefetch(flag_reader, list(flag_ids()), cache)
    for q in QUESTS.values():
        v = _view(q, flag_reader, cache)
        for st in v["steps"]:
            (done if st["done"] is True else unknown if st["done"] is None else set()).add((q["id"], st["id"]))
            if st.get("passed") and passed is not None:
                passed.add((q["id"], st["id"]))
        if v["done"] is True and finished is not None:
            finished.add(q["id"])
    return done, unknown


def flag_ids():
    """Every distinct flag id the quests read (substeps, missed, failed): {id: key}."""
    return {f: k for q in QUESTS.values() for f, k in _refs(q)}


class Announcer:
    """Popup on each step/quest that BECOMES done in the live game. The first sweep after a (re)start only records what is
    already done (old progress, no popup). A step that goes undone (flag cleared) can announce again. In memory only."""

    def __init__(self):
        self.seen, self.primed = set(), False

    def update(self, flag_reader):
        passed, finished = set(), set()
        done, unknown = done_steps(flag_reader, passed, finished)
        every = {(q["id"], st["id"]) for q in QUESTS.values() for st in q["steps"]}
        new = done - self.seen
        self.seen = (self.seen - (every - done - unknown)) | done  # unknown steps keep their old state
        if self.primed:
            _announce(new - passed, finished)  # a skipped (passed) step gets no "completed" popup
        self.primed = True
        return sorted(new)

    def reset(self):
        self.seen, self.primed = set(), False


def _announce(new, finished):
    """Popup for each step just completed; one 'Quest Completed' instead when that finished the quest (ids in `finished`)."""
    if not NOTIFY:
        return
    for qid in sorted({q for q, _ in new}):
        quest = QUESTS[qid]
        required = {(qid, st["id"]) for st in quest["steps"] if not st.get("optional")}
        if qid in finished and new & required:  # an optional step after the end is only a step
            NOTIFY({"title": "Quest Completed", "text": quest["name"], "sub": ", ".join(quest.get("reward", [])[:2]),
                    "quest": qid, "kind": "quest"})
        else:
            for st in quest["steps"]:
                if (qid, st["id"]) in new:
                    NOTIFY({"title": "Quest Step Completed", "text": st["name"], "sub": quest["name"],
                            "quest": qid, "step": st["id"], "kind": "step"})


def targets(q, step=None, substep=None):
    """Substeps selected by step id ('s2'), substep id ('s2.c') or the whole quest. -> (quest, [substep dicts]) or error dict."""
    quest = find(q)
    if not quest:
        return {"error": "no quest match", "valid": [x["name"] for x in QUESTS.values()]}
    sel = [sb for st in quest["steps"] for sb in st["substeps"]
           if (not step and not substep) or sb["id"] == substep or (step and st["id"] == step)]
    if not sel:
        return {"error": "no such step/substep", "valid": [sb["id"] for st in quest["steps"] for sb in st["substeps"]]}
    return quest, sel


def goal_target(q, flag_reader=None, step=None):
    """The "guide me there" target of a quest step, in the nav API's target shape {name, map, packed_map, area, pos, kind,
    quest, step}. step = step id ('s3'); default = the NEXT open step, read LIVE (game unreadable -> first step not known done).
    Item goals: nearest pickup is chosen by the caller (here: the first pickup on the goal's map if given, else the first).
    -> target dict, or {"error": ...}."""
    quest = find(q)
    if not quest:
        return {"error": "no quest match", "valid": [x["name"] for x in QUESTS.values()]}
    if step:
        st = next((s for s in quest["steps"] if s["id"] == step), None)
        if st is None:
            return {"error": "no such step", "valid": [s["id"] for s in quest["steps"]]}
    else:
        v = _view(quest, flag_reader)
        if v["failed"] is True:
            return {"error": "questline failed", "reason": v["failed_reason"], "quest": quest["name"]}
        if v["next"] is None:
            return {"error": "quest already done" if v["done"] else "next step unknown (game not readable)", "quest": quest["name"]}
        st = next(s for s in quest["steps"] if s["id"] == v["next"]["step_id"])
    g = st.get("goal")
    if not g:
        return {"error": "this step has no guide target", "quest": quest["name"], "step": st["name"]}
    base = {"kind": next(k for k in ("lamp", "item", "place") if k in g), "quest": quest["name"], "step": st["name"], "step_id": st["id"],
            **({"warp_lamp": g["warp_lamp"]} if g.get("warp_lamp") else {})}
    if "lamp" in g:
        h = next(h for h in data.search_lamps(g["lamp"]) if data._norm(h["name"]) == data._norm(g["lamp"]))
        return dict(h, **base)
    if "item" in g:
        hits = data.search_items(g["item"], 200)
        on_map = [h for h in hits if g.get("map") and h["map"] == g["map"]]
        return dict((on_map or hits)[0], **base)
    return dict(base, name=g["place"], map=g["map"], packed_map=g["packed_map"], pos=list(g["pos"]),
                area=data.area_name(int(g["packed_map"], 16)))
