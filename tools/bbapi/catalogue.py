"""Catalogue of known game event flags (data/flags.json): key -> {flag, kind, desc, source, verified}. The agent passes a KEY or a
few words (check_flag) and gets the live value; quest files reference keys too. Values are never stored here: always read live."""
import json, os, re

PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "flags.json")
FLAGS = json.load(open(PATH))["flags"]
BY_ID = {v["flag"]: k for k, v in FLAGS.items()}
LAST_KINDS = {"npc_state", "npc_fail"}  # game-state flags: ranked last in word search (the boss / item / area ones are asked for more)
STOP = {"the", "a", "an", "did", "is", "was", "have", "has", "i", "me", "my", "of", "to", "in", "on", "at", "yet", "already",
        "be", "been", "it", "this", "that", "and", "or", "for", "with", "by", "from", "are", "were", "do", "does", "get", "give"}


def keys():
    return sorted(FLAGS)


def get(key):
    """Entry plus its key, or None."""
    e = FLAGS.get(key)
    return dict(e, key=key) if e else None


def help():
    """Short help for check_flag with no key: how to ask, and how many keys each kind has (never the full list)."""
    kinds = {}
    for v in FLAGS.values():
        kinds[v["kind"]] = kinds.get(v["kind"], 0) + 1
    return {"count": len(FLAGS), "kinds": dict(sorted(kinds.items())),
            "how": "pass key (e.g. boss_rom) or a few words (e.g. 'gascoigne dead'); several matches come back as a short list"}


SAME = {w: "defeated" for w in ("dead", "killed", "kill", "beat", "beaten", "died", "slain", "defeat")}  # asked one way, described another


def _words(t):
    return [SAME.get(w, w) for w in re.findall(r"[a-z0-9]+", t.lower().replace("'s", ""))]


def match(text, limit=8):
    """Resolve free text to one flag. -> (key, []) for an exact key or one clear best match; (None, [{key, desc}...])
    for several candidates (best first, at most `limit`); (None, []) for nothing. Score = query words found in key + desc."""
    t = (text or "").strip().lower()
    if t in FLAGS:
        return t, []
    words = [w for w in _words(t) if w not in STOP]
    if not words:
        return None, []
    scored = []
    for k, v in FLAGS.items():
        have = set(_words(k + " " + v["desc"]))
        n = sum(w in have for w in words)
        if n:
            scored.append((-n, v["kind"] in LAST_KINDS, k))
    scored.sort()
    if not scored:
        return None, []
    if len(scored) == 1 or scored[0][:2] != scored[1][:2]:  # one clear best (NPC state flags do not compete with a real event)
        return scored[0][2], []
    return None, [{"key": k, "desc": FLAGS[k]["desc"]} for _, _, k in scored[:limit]]


def read(text, flag_reader):
    """Live value of one catalogue flag, found by key or words (see match). flag_reader: callable(flag id) -> bool, or None
    when the game cannot be read. Never guesses: no reader or unreadable -> on=None with a reason."""
    key, cands = match(text)
    if key is None:
        if cands:
            return {"matches": cands, "note": "several flags match: call again with one key"}
        return {"error": "no flag matches", "matches": [], "hint": "omit key for the kinds and counts"}
    e = get(key)
    out = {"key": key, "flag": e["flag"], "desc": e["desc"], "verified": e["verified"], "on": None}
    if flag_reader is None:
        return dict(out, error="game not running / not in world: cannot read")
    try:
        out["on"] = bool(flag_reader(e["flag"]))
    except LookupError as ex:
        out["error"] = f"not readable in this save's flag store ({ex})"
    return out
