"""POST /level_up {stat, points=1, confirm_code}: spend Blood Echoes at the Doll (Hunter's Dream) to raise a stat.
No confirm_code = dry run: level/echoes/stat + cost, presses nothing, returns a confirm_code (5 min, one use).
The agent must show the cost to the user and pass the code back only after a yes (the code stops one-call spends).
Real flow (OURS-VERIFIED 2026-12-09, instance 1, 2652x1472 capture):
  walk to 1.2 m from the Doll (MSB character c8030_0000 at -5.8, -13.6; tools/walk_point.py, facing her)
  -> "Talk" prompt -> cross -> dialogue_menu "Channel Blood Echoes" -> (first time only: an "OK" info box)
  -> Level Up screen (header "Level Up"; rows Vitality..Arcane, highlighted row = brightest, ~92 vs ~40 lum)
  -> right x points on the stat row (echoes preview drops) -> down to "Confirm" (hint "Spend Blood Echoes and level up.")
  -> cross -> YES/NO "Spend N Blood Echoes and level up?" (prompts.answer_yes_no) -> circle -> Doll options -> Leave.
ok=True only when /stats shows level +points and echoes lower afterwards (read back from memory)."""
import importlib.util
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BBAPI = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(BBAPI, "..", ".."))
sys.path[:0] = [BBAPI, os.path.join(ROOT, "tools")]
import menu  # noqa: E402
import prompts  # noqa: E402
import reader  # noqa: E402
import walk_point  # noqa: E402

DREAM_PACKED = 0x15000000
DOLL = (-5.8, -13.6)          # x, z of the Doll (MSB m21_00_00_00 c8030_0000)
TALK_M = 1.2
FAR_M = 2.5                   # retry: back off to this distance on the player's side, then approach again
APPROACH_RETRIES = 2
# in-game row label -> /stats key
STATS = {"vitality": "vigor", "endurance": "endurance", "strength": "strength", "skill": "skill",
         "bloodtinge": "bloodtinge", "arcane": "arcane"}
ALIASES = {"vigor": "vitality", "vit": "vitality", "health": "vitality", "hp": "vitality", "end": "endurance",
           "stamina": "endurance", "str": "strength", "skl": "skill", "dex": "skill", "bt": "bloodtinge",
           "blood": "bloodtinge", "arc": "arcane"}
CONFIRM_HINT = "spend blood echoes and level up"
CODE_TTL_S = 300
PENDING = {}  # confirm_code -> (stat, points, time): a real spend needs a code from a recent dry run
# Echoes to go from level L to L+1. Community formula (Dark Souls / Bloodborne soul level cost, x = L + 1):
# 0.02x^3 + 3.06x^2 + 105.6x - 895, valid from level 11. OURS-VERIFIED 2026-12-09 against the in-game
# "Required" value at levels 11, 12, 13, 14 (847, 1039, 1238, 1445). Below 11 the game uses a table: only 10 seen.
LOW_COSTS = {10: 829}


def level_cost(level):
    if level in LOW_COSTS:
        return LOW_COSTS[level]
    if level is None or level < 11:
        return None
    x = level + 1
    return round(0.02 * x ** 3 + 3.06 * x ** 2 + 105.6 * x - 895)


def total_cost(level, points):
    costs = [level_cost(level + i) for i in range(points)] if level is not None else [None]
    return None if None in costs else sum(costs)
_DLG = os.path.join(HERE, "dialogue_menu.py")


def _dialogue():
    """Sibling plugin (plugins.py loads endpoints by path, so it is not importable by name)."""
    spec = importlib.util.spec_from_file_location("bb_dialogue_for_level_up", _DLG)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def norm_stat(s):
    s = (s or "").strip().lower()
    s = ALIASES.get(s, s)
    return s if s in STATS else None


def _stats(srv):
    base = srv.S.get("base")
    st = reader.read_stats(base) if base else None
    return st or srv.S.get("stats") or {}


def _pos(srv):
    p = srv.S["state"].get("pos") or {}
    return (p["x"], p["z"]) if p.get("x") is not None else None


def _screen():
    path = prompts.shot()
    return path, prompts.boxes(path)


def _has(bx, text):
    t = text.lower()
    return any(t in b["text"].lower() for b in bx)


ROW_X = (112, 665)     # x span of one stat row on the Level Up page (box.png, 1920x1080 space)
LABEL_X_MAX = 640      # stat labels sit left of this; the right panel (Caryll Rune, Damage Reduction) does not
STATS_Y = (440, 760)   # stat label text tops: Vitality 455 ... Arcane 727


def _rows(bx):
    """Stat-row label boxes on the Level Up screen (left column, rows y 440-760), keyed by stat name."""
    out = {}
    for b in bx:
        if not (b["x"] < LABEL_X_MAX and STATS_Y[0] <= b["y"] <= STATS_Y[1]):
            continue
        words = [w for w in b["text"].lower().replace("•", " ").replace("*", " ").split() if w.isalpha()]
        for w in words:
            if w in STATS:
                out[w] = b
    return out


def _highlighted(path, rows):
    names = list(rows)
    if not names:
        return None
    rects = [(ROW_X[0], rows[n]["y"] - 10, ROW_X[1] - ROW_X[0], rows[n]["h"] + 20) for n in names]
    L = prompts.lum(path, rects)
    if len(L) != len(names):
        return None
    i = max(range(len(L)), key=lambda k: L[k])
    rest = sorted(L)[:-1]
    return names[i] if rest and L[i] > 1.6 * (sum(rest) / len(rest)) else None


def _talk_prompt(secs=3.0):
    """The action prompt text, polled for up to secs (one OCR miss is not "no Talk prompt")."""
    end = time.monotonic() + secs
    while True:
        text = prompts.action_prompt() or ""
        if "talk" in text.lower() or time.monotonic() > end:
            return text
        time.sleep(0.5)


def _walk(srv, pad, tgt):
    """walk_point to tgt, facing the Doll, with the live camera and player yaw from the API state."""
    return walk_point.walk_to(tgt, lambda: _pos(srv), pad._write, arrive=0.5, face=DOLL,
                              get_cam=lambda: walk_point.camera_heading(srv.S["state"]),
                              get_yaw=lambda: walk_point.player_yaw(srv.S["state"]))


def _from_doll(x, z, dist):
    """Point dist metres from the Doll on the side of (x, z)."""
    d = math.hypot(x - DOLL[0], z - DOLL[1])
    ux, uz = (1.0, 0.0) if d < 0.1 else ((x - DOLL[0]) / d, (z - DOLL[1]) / d)
    return (DOLL[0] + ux * dist, DOLL[1] + uz * dist)


def _approach(srv, pad):
    """Walk to the talk point facing the Doll. No Talk prompt: back off to FAR_M on the player's side and approach
    again, at most APPROACH_RETRIES times. Returns (prompt text lower-cased, list of walk results)."""
    walks, talk = [], ""
    for attempt in range(APPROACH_RETRIES + 1):
        if attempt:
            walks.append(_walk(srv, pad, _from_doll(*_pos(srv), FAR_M)))
        x, z = _pos(srv)
        near = (x, z) if math.hypot(x - DOLL[0], z - DOLL[1]) <= TALK_M else _from_doll(x, z, TALK_M)
        walks.append(_walk(srv, pad, near))
        talk = _talk_prompt().lower()
        if "talk" in talk:
            break
    return talk, walks


def _wait_for(pred, secs, step=1.0):
    end = time.monotonic() + secs
    while True:
        path, bx = _screen()
        if pred(bx):
            return path, bx
        if time.monotonic() > end:
            return None, bx
        time.sleep(step)


def _leave(pad, dlg, srv, trace):
    """Back out: dismiss OK boxes, circle until the Doll's option box shows, then Leave (we hold MENU_LOCK)."""
    for _ in range(5):
        if prompts.ok_box()["open"]:
            prompts.dismiss_ok(pad); trace.append("ok")
            continue
        st = dlg.read_state(srv)
        if st["open"] and any(dlg._norm(o) == "leave" for o in st["options"]):  # the Doll's box, not the stats panel
            r = dlg._choose_locked(srv, "Leave", pad)
            trace.append("leave" if r.get("ok") else "leave?")
            return
        pad.tap("circle"); trace.append("circle")
        time.sleep(1.5)


def level_up(srv, stat, points, pad=None):
    trace = []
    before = _stats(srv)
    key = STATS[stat]
    pad = pad or menu.Pad()
    dlg = _dialogue()
    # 1. walk to the Doll, facing her
    talk, walks = _approach(srv, pad)
    if "talk" not in talk:
        return {"ok": False, "error": "no Talk prompt at the Doll", "walk": walks[-1], "walks": len(walks),
                "prompt_seen": talk}
    # 2. talk -> Channel Blood Echoes (dialogue_menu advances the greeting lines itself)
    pad.tap("cross"); trace.append("cross")
    time.sleep(2.0)
    c = dlg._choose_locked(srv, "Channel Blood Echoes", pad)
    if not c.get("ok"):
        return {"ok": False, "error": "could not choose Channel Blood Echoes", "dialogue": c}
    # 3. level-up screen (first time: an info box with a lone OK first)
    path, bx = _wait_for(lambda b: _has(b, "Level Up") and len(_rows(b)) >= 4 or _has(b, "Use Blood Echoes"), 15)
    if path is None:
        _leave(pad, dlg, srv, trace)
        return {"ok": False, "error": "Level Up screen did not open", "trace": trace}
    if prompts.ok_box(path, bx)["open"]:  # first visit: "Use Blood Echoes to raise stats and level-up." + OK
        prompts.dismiss_ok(pad); trace.append("ok(info)")
        path, bx = _wait_for(lambda b: _has(b, "Level Up") and len(_rows(b)) >= 4, 15)
        if path is None:
            _leave(pad, dlg, srv, trace)
            return {"ok": False, "error": "Level Up screen did not open after info box", "trace": trace}
    # 4. move to the stat row
    for _ in range(8):
        rows = _rows(bx)
        hi = _highlighted(path, rows)
        if hi == stat:
            break
        names = [n for n in STATS if n in rows]
        if hi is None and not _has(bx, CONFIRM_HINT):  # fading in / unreadable: look again, do not press
            time.sleep(1.0)
            path, bx = _screen()
            continue
        if hi is None or stat not in names:
            b = "down"  # on Confirm: down wraps to the top
        else:
            b = "down" if names.index(stat) > names.index(hi) else "up"
        pad.tap(b); trace.append(b)
        time.sleep(0.6)
        path, bx = _screen()
    if _highlighted(path, _rows(bx)) != stat:
        _leave(pad, dlg, srv, trace)
        return {"ok": False, "error": f"could not highlight {stat}", "trace": trace}
    # 5. add points
    for _ in range(points):
        pad.tap("right"); trace.append("right")
        time.sleep(0.5)
    # 6. down to Confirm (its hint line is the reliable cue)
    for _ in range(8):
        pad.tap("down"); trace.append("down")
        time.sleep(0.6)
        path, bx = _wait_for(lambda b: _has(b, CONFIRM_HINT), 1.2, step=0.4)  # one OCR miss: read again
        if path is not None:
            break
    else:
        _leave(pad, dlg, srv, trace)
        return {"ok": False, "error": "Confirm row not reached", "trace": trace}
    pad.tap("cross"); trace.append("cross")
    path, bx = _wait_for(lambda b: any(t["text"].strip().upper() == "YES" for t in b), 5)
    yn = prompts.yes_no(path, bx) if path else {"open": False}
    if not yn["open"]:  # nothing to confirm: points not added (not enough echoes -> "No attribute selected" + OK)
        _leave(pad, dlg, srv, trace)
        return {"ok": False, "error": "no confirmation box: not enough Blood Echoes?", "echoes": before.get("echoes"),
                "trace": trace}
    a = prompts.answer_yes_no(True, pad)
    trace += a.get("trace", [])
    question = a.get("question") or yn.get("question")
    time.sleep(1.5)
    # 7. verify from memory, then leave the menu + dialogue
    after = _stats(srv)
    _leave(pad, dlg, srv, trace)
    time.sleep(1.0)
    after = _stats(srv) or after
    ok = (after.get("level") == (before.get("level") or 0) + points and
          (after.get("echoes") or 0) < (before.get("echoes") or 0))
    out = {"ok": ok, "stat": stat, "points": points, "question": question,
           "before": {"level": before.get("level"), "echoes": before.get("echoes"), stat: before.get(key)},
           "after": {"level": after.get("level"), "echoes": after.get("echoes"), stat: after.get(key)}}
    if not ok:
        out.update(error="level did not change as expected", trace=trace)
    return out


def _run(srv, q):
    st = srv.S["state"]
    if not st.get("in_world") or _pos(srv) is None:
        return {"ok": False, "error": "not in the game world"}
    if (st.get("map") or {}).get("packed") != DREAM_PACKED:
        return {"ok": False, "error": "not in the Hunter's Dream: teleport to lamp \"Hunter's Dream\" first"}
    stat = norm_stat(q.get("stat"))
    if stat is None:
        return {"ok": False, "error": "stat required", "valid_stats": list(STATS)}
    try:
        points = int(q.get("points", 1))
    except (TypeError, ValueError):
        points = 0
    if not 1 <= points <= 10:
        return {"ok": False, "error": "points must be 1-10"}
    s = _stats(srv)
    cost = total_cost(s.get("level"), points)
    code = str(q.get("confirm_code") or "").strip()
    if not code:
        out = {"ok": True, "dry_run": True, "stat": stat, "points": points, "level": s.get("level"),
               "echoes": s.get("echoes"), stat: s.get(STATS[stat]), "cost": cost,
               "can_afford": None if cost is None else (s.get("echoes") or 0) >= cost}
        if out["can_afford"] is False:
            out["note"] = "not enough Blood Echoes: nothing to confirm"
            return out
        new = f"{random.randint(1000, 9999)}"
        PENDING.clear()
        PENDING[new] = (stat, points, time.monotonic())
        out.update(confirm_code=new, note="nothing spent. Tell the user the cost and ask. Only if the user says yes, "
                   "call again with this confirm_code.")
        return out
    p = PENDING.get(code)
    if not p or p[:2] != (stat, points) or time.monotonic() - p[2] > CODE_TTL_S:
        return {"ok": False, "error": "invalid or expired confirm_code: do a dry run (no confirm_code) and ask the user first"}
    if cost is not None and (s.get("echoes") or 0) < cost:
        return {"ok": False, "error": "not enough Blood Echoes", "echoes": s.get("echoes"), "cost": cost}
    PENDING.pop(code, None)
    if not menu.MENU_LOCK.acquire(blocking=False):
        return {"ok": False, "error": "busy"}
    try:
        return level_up(srv, stat, points)
    finally:
        pad = menu.Pad()
        pad._write("")
        menu.MENU_LOCK.release()


def _post(q, srv):
    with srv.TP_LOCK:
        return _run(srv, q)


def _mock(q):
    stat = norm_stat(q.get("stat"))
    if stat is None:
        return {"ok": False, "error": "stat required", "valid_stats": list(STATS)}
    if not q.get("confirm_code"):
        return {"ok": True, "dry_run": True, "stat": stat, "points": 1, "level": 10, "echoes": 4620, stat: 10,
                "cost": 829, "can_afford": True, "confirm_code": "4321",
                "note": "nothing spent. Tell the user the cost and ask. Only if the user says yes, call again with this confirm_code."}
    if str(q.get("confirm_code")) != "4321":
        return {"ok": False, "error": "invalid or expired confirm_code: do a dry run (no confirm_code) and ask the user first"}
    return {"ok": True, "stat": stat, "points": 1, "before": {"level": 10, "echoes": 4620, stat: 10},
            "after": {"level": 11, "echoes": 3791, stat: 11}}


ROUTES = {("POST", "/level_up"): _post}
MOCK = {("POST", "/level_up"): _mock}
