#!/usr/bin/env python3
"""Local read-only game-data API on 127.0.0.1:8765. Memory is read only via sudo -n bb_read/bb_scan.
Endpoints: /health /player /stats /item?q=NAME /nav?item=NAME[&n=INDEX]"""
import json, math, os, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(1, os.path.join(os.path.dirname(__file__), ".."))
import bbmem
import catalogue, data, flags, info, navgraph, navmesh, quests, reader
import menu_actions, menu_screen
import plugins

PORT = int(os.environ.get("BB_API_PORT", 8765))
POLL = 0.0
S = {"base": None, "state": {"in_world": False}, "stats": None, "t": 0.0, "full_t": 0.0, "stats_t": 0.0, "pid": None, "err": None}


def poll():
    while True:
        try:
            p = reader.pid()
            if p != S["pid"]:
                S.update(pid=p, base=None)
                flags.clear_cache()  # new game process: cached flag addresses are void
                reader.clear_enemy_cache()  # ...and cached actor pointers
            if p is None:
                S.update(state={"in_world": False}, err="bb-probe not running")
            else:
                if S["base"] is None:
                    S["base"] = reader.find_base()
                    if S["base"] is None:
                        S["err"] = "image base not found (fingerprint missing or ambiguous)"
                if S["base"] is not None:
                    now = time.time()
                    prev = S["state"]
                    fast = prev.get("in_world") and now - S["full_t"] < 2.0 and reader.fast_pos(prev["_tr"])
                    if fast:
                        S["state"] = dict(prev, **fast)
                    else:
                        st = reader.read_state(S["base"])
                        S.update(state=st, err=None, full_t=now, cam_frame=None)  # full read: re-resolve the camera frame too
                        if st["in_world"] and now - S["stats_t"] > 5:
                            S.update(stats=reader.read_stats(S["base"]), stats_t=now)
                        elif not st["in_world"]:
                            S["stats"] = None
                    if S["state"].get("in_world"):  # camera (nav_walk steering): cached frame, re-resolved when invalid
                        cam = reader.read_camera(S.get("cam_frame")) or reader.read_camera(reader.camera_frame(S["base"]))
                        S["cam_frame"] = cam["_frame"] if cam else None
                        S["state"] = dict(S["state"], camera={k: v for k, v in cam.items() if k != "_frame"} if cam else None)
            S["t"] = time.time()
        except Exception as e:  # keep polling
            S["err"] = repr(e)
        time.sleep(POLL)


CHAT_DIR = os.environ.get("BB_CHAT_DIR") or os.path.join(os.path.dirname(__file__), "..", "..", "bloodborne_mac_port", "out", "macdata", "chat")
POPUPS = []  # recent popups sent (newest last), for /quest/popups and tests


def quest_popup(ev):
    """Quest step/quest completed -> banner in the game: one {"role":"popup"} line appended to <chat dir>/chat_out.jsonl
    (the overlay queues and draws it for ~6 s; same file the agent's chat uses, one small append is safe)."""
    POPUPS.append(dict(ev, t=int(time.time())))
    del POPUPS[:-50]
    if not os.path.isdir(CHAT_DIR):
        return  # chat overlay not enabled for this launch (no BB_CHAT_DIR): nothing to show
    line = json.dumps({"role": "popup", "title": ev["title"], "text": ev["text"], "sub": ev.get("sub", "")}, ensure_ascii=False) + "\n"
    with open(os.path.join(CHAT_DIR, "chat_out.jsonl"), "a") as f:
        f.write(line)


quests.NOTIFY = quest_popup
EVENT_FILE = os.environ.get("BB_EVENT_FILE") or os.path.join(os.path.dirname(__file__), "..", "..", "bloodborne_mac_port", "out", "macdata", "flag_events.jsonl")
EVENTS = {"seen": 0, "applied": 0, "last": None}
# Command channel OUT (API -> port): the port polls this file (BB_CMD_FILE) from the game's main thread and answers
# in CMD_FILE + ".ack". Used for cross-map teleport (warp to a lamp by id). Launch the game with the same BB_CMD_FILE.
CMD_FILE = os.environ.get("BB_CMD_FILE") or os.path.join(os.path.dirname(__file__), "..", "..", "bloodborne_mac_port", "out", "macdata", "bb_cmd.jsonl")
CMD_SEQ = [int(time.time())]  # command ids: unique across API restarts


WAKE = threading.Event()  # set by tail_events: a flag changed through the port hook -> sweep now (popups without the 5 s wait)


def tail_events():
    """Follow the port's SetEventFlag hook log (one JSON line per flag change). It stores NOTHING: quest status is read live from
    the game. A line only counts the event and wakes the watcher. (NPC talk flags never pass through this hook: the 5 s sweep
    is the real detector.) Starts at the END of the file; a shrunk file (new game launch truncates it) restarts from 0."""
    pos = None
    while True:
        try:
            size = os.path.getsize(EVENT_FILE)
            if pos is None or size < pos:
                pos = size if pos is None else 0
            if size > pos:
                with open(EVENT_FILE, "rb") as f:
                    f.seek(pos)
                    chunk = f.read()
                end = chunk.rfind(b"\n") + 1  # only whole lines
                pos += end
                for line in chunk[:end].splitlines():
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    EVENTS["seen"] += 1
                    EVENTS["last"] = {"flag": e.get("flag"), "on": e.get("on"), "quest_flag": e.get("flag") in quests.flag_ids()}
                    if EVENTS["last"]["quest_flag"]:
                        WAKE.set()
        except OSError:
            pos = None
        time.sleep(0.5)


WATCH = {"sweeps": 0, "last_ms": None, "errors": 0, "announced": 0}
ANNOUNCER = quests.Announcer()


def watch_flags(every=5.0):
    """Every `every` s (or at once when the hook saw a quest flag) read the quest flags LIVE and popup each step that became done.
    The first sweep after a (re)start of the game only records what is already done (no popup). No state is stored on disk."""
    pid = None
    while True:
        WAKE.wait(every)
        WAKE.clear()
        try:
            read = flag_reader()
            if read is None:
                pid = None
                continue
            if pid != S["pid"]:
                ANNOUNCER.reset()
                pid = S["pid"]
            t0 = time.time()
            new = ANNOUNCER.update(read)
            WATCH.update(sweeps=WATCH["sweeps"] + 1, last_ms=int((time.time() - t0) * 1000),
                         announced=WATCH["announced"] + (len(new) if WATCH["sweeps"] else 0))
        except Exception:
            WATCH["errors"] += 1


def _avoid(q):
    """avoid=x,y,z[,r];... (spots the walker found blocked, optional radius) -> [(x, y, z[, r])]"""
    out = []
    for part in (q.get("avoid") or "").split(";"):
        try:
            v = tuple(float(c) for c in part.split(","))
            if len(v) in (3, 4):
                out.append(v)
        except ValueError:
            pass
    return out or None


# OFF: live check 2026-12-10 (instance 1) read every m24_01 door flag (62411300-62411309) as not set, including the
# clinic start-room door this save has certainly opened, so these ObjAct flags do not say "door open". Avoiding them
# sent Central Yharnam -> Great Bridge through the sewers (568 m). Turn on once a real door-state source is verified.
DOOR_FLAGS_TRUSTED = False
_DOORS = {}  # map -> (time read, [(x, y, z, r) of doors whose event flag says not opened yet])


def _closed_doors(map_name):
    """Doors (MSB ObjAct 扉, data/navmesh/<map>.links.json gates) whose open-flag is NOT set, as avoid spots: a newbie
    cannot pass a closed iron gate or a door that opens only from the other side. Re-read every 5 s; unknown (game not
    readable) = none avoided."""
    if not DOOR_FLAGS_TRUSTED:
        return []
    t, spots = _DOORS.get(map_name, (0.0, []))
    if time.time() - t < 5.0:
        return spots
    fr, spots = flag_reader(), []
    m = navmesh.load(map_name)
    if fr is not None and m is not None:
        for g in m.gates:
            if g["kind"] == "door" and g.get("flag"):
                try:
                    if not fr(g["flag"]):
                        spots.append((g["pos"][0], g["pos"][1], g["pos"][2], 2.5))
                except Exception:
                    pass
    _DOORS[map_name] = (time.time(), spots)
    return spots


def nav(item_q, idx, lamp=None, quest=None, step=None, avoid=None):
    st = S["state"]
    if not st.get("in_world"):
        return {"error": "not in world"}
    if quest:  # guide to the quest's NEXT open step (or the given step): its lamp / pickup / place
        t = quests.goal_target(quest, flag_reader(), step)
        if "error" in t:
            return t
        hits = [t]
    else:
        hits = data.search_lamps("" if lamp in ("", "nearest") else lamp) if lamp is not None else data.search_items(item_q, 200)
    if not hits:
        return {"error": "no item match"}
    here = st["map"]["packed"] >> 16
    same = [h for h in hits if int(h["packed_map"], 16) >> 16 == here]
    pool = same or hits
    if same:
        pool.sort(key=lambda h: math.hypot(h["pos"][0] - st["pos"]["x"], h["pos"][2] - st["pos"]["z"]))
    if idx >= len(pool):
        return {"error": "index out of range", "matches": len(pool)}
    h = pool[idx]
    return compute(st, h, len(pool), bool(same), avoid)


_XLEG = {}  # (here map, target map, goal) -> cross-map plan: first crossing on the current map + summary


def _map_of(st):
    v = st["map"]["packed"] >> 16
    return f"m{v >> 8:02d}_{v & 0xff:02d}_00_00"


def compute(st, h, matches, same, avoid=None):
    out = {"target": h, "same_map": same, "matches": matches}
    me = (st["pos"]["x"], st["pos"]["y"], st["pos"]["z"])
    goal = tuple(h["pos"])
    straight = math.dist(me, goal)
    if not same:
        # walk across maps (navmesh.route_cross over data/navmesh/crossmap.json): the plan is chosen once, then each
        # update only routes to the next crossing on the current map (fast enough for the ~7 Hz stream)
        here = _map_of(st)
        avoid = (avoid or []) + _closed_doors(navmesh._base(here))
        key = (here, h["map"], goal)
        plan = _XLEG.get(key)
        r = navmesh.route(here, me, tuple(plan["next_crossing"]), avoid=avoid) if plan else None
        if r is None:
            xr = navmesh.route_cross(here, me, h["map"], goal)
            if xr is None:
                out["note"] = "target is on another map and no walking route was found (cross_map_nav warps to a lamp there)"
                return out
            leg = xr["legs"][0]
            plan = {"maps": xr["maps"], "length": round(xr["length"], 1), "next_crossing": [round(c, 2) for c in leg["to"]],
                    "cross": leg.get("cross"), "crossings": [{"type": c.get("type", "walk"), "maps": c["maps"]} for c in xr["crossings"]]}
            _XLEG[key] = plan
            r = leg["route"]
        out["cross_map"] = plan
        cx = plan.get("cross") or {}
        if r is not None and cx.get("to"):  # step over the seam (or ride the lift / climb) into the next map
            far = tuple(cx["to"])
            extra = [] if cx.get("type", "walk") == "walk" else [{"type": cx["type"], "name": cx.get("name"), "from": list(r["waypoints"][-1]), "to": list(far)}]
            r = dict(r, waypoints=list(r["waypoints"]) + [far], links=list(r.get("links", [])) + extra)
    else:
        avoid = (avoid or []) + _closed_doors(navmesh._base(h["map"]))
        r = navmesh.route(h["map"], me, goal, avoid=avoid) or navgraph.route(h["map"], me, goal)  # dense navmesh first, sparse graph as fallback
    nxt = tuple(r["waypoints"][0]) if r else goal
    if r and r["via_graph"] and len(r["waypoints"]) > 1 and math.hypot(nxt[0] - me[0], nxt[2] - me[2]) < 3:
        nxt = tuple(r["waypoints"][1])  # already at the first waypoint: aim at the next one
    dx, dz = nxt[0] - me[0], nxt[2] - me[2]
    dist = math.hypot(dx, dz)
    # Calibrated 2026-11-10 from live stick/velocity tests: world heading h = atan2(dz, dx) of the way the
    # character faces/moves = -pi/2 - yaw. Turning right DEcreases h. ang > 0: target is to the right.
    h = -math.pi / 2 - st["yaw"]
    ang = math.degrees(h - math.atan2(dz, dx))
    ang = (ang + 180) % 360 - 180
    if abs(ang) <= 45: d = "forward"
    elif abs(ang) >= 135: d = "backward"
    else: d = "right" if ang > 0 else "left"
    out.update(distance=round(dist, 2), dy=round(nxt[1] - me[1], 2), relative_angle_deg=round(ang, 1), direction=d,
               heading_convention="calibrated", goal_distance=round(straight, 2),
               me={"x": me[0], "y": me[1], "z": me[2], "yaw": st["yaw"],
                   "cam": (st.get("camera") or {}).get("heading")},  # camera world heading (None = unreadable)
               route={"router": (r or {}).get("router", "graph" if r and r["via_graph"] else "straight"), "via_graph": bool(r and r["via_graph"]), "length": round(r["length"], 1) if r else None,
                      "waypoints_left": len(r["waypoints"]) if r else 0, "next": [round(c, 1) for c in nxt],
                      "waypoints": [[round(c, 1) for c in w] for w in r["waypoints"]] if r else [list(goal)],
                      "links": (r or {}).get("links", []), "gates": (r or {}).get("gates", []),
                      # closed doors the route still needs (no way around): the player must open them first
                      # (e.g. the Tomb of Oedon iron gate before Father Gascoigne is defeated)
                      "blocked_by": [g["name"] for g in (r or {}).get("gates", [])
                                     if any(len(a_) > 3 and math.hypot(g["pos"][0] - a_[0], g["pos"][2] - a_[2]) < 0.1 for a_ in (avoid or []))]})
    return out


TP_LOCK = threading.Lock()


class LiveFlags:
    """Live event-flag reader: callable(flag id) -> bool for one flag; .many(ids) -> {id: bool | None} in a few bb_reads
    (quests._prefetch uses it to read a whole sweep at once)."""

    def __init__(self, base):
        self.base = base

    def __call__(self, f):
        return flags.read(self.base, f)

    def many(self, ids):
        return flags.read_many(self.base, ids)


def flag_reader():
    """Live event-flag reader; None when the game is not readable (status is then unknown, never guessed)."""
    base = S["base"]
    return LiveFlags(base) if base and S["state"].get("in_world") else None


def _port_cmd(msg, ack_ok=lambda st: True):
    """Append one command to the port's command channel (BB_CMD_FILE) and wait up to 5 s for its ack line.
    Returns (None, status) or (error dict, None)."""
    if not os.path.exists(CMD_FILE):
        return {"error": "port command channel not active", "detail": "launch the game with BB_CMD_FILE=" + os.path.abspath(CMD_FILE)}, None
    ack = CMD_FILE + ".ack"
    pos = os.path.getsize(ack) if os.path.exists(ack) else 0
    CMD_SEQ[0] += 1
    cid = CMD_SEQ[0]
    with open(CMD_FILE, "a") as f:
        f.write(json.dumps(dict(msg, id=cid, ms=int(time.time() * 1000)), separators=(",", ":")) + "\n")
    end = time.time() + 5
    while time.time() < end:
        if os.path.exists(ack):
            with open(ack, "rb") as f:
                f.seek(min(pos, os.path.getsize(ack)))
                for line in f.read().decode(errors="replace").splitlines():
                    try:
                        a = json.loads(line)
                    except ValueError:
                        continue
                    if a.get("id") == cid:
                        return (None, a["status"]) if ack_ok(a["status"]) else ({"error": "port refused the command", "detail": a["status"]}, None)
        time.sleep(0.02)
    return {"error": "port did not acknowledge the command", "detail": "no ack in 5 s (game launched without BB_CMD_FILE, or not in the main loop)"}, None


def _port_warp(lamp_id, timeout=90, place=None, cmd="warp"):
    """Ask the port to call WarpNextStage_Bonfire(lamp_id) and wait for the ack. Returns (None, status) or (error dict, None)."""
    msg = {"cmd": cmd, "lamp_id": int(lamp_id)}
    msg.update(place or {})  # x, y, z, heading, packed: the port forces that arrival placement (see runtime_hooks.c warp_placed)
    return _port_cmd(msg, lambda st: st.startswith("called") or st in ("dryrun", "cleared"))


SAVE_FILE = os.environ.get("BB_SAVE_FILE") or os.path.expanduser(
    "~/Library/Application Support/Bloodborne/user/savedata/1/CUSA00207/SPRJ0005/userdata0000")  # real save's character slot


def save_game(wait=15.0):
    """Ask the game to save NOW through its own SaveRequest (port command `save`). Verified by the slot file's mtime. Flag writes
    (SetEventFlag / reset) do not request a save, so they are lost on a kill-relaunch until this runs."""
    before = os.path.getmtime(SAVE_FILE) if os.path.exists(SAVE_FILE) else None
    err, status = _port_cmd({"cmd": "save"}, lambda st: st in ("saved", "dryrun"))
    if err:
        return dict(err, saved=False)
    end = time.time() + wait
    after = before
    while time.time() < end:
        after = os.path.getmtime(SAVE_FILE) if os.path.exists(SAVE_FILE) else None
        if after != before:
            break
        time.sleep(0.25)
    return {"saved": after != before, "port": status, "slot": SAVE_FILE, "mtime_before": before, "mtime_after": after,
            **({} if after != before else {"note": f"no slot write seen in {wait:.0f} s (the game may save later)"})}


SPEED = {"scale": None}  # last port-confirmed movement scale; None = never set this run (game default 1.0)


def set_speed(q):
    """Set the player's movement speed scale (port command `speed`, 0.1..5; 1.0 = game default). Confirmed by the port's read-back ack."""
    try:
        v = float(q.get("scale"))
    except (TypeError, ValueError):
        v = float("nan")
    if not (math.isfinite(v) and 0.1 <= v <= 5):
        return {"ok": False, "error": "scale must be a number in 0.1..5", "scale": q.get("scale")}
    err, status = _port_cmd({"cmd": "speed", "scale": v}, lambda st: st.startswith("speed="))
    if err:
        return dict(err, ok=False)
    try:
        confirmed = float(status.split("=", 1)[1])
    except ValueError:
        return {"ok": False, "error": "unreadable port ack", "detail": status}
    SPEED["scale"] = confirmed
    ok = abs(confirmed - v) < 0.01
    return {"ok": ok, "requested": v, "confirmed": confirmed, **({} if ok else {"error": f"port read back {confirmed:.3f}, not {v}"})}


def _set_flag(flag, on):
    """Set ONE event flag in the running game. Preferred: the port's `setflag` command (calls the game's own SetEventFlag, no root
    needed, allowlist in runtime_hooks.c). Fallback when the command channel is down: the root helper bb_write (its own allowlist).
    Returns (ok, via, detail)."""
    err, status = _port_cmd({"cmd": "setflag", "flag": int(flag), "on": 1 if on else 0}, lambda st: st == "set")
    if not err:
        return True, "port", status
    if err.get("error") == "port command channel not active":
        rc, msg = _bbw("flag", str(flag), "on" if on else "off")
        return rc == 0, "bb_write", msg[:160]
    return False, "port", err.get("detail") or err.get("error")


def _placed(st, h):
    """Is the player standing where the warp should have put them? Not at the (0, 0) loading placeholder and
    within 25 m (horizontal) / 15 m (vertical) of the lamp."""
    p = st.get("pos") or {}
    if not st.get("in_world") or "x" not in p:
        return False
    if abs(p["x"]) < 0.01 and abs(p["z"]) < 0.01:
        return False
    return math.hypot(p["x"] - h["pos"][0], p["z"] - h["pos"][2]) < 25 and abs(p["y"] - h["pos"][1]) < 15


def _poll_until(pred, timeout, step=0.05, clock=time.time, sleep=time.sleep):
    """Call pred() every `step` s until it is true (True) or `timeout` s pass (False). Returns as soon as pred() is true."""
    end = clock() + timeout
    while True:
        if pred():
            return True
        if clock() >= end:
            return False
        sleep(step)


def _wait_settled(h, timeout=30.0, need=3, step=0.1, hold=1.0, state=lambda: S["state"], sleep=time.sleep, clock=time.time):
    """After the map switched: wait until the player is placed at the lamp (_placed) AND stable: `need` distinct state
    samples in a row within 0.3 m of each other, held for `hold` s (the old 3 reads x 0.5 s window), not falling.
    Polls S["state"] every `step` s; a sample the poller has not refreshed yet is not counted twice.
    Returns (settled, last position, why)."""
    end, last, stable, since, seen, why = clock() + timeout, None, 0, None, None, "no position"
    while clock() < end:
        st = state()
        if st is seen:  # same sample as the last poll: nothing new to judge
            sleep(step)
            continue
        seen = st
        p = st.get("pos") or {}
        if _placed(st, h):
            cur = (p["x"], p["y"], p["z"])
            if last and math.dist(cur, last) < 0.3:
                stable += 1
            else:
                stable, since = 1, clock()
            last = cur
            if stable >= need and clock() - since >= hold:
                return True, p, "settled"
            why = "placed, waiting to be stable"
        else:
            last, stable, since = None, 0, None
            why = ("player at the (0, 0) loading placeholder / in the void" if p.get("x") is not None and abs(p["x"]) < 0.01 and abs(p["z"]) < 0.01
                   else "player not near the lamp (falling or not placed)")
        sleep(step)
    return False, (state().get("pos") or {}), why


def _posall(x, y, z):
    for _ in range(3):
        r = subprocess.run(["sudo", "-n", "/usr/local/sbin/bb_write", "posall", repr(x), repr(y), repr(z), *bbmem.pid_args()], capture_output=True, text=True, timeout=60)
        if r.returncode == 0 or "unexpected scan result" not in r.stderr + r.stdout:
            break
        time.sleep(0.3)
    return r.returncode == 0


def _warp_teleport(h, here_packed):
    """Cross-map teleport: the game loads the lamp's map and places the player at that lamp. ok:true ONLY when the player
    is really at the lamp and stable; if they sit at the (0, 0) loading placeholder / fall (map geometry not there), one
    rescue is tried (same-map move to the lamp, retried while the copies are out of sync) and the result says so."""
    target_area = int(h["packed_map"], 16) >> 16
    with TP_LOCK:
        place = {"x": round(h["pos"][0], 3), "y": round(h["pos"][1] + 0.3, 3), "z": round(h["pos"][2], 3), "heading": 0.0,
                 "packed": int(h["packed_map"], 16)}
        err, status = _port_warp(h["lamp_id"], place=place)
        if err:
            return err
        if status == "dryrun":
            return {"ok": False, "dryrun": True, "lamp": h["name"], "lamp_id": h["lamp_id"], "note": "port logged the warp without calling it"}
        end = time.time() + 90
        while time.time() < end:  # the target map differs from the current one, so seeing it means the load started
            st = S["state"]
            if st.get("in_world") and (st["map"]["packed"] >> 16) == target_area:
                break
            time.sleep(0.05)
        else:
            return {"error": "map load timed out", "ok": False, "lamp": h["name"], "waited_s": 90}
        settled, p, why = _wait_settled(h, timeout=12.0)
        _port_warp(h["lamp_id"], cmd="warp_clear")  # forced-placement byte is spent once the arrival is over
        rescued = False
        if not settled:  # void / falling: move the player onto the lamp while they are still alive
            x, y, z = h["pos"][0], h["pos"][1] + 0.3, h["pos"][2]
            for _ in range(8):
                _posall(x, y, z)
                _poll_until(lambda: _placed(S["state"], h), timeout=0.5)
                if _placed(S["state"], h):
                    break
            settled, p, why = _wait_settled(h, timeout=10.0)
            rescued = settled
        st = S["state"]
    out = {"lamp": h["name"], "from_map": hex(here_packed << 16), "to_map": h["packed_map"], "now": p,
           "map_loaded": (st["map"]["packed"] >> 16) == target_area, "settled": settled, "port": status}
    if p.get("x") is not None:
        out["error_m"] = round(math.hypot(p["x"] - h["pos"][0], p["z"] - h["pos"][2]), 2)
    if settled:
        out.update(ok=True, rescued=rescued)
    else:
        out.update(ok=False, error="map switched but the player never settled at the lamp: " + why +
                   " (the destination geometry may not have loaded; check the player's HP/position, do not trust this teleport)")
    return out


def teleport(q):
    """Move the player to x,y,z (current map) or to a lamp on ANY map. Same map: bb_write posall (stand still). Other map:
    the port calls the game's WarpNextStage_Bonfire(lamp_id), then we wait for the load."""
    st = S["state"]
    if not st.get("in_world"):
        return {"error": "not in world"}
    here = st["map"]["packed"] >> 16
    if q.get("lamp"):
        hits = data.search_lamps(q["lamp"])
        exact = [h for h in hits if data._norm(h["name"]) == data._norm(q["lamp"])]
        hits = exact or hits
        if len(hits) != 1:
            return {"error": "lamp name not found" if not hits else "lamp name is ambiguous",
                    "matches": [h["name"] for h in hits], "valid_lamps": data.lamp_names()}
        h = hits[0]
        if int(h["packed_map"], 16) >> 16 != here:
            return _warp_teleport(h, here)
        x, y, z = h["pos"][0], h["pos"][1] + 0.3, h["pos"][2]
        target = {"lamp": h["name"]}
    else:
        try:
            x, y, z = (float(q[k]) for k in ("x", "y", "z"))
        except (KeyError, ValueError):
            return {"error": "give lamp=NAME or numeric x, y, z"}
        if q.get("map"):
            want = data.resolve_map(q["map"])
            if want is None:
                return {"error": "unknown map", "valid_maps": data.map_names()}
            if want != here:
                return {"error": "coordinates on another map are not supported: give lamp=NAME to travel there",
                        "valid_maps": data.map_names()}
        if not all(map(math.isfinite, (x, y, z))) or abs(x) > 5000 or abs(z) > 5000 or abs(y) > 1000:
            return {"error": "coordinates out of bounds"}
        target = {}
    with TP_LOCK:
        for attempt in range(3):  # copies can be out of sync while the player moves/settles
            r = subprocess.run([*_bb_write_cmd(), "posall", repr(x), repr(y), repr(z), *bbmem.pid_args()],
                               capture_output=True, text=True, timeout=60)
            if r.returncode == 0 or "unexpected scan result" not in r.stderr + r.stdout:
                break
            time.sleep(0.5)
        if r.returncode != 0:
            detail = (r.stderr or r.stdout).strip()[:300]
            if "unexpected scan result" in detail:
                detail += " (player moving or still loading: stand still and retry)"
            return {"error": "bb_write failed", "detail": detail}
        def _arrived():  # S["state"] is refreshed by the poller; stop once the player is within 1 m (the ok rule)
            q = S["state"].get("pos") or {}
            return math.hypot(q.get("x", 1e9) - x, q.get("z", 1e9) - z) < 1.0
        _poll_until(_arrived, timeout=1.2)  # cap = the old fixed 1.2 s wait
        p = S["state"].get("pos") or {}
        err = math.hypot(p.get("x", 1e9) - x, p.get("z", 1e9) - z)
    return dict(target, requested={"x": x, "y": y, "z": z}, now=p, error_m=round(err, 2), ok=err < 1.0,
                copies=r.stdout.split(":")[1].split("copies")[0].strip() if ":" in r.stdout else None)


def _bb_write_cmd():
    return os.environ.get("BB_WRITE_CMD", "sudo -n /usr/local/sbin/bb_write").split()  # BB_WRITE_CMD: tests point it at a stub


def _bbw(*args):
    r = subprocess.run([*_bb_write_cmd(), *args, *bbmem.pid_args()], capture_output=True, text=True, timeout=60)
    return r.returncode, (r.stdout or r.stderr).strip()


def ai(state=None):
    """Enemy AI updates: state 'on' (normal) or 'off' (bb_write noai on). None = status."""
    if state not in (None, "on", "off"):
        return {"error": "state must be on or off"}
    with TP_LOCK:
        if state:
            rc, out = _bbw("noai", "on" if state == "off" else "off")
            if rc:
                return {"error": "bb_write failed", "detail": out[:300]}
        rc, out = _bbw("noai", "status")
    if rc:
        return {"error": "bb_write failed", "detail": out[:300]}
    return {"ai": "off" if out.endswith("ON") else "on", "detail": out}


def enemies(limit=10):
    """Living hostile actors (team/type from offsets.json enemy_rule), nearest first. Read-only; ~10 s."""
    st, rule = S["state"], reader.OFF["enemy_rule"]
    if not st.get("in_world") or S["base"] is None:
        return {"error": "not in world"}
    with TP_LOCK:
        es = reader.read_enemies(S["base"], st["pos"], team=rule["hostile_team"], typ=rule["hostile_type"])
    if es is None:
        return {"error": "character list not readable"}
    es = [e for e in es if e["type"] == rule["hostile_type"] and e["hp"] > 0]
    for e in es:
        e["boss"] = e["max_hp"] >= rule["boss_max_hp"]
        e["pos"] = {k: round(v, 2) for k, v in e["pos"].items()}
    return {"count": len(es), "enemies": es[:limit]}


def kill_nearest():
    """Kill the nearest living hostile non-boss within 25 m: bb_write killnearest picks the target itself."""
    if not S["state"].get("in_world"):
        return {"error": "not in world"}
    with TP_LOCK:
        rc, out = _bbw("killnearest")
    if rc:
        return {"ok": False, "error": "killnearest refused or failed", "detail": out[:300]}
    kv = dict(t.split("=", 1) for t in out.split() if "=" in t)
    hp, _, mx = kv.get("hp", "0/0").partition("/")
    return {"ok": kv.get("after") == "0", "actor": kv.get("actor"), "type": int(kv.get("type", -1)),
            "team": int(kv.get("team", -1)), "distance": float(kv.get("dist", -1)),
            "hp_before": int(hp), "max_hp": int(mx or 0), "hp_after": int(kv.get("after", -1))}


SNAP = os.environ.get("BB_FLAG_SNAPSHOTS") or os.path.join(os.path.dirname(__file__), "..", "..", "data", "progress", "flag_snapshots.json")


def _flag_now(flag):
    base = S["base"]
    return bool(flags.read(base, flag))


def game_flags(q, restore=False):
    """WRITES GAME MEMORY (event flags) for a quest's flagged substeps, so the real game sees those steps as done/undone.
    Params: quest, step | substep | (none = whole quest), on=true|false (ignored by restore). Only flags that appear in
    that quest's data file are accepted; the root helper bb_write has its own allowlist (QUEST_FLAGS). Each flag: the
    ORIGINAL value is saved once (flag_snapshots.json), written, then read back by an independent path (flags.read).
    restore=true puts every saved original back. Returns per-flag before / after / ok."""
    if not S["state"].get("in_world") or S["base"] is None:
        return {"error": "game not running / not in world"}
    t = quests.targets(q.get("quest", ""), q.get("step"), q.get("substep"))
    if isinstance(t, dict):
        return t
    quest, sel = t
    ids = {sb["flag"] for sb in sel if sb.get("flag") is not None}
    if not q.get("step") and not q.get("substep"):
        ids |= set(quest.get("reset_flags", []))  # whole-quest call also covers the talk-state extras that /quest/reset clears
        ids |= set(quest.get("reset_set", {}))
    ids = sorted(ids)
    if not ids:
        return {"error": "no game flags for that selection (implied substeps have none)", "quest": quest["id"]}
    on = str(q.get("on", "true")).lower() not in ("false", "0", "no")
    res = []
    with TP_LOCK:
        try:
            snap = json.load(open(SNAP))
        except (OSError, ValueError):
            snap = {}
        for f in ids:
            try:
                before = _flag_now(f)
            except LookupError as e:
                res.append({"flag": f, "ok": False, "error": f"flag not readable in this save: {e}"})
                continue
            if restore:
                if str(f) not in snap:
                    res.append({"flag": f, "ok": True, "note": "no snapshot (never written by this API)", "now": before})
                    continue
                want = bool(snap[str(f)])
            else:
                want = on
                snap.setdefault(str(f), before)  # first write remembers the original
            if before != want:
                ok_w, via, detail = _set_flag(f, want)
                if not ok_w:
                    res.append({"flag": f, "ok": False, "before": before, "error": "flag write failed", "via": via, "detail": str(detail)[:200]})
                    continue
                time.sleep(0.3)
            try:
                after = _flag_now(f)
            except LookupError as e:
                res.append({"flag": f, "ok": False, "before": before, "error": f"readback failed: {e}"})
                continue
            res.append({"flag": f, "before": before, "wanted": want, "after": after, "ok": after == want,
                        "changed": before != after})
            if restore and after == want:
                snap.pop(str(f), None)
        os.makedirs(os.path.dirname(SNAP), exist_ok=True)
        json.dump(snap, open(SNAP, "w"), indent=1)
    return {"quest": quest["id"], "restore": restore, "all_ok": all(r["ok"] for r in res), "flags": res,
            "pending_restore": sorted(int(k) for k in snap)}


def reset_quest(q):
    """Reset a quest IN THE GAME: turn its resettable flags OFF (the NPC talk/gift flags marked in the quest file; never boss, shop,
    badge or other world flags: those substeps have reset_game:false). Quest status follows at once (it is read live).
    Originals are snapshotted: /quest/game/restore puts them back."""
    quest = quests.find(q.get("quest", ""))
    if not quest:
        return {"error": "no quest match", "valid": [x["name"] for x in quests.QUESTS.values()]}
    out = {"quest": quest["id"], "game": None}
    forced = dict(quest.get("reset_set", {}))  # {flag id: value}: set to that value (stage flags), not just cleared
    flags_on = sorted(({sb["flag"] for st in quest["steps"] for sb in st["substeps"]
                        if sb.get("flag") is not None and sb.get("reset_game", True)} | set(quest.get("reset_flags", []))) - set(forced))
    if flags_on or forced:
        if not S["state"].get("in_world") or S["base"] is None:
            return {"error": "game not running / not in world: nothing was reset", "quest": quest["id"]}
        res, snap = [], {}
        with TP_LOCK:
            try:
                snap = json.load(open(SNAP))
            except (OSError, ValueError):
                snap = {}
            for f in flags_on:
                try:
                    before = _flag_now(f)
                except LookupError as e:
                    res.append({"flag": f, "ok": True, "note": f"not in this save's flag store (nothing to clear): {e}"})
                    continue
                snap.setdefault(str(f), before)
                if before:
                    ok_w, via, detail = _set_flag(f, False)
                    if not ok_w:
                        res.append({"flag": f, "ok": False, "before": True, "error": "flag write failed", "via": via, "detail": str(detail)[:200]})
                        continue
                    time.sleep(0.3)
                try:
                    after = _flag_now(f)
                except LookupError:
                    after = None
                res.append({"flag": f, "before": before, "after": after, "ok": after is False, "changed": before != after})
            for f, want in sorted(forced.items()):  # stage flags: force the value
                try:
                    before = _flag_now(f)
                except LookupError as e:
                    res.append({"flag": f, "ok": False, "error": f"stage flag not readable in this save: {e}"})
                    continue
                snap.setdefault(str(f), before)
                if before != want:
                    ok_w, via, detail = _set_flag(f, want)
                    if not ok_w:
                        res.append({"flag": f, "ok": False, "before": before, "error": "flag write failed", "via": via, "detail": str(detail)[:200]})
                        continue
                    time.sleep(0.3)
                try:
                    after = _flag_now(f)
                except LookupError:
                    after = None
                res.append({"flag": f, "before": before, "wanted": want, "after": after, "ok": after == want, "changed": before != after})
            os.makedirs(os.path.dirname(SNAP), exist_ok=True)
            json.dump(snap, open(SNAP, "w"), indent=1)
        out["game"] = {"all_ok": all(r["ok"] for r in res), "flags": res}
        if not out["game"]["all_ok"]:
            out["error"] = "some game flags could not be cleared"
        elif str(q.get("save", "true")).lower() not in ("false", "0", "no"):
            out["save"] = save_game()  # persist: the game's own save, so a relaunch keeps the reset
    return out


def info_for(query):
    """GET /info?q=NAME -> everything we can read about one thing in ONE object (item: stats, where found, owned flag, inventory,
    equipped; boss: defeated flag + standpoint; flag key: live value). See info.py. Read-only; existing endpoints stay."""
    game = {"base": S["base"] if S["state"].get("in_world") else None, "flag": flag_reader()}
    return info.get(query, game)


def inventory_now(category=None):
    """GET /inventory[?category=weapon|armor|goods] -> every held item (id, name, cat, count, equipped slots), live. Read-only."""
    game = {"base": S["base"] if S["state"].get("in_world") else None}
    return info.inventory(game, category or None)


def flag_state(key=None):
    """GET /flag?key=KEY|words -> live value of one catalogue flag, or {matches} when several fit; no key -> short help. Read-only."""
    if not key:
        return dict(catalogue.help(), game_readable=flag_reader() is not None)
    return catalogue.read(key, flag_reader())


LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]")  # the only names a local client may use (anti DNS-rebinding + CSRF)
CROSS_MSG = "cross-origin request refused"
CT_MSG = "POST body must be Content-Type: application/json"


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _blocked(self):
        """None if the request may proceed, else the refusal message. Browsers can't pass these checks cross-site;
        curl/urllib send no Origin and a local Host, so they pass."""
        port = self.server.server_address[1]
        if (self.headers.get("Host") or "").lower() not in {f"{h}:{port}" for h in LOCAL_HOSTS}:
            return "bad Host"
        origin = self.headers.get("Origin")
        if origin is not None and origin not in {f"http://{h}:{port}" for h in LOCAL_HOSTS}:
            return CROSS_MSG
        if (self.headers.get("Sec-Fetch-Site") or "").lower() in ("cross-site", "same-site"):
            return CROSS_MSG
        if self.command == "POST" and int(self.headers.get("Content-Length") or 0) > 0:
            if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
                return CT_MSG
        return None

    def _no_method(self):  # no Access-Control-* headers anywhere, so CORS preflights always fail
        self._send({"error": "method not allowed"}, 405)

    do_OPTIONS = do_PUT = do_DELETE = do_PATCH = _no_method

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _stream(self, q):
        """Server-Sent Events: target fixed at start, direction + distance recomputed on every new position read."""
        av = _avoid(q)
        first = nav(q.get("item", ""), int(q.get("n", 0)), q.get("lamp"), q.get("quest"), q.get("step"), av)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        if "error" in first or not (first.get("same_map") or first.get("cross_map")):
            self.wfile.write(("data: " + json.dumps(first) + "\n\n").encode())
            return
        h, last_t = first["target"], 0
        try:
            while True:
                if S["t"] != last_t:
                    last_t = S["t"]
                    st = S["state"]
                    same = not first.get("cross_map") or (st.get("in_world") and _map_of(st) == navmesh._base(h["map"]))
                    msg = compute(st, h, first["matches"], same, av) if st.get("in_world") else {"error": "not in world"}
                    msg["t"] = round(last_t, 2)
                    msg["arrived"] = msg.get("goal_distance", 99) < 3
                    self.wfile.write(("data: " + json.dumps(msg) + "\n\n").encode())
                    self.wfile.flush()
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        msg = self._blocked()
        if msg:
            return self._send({"error": msg}, 415 if msg == CT_MSG else 403)
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        n = int(self.headers.get("Content-Length") or 0)
        if n:
            try:
                q.update({k: str(v) for k, v in json.loads(self.rfile.read(n)).items()})
            except Exception:
                return self._send({"error": "bad JSON body"}, 400)
        if u.path == "/teleport":
            return self._send(teleport(q))
        if u.path == "/ai":
            return self._send(ai(q.get("state")))
        if u.path == "/quest/game":
            return self._send(game_flags(q))
        if u.path == "/quest/game/restore":
            return self._send(game_flags(q, restore=True))
        if u.path == "/quest/popup":  # TEST: show a banner now (title, text, sub)
            quest_popup({"title": q.get("title", "Quest Completed"), "text": q.get("text", "Test"), "sub": q.get("sub", ""), "kind": "test"})
            return self._send({"ok": True, "sent": POPUPS[-1]})
        if u.path == "/save":
            return self._send(save_game())
        if u.path == "/quest/reset":
            return self._send(reset_quest(q))
        if u.path == "/kill_nearest":
            return self._send(kill_nearest())
        if u.path in ("/menu/equip", "/menu/use"):  # drives the in-game menus with pad input; never writes memory
            if not S["base"] or not S["state"].get("in_world"):
                return self._send({"ok": False, "error": "not in the game world"})
            with TP_LOCK:
                if u.path == "/menu/equip":
                    if not q.get("slot"):
                        return self._send({"ok": False, "error": "slot required", "valid_slots": list(menu_actions.SLOTS)})
                    return self._send(menu_actions.equip(q["slot"], q.get("item") or None))
                if not q.get("item"):
                    return self._send({"ok": False, "error": "item required"})
                real = str(q.get("confirm", "")).lower() in ("1", "true", "yes")
                return self._send(menu_actions.use_item(q["item"], dry_run=not real))
        if u.path == "/speed":
            return self._send(set_speed(q))
        r = _plugin(self.command, u.path, q)
        if r is not None:
            return self._send(r)
        self._send({"error": "unknown path"}, 404)

    def do_GET(self):
        msg = self._blocked()
        if msg:
            return self._send({"error": msg}, 403)
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        age = round(time.time() - S["t"], 2) if S["t"] else None
        if u.path == "/health":
            return self._send({"pid": S["pid"], "base": hex(S["base"]) if S["base"] else None,
                               "in_world": S["state"].get("in_world"), "poll_age_s": age, "error": S["err"]})
        if u.path == "/speed":
            return self._send({"scale": SPEED["scale"], "note": "last value confirmed by the port in this API run; None = not set (game default 1.0)"})
        if u.path == "/player":
            st = {k: v for k, v in S["state"].items() if not k.startswith("_")}
            if st.get("in_world"):
                st["map"] = dict(st["map"], name=data.area_name(st["map"]["packed"]))
            st["poll_age_s"] = age
            return self._send(st)
        if u.path == "/ai":
            return self._send(ai())
        if u.path == "/enemies":
            return self._send(enemies(int(q.get("n", 10))))
        if u.path == "/stats":
            return self._send({"stats": S["stats"], "poll_age_s": age})
        if u.path == "/item":
            return self._send({"matches": data.search_items(q.get("q", ""))})
        if u.path == "/lamp":
            return self._send({"matches": data.search_lamps(q.get("q", ""))})
        if u.path == "/info":
            return self._send(info_for(q.get("q", "")))
        if u.path == "/menu/state":
            shot = str(q.get("screenshot", "1")).lower() not in ("0", "false", "no")
            return self._send(menu_screen.read_menu_state(screenshot=shot))
        if u.path == "/menu/loadout":
            return self._send(menu_actions.GameIO().loadout() or {"error": "unreadable"})
        if u.path == "/inventory":
            return self._send(inventory_now(q.get("category")))
        if u.path == "/flag":
            return self._send(flag_state(q.get("key")))
        if u.path == "/quests":
            return self._send(quests.index(flag_reader()))
        if u.path == "/quest/popups":
            return self._send({"chat_dir": CHAT_DIR, "enabled": os.path.isdir(CHAT_DIR), "sent": POPUPS})
        if u.path == "/quest/events":
            return self._send(dict(EVENTS, file=EVENT_FILE, watch=WATCH))
        if u.path == "/quest":
            return self._send(quests.get(q.get("q", ""), flag_reader()))
        if u.path == "/nav/stream":
            return self._stream(q)
        if u.path == "/nav":
            return self._send(nav(q.get("item", ""), int(q.get("n", 0)), q.get("lamp"), q.get("quest"), q.get("step"), _avoid(q)))
        r = _plugin(self.command, u.path, q)
        if r is not None:
            return self._send(r)
        self._send({"error": "unknown path"}, 404)


def _plugin(method, path, q):
    """tools/bbapi/endpoints/<name>.py ROUTES; None = no such plugin route."""
    fn = PLUGIN_ROUTES.get((method, path))
    if fn is None:
        return None
    try:
        return fn(q, sys.modules[__name__])
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


PLUGIN_ROUTES = plugins.routes("ROUTES")

if __name__ == "__main__":
    threading.Thread(target=poll, daemon=True).start()
    threading.Thread(target=tail_events, daemon=True).start()
    threading.Thread(target=watch_flags, daemon=True).start()
    print(f"listening on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
