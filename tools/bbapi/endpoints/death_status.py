"""GET /death_status: did the character just die, respawn or fall? Read-only.
A background sampler (started on the first request) keeps ~5 min of /player + /stats samples. analyze() then looks for:
  death  = hp drops to 0, or echoes drop to 0 during a load (death loading screen) within 30 s of it
  fall   = y drops > 3 m between two samples <= 1.5 s apart
  dead_now = the latest sample has hp 0
Coverage starts at the first call: a death before that is not seen (coverage_s shows how far back the data goes)."""
import collections
import sys
import threading
import time

WINDOW_S = 300.0      # how far back analyze() looks
SAMPLE_S = 0.5        # sampler period
FALL_DROP_M = 3.0     # metres of y drop that count as a fall
FALL_DT_S = 1.5       # ...if it happens within this many seconds
LOAD_LINK_S = 30.0    # echoes-to-0 must fall within this many seconds of a load to count as a death

_BUF = collections.deque(maxlen=int(WINDOW_S / SAMPLE_S) + 60)
_START_LOCK = threading.Lock()
_STARTED = [False]


WARP_H_M = 10.0  # sideways move in one sample bigger than this = a warp, not a fall (real falls are mostly vertical)


def _sampler(srv):
    while True:
        try:
            st = srv.S["state"] or {}
            stats = srv.S.get("stats") or {}
            pos = st.get("pos") if st.get("in_world") else None
            _BUF.append({"t": time.time(), "in_world": bool(st.get("in_world")), "hp": st.get("hp"),
                         "pos": (pos.get("x"), pos.get("y"), pos.get("z")) if pos else None,
                         "echoes": stats.get("echoes"), "map": (st.get("map") or {}).get("packed")})
        except Exception:
            pass  # keep sampling
        time.sleep(SAMPLE_S)


def _ensure(srv):
    with _START_LOCK:
        if not _STARTED[0]:
            threading.Thread(target=_sampler, args=(srv,), daemon=True).start()
            _STARTED[0] = True


def analyze(samples, now, window=WINDOW_S):
    """Pure function over samples (dicts: t, in_world, hp, pos (x,y,z) or None, echoes or None), oldest first."""
    s = [x for x in samples if now - x["t"] <= window]
    if len(s) < 2:
        return {"ok": True, "status": "no_data", "coverage_s": round(now - s[0]["t"], 1) if s else 0}
    deaths, falls, loads, echo_zero = [], [], [], []
    last_echo = None
    for a, b in zip(s, s[1:]):
        if a["in_world"] and not b["in_world"]:
            loads.append(("start", b["t"]))
        if not a["in_world"] and b["in_world"]:
            loads.append(("end", b["t"]))
        if a["hp"] is not None and b["hp"] == 0 and a["hp"] > 0:
            deaths.append({"t": b["t"], "why": "hp_zero"})
        if b["echoes"] is not None:
            if last_echo is not None and last_echo[1] > 0 and b["echoes"] == 0:
                echo_zero.append({"t": b["t"], "lost": last_echo[1]})
            last_echo = (b["t"], b["echoes"])
        if a["pos"] and b["pos"] and a["in_world"] and b["in_world"]:
            dt = b["t"] - a["t"]
            dy = a["pos"][1] - b["pos"][1]
            hd = ((a["pos"][0] - b["pos"][0]) ** 2 + (a["pos"][2] - b["pos"][2]) ** 2) ** 0.5
            warp = hd > WARP_H_M or a.get("map") != b.get("map")  # teleport/lamp warp: big sideways jump or new map
            if dy > FALL_DROP_M and dt <= FALL_DT_S and not warp:
                falls.append({"t": b["t"], "y_drop": round(dy, 1)})
    # echoes -> 0 with a load cycle near it = death (the bloodstain takes the echoes)
    hp_deaths = list(deaths)
    for e in echo_zero:  # one death = one entry: skip echoes-0 that is the same death as an hp-0 seen nearby
        if any(abs(e["t"] - d["t"]) <= LOAD_LINK_S for d in hp_deaths):
            continue
        if any(abs(e["t"] - t) <= LOAD_LINK_S for _, t in loads):
            deaths.append({"t": e["t"], "why": "echoes_zero_after_load", "lost": e["lost"]})
    last = s[-1]
    out = {"ok": True, "hp": last["hp"], "coverage_s": round(now - s[0]["t"], 1)}
    if last["in_world"] and last["hp"] == 0:
        out["status"] = "dead_now"
    if deaths:
        d = max(deaths, key=lambda x: x["t"])
        out.setdefault("status", "death")
        out.update(ago_s=round(now - d["t"], 1), why=d["why"])
        if "lost" in d:
            out["echoes_lost"] = d["lost"]
        after = [t for k, t in loads if k == "end" and t > d["t"]]
        out["respawned"] = bool(after) and last["in_world"] and last["hp"] not in (None, 0)
    elif falls and "status" not in out:
        f = falls[-1]
        out.update(status="fall", ago_s=round(now - f["t"], 1), y_drop=f["y_drop"])
    out.setdefault("status", "none")
    return out


def death_status(q, srv):
    _ensure(srv)
    return analyze(list(_BUF), time.time())


ROUTES = {("GET", "/death_status"): death_status}
MOCK = {("GET", "/death_status"): lambda q: {"ok": True, "status": "none", "hp": 594, "coverage_s": 300.0}}


# Start sampling when the real API loads this plugin (server.py runs as __main__ and defines S), so "did I just die?"
# covers the time before the first call. Mock/tests: no S in __main__, sampler starts lazily as before.
_main = sys.modules.get("__main__")
if isinstance(getattr(_main, "S", None), dict) and hasattr(_main, "poll"):
    _ensure(_main)
