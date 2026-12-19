#!/usr/bin/env python3
"""Walk to an exact (x, z) point with short closed-loop stick pulses (no navmesh; straight line, short range).
Stick input is camera-relative and the camera heading is unknown, so: each pulse pushes the stick toward the target
under the current camera estimate, then the achieved displacement re-estimates the camera heading
(heading moved = cam - alpha, alpha = stick angle, + = right; same convention as nav_walk.py). Pulses shorten near
the target so we stop within `arrive` metres. Only pad input is written.

Library: walk_to((x, z), get_pos, pad_write) -> dict.  get_pos() -> (x, z) or None; pad_write("lx=.. ly=..") / ("").
CLI: python3 tools/walk_point.py X Z [--arrive 0.7]  (instance env: BB_API, BB_PAD_FILE)."""
import json, math, os, sys, time, urllib.request

PROBES = (("ly=0", 0.0), ("lx=255", math.pi / 2), ("ly=255", math.pi), ("lx=0", -math.pi / 2))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def camera_heading(state):
    """Camera heading in walk_to's convention (atan2(fwd z, fwd x)) from the /player state, or None (camera missing)."""
    h = ((state or {}).get("camera") or {}).get("heading")
    return None if h is None else wrap(h)


def player_yaw(state):
    """Player yaw (radians) from the /player state, or None. Facing bearing = wrap(-pi/2 - yaw), as reader.read_camera."""
    return (state or {}).get("yaw")


def _stick(alpha):
    return f"lx={round(128 + 127 * math.sin(alpha))} ly={round(128 - 127 * math.cos(alpha))}"


def walk_to(target, get_pos, pad_write, arrive=0.7, timeout=25.0, settle=0.35, log=None, face=None,
            get_cam=None, get_yaw=None):
    """face=(x, z): after arriving, short pulses toward that point so the character turns to face it (use prompts
    need the target in front). get_cam() -> camera heading (camera_heading) or None: when it answers, the heading is
    live for every pulse and the probing is skipped (None read: last known heading; never any: probe as without it).
    A start already within `arrive` does not move. get_yaw() -> player yaw (player_yaw): checks the facing after the
    face pulse (up to 4 pulses); "facing" is True/False, None when get_yaw is not given."""
    log = log or (lambda **k: None)
    tx, tz = target
    t0 = time.monotonic()
    trace = []

    def pulse(tokens, secs):
        pad_write(tokens)
        time.sleep(secs)
        pad_write("")
        time.sleep(settle)

    def live_cam(last):
        c = get_cam() if get_cam is not None else None
        return last if c is None else c

    def face_target(p, cam):
        """Turn to `face`: returns True/False from the yaw check, None when no yaw reader."""
        fx, fz = face
        for _ in range(4 if get_yaw is not None else 1):
            b = math.atan2(fz - p[1], fx - p[0])
            pulse(_stick(wrap(cam - b)), 0.1)
            if get_yaw is None:
                return None
            p = get_pos() or p
            yaw = get_yaw()
            if yaw is not None and abs(wrap((-math.pi / 2 - yaw) - math.atan2(fz - p[1], fx - p[0]))) <= 0.5:
                return True
            cam = live_cam(cam)
        return False

    try:
        p = get_pos()
        if p is None:
            return {"ok": False, "error": "no position"}
        start = p
        cam = live_cam(None) if get_cam is not None else None
        adjacent = math.hypot(tx - p[0], tz - p[1]) <= arrive
        if cam is None and not (get_cam is not None and adjacent):
            # 1. probe camera heading: the first pulse that moves us (>= 0.25 m) gives it
            for stick, alpha in PROBES:
                pulse(stick, 0.35)
                q = get_pos()
                d = math.dist(p, q)
                trace.append({"probe": stick, "moved": round(d, 2)})
                if d >= 0.25:
                    cam = wrap(math.atan2(q[1] - p[1], q[0] - p[0]) + alpha)
                    p = q
                    break
                p = q
            if cam is None:
                return {"ok": False, "error": "probe did not move the character (blocked, menu open, or no control)",
                        "trace": trace}
        # 2. pulses toward the target (live heading when get_cam is given)
        stalls = 0
        while True:
            if get_cam is not None:
                cam = live_cam(cam)
            dist = math.hypot(tx - p[0], tz - p[1])
            if dist <= arrive:
                out = {"ok": True, "pos": [round(p[0], 2), round(p[1], 2)], "dist": round(dist, 2),
                       "from": [round(start[0], 2), round(start[1], 2)], "pulses": len(trace),
                       "secs": round(time.monotonic() - t0, 1)}
                if face is not None:
                    out["facing"] = face_target(p, cam) if cam is not None else None
                    p = get_pos() or p
                    out["pos"] = [round(p[0], 2), round(p[1], 2)]
                return out
            if time.monotonic() - t0 > timeout:
                return {"ok": False, "error": "timeout", "dist": round(dist, 2), "pos": list(p), "trace": trace[-6:]}
            bearing = math.atan2(tz - p[1], tx - p[0])
            alpha = wrap(cam - bearing)
            secs = max(0.12, min(0.6, dist * 0.18))
            stick = _stick(alpha)
            pulse(stick, secs)
            q = get_pos()
            moved = math.dist(p, q)
            if get_cam is None and moved >= 0.2:  # no live heading: re-estimate it from what this pulse achieved
                disp = math.atan2(q[1] - p[1], q[0] - p[0])
                cam = wrap(cam + 0.6 * wrap((disp + alpha) - cam))
            if moved >= 0.2:
                stalls = 0
            else:
                stalls += 1
                if stalls >= 4:
                    return {"ok": False, "error": "blocked (no movement for 4 pulses)", "dist": round(dist, 2),
                            "pos": list(p), "trace": trace[-6:]}
            trace.append({"pos": [round(q[0], 2), round(q[1], 2)], "stick": stick, "secs": round(secs, 2),
                          "moved": round(moved, 2), "cam": round(cam, 2)})
            log(**trace[-1])
            p = q
    finally:
        pad_write("")


def _api_pos(api):
    def f():
        d = json.load(urllib.request.urlopen(api + "/player", timeout=5))
        return (d["pos"]["x"], d["pos"]["z"]) if d.get("pos") else None
    return f


def _pad_writer(path):
    def f(tokens):
        with open(path, "w") as fh:
            fh.write(tokens + ("\n" if tokens else ""))
    return f


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("x", type=float)
    ap.add_argument("z", type=float)
    ap.add_argument("--arrive", type=float, default=0.7)
    a = ap.parse_args()
    api = os.environ.get("BB_API") or os.environ.get("BB_API_URL") or "http://127.0.0.1:8765"
    pad = os.environ.get("BB_PAD_FILE") or sys.exit("BB_PAD_FILE not set")
    r = walk_to((a.x, a.z), _api_pos(api), _pad_writer(pad), arrive=a.arrive)
    print(json.dumps(r))
    sys.exit(0 if r["ok"] else 2)
