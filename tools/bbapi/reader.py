"""Read live game state through the read-only bb_read/bb_scan helpers. No writes."""
import json, math, os, struct, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bbmem

OFF = json.load(open(os.path.join(os.path.dirname(__file__), "offsets.json")))
I = lambda s: int(s, 16)


def pid():
    """The bb-probe this process reads: BB_PID (multi-instance) or the real-save game (bbmem.target_pid)."""
    p = bbmem.target_pid()[0]
    if p and os.environ.get("BB_PID"):  # root helpers enforce the real check; skip the ps fork on the hot path
        out = subprocess.run(["/bin/ps", "-p", str(p), "-o", "uid=,comm="], capture_output=True, text=True).stdout.split(None, 1)
        comm = out[1].strip() if len(out) > 1 else ""
        if not out or os.path.basename(comm) != "bb-probe" or int(out[0]) != os.getuid():
            return None  # instance gone, or not the caller's own bb-probe
    return p


def find_base():
    fp = OFF["fingerprint"]
    out = subprocess.run(["sudo", "-n", "/usr/local/sbin/bb_scan", "findbytes", fp["bytes"], *bbmem.pid_args()],
                         capture_output=True, text=True).stdout.split()
    hits = [int(h, 16) for h in out if h.startswith("0x")]
    cand = [h - I(fp["offset"]) for h in hits]
    return cand[0] if len(cand) == 1 else None  # ambiguous or missing -> refuse


def _f(addr, fmt, n):
    b = bbmem.rd(addr, n)
    return struct.unpack(fmt, b) if b else None


def valid_ptr(p):
    return p is not None and 0x1000 < p < 0x7FFFFFFFFFFF


def read_state(base):
    """Follow the verified chain. Returns dict; in_world False when any link is not ready."""
    world = bbmem.q(base + I(OFF["world_ptr"]["offset"]))
    if not valid_ptr(world):
        return {"in_world": False}
    actor = bbmem.q(world + I(OFF["actor_from_world"]["offset"]))
    if not valid_ptr(actor):
        return {"in_world": False}
    mod = bbmem.q(actor + I(OFF["actor"]["modules"]))
    if not valid_ptr(mod):
        return {"in_world": False}
    comp = bbmem.q(mod + I(OFF["modules"]["component"]))
    tr = bbmem.q(mod + I(OFF["modules"]["transform"]))
    if not (valid_ptr(comp) and valid_ptr(tr)):
        return {"in_world": False}
    hp = _f(comp + I(OFF["component"]["hp"]), "<ii", 8)
    if not hp or not 0 < hp[1] < 100000 or not 0 <= hp[0] <= hp[1]:
        return {"in_world": False}
    st = _f(comp + I(OFF["component"]["stamina"]), "<i", 4)
    mst = _f(comp + I(OFF["component"]["max_stamina"]), "<i", 4)
    pos = _f(tr + I(OFF["transform"]["pos"]), "<fff", 12)
    yaw = _f(tr + I(OFF["transform"]["yaw"]), "<f", 4)
    packed = _f(actor + I(OFF["actor"]["packed_map"]), "<I", 4)
    if not (pos and yaw and packed):
        return {"in_world": False}
    return {
        "in_world": True, "actor": hex(actor), "_tr": tr,
        "pos": {"x": pos[0], "y": pos[1], "z": pos[2]}, "yaw": yaw[0],
        "map": {"packed": packed[0], "area": packed[0] >> 24, "block": (packed[0] >> 16) & 0xFF},
        "hp": hp[0], "max_hp": hp[1],
        "stamina": st[0] if st else None, "max_stamina": mst[0] if mst else None,
    }


def read_stats(base):
    ptr = bbmem.q(base + I(OFF["chardata_ptr"]["offset"]))
    if not valid_ptr(ptr):
        return None
    d = bbmem.q(ptr + I(OFF["chardata_ptr"]["then_add"]))
    if not valid_ptr(d):
        return None
    out = {}
    for k, v in OFF["chardata"].items():
        if k == "status":
            continue
        r = _f(d + I(v), "<i", 4)
        out[k] = r[0] if r else None
    return out


def fast_pos(tr):
    """One 24-byte read of yaw + position at the cached transform address. None if it looks invalid."""
    b = bbmem.rd(tr + I(OFF["transform"]["yaw"]), 24)
    if not b:
        return None
    yaw = struct.unpack_from("<f", b, 0)[0]
    x, y, z = struct.unpack_from("<fff", b, I(OFF["transform"]["pos"]) - I(OFF["transform"]["yaw"]))
    if not all(abs(v) < 1e5 and v == v for v in (yaw, x, y, z)):
        return None
    return {"yaw": yaw, "pos": {"x": x, "y": y, "z": z}}


def camera_frame(base):
    """Address of the rendered camera frame ([image+0x553E860]+0x2830), or None."""
    m = bbmem.q(base + I(OFF["camera"]["manager"]))
    if not valid_ptr(m):
        return None
    f = bbmem.q(m + I(OFF["camera"]["frame"]))
    return f if valid_ptr(f) else None


def read_camera(frame):
    """Camera forward + position from the frame (one 32-byte read). heading = atan2(fz, fx), the same world-heading
    convention as the player (player heading = -pi/2 - yaw); yaw = -pi/2 - heading. None if it looks invalid."""
    if not frame:
        return None
    b = bbmem.rd(frame + I(OFF["camera"]["forward"]), 0x20)
    if not b:
        return None
    fx, fy, fz, _w, px, py, pz = struct.unpack_from("<7f", b, 0)
    n = math.hypot(fx, fz)
    if not (0.2 < n and abs(fx * fx + fy * fy + fz * fz - 1) < 0.05 and all(abs(v) < 1e5 for v in (px, py, pz))):
        return None
    h = math.atan2(fz, fx)
    return {"heading": h, "yaw": (-math.pi / 2 - h + math.pi) % (2 * math.pi) - math.pi,
            "fwd": [fx, fy, fz], "pos": [px, py, pz], "_frame": frame}


ENEMY_CACHE_TTL = 30.0  # s: cached component/transform pointers older than this are read again
WINDOW = 0x40000        # one bb_read covers nearby ranges up to 256 KiB (measured live: 8 B 45 ms, 256 KiB 81 ms, 1 MiB 200 ms)
_EC = {"mods": {}}      # actor addr -> (modules ptr, component ptr, transform ptr, time read)


def clear_enemy_cache():
    """Forget cached actor pointers (call when the game process changes)."""
    _EC["mods"].clear()


def _read_many(ranges):
    """{(addr, n): bytes or None} for every range, with as few bb_read calls as possible: sorted ranges that fit in one
    WINDOW are read together. A range that comes back unreadable or all zero from a shared window (unmapped hole) is
    read again on its own, so the bytes are the same as one bb_read per range."""
    out, group = {}, []

    def flush():
        lo, hi = group[0][0], max(a + n for a, n in group)
        blob = bbmem.rd(lo, hi - lo) if len(group) > 1 else None
        for a, n in group:
            b = blob[a - lo:a - lo + n] if blob else None
            out[(a, n)] = b if b and any(b) else bbmem.rd(a, n)
        group.clear()

    for a, n in sorted(set(ranges)):
        if group and a + n - group[0][0] > WINDOW:
            flush()
        group.append((a, n))
    if group:
        flush()
    return out


def read_enemies(base, player_pos, team=None, typ=None, now=None):
    """Actors in the character list (type/team/hp/pos), nearest first. Read-only. team / typ: keep only
    these team / type ids. Same output as one bb_read per value, in far fewer calls: actors, their components and
    transforms sit close together (live: within ~6 KiB), so headers + hp + pos are read in shared windows
    (_read_many), and component/transform pointers are cached per actor (same modules ptr, < ENEMY_CACHE_TTL)."""
    now = time.monotonic() if now is None else now
    lst = bbmem.q(base + I(OFF["charlist"]["ptr"]))
    if not valid_ptr(lst):
        return None
    hdr = _f(lst + I(OFF["charlist"]["first"]), "<QQ", 16)
    if not hdr or not valid_ptr(hdr[0]) or not hdr[0] < hdr[1] or (hdr[1] - hdr[0]) // 8 > 512:
        return None
    n = (hdr[1] - hdr[0]) // 8
    arr = _f(hdr[0], f"<{n}Q", 8 * n) or ()
    addrs = [a for a in arr if valid_ptr(a)]
    HP, POS = I(OFF["component"]["hp"]), I(OFF["transform"]["pos"])
    co, to = I(OFF["modules"]["component"]), I(OFF["modules"]["transform"])
    lo_m, n_m = min(co, to), max(co, to) + 8 - min(co, to)

    def cached(a):
        h = _EC["mods"].get(a)
        return h if h and now - h[3] < ENEMY_CACHE_TTL else None

    # stage 1: every header, plus hp/pos at the cached pointers (validated below by the header's modules ptr)
    r1 = [(a, 0x400) for a in addrs]
    for a in addrs:
        h = cached(a)
        if h:
            r1 += [(h[1] + HP, 8), (h[2] + POS, 12)]
    got = _read_many(r1)
    keep = []  # (addr, type, team, modules ptr)
    for a in addrs:
        b = got[(a, 0x400)]
        if not b:
            continue
        typ_ = struct.unpack_from("<i", b, I(OFF["actor"]["type"]))[0]
        tm = struct.unpack_from("<i", b, I(OFF["actor"]["team"]))[0]
        mod = struct.unpack_from("<Q", b, I(OFF["actor"]["modules"]))[0]
        if (team is not None and tm != team) or (typ is not None and typ_ != typ) or not valid_ptr(mod):
            continue
        keep.append((a, typ_, tm, mod))

    def hp_pos(comp, tr):
        hb, pb = got.get((comp + HP, 8)), got.get((tr + POS, 12))
        return (struct.unpack("<ii", hb) if hb else None), (struct.unpack("<fff", pb) if pb else None)

    # stage 2: (re)resolve pointers for actors with no usable cache (new actor, other modules ptr, expired, or stale values)
    vals, todo = {}, []
    for a, typ_, tm, mod in keep:
        h = cached(a)
        if h and h[0] == mod:
            hp, pos = hp_pos(h[1], h[2])
            if hp and pos:
                vals[a] = (hp, pos)
                continue
        todo.append((a, mod))
    if todo:
        mods = _read_many([(mod + lo_m, n_m) for _, mod in todo])
        ptrs = {}
        for a, mod in todo:
            b = mods[(mod + lo_m, n_m)]
            comp = tr = None
            if b:
                comp, tr = struct.unpack_from("<Q", b, co - lo_m)[0], struct.unpack_from("<Q", b, to - lo_m)[0]
            if valid_ptr(comp) and valid_ptr(tr):
                ptrs[a] = (mod, comp, tr)
                _EC["mods"][a] = (mod, comp, tr, now)
            else:
                _EC["mods"].pop(a, None)
        got.update(_read_many([r for _, comp, tr in ptrs.values() for r in ((comp + HP, 8), (tr + POS, 12))]))
        for a, (mod, comp, tr) in ptrs.items():
            hp, pos = hp_pos(comp, tr)
            if hp and pos:
                vals[a] = (hp, pos)
    out = []
    for a, typ_, tm, mod in keep:
        if a not in vals:
            continue
        hp, pos = vals[a]
        d = sum((pos[i] - player_pos[k]) ** 2 for i, k in enumerate("xyz")) ** 0.5
        out.append({"actor": hex(a), "type": typ_, "team": tm, "hp": hp[0], "max_hp": hp[1],
                    "pos": dict(zip("xyz", pos)), "distance": round(d, 2)})
    live = set(addrs)
    for k in [k for k in _EC["mods"] if k not in live]:  # actors gone from the list
        del _EC["mods"][k]
    out.sort(key=lambda e: e["distance"])
    return out

# --- inventory + equipment (our own mapping, proj_history "Inventory table" / "Armor slots" / "Weapons": offsets there are
# relative to the echoes address E = D + 0x94, D = chardata base). OURS-VERIFIED 2026-11-06 on a scratch save; re-checked live
# on the real save 2026-11-25 (slots matched the equipment screen: pistol L1, Saw Cleaver R1).
INV_START, INV_CHUNK, INV_MAX = 0x6C0, 0x1000, 0x4000   # from D: 16-byte records [handle][tagged id][count][extra]; id -1 = free
EQUIP_WEAPONS = (("L1", 0x2A4), ("R1", 0x2A8), ("L2", 0x2AC), ("R2", 0x2B0))      # D + (echoes + 0x210..0x21C): weapon ids
EQUIP_ARMOR = (("head", 0x2C4), ("body", 0x2C8), ("hands", 0x2CC), ("legs", 0x2D0))  # D + (echoes + 0x230..0x23C): armor ROW ids


def _chardata(base):
    ptr = bbmem.q(base + I(OFF["chardata_ptr"]["offset"]))
    return bbmem.q(ptr + I(OFF["chardata_ptr"]["then_add"])) if valid_ptr(ptr) else None


def read_inventory(base):
    """Held items: [{'id': tagged id, 'count': n, 'handle': h}] from the live inventory table; None if unreadable.
    Weapons are plain ids, armor 0x10000000+row, goods 0x40000000+row (same as data/item_names.json)."""
    d = _chardata(base)
    if not valid_ptr(d):
        return None
    out = []
    for off in range(0, INV_MAX, INV_CHUNK):
        b = bbmem.rd(d + INV_START + off, INV_CHUNK)
        if b is None:
            return None if not out else out
        for i in range(0, INV_CHUNK, 16):
            h, tid, cnt, extra = struct.unpack("<IIII", b[i:i + 16])
            if tid == 0xFFFFFFFF:
                return out
            out.append({"id": tid, "count": cnt, "handle": h, "index": extra & 0xFFF})  # index: see read_quick_items
    return out


def read_equipped(base):
    """{'L1':id,...,'head':tagged id,...} ids of the equipped weapons and armor (empty slot = None); None if unreadable."""
    d = _chardata(base)
    if not valid_ptr(d):
        return None
    out = {}
    for slot, off in EQUIP_WEAPONS:
        v = _f(d + off, "<i", 4)
        out[slot] = v[0] if v and v[0] not in (1000000, -1) else None   # 1000000 = fists placeholder
    for slot, off in EQUIP_ARMOR:
        v = _f(d + off, "<i", 4)
        out[slot] = (0x10000000 + v[0]) if v and v[0] < 900000 else None  # row id + 670000 = "none"
    return out


# --- per-item live data (2026-12-05) ---------------------------------------------------------------------------
# Inventory record `extra` low 12 bits (high nibble varies) = the record's equip index ('index' in read_inventory) (64 = first record); slots refer to records by it.
# OURS-VERIFIED 2026-12-05: slot indices 75/77 -> Hunter Pistol/Saw Cleaver records.
GAITEM_MGR = 0x553E990   # image offset -> SprjGaitem (community BBSC/bb-tools); OURS-VERIFIED 2026-12-05 by read
EMPTY_GEM = 0x80000000   # gem handle of an empty weapon gem slot (all 10 live slots, no gems owned)
QUICK_SLOTS = (0x3EC, 6, 8)   # D + 0x3EC + 8*k = record index (-1 empty). OURS-VERIFIED all 6 (2026-12-05: Molotov into Quick Item
                              # 1..6 -> D+0x3EC/3F4/3FC/404/40C/414 = 79, removed -> memory = baseline; /info quick_slot [6] -> []).
ATTACK_SLOTS = (("L1", 0x5E0), ("R1", 0x5E4), ("L2", 0x5E8), ("R2", 0x5EC))  # D + (echoes + 0x54C..): menu attack total per
# weapon slot. Saw Cleaver R1 94 = screen Physical 90 +4 (match); Hunter Pistol L1 70 but screen Blood ATK 70 +1 (NO match): trusted for display type 1 only.


def read_weapon_object(base, handle):
    """{'id', 'durability', 'gems': [gem handle, ...]} for one weapon handle; None if unreadable or stale.
    SprjGaitem: object ptr at mgr + 8 + (handle & 0xFFFF)*8; object +8 handle, +0xC id (both checked), +0x18 current
    durability (OURS-VERIFIED: Saw Cleaver 193 = screen 193/200, Hunter Pistol 100 = screen 100/100), 5 gem slots at
    +0x30 + 16*i, gem handle at slot +8 (empty = 0x80000000; a filled slot never seen: no gems owned)."""
    mgr = bbmem.q(base + GAITEM_MGR)
    if not valid_ptr(mgr):
        return None
    obj = bbmem.q(mgr + 8 + (handle & 0xFFFF) * 8)
    if not valid_ptr(obj):
        return None
    raw = bbmem.rd(obj, 0x80)
    if not raw:
        return None
    h, tid, dur = struct.unpack_from("<I", raw, 8)[0], struct.unpack_from("<I", raw, 0xC)[0], struct.unpack_from("<I", raw, 0x18)[0]
    if h != handle & 0xFFFFFFFF:
        return None
    gems = [g for g in (struct.unpack_from("<I", raw, 0x38 + 16 * i)[0] for i in range(5)) if g not in (0, EMPTY_GEM)]
    return {"id": tid, "durability": dur, "gems": gems}


def read_quick_items(base):
    """[record index or None] x6 (quick item slots 1-6); None if unreadable."""
    d = _chardata(base)
    if not valid_ptr(d):
        return None
    off, n, stride = QUICK_SLOTS
    b = bbmem.rd(d + off, n * stride)
    if b is None:
        return None
    return [(v if v >= 0 else None) for v in (struct.unpack_from("<i", b, k * stride)[0] for k in range(n))]


def read_attack(base):
    """{'L1': n, 'R1': n, 'L2': n, 'R2': n} the game's attack totals per weapon slot; None if unreadable."""
    d = _chardata(base)
    if not valid_ptr(d):
        return None
    out = {}
    for slot, off in ATTACK_SLOTS:
        v = _f(d + off, "<i", 4)
        out[slot] = v[0] if v else None
    return out


# Storage box (Hunter's Dream). OURS-VERIFIED 2026-12-05: user stored 1 Molotov -> carried count D+0x7B8 6->5, struct D+0x8C60
# count +0x20 0->1, record [0xb00004b0][0x400004b0][1][..] at its table D+0x8D20. Same vtable word as the carried struct at
# D+0x328 (EquipInventoryData). Table +0x18 ptr, count +0x20, capacity +0x14 (0x7C0). Free records have id -1 and may sit
# between used ones, so read up to `count` used records instead of stopping at the first -1.
STORAGE = 0x8C60


def read_storage(base):
    """[{'id','count','handle'}] in the storage box; None if unreadable."""
    d = _chardata(base)
    if not valid_ptr(d):
        return None
    hdr = bbmem.rd(d + STORAGE, 0x28)
    ref = bbmem.rd(d + 0x328, 4)
    if not hdr or not ref or hdr[:4] != ref:
        return None
    cap, tbl, cnt = struct.unpack_from("<I", hdr, 0x14)[0], struct.unpack_from("<Q", hdr, 0x18)[0], struct.unpack_from("<I", hdr, 0x20)[0]
    if not valid_ptr(tbl) or cnt > cap or cap > 0x1000:
        return None
    out = []
    for off in range(0, cap * 16, INV_CHUNK):
        if len(out) >= cnt:
            break
        b = bbmem.rd(tbl + off, min(INV_CHUNK, cap * 16 - off))
        if b is None:
            return None
        for i in range(0, len(b), 16):
            h, tid, c, _ = struct.unpack("<IIII", b[i:i + 16])
            if tid != 0xFFFFFFFF and h:
                out.append({"id": tid, "count": c, "handle": h})
    return out
