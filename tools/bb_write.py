#!/usr/bin/python3 -I
"""Narrow, reversible debug writer for the running bb-probe process. Meant to be installed root-owned
(/usr/local/sbin/bb_write) and run through its own sudoers rule. It refuses any process that is not the caller's own
bb-probe (exact name + owner), verifies the image base by code fingerprint, changes ONE bit of ONE whitelisted location, reads it
back, and prints one line.

  bb_write noai on | off | status         bit 0 of image+0x553E895 ("All No Update Ai")
  bb_write flag <ID> on | off | status    one event flag; ID must be in BOSS_DEFEAT_FLAGS or QUEST_FLAGS
  bb_write pos status                     print player x y z (transform)
  bb_write pos <x> <y> <z>                set player x y z (12 bytes at transform+0x1E0), bounded
  bb_write posall <x> <y> <z>             same, but also every other exact copy of the current x y z triple
                                          (physics/animation copies); copies re-checked before the write

  bb_write killnearest status             dry-run: print the nearest living hostile non-boss actor (type 5, team 23,
                                          max HP < 3000, <= 25 m); the helper picks the target itself, no address given
  bb_write killnearest                    write HP = 0 (one int32 at actor component+0xF8) of that actor only,
                                          process suspended, value re-checked inside, read back, prints one line

Event flags: walks the game's flag store (layout from bb-tools EventFlagStore, game 1.09). The process is
suspended only for the read-modify-write of the one byte and always resumed (finally block).
--pid P (any position): target that bb-probe pid (multi-instance); default = first bb-probe.
"""
import ctypes
import os
import struct
import subprocess
import sys
import time

FINGERPRINT = bytes.fromhex("554889E54156534889FB4C8D3567BBC703")
FINGERPRINT_OFF = 0x18C2D00
TOGGLES = {"noai": 0x553E895}  # name -> image offset (bit 0)
MANAGER_PTR = 0x553B100
BOSS_DEFEAT_FLAGS = {
    12411700, 12411800, 12301800, 12401800, 12201800, 12301700, 12701800, 13201800, 12801800, 12501800,
    13301800, 12421700, 12421800, 12601800, 12601850, 12101800, 12101850,
    13401800, 13501850, 13501800, 13401850, 13601800,  # DLC
}
# Quest-tracker test flags (community ids, BBSC-Yharnam-Together; Eileen the Crow questline). Writable so the API can
# run quest steps for testing; every write is reversible (on/off) and the API snapshots the original value first.
QUEST_FLAGS = {
    6744, 6750, 6751, 6754,   # Eileen's gestures: Shake off Cape, Wait, Shh!, Approval
    9074, 9075,               # Eileen's gifts: Bold Hunter's Mark, rune
    6643,                     # holds the Crow Hunter Badge
    70009250,                 # Hunter Chief Emblem bought
}
GUEST_LO, GUEST_HI, CHUNK = 0x800000000, 0x7400000000, 16 * 1024 * 1024

libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libc.task_for_pid.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
libc.task_suspend.argtypes = [ctypes.c_uint]
libc.task_resume.argtypes = [ctypes.c_uint]
libc.mach_vm_read_overwrite.argtypes = [ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p,
                                        ctypes.POINTER(ctypes.c_uint64)]
libc.mach_vm_write.argtypes = [ctypes.c_uint, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32]
libc.mach_vm_region.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                                ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
                                ctypes.POINTER(ctypes.c_uint)]
self_task = ctypes.c_uint.in_dll(libc, "mach_task_self_").value


def _pid_arg():
    """--pid P (multi-instance): pick that bb-probe instead of the first one. Removed from sys.argv."""
    a = sys.argv
    for i, x in enumerate(a[1:], 1):
        if x == "--pid" and i + 1 < len(a):
            v = a[i + 1]; del a[i:i + 2]; break
        if x.startswith("--pid="):
            v = x[6:]; del a[i]; break
    else:
        return None
    if not v.isdigit():
        sys.exit("--pid must be a number")
    return int(v)


PID_ARG = _pid_arg()


def invoking_uid():
    if os.geteuid() != 0:
        return os.getuid()
    try:
        return int(os.environ["SUDO_UID"])
    except (KeyError, ValueError):
        sys.exit("refusing: run through sudo (SUDO_UID missing)")


def check_target(pid):
    out = subprocess.run(["/bin/ps", "-p", str(pid), "-o", "uid=,comm="], capture_output=True, text=True).stdout.split(None, 1)
    if not out:
        sys.exit("bb-probe is not running")
    comm = out[1].strip() if len(out) > 1 else ""
    if os.path.basename(comm) != "bb-probe":
        sys.exit("refusing: target is not bb-probe")
    if int(out[0]) != invoking_uid():
        sys.exit("refusing: bb-probe is not owned by the caller")
    return pid


def pid():
    if PID_ARG is not None:
        p = PID_ARG
    else:
        out = subprocess.run(["/usr/bin/pgrep", "-x", "-U", str(invoking_uid()), "bb-probe"], capture_output=True, text=True).stdout.split()
        if not out:
            sys.exit("bb-probe is not running")
        p = int(out[0])
    return check_target(p)


def open_task():
    p = pid()
    t = ctypes.c_uint(0)
    if libc.task_for_pid(self_task, p, ctypes.byref(t)) != 0:
        sys.exit("task_for_pid failed")
    check_target(p)
    return t.value


def read(task, addr, n):
    buf = ctypes.create_string_buffer(n)
    got = ctypes.c_uint64(0)
    if libc.mach_vm_read_overwrite(task, addr, n, ctypes.addressof(buf), ctypes.byref(got)) != 0 or got.value != n:
        sys.exit(f"read failed at {addr:#x}")
    return buf.raw[:n]


def scan_read(task, addr, n):
    buf = ctypes.create_string_buffer(n)
    got = ctypes.c_uint64(0)
    if libc.mach_vm_read_overwrite(task, addr, n, ctypes.addressof(buf), ctypes.byref(got)) != 0:
        return None
    return buf.raw[:got.value]


def find_base(task):
    addr = ctypes.c_uint64(GUEST_LO)
    hits = []
    while addr.value < GUEST_HI:
        size, info, count, obj = ctypes.c_uint64(0), ctypes.create_string_buffer(64), ctypes.c_uint32(9), ctypes.c_uint(0)
        if libc.mach_vm_region(task, ctypes.byref(addr), ctypes.byref(size), 9, info, ctypes.byref(count),
                               ctypes.byref(obj)) != 0:
            break
        start, sz, prot = addr.value, size.value, struct.unpack_from("<i", info, 0)[0]
        if prot & 1:
            off = 0
            while off < sz:
                n = min(CHUNK, sz - off)
                data = scan_read(task, start + off, n)
                if data:
                    i = data.find(FINGERPRINT)
                    while i >= 0:
                        hits.append(start + off + i - FINGERPRINT_OFF)
                        i = data.find(FINGERPRINT, i + 1)
                off += n
        addr = ctypes.c_uint64(start + sz)
    if len(set(hits)) != 1:
        sys.exit(f"image base not unique/found ({len(set(hits))} candidates): refusing")
    return hits[0]


def u32(task, a): return struct.unpack("<I", read(task, a, 4))[0]
def i32(task, a): return struct.unpack("<i", read(task, a, 4))[0]
def ptr(task, a): return struct.unpack("<Q", read(task, a, 8))[0]


def locate_flag(task, base, flag):
    """(byte address, mask) of an event flag; exits if it is not in this save's store."""
    mgr = ptr(task, base + MANAGER_PTR)
    size = u32(task, mgr + 0x1C)
    if not 8 <= size <= 65536:
        sys.exit("bad flag block size")
    block, bit = divmod(flag, size)
    head = ptr(task, mgr + 0x38)
    node, found, seen = ptr(task, head + 8), head, set()
    while read(task, node + 0x19, 1)[0] == 0:
        if node in seen or len(seen) > 64:
            sys.exit("bad flag tree")
        seen.add(node)
        if u32(task, node + 0x20) < block:
            node = ptr(task, node + 0x10)
        else:
            found = node
            node = ptr(task, node)
    if found == head or u32(task, found + 0x20) != block:
        sys.exit(f"flag {flag} is not in this save's store")
    kind = i32(task, found + 0x28)
    if kind == 2:
        data = ptr(task, found + 0x30)
    elif kind == 1:
        stride, idx = u32(task, mgr + 0x20), u32(task, found + 0x30)
        if not (size + 7) // 8 <= stride <= 1048576:
            sys.exit("bad flag pool")
        data = ptr(task, mgr + 0x28) + stride * idx
    else:
        sys.exit("unknown flag storage")
    return data + (bit >> 3), 0x80 >> (bit & 7)


def write_bit(task, addr, mask, value):
    """Set/clear mask bits of one byte with the process suspended; returns (before, after)."""
    libc.task_suspend(task)
    try:
        before = read(task, addr, 1)[0]
        new = (before | mask) if value else (before & ~mask & 0xFF)
        buf = ctypes.create_string_buffer(bytes([new]), 1)
        if libc.mach_vm_write(task, addr, ctypes.addressof(buf), 1) != 0:
            sys.exit("write failed")
        after = read(task, addr, 1)[0]
    finally:
        libc.task_resume(task)
    return before, after


WORLD_PTR, ACTOR_OFF, MODULES_OFF, TRANSFORM_OFF, POS_OFF = 0x553E878, 0x60, 0x3B0, 0x68, 0x1E0


def pos_addr(task, base):
    world = ptr(task, base + WORLD_PTR)
    actor = ptr(task, world + ACTOR_OFF) if world else 0
    if not actor:
        sys.exit("not in world")
    mod = ptr(task, actor + MODULES_OFF)
    tr = ptr(task, mod + TRANSFORM_OFF) if mod else 0
    if not tr:
        sys.exit("no transform")
    return tr + POS_OFF


def scan_all(task, pat):
    hits, addr = [], ctypes.c_uint64(GUEST_LO)
    while addr.value < GUEST_HI:
        size, info, count, obj = ctypes.c_uint64(0), ctypes.create_string_buffer(64), ctypes.c_uint32(9), ctypes.c_uint(0)
        if libc.mach_vm_region(task, ctypes.byref(addr), ctypes.byref(size), 9, info, ctypes.byref(count),
                               ctypes.byref(obj)) != 0:
            break
        start, sz, prot = addr.value, size.value, struct.unpack_from("<i", info, 0)[0]
        if prot & 3 == 3:  # readable + writable only
            off = 0
            while off < sz:
                n = min(CHUNK, sz - off)
                data = scan_read(task, start + off, n)
                if data:
                    i = data.find(pat)
                    while i >= 0:
                        hits.append(start + off + i)
                        i = data.find(pat, i + 1)
                off += n
        addr = ctypes.c_uint64(start + sz)
    return hits


CHARLIST_PTR, TYPE_OFF, TEAM_OFF, COMP_OFF, HP_OFF = 0x553B098, 0x78, 0x88, 0x20, 0xF8
HOSTILE_TEAM, HOSTILE_TYPE = 23, 5  # GUESS from live reads: mobs are type 5 / team 23 (player team 19)
BOSS_MAX_HP, MAX_KILL_DIST = 3000, 25.0  # refuse anything with max HP >= 3000 (bosses; Cainhurst mobs have 1362 HP, so 1000 was too low; real bosses are type 7 anyway) or farther than 25 m


def valid(p):
    return 0x1000 < p < 0x7FFFFFFFFFFF


def find_target(task, base):
    """Nearest living hostile non-boss actor: (dist, actor, comp, hp, max_hp, type, team, n_candidates)."""
    world = ptr(task, base + WORLD_PTR)
    player = ptr(task, world + ACTOR_OFF) if world else 0
    me = struct.unpack("<3f", read(task, pos_addr(task, base), 12))
    # The list is rebuilt during loads / respawns: retry a torn or empty header briefly instead of aborting.
    for _ in range(10):
        lst = ptr(task, base + CHARLIST_PTR)
        hdr = scan_read(task, lst + 8, 16) if valid(lst) else None
        if hdr and len(hdr) == 16:
            first, last = struct.unpack("<QQ", hdr)
            n = (last - first) // 8
            if valid(first) and first <= last and n <= 512:
                break
        time.sleep(0.05)
    else:
        sys.exit("killnearest refused: character list not readable (loading?), retry")
    if n == 0:
        return None, 0
    best, cands = None, 0
    for a in struct.unpack(f"<{n}Q", read(task, first, 8 * n)):
        if not valid(a) or a == player:
            continue
        b = scan_read(task, a, 0x400)
        if not b or len(b) < 0x400:
            continue
        typ, team = struct.unpack_from("<i", b, TYPE_OFF)[0], struct.unpack_from("<i", b, TEAM_OFF)[0]
        mod = struct.unpack_from("<Q", b, MODULES_OFF)[0]
        if typ != HOSTILE_TYPE or team != HOSTILE_TEAM or not valid(mod):
            continue
        comp, tr = ptr(task, mod + 0x20), ptr(task, mod + TRANSFORM_OFF)
        if not (valid(comp) and valid(tr)):
            continue
        hp, mx = struct.unpack("<ii", read(task, comp + HP_OFF, 8))
        pos = struct.unpack("<3f", read(task, tr + POS_OFF, 12))
        if not (0 < hp <= mx < BOSS_MAX_HP) or not all(abs(v) < 1e5 for v in pos):
            continue
        cands += 1
        d = sum((pos[i] - me[i]) ** 2 for i in range(3)) ** 0.5
        if best is None or d < best[0]:
            best = (d, a, comp, hp, mx, typ, team)
    return best, cands


def do_killnearest(args):
    task = open_task()
    base = find_base(task)
    best, cands = find_target(task, base)
    if best is None:
        sys.exit("killnearest refused: no living hostile non-boss actor found")
    d, a, comp, hp, mx, typ, team = best
    desc = f"actor={a:#x} type={typ} team={team} dist={d:.2f} hp={hp}/{mx} candidates={cands}"
    if d > MAX_KILL_DIST:
        sys.exit(f"killnearest refused: nearest is {d:.1f} m away (max {MAX_KILL_DIST:.0f} m) {desc}")
    if args == ["status"]:
        print(f"killnearest dry-run {desc}")
        return
    buf = ctypes.create_string_buffer(struct.pack("<i", 0), 4)
    libc.task_suspend(task)
    try:
        cur = i32(task, comp + HP_OFF)
        if cur != hp or cur <= 0:
            sys.exit(f"killnearest refused: hp changed ({hp} -> {cur}), retry")
        if libc.mach_vm_write(task, comp + HP_OFF, ctypes.addressof(buf), 4) != 0:
            sys.exit("write failed")
        after = i32(task, comp + HP_OFF)
    finally:
        libc.task_resume(task)
    print(f"killnearest ok {desc} after={after}")


def do_posall(args):
    task = open_task()
    base = find_base(task)
    main_addr = pos_addr(task, base)
    old = read(task, main_addr, 12)
    x, y, z = (float(v) for v in args)
    if not (abs(x) < 5000 and abs(z) < 5000 and abs(y) < 1000):
        sys.exit("position out of bounds")
    hits = scan_all(task, old)
    if main_addr not in hits or len(hits) > 80:
        sys.exit(f"unexpected scan result ({len(hits)} hits)")
    new = struct.pack("<3f", x, y, z)
    buf = ctypes.create_string_buffer(new, 12)
    done = []
    libc.task_suspend(task)
    try:
        for a in hits:
            if read(task, a, 12) == old and libc.mach_vm_write(task, a, ctypes.addressof(buf), 12) == 0:
                done.append(a)
    finally:
        libc.task_resume(task)
    print(f"posall: {len(done)}/{len(hits)} copies written: " + " ".join(f"{a:#x}" for a in done))


def do_pos(args):
    task = open_task()
    addr = pos_addr(task, find_base(task))
    cur = struct.unpack("<3f", read(task, addr, 12))
    if args == ["status"]:
        print(f"pos @ {addr:#x}: {cur[0]:.2f} {cur[1]:.2f} {cur[2]:.2f}")
        return
    x, y, z = (float(v) for v in args)
    if not (abs(x) < 5000 and abs(z) < 5000 and abs(y) < 1000):
        sys.exit("position out of bounds")
    buf = ctypes.create_string_buffer(struct.pack("<3f", x, y, z), 12)
    libc.task_suspend(task)
    try:
        if libc.mach_vm_write(task, addr, ctypes.addressof(buf), 12) != 0:
            sys.exit("write failed")
        after = struct.unpack("<3f", read(task, addr, 12))
    finally:
        libc.task_resume(task)
    print(f"pos @ {addr:#x}: {cur[0]:.2f} {cur[1]:.2f} {cur[2]:.2f} -> {after[0]:.2f} {after[1]:.2f} {after[2]:.2f}")


def main():
    a = sys.argv[1:]
    if a[:1] == ["posall"] and len(a) == 4:
        return do_posall(a[1:])
    if a[:1] == ["killnearest"] and a[1:] in ([], ["status"]):
        return do_killnearest(a[1:])
    if a[:1] == ["pos"] and (a[1:] == ["status"] or len(a) == 4):
        return do_pos(a[1:])
    if a[:1] == ["noai"] and len(a) == 2 and a[1] in ("on", "off", "status"):
        kind, flag, action = "noai", None, a[1]
    elif a[:1] == ["flag"] and len(a) == 3 and a[1].isdigit() and a[2] in ("on", "off", "status"):
        kind, flag, action = "flag", int(a[1]), a[2]
        if flag not in BOSS_DEFEAT_FLAGS and flag not in QUEST_FLAGS:
            sys.exit(f"flag {flag} is not in the allowlist")
    else:
        sys.exit(__doc__)
    task = open_task()
    base = find_base(task)
    if kind == "noai":
        addr, mask, label = base + TOGGLES["noai"], 1, "noai"
    else:
        addr, mask = locate_flag(task, base, flag)
        label = f"flag {flag}"
    cur = read(task, addr, 1)[0]
    if action == "status":
        print(f"{label} @ {addr:#x} mask {mask:#04x}: {'ON' if cur & mask else 'off'}")
        return
    before, after = write_bit(task, addr, mask, action == "on")
    print(f"{label} @ {addr:#x} mask {mask:#04x}: {before:#04x} -> {after:#04x} ({'ON' if after & mask else 'off'})")


if __name__ == "__main__":
    main()
