#!/usr/bin/python3 -I
"""Read-only memory scanner for the running bb-probe process. Meant to be installed root-owned
(/usr/local/sbin/bb_scan) and run through a narrow sudoers rule. It never writes files, never
signals or modifies processes, reads no files, refuses any process that is not the caller's own bb-probe (exact name + owner),
and prints to stdout only (at most MAX_HITS lines).

  bb_scan regions                      list readable regions (start size protection)
  bb_scan find64 0x7008067450 [...]    addresses (8-aligned) holding any of these 64-bit values
  bb_scan findbytes 554889e54157       addresses holding this byte string (hex, 2-32 bytes)
Options: --lo/--hi limit the address range (default: whole guest range).
--pid P (any position): target that bb-probe pid (multi-instance); default = first bb-probe.
"""
import argparse
import ctypes
import os
import struct
import subprocess
import sys

MAX_HITS = 500
CHUNK = 16 * 1024 * 1024
GUEST_LO = 0x800000000
GUEST_HI = 0x7400000000  # guest memory reserved range ends well before this

libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libc.task_for_pid.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
libc.task_for_pid.restype = ctypes.c_int
libc.mach_vm_read_overwrite.argtypes = [ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint64,
                                        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
libc.mach_vm_read_overwrite.restype = ctypes.c_int
libc.mach_vm_region.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                                ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
                                ctypes.POINTER(ctypes.c_uint)]
libc.mach_vm_region.restype = ctypes.c_int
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


def bb_probe_pid():
    if PID_ARG is not None:
        pid = PID_ARG
    else:
        out = subprocess.run(["/usr/bin/pgrep", "-x", "-U", str(invoking_uid()), "bb-probe"], capture_output=True, text=True).stdout.split()
        if not out:
            sys.exit("bb-probe is not running")
        pid = int(out[0])
    return check_target(pid)


def regions(task, lo, hi):
    """Yield (start, size, prot) for mapped regions inside [lo, hi)."""
    addr = ctypes.c_uint64(lo)
    while addr.value < hi:
        size = ctypes.c_uint64(0)
        info = ctypes.create_string_buffer(64)
        count = ctypes.c_uint32(9)  # VM_REGION_BASIC_INFO_COUNT_64
        obj = ctypes.c_uint(0)
        if libc.mach_vm_region(task, ctypes.byref(addr), ctypes.byref(size), 9, info,
                               ctypes.byref(count), ctypes.byref(obj)) != 0:
            return
        prot = struct.unpack_from("<i", info, 0)[0]
        if addr.value >= hi:
            return
        yield addr.value, size.value, prot
        addr = ctypes.c_uint64(addr.value + size.value)


def read(task, addr, size):
    buf = ctypes.create_string_buffer(size)
    got = ctypes.c_uint64(0)
    if libc.mach_vm_read_overwrite(task, addr, size, ctypes.addressof(buf), ctypes.byref(got)) != 0:
        return None
    return buf.raw[:got.value]


def scan(task, lo, hi, patterns, align):
    hits = 0
    for start, size, prot in regions(task, lo, hi):
        if not prot & 1:  # not readable
            continue
        off = 0
        while off < size:
            n = min(CHUNK, size - off)
            data = read(task, start + off, n)
            off += n
            if not data:
                continue
            for pat in patterns:
                i = data.find(pat)
                while i >= 0:
                    if (start + off - n + i) % align == 0:
                        print(f"{start + off - n + i:#x}")
                        hits += 1
                        if hits >= MAX_HITS:
                            print("... (hit limit)")
                            return
                    i = data.find(pat, i + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["regions", "find64", "findbytes"])
    ap.add_argument("values", nargs="*")
    ap.add_argument("--lo", type=lambda s: int(s, 0), default=GUEST_LO)
    ap.add_argument("--hi", type=lambda s: int(s, 0), default=GUEST_HI)
    a = ap.parse_args()
    if not 0x1000 <= a.lo < a.hi <= 0x800000000000:
        sys.exit("address range out of bounds")

    pid = bb_probe_pid()
    task = ctypes.c_uint(0)
    if libc.task_for_pid(self_task, pid, ctypes.byref(task)) != 0:
        sys.exit("task_for_pid failed")
    check_target(pid)
    task = task.value

    if a.cmd == "regions":
        n = 0
        for start, size, prot in regions(task, a.lo, a.hi):
            if prot & 1:
                print(f"{start:#x} {size:#x} {prot}")
                n += 1
                if n >= MAX_HITS:
                    print("... (limit)")
                    break
    elif a.cmd == "find64":
        if not 1 <= len(a.values) <= 8:
            sys.exit("give 1-8 values")
        pats = [struct.pack("<Q", int(v, 0)) for v in a.values]
        scan(task, a.lo, a.hi, pats, 8)
    else:
        if len(a.values) != 1:
            sys.exit("give one hex string")
        pat = bytes.fromhex(a.values[0])
        if not 2 <= len(pat) <= 32:
            sys.exit("pattern must be 2-32 bytes")
        scan(task, a.lo, a.hi, [pat], 1)


if __name__ == "__main__":
    main()
