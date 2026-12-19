#!/usr/bin/python3 -I
"""Read-only memory dump of the running bb-probe process. Meant to be installed root-owned and
run through a narrow sudoers rule. It never writes files, never signals or modifies processes,
and refuses any process that is not the caller's own bb-probe (exact name + owner). Output goes to stdout only.

  bb_read --addr 0x70080674E4 --before 0x400 --after 0x400
Prints: offset (relative to --addr), signed 32-bit value, hex. Zero values are skipped.
--pid P (any position): target that bb-probe pid (multi-instance); default = first bb-probe.
"""
import argparse
import ctypes
import os
import struct
import subprocess
import sys

MAX_BYTES = 0x100000  # 1 MiB per call

libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libc.task_for_pid.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
libc.task_for_pid.restype = ctypes.c_int
libc.mach_vm_read_overwrite.argtypes = [ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint64,
                                        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
libc.mach_vm_read_overwrite.restype = ctypes.c_int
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--addr", type=lambda s: int(s, 0), default=0x70080674E4)
    ap.add_argument("--before", type=lambda s: int(s, 0), default=0x400)
    ap.add_argument("--after", type=lambda s: int(s, 0), default=0x400)
    a = ap.parse_args()
    if a.before < 0 or a.after < 0 or a.before + a.after > MAX_BYTES:
        sys.exit(f"range too large (max {MAX_BYTES:#x} bytes)")
    if not 0x1000 <= a.addr < 0x800000000000:
        sys.exit("address out of range")

    pid = bb_probe_pid()
    task = ctypes.c_uint(0)
    if libc.task_for_pid(self_task, pid, ctypes.byref(task)) != 0:
        sys.exit("task_for_pid failed")
    check_target(pid)
    start = (a.addr - a.before) & ~3
    size = (a.addr + a.after - start + 3) & ~3
    buf = ctypes.create_string_buffer(size)
    got = ctypes.c_uint64(0)
    if libc.mach_vm_read_overwrite(task.value, start, size, ctypes.addressof(buf), ctypes.byref(got)) != 0:
        sys.exit(f"read failed at {start:#x} size {size:#x}")
    data = buf.raw[:got.value]
    print(f"pid {pid}, {len(data):#x} bytes from {start:#x}; offsets relative to {a.addr:#x}")
    for i in range(0, len(data) - 3, 4):
        (v,) = struct.unpack_from("<i", data, i)
        if v:
            print(f"{start + i - a.addr:+#06x}  {v:>12}  {v & 0xffffffff:#010x}")


if __name__ == "__main__":
    main()
