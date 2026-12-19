import os,subprocess,struct,sys,time
# Which bb-probe to read (multi-instance, tools/instance.sh): BB_PID if set. Unset: the only bb-probe
# (old behaviour, no --pid passed); with several running, the real-save one (no BB_DATA_DIR in its env).
_PC={"t":0.0,"v":None}
def probe_pids():
    return [int(p) for p in subprocess.run(["/usr/bin/pgrep","-x","bb-probe"],capture_output=True,text=True).stdout.split()]
def is_instance(pid):
    """True if that bb-probe was started with BB_DATA_DIR (a throwaway instance, not the real save)."""
    e=subprocess.run(["/bin/ps","eww","-o","command=","-p",str(pid)],capture_output=True,text=True).stdout
    return " BB_DATA_DIR=" in e
def target_pid():
    """(pid or None, explicit): explicit=True when --pid must be passed to the root helpers."""
    if os.environ.get("BB_PID"):
        return int(os.environ["BB_PID"]),True
    ps=probe_pids()
    if len(ps)<=1:
        return (ps[0] if ps else None),False
    real=[p for p in ps if not is_instance(p)]
    return (real[0] if real else None),True
def pid_args():
    """Extra args for sudo bb_read/bb_scan/bb_write: [] or ["--pid", P]. Cached 2 s."""
    if time.time()-_PC["t"]>2:
        p,ex=target_pid(); _PC.update(t=time.time(),v=["--pid",str(p if p else 0)] if ex else [])
    return _PC["v"]
def rd(addr,n):
    out=subprocess.run(["sudo","-n","/usr/local/sbin/bb_read","--addr",hex(addr),"--before","0","--after",hex(n),*pid_args()],capture_output=True,text=True).stdout.splitlines()
    if not out or not out[0].startswith("pid"): return None
    b=bytearray(n)
    for l in out[1:]:
        a=l.split(); o=int(a[0],16)
        if 0<=o<n-3: b[o:o+4]=struct.pack("<I",int(a[1])&0xffffffff)
    return bytes(b)
def q(addr):
    b=rd(addr,8); return struct.unpack("<Q",b)[0] if b else None
if __name__=="__main__":
    for h in [0x7008067338,0x70080678b0,0x70080679f8,0x700807bbf8,0x70148e5630,0x70148e8078]:
        a=h-0x3c0
        p=q(a+0x3b0)
        comp=q(p+0x20) if p and p>0x1000 else None
        hp=None
        if comp and comp>0x1000:
            b=rd(comp+0xf8,8); hp=struct.unpack("<ii",b) if b else None
        print(hex(h),"actor",hex(a),"ptr3b0",hex(p) if p else p,"comp",hex(comp) if comp else comp,"hp/max",hp)
