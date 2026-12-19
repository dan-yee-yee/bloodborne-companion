"""Read-only event flag lookup (layout from bb-tools EventFlagStore, game 1.09). Uses bbmem (bb_read)."""
import os, struct, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bbmem

MANAGER_PTR = 0x553B100


def _b(addr, n=1):
    """n bytes at any address (bb_read works on aligned 4-byte words, so read aligned and slice)."""
    a = addr & ~3
    d = bbmem.rd(a, ((addr - a + n + 3) // 4 + 1) * 4)
    return d[addr - a: addr - a + n] if d else None


def _u32(addr): return struct.unpack("<I", bbmem.rd(addr, 8)[:4])[0]
def _i32(addr): return struct.unpack("<i", bbmem.rd(addr, 8)[:4])[0]


def _header(base):
    """Flag store manager fields, read ONCE per call (not per flag): block size, pool stride, pool, tree head."""
    mgr = bbmem.q(base + MANAGER_PTR)
    if not mgr:
        raise LookupError("no flag manager")
    size = _u32(mgr + 0x1C)
    if not 8 <= size <= 65536:
        raise LookupError("bad block size")
    return {"size": size, "stride": _u32(mgr + 0x20), "pool": bbmem.q(mgr + 0x28), "head": bbmem.q(mgr + 0x38)}


def _node(addr, pages):
    """One tree node (0x38 bytes) out of a 64 KB page. The ~1250 nodes lie together, so a whole walk costs 1-2 bb_reads
    instead of ~3 per node (measured 2026-12-11: 90 s -> seconds for 60 blocks). pages: {page address: bytes}, one request only."""
    lo = addr & ~(PAGE - 1)
    if lo not in pages:
        pages[lo] = bbmem.rd(lo, PAGE + 0x40) or b""
    b = pages[lo][addr - lo:addr - lo + 0x38]
    if len(b) < 0x38 or not any(b):  # page partly unmapped: read just the node
        b = bbmem.rd(addr, 0x3C)
        if not b:
            raise LookupError("tree node unreadable")
    return b


def _block(base, h, block, pages=None):
    """Data address of one store block (flag // size). Walks the flag tree once per block; cached (_BLK)."""
    hit = _BLK.get((base, block))
    if hit and time.time() - hit[1] <= LOC_TTL:  # same block already walked: no tree walk needed
        return hit[0]
    pages = {} if pages is None else pages
    node, found, best, seen = bbmem.q(h["head"] + 8), None, None, set()
    while True:
        n = _node(node, pages)
        if n[0x19]:
            break
        if node in seen or len(seen) > 64:
            raise LookupError("bad tree")
        seen.add(node)
        if struct.unpack_from("<I", n, 0x20)[0] < block:
            node = struct.unpack_from("<Q", n, 0x10)[0]
        else:
            found, best, node = node, n, struct.unpack_from("<Q", n, 0)[0]
    if found is None or struct.unpack_from("<I", best, 0x20)[0] != block:
        raise LookupError(f"flag {block * h['size']} not in store")
    kind = struct.unpack_from("<i", best, 0x28)[0]
    if kind == 2:
        data = struct.unpack_from("<Q", best, 0x30)[0]
    elif kind == 1:
        data = h["pool"] + h["stride"] * struct.unpack_from("<I", best, 0x30)[0]
    else:
        raise LookupError("unknown storage")
    _BLK[(base, block)] = (data, time.time())
    return data


def locate(base, flag):
    """Return (byte_address, mask). Raises LookupError when the flag is not in this save's store."""
    h = _header(base)
    block, bit = divmod(flag, h["size"])
    return _block(base, h, block) + (bit >> 3), 0x80 >> (bit & 7)


def read_many(base, flag_ids):
    """{flag id: bool | None} in few bb_reads: one header read, one tree walk per block (cached), and the bytes of
    neighbouring flags read in shared windows (like reader._read_many). A flag not in the store (or unreadable) -> None."""
    ids = set(flag_ids)
    out = {f: None for f in ids}
    try:
        h = _header(base)
    except (LookupError, TypeError):
        return out
    by_block, data, pages = {}, {}, {}  # each block is located once per call, also when it is missing (None)
    for f in ids:
        by_block.setdefault(f // h["size"], []).append(f)
    for block in by_block:
        try:
            data[block] = _block(base, h, block, pages)
        except LookupError:
            data[block] = None
    want = []  # (flag, byte address, mask), sorted by address
    for block, fs in by_block.items():
        if data[block] is not None:
            for f in fs:
                bit = f % h["size"]
                want.append((f, data[block] + (bit >> 3), 0x80 >> (bit & 7)))
    want.sort(key=lambda w: w[1])
    group = []

    def flush():
        lo = group[0][1] & ~3
        n = ((max(w[1] for w in group) + 1 - lo + 3) // 4 + 1) * 4  # same length rule as _b: the last partial word is kept
        blob = bbmem.rd(lo, n)
        for f, a, m in group:
            out[f] = None if blob is None else bool(blob[a - lo] & m)
        group.clear()

    for w in want:
        if group and w[1] + 1 - (group[0][1] & ~3) > WINDOW:
            flush()
        group.append(w)
    if group:
        flush()
    return out


WINDOW = 0x40000  # bytes per bb_read window (same as reader.WINDOW)


_BLK = {}       # (base, block) -> (block data address, time): flags in one block (flag // size) share one tree walk
_LOC = {}       # (base, flag) -> (byte address, mask, time located)
PAGE = 0x10000
LOC_TTL = 300   # s. A cached read is ONE bb_read (~65 ms); locating a block needs 1-2 more.
                # Addresses are stable while the game runs (2026-12-11: all 1250 blocks unchanged after ~25 map loads).


def clear_cache():
    _LOC.clear()
    _BLK.clear()


def read(base, flag):
    hit = _LOC.get((base, flag))
    if not hit or time.time() - hit[2] > LOC_TTL:
        addr, mask = locate(base, flag)
        hit = _LOC[(base, flag)] = (addr, mask, time.time())
    b = _b(hit[0])
    if b is None:
        _LOC.pop((base, flag), None)
        raise LookupError("memory unreadable")
    return bool(b[0] & hit[1])


if __name__ == "__main__":
    import reader
    base = reader.find_base()
    for f in map(int, sys.argv[1:]):
        try:
            a, m = locate(base, f)
            print(f, "ON" if read(base, f) else "off", f"byte {a:#x} mask {m:#04x}")
        except LookupError as e:
            print(f, "unavailable:", e)
