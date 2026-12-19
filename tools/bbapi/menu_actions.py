"""Change equipment by DRIVING THE IN-GAME MENUS with pad input (BB_PAD_FILE). Never writes game memory.

Every action: world check -> Options -> grid navigation (cursor checked on screen each step) -> list search
(highlighted item OCR) -> cross/square -> independent memory readback -> circle back to the world.
ok=True only when the memory readback matches the request. Any unexpected screen: back out, ok=False + what was seen.
Layout + offsets: docs/api/menus.md. IO is injectable (tests: tools/bbapi/test_menu_actions.py).
"""
import json
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import menu_screen as ms  # noqa: E402
from menu import MENU_LOCK, Pad  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
_NAMES = json.load(open(os.path.join(ROOT, "data", "item_names.json")))

WEAPON_SLOTS = ("R1", "R2", "L1", "L2")
ARMOR_SLOTS = ("head", "body", "hands", "legs")
QUICK_SLOTS = ("Q1", "Q2", "Q3", "Q4", "Q5")
SLOTS = WEAPON_SLOTS + ARMOR_SLOTS + QUICK_SLOTS
GRID_POS = {s: (r, c) for r, row in enumerate(ms.GRID) for c, s in enumerate(row)}
SUBTITLE = {"R1": "Right Hand Weapon 1", "R2": "Right Hand Weapon 2", "L1": "Left Hand Weapon 1",
            "L2": "Left Hand Weapon 2", **{f"Q{k}": f"Quick Item {k}" for k in range(1, 7)}}
# Quick item slots: chardata D + 0x3EC + 8*k = inventory index (low 12 bits of the record 4th word = 64 + record position), -1 = empty.
# OURS-VERIFIED 2026-12-05 (Q1 +0x3EC = 79 Molotov, Q2 +0x3F4 = 82 Bold Hunter's Mark; removed -> -1).
QUICK_OFF, QUICK_STRIDE = 0x3EC, 8
INV_REC0 = 0x6C0
TRIANGLE_ITEMS = {"Blood Vial"}


def resolve(item, names):
    """Best owned name for a user phrase: exact/substring match first (unique), else fuzzy ratio >= 0.75."""
    q = ms.norm(item)
    names = list(dict.fromkeys(names))
    exact = [n for n in names if ms.norm(n) == q]
    if exact:
        return exact[0]
    sub = [n for n in names if q and q in ms.norm(n)]
    if len(sub) == 1:
        return sub[0]
    best = max(names, key=lambda n: ms.similar(n, item), default=None)
    return best if best and ms.similar(best, item) >= 0.75 else None


def best_name(text, names):
    """Owned item an OCR'd row shows: the closest name, if >= 0.8 similar. Compared with every owned name, because look-alikes
    pass the ratio too ("Bold Hunter's Mark" is 0.85 similar to "Hunter's Mark")."""
    best = max(names, key=lambda n: ms.similar(text, n), default=None)
    return best if best and ms.similar(text, best) >= 0.8 else None


def name_of(tid):
    return (_NAMES.get(str(tid)) or {}).get("name")


class GameIO:
    """Real game: pad file + memory reads + screenshots."""

    def __init__(self, base=ms.IMAGE, pad=None):
        import reader
        self.reader, self.base = reader, base
        self.pad = pad or Pad(os.environ.get("BB_PAD_FILE") or os.path.join(ROOT, "bloodborne_mac_port", "out", "macdata", "pad.txt"))

    def tap(self, button):
        self.pad.tap(button)

    def is_open(self):
        return ms.menu_open(self.base)

    def screen(self):
        return ms.read_menu_state(self.base)

    def _records(self):
        d = self.reader._chardata(self.base)
        if not d:
            return None, []
        import bbmem
        b = bbmem.rd(d + INV_REC0, 0x1000) or b""
        recs = []
        for i in range(0, len(b), 16):
            h, tid, cnt, extra = struct.unpack_from("<IIII", b, i)
            if tid == 0xFFFFFFFF:
                break
            recs.append({"id": tid, "count": cnt, "index": extra & 0xFFF})
        return d, recs

    def loadout(self):
        """{'R1': name|None, ..., 'head': ..., 'Q1': ...} from memory; None if unreadable."""
        eq = self.reader.read_equipped(self.base)
        if eq is None:
            return None
        out = {s: (name_of(eq.get(s)) if eq.get(s) else None) for s in WEAPON_SLOTS + ARMOR_SLOTS}
        d, recs = self._records()
        import bbmem
        q = bbmem.rd(d + QUICK_OFF, QUICK_STRIDE * len(QUICK_SLOTS)) if d else None
        by_idx = {r["index"]: r for r in recs}
        for k, s in enumerate(QUICK_SLOTS):
            v = struct.unpack_from("<i", q, k * QUICK_STRIDE)[0] if q else -1
            out[s] = name_of(by_idx[v]["id"]) if v in by_idx else None
        return out

    def owned(self):
        """[(name, tagged id, count)] of held items."""
        _, recs = self._records()
        return [(name_of(r["id"]), r["id"], r["count"]) for r in recs if name_of(r["id"]) not in (None, "*", "Bare Fists")]


class Abort(Exception):
    def __init__(self, msg, seen=None):
        super().__init__(msg)
        self.seen = seen


class Menus:
    def __init__(self, io, sleep=time.sleep, clock=time.monotonic, settle=1.0):
        self.io, self.sleep, self.clock, self.settle = io, sleep, clock, settle
        self.trace = []

    # --- primitives -------------------------------------------------------------------------------------------
    def press(self, button, need_open=True):
        """One button. Menu buttons are only pressed while memory says a menu is open (never leak into the world)."""
        if need_open and not self.io.is_open():
            raise Abort(f"menu closed unexpectedly before '{button}'", self.io.screen())
        self.io.tap(button)
        self.trace.append(button)
        self.sleep(self.settle)

    def wait_open(self, want, timeout=4.0):
        t = self.clock()
        while self.clock() - t < timeout:
            if self.io.is_open() == want:
                return True
            self.sleep(0.25)
        return False

    def back_out(self, max_presses=6):
        for _ in range(max_presses):
            if not self.io.is_open():
                return True
            self.io.tap("circle"); self.trace.append("circle"); self.sleep(self.settle)
        return self.wait_open(False, 2.0)

    def read_until(self, ok, timeout=3.0):
        """Screen reads only (no button) until ok(state) or timeout; returns the last state. The menu may still be
        fading in after the memory flag flips, so one settle is not always enough."""
        t = self.clock()
        while True:
            st = self.io.screen()
            if ok(st) or self.clock() - t > timeout:
                return st
            self.sleep(0.25)

    def open_grid(self):
        if self.io.is_open():
            raise Abort("a menu was already open; backed out of it, retry", self.io.screen())
        self.io.tap("options"); self.trace.append("options")
        if not self.wait_open(True):
            raise Abort("Options menu did not open (busy, loading, or in a dialog?)", self.io.screen())
        self.sleep(self.settle)
        # the game remembers the last cursor cell (seen at Q3 on 2026-12-10): accept any cell, goto_cell moves relative
        st = self.read_until(lambda s: s.get("screen") == "grid" and s.get("cursor"))
        if st.get("screen") != "grid" or not st.get("cursor"):
            raise Abort("Options grid not shown", st)
        return st

    def _grid_cursor(self, st):
        """(row, col) of the grid cursor. Never guessed: an unread cursor aborts."""
        cur = st.get("cursor") if st.get("screen") == "grid" else None
        if not cur:
            raise Abort("grid cursor not readable", st)
        return cur[0], cur[1]

    def goto_cell(self, slot):
        """Move the cursor to slot, reading it before and after each move pass. A swallowed press shows up as a
        cursor off target: correct it, at most 2 correction passes."""
        r, c = GRID_POS[slot]
        st = self.io.screen()
        for attempt in range(4):  # check; move; check; move; check; move; check
            r0, c0 = self._grid_cursor(st)
            if (r0, c0) == (r, c):
                return st
            if attempt == 3:
                break
            for _ in range(abs(r - r0)):  # rows first: rows have different lengths
                self.press("down" if r > r0 else "up")
            c1 = self._grid_cursor(self.io.screen())[1]
            for _ in range(abs(c - c1)):
                self.press("right" if c > c1 else "left")
            st = self.io.screen()
        raise Abort(f"cursor not on {slot}", st)

    def _list_row(self, st):
        """Cursor and item of a list, read again if unread. Unread is an error, never 'bottom of the list'."""
        if st.get("cursor") is None or st.get("item") is None:
            st = self.read_until(lambda s: s.get("screen") == "list" and s.get("cursor") is not None
                                 and s.get("item") is not None, 1.0)
        if st.get("cursor") is None:
            raise Abort("list cursor not readable", st)
        if st.get("item") is None:
            raise Abort("list item not readable", st)
        return st

    def find_in_list(self, item, slot, max_presses=60):
        st = self.read_until(lambda s: s.get("screen") == "list")
        if st.get("screen") != "list":
            raise Abort("item list did not open", st)
        want = SUBTITLE.get(slot)
        if want and ms.similar(st.get("subtitle") or "", want) < 0.8:
            raise Abort(f"wrong list (expected '{want}')", st)
        last, owned = None, [n for n, _, _ in self.io.owned()]
        for _ in range(max_presses):
            if st.get("item") and best_name(st["item"], owned) == item:
                return st
            st = self._list_row(st)
            key = (st["cursor"], st["item"])
            if key == last:  # bottom of the list: cursor no longer moves
                raise Abort(f"'{item}' is not in the {slot} list", st)
            last = key
            self.press("down")
            st = self.io.screen()
        raise Abort(f"'{item}' not found after {max_presses} rows", st)

    # --- actions ----------------------------------------------------------------------------------------------
    def equip(self, slot, item=None):
        """item=None -> unequip the slot (square). Returns the result dict."""
        if slot not in SLOTS:
            return {"ok": False, "error": f"bad slot '{slot}'", "valid_slots": list(SLOTS)}
        before = self.io.loadout()
        if before is None:
            return {"ok": False, "error": "game data unreadable (not in the world?)"}
        target = None
        if item is not None:
            target = resolve(item, [n for n, _, _ in self.io.owned()])
            if not target:
                return {"ok": False, "error": f"'{item}' is not in the inventory", "before": before}
            if before.get(slot) == target:
                return {"ok": True, "note": "already equipped", "slot": slot, "item": target, "before": before, "after": before}
        elif before.get(slot) is None:
            return {"ok": True, "note": "slot already empty", "slot": slot, "before": before, "after": before}
        seen = None
        try:
            self.open_grid()
            self.goto_cell(slot)
            if target is None:
                self.press("square")
            else:
                self.press("cross")
                self.find_in_list(target, slot)
                self.press("cross")
            after = self.readback(slot, target)
            seen = self.io.screen()
        except Abort as e:
            out = {"ok": False, "error": str(e), "seen": e.seen, "trace": self.trace}
            out["backed_out"] = self.back_out()
            out["after"] = self.io.loadout()
            out["before"] = before
            return out
        backed = self.back_out()
        ok = after.get(slot) == target and backed
        res = {"ok": ok, "slot": slot, "item": target, "before": before, "after": after, "trace": self.trace}
        if not ok:
            res["error"] = "readback mismatch" if after.get(slot) != target else "could not close the menu"
            res["seen"] = seen
        return res

    def readback(self, slot, target, timeout=3.0):
        t = self.clock()
        while True:
            after = self.io.loadout() or {}
            if after.get(slot) == target or self.clock() - t > timeout:
                return after
            self.sleep(0.3)

    def count_of(self, name):
        return sum(c for n, _, c in self.io.owned() if n == name)

    def use_item(self, item, dry_run=True):
        """Inventory -> Consumables -> item -> cross -> 'Use' box. dry_run (default): stop at the box, circle, verify
        nothing changed. Real use (dry_run=False) is IRREVERSIBLE: only when the user explicitly asked."""
        target = resolve(item, [n for n, _, _ in self.io.owned()])
        if not target:
            return {"ok": False, "error": f"'{item}' is not in the inventory"}
        before = self.count_of(target)
        if target in TRIANGLE_ITEMS:  # Blood Vial: no menu entry, used with triangle in the world (no confirm box)
            if dry_run:
                return {"ok": True, "dry_run": True, "item": target, "count": before,
                        "note": "Blood Vial is used with triangle in the world (no confirm box); nothing pressed"}
            if self.io.is_open():
                return {"ok": False, "error": "a menu is open; close it first"}
            self.io.tap("triangle"); self.trace.append("triangle")
            after = self._wait_count(target, before - 1)
            return {"ok": after == before - 1, "item": target, "before": before, "after": after, "trace": self.trace}
        seen = None
        try:
            self.open_grid()
            self.press("cross")  # Inventory
            st = self.io.screen()
            for _ in range(10):
                if st.get("screen") == "list" and ms.similar(st.get("subtitle") or "", "Consumables") >= 0.8:
                    break
                self.press("right")
                st = self.io.screen()
            else:
                raise Abort("Consumables tab not found", st)
            self.find_in_list(target, None)
            self.press("cross")
            seen = self.io.screen()
            if seen.get("screen") != "command" or seen.get("cursor") != 0:
                raise Abort("'Use' box not shown with 'Use' highlighted", seen)
            if dry_run:
                self.press("circle")
                back = self.io.screen()
                if back.get("screen") != "list":
                    raise Abort("did not return to the list after cancel", back)
            else:
                self.press("cross")
        except Abort as e:
            return {"ok": False, "error": str(e), "seen": e.seen, "trace": self.trace,
                    "backed_out": self.back_out(), "before": before, "after": self.count_of(target)}
        backed = self.back_out()
        want = before if dry_run else before - 1
        after = self._wait_count(target, want)
        res = {"ok": after == want and backed, "dry_run": dry_run, "item": target, "before": before, "after": after,
               "confirm_box": seen.get("rows"), "trace": self.trace}
        if not res["ok"]:
            res["error"] = "count mismatch" if after != want else "could not close the menu"
        return res

    def _wait_count(self, name, want, timeout=4.0):
        t = self.clock()
        while True:
            c = self.count_of(name)
            if c == want or self.clock() - t > timeout:
                return c
            self.sleep(0.3)


def guarded(fn, io=None):
    """One menu action at a time; on a crash, back out to the world (memory-checked circles) and report it."""
    if not MENU_LOCK.acquire(blocking=False):
        return {"ok": False, "error": "busy: another menu action is running"}
    io = io or GameIO()
    m = Menus(io)
    try:
        return fn(m)
    except Exception as e:
        out = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": m.trace}
        try:
            out["backed_out"] = m.back_out()
        except Exception:
            out["backed_out"] = False
        return out
    finally:
        MENU_LOCK.release()


def equip(slot, item=None, io=None):
    return guarded(lambda m: m.equip(slot, item), io)


def use_item(item, dry_run=True, io=None):
    return guarded(lambda m: m.use_item(item, dry_run), io)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="equip SLOT [ITEM] | use ITEM [--real]")
    ap.add_argument("action", choices=["equip", "use"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--real", action="store_true", help="use: really consume (default dry run)")
    a = ap.parse_args()
    if a.action == "equip":
        r = equip(a.args[0], a.args[1] if len(a.args) > 1 else None)
    else:
        r = use_item(a.args[0], dry_run=not a.real)
    print(json.dumps(r, indent=1))
