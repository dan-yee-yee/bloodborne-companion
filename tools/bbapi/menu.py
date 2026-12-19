"""Offline-testable menu driver: taps pad buttons and waits for an expected menu state.

Nothing here talks to the game directly. The caller injects the pad (file writer)
and read_state (returns {"menu", "cursor", "item_id"}). Button presses use the same
timing as tools/pad.sh: write name, hold, truncate, gap.
"""
import os
import threading
import time

BUTTONS = frozenset({
    "cross", "circle", "square", "triangle", "l1", "r1", "l2", "r2", "l3", "r3",
    "options", "touchpad", "up", "down", "left", "right",
})

MENU_LOCK = threading.Lock()


def validate_button(button):
    if button not in BUTTONS:
        raise ValueError(f"invalid button {button!r}; valid: {sorted(BUTTONS)}")
    return button


class MenuError(Exception):
    def __init__(self, message, *, seen=None, step=None):
        super().__init__(message)
        self.seen = seen
        self.step = step


class Pad:
    """Writes button tokens to the pad file (same protocol as tools/pad.sh)."""

    def __init__(self, path=None, sleep=time.sleep):
        # default = the main game's pad file (same fallback as menu_actions.GameIO): the API server may run without BB_PAD_FILE
        self.path = path or os.environ.get("BB_PAD_FILE") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", "bloodborne_mac_port", "out", "macdata", "pad.txt")
        if not self.path:
            raise ValueError("no pad path: pass path or set BB_PAD_FILE")
        self.sleep = sleep

    def _write(self, text):
        with open(self.path, "w") as f:
            f.write(text)

    def tap(self, button, hold=0.15, gap=0.35):
        validate_button(button)
        self._write(f"{button}\n")
        self.sleep(hold)
        self._write("")
        self.sleep(gap)


class MenuDriver:
    def __init__(self, pad, read_state, sleep=time.sleep, clock=time.monotonic):
        self.pad = pad
        self.read_state = read_state
        self.sleep = sleep
        self.clock = clock
        self.trace = []        # [{"button", "state"}] for every tap, newest last
        self.last_state = None

    def _read(self):
        self.last_state = self.read_state()
        return self.last_state

    def step(self, button, expect=None, timeout=3.0, poll=0.25):
        """Tap button, then poll until expect(state) is true (or any state if expect is None)."""
        validate_button(button)
        self.pad.tap(button)
        start = self.clock()
        while True:
            state = self._read()
            if expect is None or expect(state):
                self.trace.append({"button": button, "state": state})
                return state
            if self.clock() - start >= timeout:
                self.trace.append({"button": button, "state": state})
                raise MenuError(f"step {button!r}: expected state not reached",
                                seen=state, step=button)
            self.sleep(poll)

    def run(self, steps):
        """steps: list of (button, expect). Returns the trace of these steps."""
        start = len(self.trace)
        for button, expect in steps:
            self.step(button, expect)
        return self.trace[start:]

    def back_out(self, max_presses=8):
        """Tap circle until the menu is 'world'. Returns True if reached."""
        for presses in range(max_presses + 1):
            if self._read().get("menu") == "world":
                return True
            if presses == max_presses:
                break
            self.pad.tap("circle")
            self.trace.append({"button": "circle", "state": self.last_state})
        return False

    def move_cursor_to(self, target_index, axis_buttons=("up", "down"), max_presses=20,
                       timeout=3.0, poll=0.25):
        """Press up/down until cursor == target_index. axis_buttons = (decrease, increase)."""
        state = self._read()
        if state.get("cursor") is None:
            raise MenuError("cursor unknown; cannot move", seen=state, step=None)
        for _ in range(max_presses):
            cur = state.get("cursor")
            if cur == target_index:
                return state
            button = axis_buttons[0] if target_index < cur else axis_buttons[1]
            state = self.step(button, expect=lambda s, c=cur: s.get("cursor") != c,
                              timeout=timeout, poll=poll)
        if state.get("cursor") == target_index:
            return state
        raise MenuError(f"cursor did not reach {target_index} in {max_presses} presses",
                        seen=state, step="move_cursor_to")

    def guarded(self, fn):
        """Run fn() under MENU_LOCK. On failure, back out to world and report context."""
        if not MENU_LOCK.acquire(blocking=False):
            return {"ok": False, "error": "busy"}
        try:
            self.trace = []
            try:
                result = fn()
            except Exception as e:  # noqa: BLE001 - any failure must back out
                seen = self.last_state
                try:
                    backed = self.back_out()
                except Exception:  # noqa: BLE001
                    backed = False
                return {"ok": False, "error": str(e), "seen": seen,
                        "trace": list(self.trace), "backed_out": backed}
            return {"ok": True, "result": result, "trace": list(self.trace)}
        finally:
            MENU_LOCK.release()


def verify(before, after, expect_fn=None):
    """Return (ok, diff). diff maps changed keys to {"before", "after"}."""
    keys = set(before or {}) | set(after or {})
    diff = {k: {"before": (before or {}).get(k), "after": (after or {}).get(k)}
            for k in sorted(keys) if (before or {}).get(k) != (after or {}).get(k)}
    ok = True if expect_fn is None else bool(expect_fn(after or {}))
    return ok, diff
