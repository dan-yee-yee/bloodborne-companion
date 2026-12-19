#!/usr/bin/env python3
"""Reusable in-game prompt helpers on the fixed 1920x1080 game picture (screenshot + OCR via gamescreen.py):
- Action prompt: the bar at the bottom centre ("Talk", "Light lamp", "Return to the Hunter's Dream"), text top y 860-940.
- Subtitle: the spoken line under it ("Honourable hunter, ..."), text top y 940-1010, centred on x 960.
- YES/NO box: question line + "YES" and "NO" side by side; highlighted word = the brighter one.
  Default highlight is NO; left = YES, right = NO.
- OK box: a message + a lone "OK" button ("No attribute selected", first-time "Use Blood Echoes to raise stats...").
  Cross dismisses it. Hint-bar entries (": OK", "× : OK") are not OK buttons.
Measured 2026-12-14 on live captures (tools/bbapi/testdata/prompt_screens.json). Tolerances of the older 2652x1472
capture were scaled by 1/0.85 (its game picture was smaller) and rounded up.
Library: action_prompt(), subtitle(), yes_no(), answer_yes_no(True|False), ok_box(), dismiss_ok() (pad + read injectable).
CLI (instance env BB_PAD_FILE, BB_PID):  prompts.py read | prompts.py yes | prompts.py no | prompts.py ok
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gamescreen  # noqa: E402

LIT_RATIO = 1.5   # highlighted word is >= 1.5x brighter than the other (measured 2.3-2.8x)
PROMPT_Y = (860, 940)       # action prompt: text top
PROMPT_X = (600, 1400)      # action prompt: centre x
SUBTITLE_Y = (940, 1010)    # subtitle: text top
SUBTITLE_CX = (900, 1020)   # subtitle: centre x = 960 +- 60


def ocr_bin():
    return gamescreen.ocr_bin()


def shot(path=None):
    return gamescreen.shot(path)


def boxes(path):
    return gamescreen.boxes(path)


def lum(path, rects):
    return gamescreen.lum(path, rects)


def _letters(s):
    return sum(c.isalpha() for c in s)


def _centre(b):
    return b["x"] + b["w"] / 2


def _line(bx, y0, y1, x0, x1):
    """Text of the boxes with text top in [y0, y1) and centre x in [x0, x1], left to right; None if < 2 letters."""
    hits = sorted((b for b in bx if y0 <= b["y"] < y1 and x0 <= _centre(b) <= x1 and _letters(b["text"]) > 0),
                  key=lambda b: b["x"])
    text = " ".join(b["text"].strip() for b in hits)
    return text if _letters(text) >= 2 else None


def action_prompt(path=None, bx=None):
    """Text of the bottom action prompt ("Talk", "Light lamp", "Return to the Hunter's Dream"), or None."""
    path = path or shot()
    bx = bx if bx is not None else boxes(path)
    return _line(bx, *PROMPT_Y, *PROMPT_X)


def subtitle(path=None, bx=None):
    """Text of the spoken subtitle line under the action bar (centred on x 960), or None."""
    path = path or shot()
    bx = bx if bx is not None else boxes(path)
    return _line([b for b in bx if ":" not in b["text"]], *SUBTITLE_Y, *SUBTITLE_CX)  # ": Controls" = hint bar


def yes_no(path=None, bx=None, lum_fn=None):
    """{"open", "question", "highlighted": "YES"|"NO"|None}. open=False when no YES/NO pair is on screen."""
    path = path or shot()
    bx = bx if bx is not None else boxes(path)
    yes = [b for b in bx if b["text"].strip().upper() == "YES"]
    no = [b for b in bx if b["text"].strip().upper() == "NO"]
    pair = [(y, n) for y in yes for n in no if abs(y["y"] - n["y"]) < 25 and n["x"] > y["x"]]
    if not pair:
        return {"open": False, "question": None, "highlighted": None}
    y, n = pair[0]
    above = _lines_above(bx, y["y"], 240)  # question may wrap over 2 lines ("Spend 829 Blood Echoes" / "and level up?")
    q = " ".join(b["text"] for b in above) or None
    ly, ln = (lum_fn or lum)(path, [(y["x"], y["y"], y["w"], y["h"]), (n["x"], n["y"], n["w"], n["h"])])
    hi = "YES" if ly >= LIT_RATIO * ln else "NO" if ln >= LIT_RATIO * ly else None
    return {"open": True, "question": q, "highlighted": hi}


def _lines_above(bx, y, reach):
    """Message lines of a box: text tops 0-reach px above y, centred on x 960 (+-40), 3+ letters. Background page text
    (stat numbers, row labels) is off-centre and dropped."""
    return sorted((b for b in bx if 0 < y - b["y"] < reach and abs(_centre(b) - 960) <= 40 and _letters(b["text"]) >= 3),
                  key=lambda b: b["y"])


def _hint_entry(b, bx):
    """A hint-bar entry: another box on the same row holds the ':' (": OK", "× : OK" as separate boxes)."""
    return any(c is not b and ":" in c["text"] and abs(c["y"] - b["y"]) < 15 for c in bx)


def ok_box(path=None, bx=None):
    """{"open", "message"}: a lone "OK" button (no YES/NO, no hint-bar entry) with its message line just above."""
    path = path or shot()
    bx = bx if bx is not None else boxes(path)
    oks = [b for b in bx if b["text"].strip().upper() == "OK" and not _hint_entry(b, bx)]
    if not oks or any(b["text"].strip().upper() in ("YES", "NO") for b in bx):
        return {"open": False, "message": None}
    ok = oks[0]
    above = _lines_above(bx, ok["y"], 180)
    return {"open": True, "message": " ".join(b["text"] for b in above) or None}


def dismiss_ok(pad, read=ok_box, sleep=time.sleep):
    """Cross on an OK box; ok=True when it closed (observed)."""
    st = read()
    if not st["open"]:
        return {"ok": False, "error": "no OK box on screen"}
    pad.tap("cross")
    sleep(1.0)
    return {"ok": not read()["open"], "message": st["message"]}


def answer_yes_no(yes, pad, read=yes_no, sleep=time.sleep, tries=3):
    """Move the highlight to YES (left) or NO (right), verify it, press cross.
    ok=True when the box closed after cross (observed). pad: object with tap(button)."""
    want = "YES" if yes else "NO"
    st = read()
    if not st["open"]:
        return {"ok": False, "error": "no YES/NO box on screen"}
    question, trace = st["question"], []
    for _ in range(tries):
        if st["highlighted"] == want:
            break
        b = "left" if yes else "right"
        pad.tap(b); trace.append(b)
        sleep(0.6)
        st = read()
    if st["highlighted"] != want:
        return {"ok": False, "error": f"could not highlight {want}", "seen": st, "trace": trace}
    pad.tap("cross"); trace.append("cross")
    sleep(1.0)
    after = read()
    return {"ok": not after["open"], "answered": want, "question": question, "trace": trace,
            **({} if not after["open"] else {"error": "box still open after cross"})}


def _main(argv):
    cmd = argv[1] if len(argv) > 1 else "read"
    if cmd == "read":
        p = shot()
        bx = boxes(p)
        print({"action_prompt": action_prompt(p, bx), "subtitle": subtitle(p, bx), "yes_no": yes_no(p, bx),
               "ok_box": ok_box(p, bx)})
        return 0
    if cmd == "ok":
        from menu import Pad
        r = dismiss_ok(Pad())
        print(r)
        return 0 if r["ok"] else 2
    if cmd in ("yes", "no"):
        from menu import Pad
        r = answer_yes_no(cmd == "yes", Pad())
        print(r)
        return 0 if r["ok"] else 2
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
