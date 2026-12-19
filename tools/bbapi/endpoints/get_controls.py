"""GET /controls?q=<action | button | key>: how to do something with the controls, with the player's OWN keys.
Text: data/controls.json. Keys: bbport.ini bind_<action>= of the running game's config, else the port defaults
(same rules as bloodborne_mac_port/src/runtime_bindings.c: absent = default, empty = unbound). No q = every action.
Read-only, works without the game. The game reads its keys at start, so an ini edited later shows here first."""
import difflib
import json
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DATA = json.load(open(os.path.join(ROOT, "data", "controls.json")))
BINDINGS, ACTIONS = DATA["bindings"], DATA["actions"]
REAL_INI = os.path.expanduser("~/Library/Application Support/Bloodborne/bbport.ini")
KEY_LABELS = {"Mouse Left": "left click", "Mouse Right": "right click", "Mouse Middle": "middle click",
              "Mouse Back": "mouse back button", "Mouse Forward": "mouse forward button", "Left Alt": "Left Option",
              "Right Alt": "Right Option", "Backspace": "Delete", "Up": "Up arrow", "Down": "Down arrow",
              "Left": "Left arrow", "Right": "Right arrow"}
FILLER = set("how do i you we to a an the my me can could what whats which is are does for in on of with this game "
             "button key press hit's please it and control mapping bloodborne should need want this that some different".split())


def ini_path():
    """The running game's bbport.ini: BB_CONFIG, else an instance's (next to its pad file), else the real one."""
    if os.environ.get("BB_CONFIG"):
        return os.environ["BB_CONFIG"]
    pad = os.environ.get("BB_PAD_FILE")
    inst = os.path.join(os.path.dirname(pad), "data", "bbport.ini") if pad else ""
    return inst if inst and os.path.exists(inst) else REAL_INI


def read_ini(path):
    out = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    out[k.strip()] = v.strip()
    except OSError:
        pass  # no settings file: the port uses its defaults too
    return out


def keys_of(ini):
    """binding -> [key labels] that work now. Mouse buttons and arrows-as-d-pad only count with the mouse camera on."""
    mouse = ini.get("mouse_look", "0") not in ("0", "")
    out = {}
    for b, d in BINDINGS.items():
        names = [n.strip() for n in ini.get("bind_" + b, d["default"]).split(",") if n.strip()][:4]
        names = [n for n in names if mouse or not n.lower().startswith(("mouse ", "wheel "))]
        out[b] = [next((v for k, v in KEY_LABELS.items() if k.lower() == n.lower()), n) for n in names]
    if mouse and ini.get("camera_keys_dpad", "1") != "0":
        for way in ("up", "down", "left", "right"):
            out["dpad_" + way] += [k for k in out["camera_" + way] if k not in out["dpad_" + way]]
            out["camera_" + way] = []
    return out


def fill(how, keys, ini):
    """Fill {placeholders}: '{r1}' -> 'R1 (left click / 3)'."""
    def many(prefix):
        ks = [keys[prefix + w] for w in (("forward", "left", "back", "right") if prefix == "move_" else ("up", "left", "down", "right"))]
        return "/".join(k[0] for k in ks) if all(ks) else ""

    mouse = ini.get("mouse_look", "0") not in ("0", "")
    cam = [x for x in ("mouse" if mouse else "", many("camera_")) if x]
    voice, mode = ini.get("voice_key", "T"), ini.get("voice_mode", "hold")
    sub = {b: d["button"] + (f" ({' / '.join(keys[b])})" if keys[b] else " (no key)") for b, d in BINDINGS.items()}
    sub["walk"] = " / ".join(keys["walk"]) or "(no key; tilt the stick half way)"
    sub["move_keys"] = many("move_") or "some keys unbound"
    sub["camera"] = "right stick" + (f" ({' or '.join(cam)})" if cam else "")
    sub["menu_move"] = "D-pad" + (f" ({many('dpad_')})" if many("dpad_") else "")
    sub["voice"] = "" if not voice else f" Voice: {'hold ' + voice + ', release to send' if mode != 'toggle' else 'press ' + voice + ', press again to send'}."
    sub["settings_combo"] = " (pad: L3+R3)" if ini.get("pad_menu_combo", "1") != "0" else ""
    return re.sub(r"\{(\w+)\}", lambda m: sub[m.group(1)], how)


def _stem(w):
    if len(w) >= 6 and w.endswith("ing"):
        w = w[:-3]
        if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "ls":
            w = w[:-1]  # running -> run
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w[:-1] if len(w) > 3 and w.endswith("e") else w


def _words(text):
    ws = re.sub(r"[^a-z0-9]+", " ", text.lower().replace("_", " ").replace("'", "")).split()
    return [_stem(w) for w in ws if w not in FILLER]


def find_binding(q, keys):
    """Binding(s) named by a button or key: 'R1', 'what does the F key do', 'left click'."""
    t = re.sub(r"^(what|which)\b.*?\b(does|is|do)\b", "", q.lower().replace("what's", "what is").strip(" ?.!"))
    t = re.sub(r"\b(the|button|key|do|does|press|pressing|for|used)\b", " ", t)
    t = " ".join(t.replace("d-pad", "dpad").split())
    if not t:
        return []
    out = []
    for b, d in BINDINGS.items():
        names = {b.replace("_", " "), d["button"].lower().replace("d-pad", "dpad")} | {k.lower() for k in keys[b]}
        names |= {n.replace("left ", "") for n in names if n in ("left shift", "left option")}
        if b.startswith("touch_"):
            names.add("touchpad")  # no side named: both
        if t in names:
            out.append(b)
    return out


def find_actions(q):
    """Best action ids (max 3): every word of an alias is in the question; the longest alias wins, ties all count."""
    ws = _words(q)
    best = {}
    for a, d in ACTIONS.items():
        for alias in d["aliases"] + [a]:
            al = _words(alias)
            if al and set(al) <= set(ws):
                best[a] = max(best.get(a, 0), len(al))
    if best:
        top = max(best.values())
        return [a for a, n in best.items() if n == top][:3]
    flat = {" ".join(_words(al)): a for a, d in ACTIONS.items() for al in d["aliases"] + [a]}
    close = difflib.get_close_matches(" ".join(ws), flat, n=1, cutoff=0.8) if ws else []
    return [flat[c] for c in close]


def controls(q, ini=None):
    ini = read_ini(ini_path()) if ini is None else ini
    keys = keys_of(ini)
    query = str(q.get("q") or "").strip()
    if not query:
        return {"actions": {a: fill(d["how"], keys, ini) for a, d in ACTIONS.items()}}
    if query.lower().replace(" ", "_") not in ACTIONS:
        hit = find_binding(query, keys)
        if hit:
            return {"matches": [{"input": fill("{%s}" % b, keys, ini) if b != "walk" else " / ".join(keys[b]),
                                 "does": BINDINGS[b]["does"]} for b in hit]}
        ids = find_actions(query)
    else:
        ids = [query.lower().replace(" ", "_")]
    if not ids:
        return {"error": f"no control mapped for {query!r}", "valid_actions": list(ACTIONS)}
    return {"matches": [{"action": a, "how": fill(ACTIONS[a]["how"], keys, ini),
                         **({"unverified": True} if ACTIONS[a]["source"] == "unverified" else {})} for a in ids]}


ROUTES = {("GET", "/controls"): lambda q, srv: controls(q)}
MOCK = {("GET", "/controls"): lambda q: controls(q, ini={"mouse_look": "1"})}  # port defaults + mouse camera
