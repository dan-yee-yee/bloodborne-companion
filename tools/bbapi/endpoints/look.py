"""GET /look: one screenshot + live data -> a short text description of what the player sees.

Screen kind from the same PNG (1920x1080 game picture): menu_screen.parse_screen (grid / list / command). Grid and
menus win over dialogue; dialogue_menu._parse (option box / subtitle) only when no menu screen is recognised.
Memory says a menu is open but the kind is unknown -> "menu:unknown" (never "world").
Prompt band: OCR text at y 860-940 ("Talk" sits at y ~895; subtitles at y ~959 are outside it).
Map, HP, nearest enemies: live state (/player, /enemies). Stale: PNG md5 equal to the previous /look while the
position changed. Read-only: no pad input, no memory writes. Output stays small (~150 tokens).
"""
import hashlib
import os
import time

import importlib.util

import menu_screen  # noqa: E402  (tools/bbapi on sys.path via server)

_dm_spec = importlib.util.spec_from_file_location(
    "bb_endpoint_dialogue_menu", os.path.join(os.path.dirname(os.path.abspath(__file__)), "dialogue_menu.py"))
dialogue_menu = importlib.util.module_from_spec(_dm_spec)
_dm_spec.loader.exec_module(dialogue_menu)  # sibling plugin; plugins cannot import each other by name

PROMPT_Y = (860, 940)
PROMPT_MIN_W = 40  # "Talk" is 55 px wide; OCR junk from ornaments is narrower
_LAST = {"md5": None, "pos": None}
OUT_DIR = os.path.join(menu_screen.ROOT, "logs", "look")


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _describe(srv, path, st):
    opened = menu_screen.menu_open(srv.S["base"]) if srv.S.get("base") else menu_screen.menu_open()
    kind = menu_screen.parse_screen(path, opened)
    if kind["screen"] in ("grid", "list", "command"):  # a recognised menu page wins: no dialogue, no prompt
        return {"screen": "menu:" + kind["screen"], "title": kind.get("title") or None}
    dlg = dialogue_menu._parse(srv, path)
    if dlg["open"]:
        out = {"screen": "dialogue", "title": None, "options": dlg["options"], "highlighted": dlg["highlighted"]}
        if dlg["subtitle"]:
            out["subtitle"] = dlg["subtitle"]
        return out
    if opened:  # memory says a menu is open, but no page we know
        return {"screen": "menu:unknown", "title": None}
    out = {"screen": "world", "title": None}
    if dlg["subtitle"]:
        out["subtitle"] = dlg["subtitle"]
    prompt = [b["text"] for b in dialogue_menu._boxes(srv, path)
              if PROMPT_Y[0] < b["y"] < PROMPT_Y[1] and b["w"] >= PROMPT_MIN_W and b["text"].strip()]
    if prompt:
        out["prompt"] = " ".join(prompt)
    return out


def _enemies(srv, n=2):
    st, rule = srv.S["state"], srv.reader.OFF["enemy_rule"]
    es = srv.reader.read_enemies(srv.S["base"], st["pos"], team=rule["hostile_team"]) or []
    es = [e for e in es if e["type"] == rule["hostile_type"] and e["hp"] > 0]
    es.sort(key=lambda e: e["distance"])
    return [{"hp": e["hp"], "dist": round(e["distance"], 1)} for e in es[:n]]


def _get(q, srv):
    st = srv.S["state"]
    if not srv.S["base"] or not st.get("in_world"):
        return {"ok": False, "error": "not in the game world"}
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "look_%s_%d.png" % (os.environ.get("BB_INSTANCE") or os.environ.get("BB_API_PORT", "main"), int(time.time() * 1000)))
    with srv.TP_LOCK:
        path = menu_screen.shot(path)
        desc = _describe(srv, path, st)
        res_en = _enemies(srv) if str(q.get("enemies", "")).lower() in ("1", "true", "yes") else None  # ~7 s scan: opt-in
    pos = (round(st["pos"]["x"], 1), round(st["pos"]["z"], 1))
    md5 = _md5(path)
    stale = md5 == _LAST["md5"] and pos != _LAST["pos"] and _LAST["pos"] is not None
    _LAST.update(md5=md5, pos=pos)
    p = st["map"]
    res = dict(ok=True, png=path, stale=stale, **desc)
    res["map"] = srv.data.area_name(p["packed"]) or p["packed"]
    res["hp"] = "%s/%s" % (st.get("hp"), st.get("max_hp"))
    if res_en is not None:
        res["enemies"] = res_en
    return res


ROUTES = {("GET", "/look"): _get}
MOCK = {("GET", "/look"): lambda q: {
    "ok": True, "png": "/tmp/mock_look.png", "stale": False, "screen": "world", "title": None,
    "map": "Forsaken Castle Cainhurst", "hp": "594/594", "enemies": [{"hp": 510, "dist": 51.5}]}}
