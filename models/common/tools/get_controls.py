"""How to do something with the controls: PS4 button + the player's own keyboard/mouse keys."""
import urllib.parse

import tools_api

SPEC = {"type": "function", "function": {
    "name": "get_controls",
    "description": "Look up the CONTROLS: which button / key does something, or what a button or key does. Returns the PS4 button with the player's own keyboard/mouse keys, or the menu steps. Read-only; presses nothing. "
                   "USE THIS for: how do I attack / dodge / heal / shoot / parry / lock on, how do I equip a weapon, which button opens the menu, what does R1 do. ALWAYS use it, never answer controls from memory. "
                   "NOT for doing the action ('equip the Saw Cleaver' = equip, 'use a vial' = use_item) and not for directions ('how do I get to X' = start_nav).",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "The action in a few words, e.g. 'attack', 'equip weapon', 'switch item', or a button / key, e.g. 'R1'. Omit = all controls."}},
        "required": []}}}


def run(query=None):
    return tools_api._get("/controls" + ("?q=" + urllib.parse.quote(query) if query else ""))
