"""Press the action button once: open a door, pick up an item, talk, use a ladder or lift."""
import tools_api

SPEC = {"type": "function", "function": {
    "name": "interact",
    "description": "Press the action button (X) once on what is RIGHT IN FRONT of the player: open a door, pick up an item, talk to an NPC, use a ladder, lift or lever, use or light the lamp in front of me. USE THIS for: open the door, pick it up, talk to her, use the lamp here, climb the ladder, press X. Returns what changed.",
    "parameters": {"type": "object", "properties": {}, "required": []}}}


def run():
    r = tools_api._post("/interact", {})
    return {k: v for k, v in r.items() if v not in (None, [], "")}
