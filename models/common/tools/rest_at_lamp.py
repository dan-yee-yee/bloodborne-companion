"""Rest at the nearest lamp: walk to it, use it, travel to the Hunter's Dream."""
import tools_api

SPEC = {"type": "function", "function": {
    "name": "rest_at_lamp",
    "description": "Rest at the lamp near the player and travel back to the Hunter's Dream from it (walks to the lamp, uses it, answers YES). USE THIS for: rest at the lamp, use this lamp to go to the dream, sit at the lantern, go back to the Hunter's Dream from this lamp. Needs a lamp nearby (else teleport to a lamp first). Fails if already in the Hunter's Dream.",
    "parameters": {"type": "object", "properties": {}, "required": []}}}


def run():
    r = tools_api._post("/rest_at_lamp", {}, timeout=90)
    r.pop("answer", None)
    return {k: v for k, v in r.items() if v not in (None, [], "")}
