"""Look at the game screen (read-only): screenshot + screen kind, prompt, map, HP, nearest enemies."""
import tools_api

SPEC = {"type": "function", "function": {
    "name": "look",
    "description": "Look at the game screen now: whether it is the world, a menu or a dialogue, any prompt text, the map and HP (nearest enemies only with enemies=true: slower). Use when asked what is on screen, what the game shows, or what the prompt says. Read-only; presses no buttons.",
    "parameters": {"type": "object", "properties": {"enemies": {"type": "boolean", "description": "also list the nearest enemies (adds ~7 s)"}}, "required": []}}}


def run(enemies=False):
    r = tools_api._get("/look" + ("?enemies=1" if enemies else ""))
    if not r.get("ok"):
        return {"ok": False, "error": r.get("error", "look failed")}
    out = {k: r[k] for k in ("screen", "title", "prompt", "subtitle", "options", "highlighted", "map", "hp", "enemies", "stale") if r.get(k) not in (None, [], "")}
    out["png"] = r.get("png")
    return out
