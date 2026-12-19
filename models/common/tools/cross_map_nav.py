"""Go to a lamp/item on ANOTHER map: warp to the nearest lamp there, then start live directions (same map: directions only)."""
import tools_api

SPEC = {"type": "function", "function": {
    "name": "cross_map_nav",
    "description": "Directions to a lamp, item or quest step on ANY map. If it is on another map, first warps the player to the lamp there (the quest's next lamp, or the nearest lamp), then starts live directions. Use for 'guide me to', 'directions to', 'take me to', 'get me to' an item, lamp or quest step, INSTEAD of start_nav (start_nav fails on other maps). Quest: 'what's next' / 'guide me there' -> quest=<quest name>. Give exactly one of lamp, item or quest. Moves the player.",
    "parameters": {"type": "object", "properties": {
        "lamp": {"type": "string", "description": "Lamp name, e.g. \"Hunter's Dream\"."},
        "item": {"type": "string", "description": "Item name, e.g. 'Saw Spear'."},
        "quest": {"type": "string", "description": "Quest name, e.g. 'main path': guide to the NEXT step of that quest."}}, "required": []}}}


def run(lamp=None, item=None, quest=None):
    if sum(bool(x) for x in (lamp, item, quest)) != 1:
        return {"error": "give exactly one of lamp, item or quest"}
    if quest:
        body = {"quest": quest}
    elif lamp:
        lamp, err = tools_api._resolve("lamp", lamp, tools_api.LAMPS)
        if err:
            return err
        body = {"lamp": lamp}
    else:
        body = {"item": tools_api.fix_item(item)[0] or item}
    r = tools_api._post("/cross_map_nav", body, timeout=tools_api.TELEPORT_TIMEOUT)
    if not r.get("ok"):
        return r
    if r.get("warp_to"):
        r["note"] = f"warped to {r['warp_to']}"
    if quest:
        nav = tools_api.start_nav(quest=quest)
    elif lamp:
        nav = tools_api.start_nav(lamp=lamp)
    else:
        nav = tools_api.start_nav(item=body["item"])
    return dict(nav, warped_to=r.get("warp_to"))
