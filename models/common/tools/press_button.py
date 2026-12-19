"""Raw pad input fallback: press one button or a short sequence in the game."""
import tools_api

BUTTONS = ["cross", "circle", "square", "triangle", "l1", "r1", "l2", "r2", "l3", "r3",
           "options", "touchpad", "up", "down", "left", "right"]

SPEC = {"type": "function", "function": {
    "name": "press_button",
    "description": "Press controller buttons in the game, one at a time, in order (max 8). Use ONLY when no other tool fits, or the user names buttons: raw pad input for menus or prompts (open the menu / options menu / pause menu = [\"options\"], back/close = [\"circle\"]). Prefer interact, teleport, equip or use_item. Returns what was sent.",
    "parameters": {"type": "object", "properties": {
        "buttons": {"type": "array", "items": {"type": "string", "enum": BUTTONS}, "minItems": 1, "maxItems": 8,
                    "description": "Button names in order, e.g. [\"cross\"] or [\"down\", \"down\", \"cross\"]"}},
        "required": ["buttons"]}}}


def run(buttons):
    # server stores JSON body values as str (tools/bbapi/server.py), so send the sequence as one string
    seq = buttons.split() if isinstance(buttons, str) else list(buttons)
    r = tools_api._post("/press_button", {"buttons": " ".join(seq)})
    return {k: v for k, v in r.items() if v not in (None, [], "")}
