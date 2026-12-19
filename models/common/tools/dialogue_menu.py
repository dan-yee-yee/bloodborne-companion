"""Read the NPC dialogue on screen, or choose an option (drives the pad; the option is pressed in the game)."""
import urllib.parse

import tools_api

SPEC = {"type": "function", "function": {
    "name": "dialogue_menu",
    "description": "Read the NPC dialogue or option box on screen, or choose an option. Call with no option to read "
                   "(returns options, highlighted option, subtitle, speaking). While speaking, pass option to advance the lines and pick one (e.g. 'Talk', 'Leave'; leave/exit/end the conversation = option 'Leave'). "
                   "Choosing presses buttons in the game. Use only when the player is talking to an NPC or a shop: NOT for the game's options/pause menu.",
    "parameters": {"type": "object", "properties": {
        "option": {"type": "string", "description": "Option text to choose exactly as shown on screen; omit to read only."}},
        "required": []}}}


def run(option=None):
    if option:
        r = tools_api._post("/dialogue/choose?option=" + urllib.parse.quote(option))
        return {k: r.get(k) for k in ("ok", "chosen", "error", "options", "after") if r.get(k) is not None}
    r = tools_api._get("/dialogue")
    return {k: r.get(k) for k in ("ok", "open", "options", "highlighted", "subtitle", "speaking", "error") if r.get(k) is not None}
