"""Level up at the Doll (Hunter's Dream): spend Blood Echoes on a stat. Two steps: dry run (cost + code), then confirm."""
import tools_api

SPEC = {"type": "function", "function": {
    "name": "level_up",
    "description": "Level up: spend Blood Echoes at the Doll in the Hunter's Dream to raise one stat. USE THIS for: level up, spend my echoes, raise vitality/endurance/strength/skill/bloodtinge/arcane. Player must be in the Hunter's Dream. TWO STEPS: 1) call WITHOUT confirm_code: spends nothing, returns the cost and a confirm_code; tell the user the cost and ask if they want it, then STOP and wait for their answer. 2) only after the user says yes in a later message, call again with that confirm_code.",
    "parameters": {"type": "object", "properties": {
        "stat": {"type": "string", "enum": ["vitality", "endurance", "strength", "skill", "bloodtinge", "arcane"],
                 "description": "stat to raise"},
        "points": {"type": "integer", "description": "levels to buy, default 1"},
        "confirm_code": {"type": "string", "description": "code from the dry run; pass ONLY after the user said yes"}},
        "required": ["stat"]}}}


def run(stat, points=1, confirm_code=None):
    body = {"stat": stat, "points": points}
    if confirm_code:
        body["confirm_code"] = str(confirm_code)
    r = tools_api._post("/level_up", body, timeout=150)
    r.pop("trace", None)
    return {k: v for k, v in r.items() if v not in (None, [], "")}
