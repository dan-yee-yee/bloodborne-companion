"""Did my character just die, respawn or fall? Read-only: reads the recent HP, echoes and height history."""
import tools_api

SPEC = {"type": "function", "function": {
    "name": "death_status",
    "description": "Check whether the character just died, respawned after death, or fell (recent history, about 5 min). USE THIS for: did I die, am I dead, where did my echoes go, did I fall. Returns status (death, dead_now, fall, none, no_data).",
    "parameters": {"type": "object", "properties": {}, "required": []}}}


def run():
    r = tools_api._get("/death_status")
    return {k: v for k, v in r.items() if v not in (None, [], "") and k != "ok"}
