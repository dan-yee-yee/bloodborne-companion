"""Template (skipped: leading _). Copy to <name>.py; keep results small (<300 tokens)."""
import tools_api

SPEC = {"type": "function", "function": {
    "name": "example", "description": "One line: what it does and when to use it.",
    "parameters": {"type": "object", "properties": {}, "required": []}}}


def run():
    return tools_api._get("/example")
