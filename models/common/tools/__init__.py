"""Agent-tool plugins: one file per tool, models/common/tools/<name>.py, defining
  SPEC = {"type": "function", "function": {"name": ..., "description": ..., "parameters": {...}}}
  run(**arguments) -> small dict (under 300 tokens)
Call the API with tools_api.base() / tools_api._get(path) / tools_api._post(path, body) (import tools_api inside run or at
module level: tools_api loads plugins after its own helpers exist). tools_api.py registers every plugin into ALL_TOOLS."""
