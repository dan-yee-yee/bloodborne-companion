"""Plugin endpoints: one file per feature in tools/bbapi/endpoints/<name>.py (no edits to server.py / mock_api.py).
A plugin file may define:
  ROUTES = {("GET" | "POST", "/path"): fn(q, srv) -> dict}   real API; q = query+JSON body (str values), srv = server module
  MOCK   = {("GET" | "POST", "/path"): fn(q) -> dict}        models/bench/mock_api.py (unit tests, benchmark)
Files starting with "_" or "test_" are skipped. A plugin that fails to import is reported, never fatal."""
import importlib.util
import os
import sys

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "endpoints")
ERRORS = {}


def modules():
    out = []
    for f in sorted(os.listdir(DIR)) if os.path.isdir(DIR) else []:
        if not f.endswith(".py") or f.startswith(("_", "test_")):
            continue
        name = "bb_endpoint_" + f[:-3]
        try:
            spec = importlib.util.spec_from_file_location(name, os.path.join(DIR, f))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            out.append(mod)
        except Exception as e:  # one broken plugin must not take the API down
            ERRORS[f] = repr(e)
            print(f"plugin {f} failed to load: {e!r}", file=sys.stderr, flush=True)
    return out


def routes(attr="ROUTES"):
    r = {}
    for m in modules():
        r.update(getattr(m, attr, None) or {})
    return r
