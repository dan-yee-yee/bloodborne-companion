"""Model specs: dir[@backend[:port]] -> (dir, backend, port), weights paths, servers, agents. No side effects on import
(bench/run_one.py starts a mock API at import; this module is what the CLI and eval.py share instead).

  qwen3-4b                   our MLX engine (in-process)         qwen3.5-4b            mlx_lm (in-process; any model_type but qwen3 / qwen3_moe)
  qwen3.5-4b@bobcat:8081     a `bobcat serve` on that port        qwen3.5-4b@mlx-lm:8082  an `mlx_lm.server` on that port
A port (bobcat | mlx-lm) always means an OpenAI-compatible server you started (models/cli.py serve). bobcat without a
port = $BOBCAT_URL or :8080."""
import glob
import json
import os
import sys

MODELS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
BACKENDS = ("mlx", "mlx-lm", "bobcat")
DRAFT = "qwen3-0.6b"  # shares its vocabulary with every qwen3 / qwen3_moe main model


def result_label(spec):
    """File-name form of a model spec (also used by run_bench.py)."""
    return spec.replace("@", "+").replace(":", "-")


def default_backend(name):
    """Our mlx engine only knows qwen3 / qwen3_moe; any other model_type in weights/config.json (qwen3_5, phi3, lfm2, ...) runs on mlx-lm.
    No config.json (GGUF-only dir): mlx-lm for qwen3.5*, else mlx."""
    try:
        with open(os.path.join(MODELS, name, "weights", "config.json")) as f:
            return "mlx" if json.load(f).get("model_type") in ("qwen3", "qwen3_moe") else "mlx-lm"
    except (OSError, ValueError):
        return "mlx-lm" if name.startswith("qwen3.5") else "mlx"


def parse_spec(spec):
    """'qwen3.5-4b@bobcat:8081' -> (dir, backend, port). Backend default: default_backend(dir), read from weights/config.json."""
    name, _, rest = spec.partition("@")
    backend, _, port = rest.partition(":")
    backend = backend or default_backend(name)
    if backend not in BACKENDS:
        sys.exit(f"unknown backend {backend!r} in {spec!r} ({' | '.join(BACKENDS)})")
    return name, backend, port


def weights_dir(name):
    return os.path.join(MODELS, name, "weights")


def default_draft(spec):
    """Draft model dir for speculative decoding (the default for chat / ask), or None = plain engine: only our mlx engine,
    in-process, has it, and the draft must be another model whose weights are here."""
    name, backend, port = parse_spec(spec)
    if backend != "mlx" or port or name == DRAFT or not glob.glob(os.path.join(weights_dir(DRAFT), "*.safetensors")):
        return None
    return DRAFT


def server_url(spec):
    """Base URL of the OpenAI-compatible server this spec talks to, or None when it runs in-process."""
    name, backend, port = parse_spec(spec)
    if port:
        return f"http://127.0.0.1:{port}"
    if backend == "bobcat":
        return os.environ.get("BOBCAT_URL", "http://127.0.0.1:8080")
    return None


def pick_gguf(wdir, prefer=None):
    """The GGUF `bobcat serve` should load: `prefer` (name or substring), else Q4_K_M (what `bobcat pull` gives), else the largest."""
    ggufs = sorted(glob.glob(os.path.join(wdir, "*.gguf")), key=os.path.getsize)
    if prefer:
        ggufs = [g for g in ggufs if prefer in os.path.basename(g)] or sys.exit(f"no .gguf matching {prefer!r} in {wdir}")
    km = [g for g in ggufs if "Q4_K_M" in g]
    return (km or ggufs or [None])[-1]


def available():
    """Specs of the models found under models/*/weights: [(spec, note)]."""
    out = []
    for w in sorted(glob.glob(os.path.join(MODELS, "*", "weights"))):
        name = os.path.basename(os.path.dirname(w))
        if glob.glob(os.path.join(w, "*.safetensors")):
            out.append((name, "in-process" + (" (our mlx engine)" if default_backend(name) == "mlx" else " (mlx_lm)")))
            out.append((f"{name}@mlx-lm:PORT", "mlx_lm.server"))
        if glob.glob(os.path.join(w, "*.gguf")):
            out.append((f"{name}@bobcat:PORT", "bobcat serve: " + os.path.basename(pick_gguf(w))))
    return out


def make_agent(args, name, backend, port, wdir, speed=None, base_url=None):
    """The Agent for this backend. teal / MBU options only exist on the 'mlx' engine. A port or base_url on bobcat / mlx-lm
    = an HTTP client of that server (BobcatAgent, which speaks the OpenAI API); otherwise in-process."""
    base_url = base_url or (f"http://127.0.0.1:{port}" if port else None)
    if backend == "mlx":
        from engine import Agent
        return Agent(wdir, args.model, max_tokens=args.max_tokens, verbose=False, debug_file=None,
                     teal_sparsity=args.teal_sparsity,
                     teal_thresholds=args.teal_thresholds or os.path.join(MODELS, name, "teal_thresholds.json"),
                     teal_model=args.teal_model, speed=speed, teal=args.teal)
    if args.teal_sparsity is not None or args.teal_model or args.teal:
        sys.exit(f"--teal-* needs the mlx backend, not {backend}")
    if base_url or backend == "bobcat":
        from bobcat_agent import BobcatAgent as A
        return A(wdir, args.model, max_tokens=args.max_tokens, verbose=False, debug_file=None, speed=speed,
                 base_url=base_url or server_url(args.model))
    from mlx_lm_agent import MlxLmAgent as A
    return A(wdir, args.model, max_tokens=args.max_tokens, verbose=False, debug_file=None, speed=speed)
