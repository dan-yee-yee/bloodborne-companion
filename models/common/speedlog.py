"""Model speed logging (pure functions + a tiny JSONL writer). OFF by default; engine.Agent turns it on with
speed=<path|True>, `--speed [PATH]` or env BB_SPEED=<path|1>. Off means no timestamps are taken and no file exists.

Per generation one JSONL line (type "gen"), per user turn one (type "turn"). t_start/t_end are epoch seconds so a
generation can be lined up with the game's perf.jsonl (port BB_FRAME_LOG). Token gaps are measured at the existing
`.item()` sync of each decode step, so taking them costs nothing extra.

Dip = a slow token: gap > DIP_FACTOR x median gap. Consecutive slow tokens form one dip run; "longest run ms" is
the summed gap time of the longest run."""
import json
import os
import statistics

DIP_FACTOR = 1.5
DEFAULT_NAME = "speed_log.jsonl"


def resolve(speed, model_dir_parent):
    """speed: None/False (env BB_SPEED decides), True (default path), or a path. Returns the log path or None (off)."""
    if speed is None or speed is False:
        env = os.environ.get("BB_SPEED", "").strip()
        if not env or env in ("0", "off"):
            return None
        speed = True if env == "1" else env
    if speed is True:
        return os.path.join(model_dir_parent, DEFAULT_NAME)
    return str(speed)


def percentile(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def dips(gaps, factor=DIP_FACTOR):
    """Runs of consecutive gaps above factor x median. Returns [(start_index, n_tokens, total_ms)]."""
    if len(gaps) < 3:
        return []
    limit = factor * statistics.median(gaps)
    runs, cur = [], None
    for i, g in enumerate(gaps):
        if g > limit:
            if cur is None:
                cur = [i, 0, 0.0]
            cur[1] += 1
            cur[2] += g
        elif cur is not None:
            runs.append(tuple(cur))
            cur = None
    if cur is not None:
        runs.append(tuple(cur))
    return [(i, n, round(ms * 1000, 3)) for i, n, ms in runs]  # gaps are seconds -> ms


def summarize(stamps, t_start, n_prompt):
    """stamps: perf_counter times: [t_begin, t_first_token, t_tok2, ...] (one per .item() sync). Returns the
    speed dict. Gaps are between consecutive tokens (decode only; the first token includes prefill = ttft)."""
    ttft = stamps[1] - stamps[0] if len(stamps) > 1 else None
    gaps = [b - a for a, b in zip(stamps[1:], stamps[2:])]
    out = {"ttft_s": round(ttft, 4) if ttft is not None else None,
           "prefill_tok_s": round(n_prompt / ttft, 1) if ttft else None,
           "decode_tok_s": round(len(gaps) / sum(gaps), 1) if gaps and sum(gaps) > 0 else None}
    if gaps:
        ms = [g * 1000 for g in gaps]
        out.update(gap_p50_ms=round(percentile(ms, 0.5), 2), gap_p95_ms=round(percentile(ms, 0.95), 2),
                   gap_p99_ms=round(percentile(ms, 0.99), 2), gap_max_ms=round(max(ms), 2))
        d = dips(gaps)
        out["dip_count"] = len(d)
        out["dip_longest_ms"] = round(max((x[2] for x in d), default=0.0), 2)
        out["dip_total_ms"] = round(sum(x[2] for x in d), 2)
    else:
        out.update(gap_p50_ms=None, gap_p95_ms=None, gap_p99_ms=None, gap_max_ms=None,
                   dip_count=0, dip_longest_ms=0.0, dip_total_ms=0.0)
    return out


def mode_info():
    """Dense / TEAL mode and kernel config, read from the live modules (no import side effects if TEAL unused)."""
    import sys
    qt = sys.modules.get("qwen3_teal")
    if qt is None:
        return {"mode": "dense", "teal_sparsity": None}
    sp = getattr(qt, "TEAL_SPARSITY", None)
    on = sp is not None and bool(getattr(qt, "_teal_table", {}))
    info = {"mode": "teal" if on else "dense", "teal_sparsity": sp if on else None}
    t = sys.modules.get("teal")
    k = getattr(t, "TEAL_KERNEL", None) if t else None
    if on and k is not None:
        info["kernel"] = {"V": k.V, "unroll": k.unroll, "SP": k.sp, "atomic": k.atomic,
                          "fuse": getattr(t, "FUSE", None)}
    return info


class Writer:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def write(self, **rec):
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
