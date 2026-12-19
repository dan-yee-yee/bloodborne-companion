"""Chat history reuse in spec_dec_engine.Agent.generate(): with the caches kept from the last call, the output must
equal a full re-read (reset_history() before every call). Fake models, no weights, no tokenizer download:
  .venv/bin/python models/common/test_history_cache.py
"""
import os
import string
import sys
from types import SimpleNamespace

import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cache import KVCache  # noqa: E402
from chat_commands import CLEARED, handle_command  # noqa: E402
from spec_dec_engine import Agent, common_prefix  # noqa: E402

ALPHABET = string.ascii_letters + " .?!\n"
EOS = len(ALPHABET)  # id 58; every other id is one character
VOCAB = EOS + 1
ROLE = {"system": "S", "user": "U", "assistant": "A"}
SYSTEM = "You are a quiet companion"
MOD = (1 << 61) - 1


class FakeTokenizer:
    """One character = one token. The chat template is role letters, so a prompt is easy to read."""

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, enable_thinking=False):
        text = "".join(ROLE[m["role"]] + m["content"] + "\n" for m in messages)
        return text + ("A" if add_generation_prompt else "")

    def encode(self, text):
        return [ALPHABET.index(c) for c in text]

    def decode(self, ids):
        return "".join(ALPHABET[i] for i in ids)


class World:
    """Shared by the main and the draft fake: the draft tokens proposed since the last main call, and how each
    verify round ended (so a test can show that every accept path was taken)."""

    def __init__(self):
        self.pending = 0
        self.counts = {"accept_all": 0, "partial": 0, "reject": 0, "draft_agree": 0, "draft_disagree": 0, "draft_eos": 0}


def token_at(h, draft, eos_every):
    """Next token from the hash of the whole history. The draft disagrees with main on 1 position in 5."""
    if eos_every and h % eos_every == 0:
        return EOS
    t = (h // 7) % EOS
    if draft and h % 5 == 0:
        t = (t + 1) % EOS
    return t


def history_hashes(keys, vals):
    h, out = 0, []
    for a, b in zip(keys, vals):
        h = (h * 1000003 + int(a) * 31 + int(b) * 17 + 1) % MOD
        out.append(h)
    return out


class FakeLM:
    """Stands in for a model. It writes its input ids into its own KVCaches (layer i stores ids + i), then predicts
    each position from a hash of every id the caches hold up to that position: stale or misaligned cache content
    changes the output. It raises once, before touching the cache, when call number fail_on_call is reached."""

    def __init__(self, world, draft, eos_every):
        self.world, self.draft, self.eos_every = world, draft, eos_every
        self.calls = 0
        self.fail_on_call = None
        self.fed = []  # tokens fed per call

    def __call__(self, tokens, cache):
        ids = tokens[0].tolist()
        self.calls += 1
        if self.calls == self.fail_on_call:
            self.fail_on_call = None
            self.world.pending = 0
            raise RuntimeError(f"fake failure on call {self.calls}")
        start, L = cache[0].offset, len(ids)
        arr = mx.array(ids, dtype=mx.float32).reshape(1, 1, L, 1)
        for i, c in enumerate(cache):
            c.update_and_fetch(arr, arr + float(i))
        self.fed.append(L)
        keys = cache[0].keys_and_values()[0][0, 0, :, 0].tolist()
        vals = cache[1].keys_and_values()[1][0, 0, :, 0].tolist()
        hs = history_hashes(keys, vals)
        logits = [[0.0] * VOCAB for _ in range(L)]
        for i in range(L):
            logits[i][token_at(hs[start + i], self.draft, self.eos_every)] = 1.0
        w = self.world
        if self.draft:  # one draft call = one proposed token (the last row)
            t = token_at(hs[-1], True, self.eos_every)
            w.counts["draft_eos"] += t == EOS
            w.counts["draft_agree" if t == token_at(hs[-1], False, self.eos_every) else "draft_disagree"] += 1
            w.pending += 1
        elif w.pending:  # verify: the last `pending` ids are the drafts; row j = main's token after drafts[:j]
            D = w.pending
            drafted = ids[-D:]
            pred = [token_at(hs[start + L - D - 1 + j], False, self.eos_every) for j in range(D + 1)]
            k = 0
            while k < D and drafted[k] == pred[k]:
                k += 1
            w.counts["accept_all" if k == D else "reject" if k == 0 else "partial"] += 1
            w.pending = 0
        return mx.array([logits])


def make_agent(max_tokens=40, eos_every=None):
    """An Agent built without weights: the same prefill as Agent.__init__, then the real reset_history()."""
    world = World()
    a = Agent.__new__(Agent)
    a.name, a.max_tokens, a.draft_max_tokens = "fake", max_tokens, 5
    a.verbose, a.show_all, a.stream, a.speed, a.debug_file, a.events = False, False, None, None, None, []
    a.tokenizer = FakeTokenizer()
    a.cfg = SimpleNamespace(eos_token_id=EOS)
    a.model = FakeLM(world, False, eos_every)
    a.draft_model = FakeLM(world, True, eos_every)
    a.cache = [KVCache() for _ in range(2)]
    a.draft_cache = [KVCache() for _ in range(2)]
    a.prefix_text = a.tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM}], add_generation_prompt=False)
    a.prefix_ids = a.tokenizer.encode(a.prefix_text)
    a.model(mx.array([a.prefix_ids]), a.cache)
    a.draft_model(mx.array([a.prefix_ids]), a.draft_cache)
    world.pending = 0  # the prefill's draft call is not a proposal
    a.reset_history()
    return a


def gen(agent, messages, reset):
    if reset:
        agent.reset_history()
    reply = agent.generate(messages)
    return {"reply": reply, "gen": dict(agent.last_gen)}


def ask(agent, messages, text, reset):
    """One user turn, as run() does it: append the message, generate, append the reply."""
    messages.append({"role": "user", "content": text})
    res = gen(agent, messages, reset)
    messages.append({"role": "assistant", "content": res["reply"]})
    return res


def both(scenario, **kw):
    """scenario(agent, reset) on a cached agent and on a reference agent that re-reads everything every time.
    The replies and the number of model calls must match. Returns (cached agent, cached results, reference results,
    reference agent)."""
    cached, ref = make_agent(**kw), make_agent(**kw)
    got, want = scenario(cached, False), scenario(ref, True)
    assert [g["reply"] for g in got] == [w["reply"] for w in want], (got, want)
    assert (cached.model.calls, cached.draft_model.calls) == (ref.model.calls, ref.draft_model.calls)
    return cached, got, want, ref


def sys_msgs():
    return [{"role": "system", "content": SYSTEM}]


def growing(agent, reset):
    msgs = sys_msgs()
    return [ask(agent, msgs, f"tell me number {word}", reset) for word in ("one", "two", "three", "four")]


def clearing(agent, reset):
    msgs = sys_msgs()
    outs = [ask(agent, msgs, "first topic", reset), ask(agent, msgs, "second topic", reset)]
    assert handle_command("/clear", msgs) == CLEARED  # in place, like run()
    outs.append({"reply": CLEARED, "gen": None})
    outs += [ask(agent, msgs, "new topic", reset), ask(agent, msgs, "more", reset)]
    return outs


WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]


def capped(agent, reset):
    msgs = sys_msgs()
    outs = []
    for cut, word in enumerate(WORDS, start=1):  # every cut position: the last token may be a bonus, not in the cache
        agent.max_tokens = cut
        outs.append(ask(agent, msgs, f"{word} cut", reset))
    agent.max_tokens = 40
    outs.append(ask(agent, msgs, "now a long one", reset))
    return outs


def twice(agent, reset):
    msgs = sys_msgs() + [{"role": "user", "content": "hello twice"}]
    return [gen(agent, msgs, reset), gen(agent, msgs, reset)]


def failing(side, at):
    def scenario(agent, reset):
        model = agent.model if side == "main" else agent.draft_model
        msgs = sys_msgs()
        outs = [ask(agent, msgs, "before the failure", reset)]
        model.fail_on_call = model.calls + at  # lands inside the next generation, after some verify rounds
        try:
            outs.append(ask(agent, msgs, "this one fails", reset))
            outs.append({"reply": "NO ERROR", "gen": None})
        except RuntimeError:
            outs.append({"reply": "EXC", "gen": None})
        outs.append(ask(agent, msgs, "after the failure", reset))
        return outs
    return scenario


def test_common_prefix():
    assert common_prefix([], []) == 0
    assert common_prefix([1, 2], []) == 0
    assert common_prefix([], [1, 2]) == 0
    assert common_prefix([1, 2, 3], [1, 2, 3]) == 3
    assert common_prefix([1, 2], [1, 2, 3]) == 2
    assert common_prefix([1, 2, 3], [1, 2]) == 2
    assert common_prefix([9, 2, 3], [1, 2, 3]) == 0
    assert common_prefix([1, 2, 9, 4], [1, 2, 3, 4]) == 2


def test_growing_chat_reuses_cache():
    cached, got, want, ref = both(growing, max_tokens=30)
    for i in range(1, len(got)):
        cur, full_read = got[i]["gen"], want[i]["gen"]
        assert cur["cached_tokens"] > got[i - 1]["gen"]["cached_tokens"], cur
        assert cur["prompt_tokens"] * 2 < full_read["prompt_tokens"], (cur, full_read)  # only the new turn is read
    assert want[0]["gen"]["cached_tokens"] == len(cached.prefix_ids)  # the reference always starts at the prefix
    assert sum(cached.model.fed) < sum(ref.model.fed), (sum(cached.model.fed), sum(ref.model.fed))  # all model calls


def test_clear_mid_chat():
    cached, got, _, _ = both(clearing)
    # after /clear the new turn diverges from the old chat at its first letter: only the prefix and "U" are kept
    assert got[3]["gen"]["cached_tokens"] == len(cached.prefix_ids) + 1, got[3]["gen"]


def test_eos_inside_drafts():
    cached, _, _, _ = both(growing, eos_every=7, max_tokens=60)
    assert cached.model.world.counts["draft_eos"] > 0, cached.model.world.counts


def test_max_tokens_cut_then_continue():
    _, got, _, _ = both(capped)
    assert all(len(g["reply"]) <= cut for cut, g in enumerate(got[:len(WORDS)], start=1)), got
    assert len(got[-1]["reply"]) > 8, got[-1]  # the chat goes on after the cuts


def test_same_messages_twice():
    _, got, _, _ = both(twice)
    assert got[1]["gen"]["prompt_tokens"] == 1, got[1]["gen"]  # the whole prompt is already cached


def test_exception_midway_main():
    cached, got, _, _ = both(failing("main", 4), max_tokens=40)
    assert [g["reply"] for g in got][1] == "EXC" and got[2]["reply"] != "EXC", got


def test_exception_midway_draft():
    cached, got, _, _ = both(failing("draft", 9), max_tokens=40)
    assert [g["reply"] for g in got][1] == "EXC" and got[2]["reply"] != "EXC", got


def test_every_verify_path_taken():
    cached, _, _, _ = both(growing, max_tokens=60)
    c = cached.model.world.counts
    assert c["accept_all"] > 0 and c["partial"] > 0 and c["reject"] > 0, c
    assert c["draft_agree"] > 0 and c["draft_disagree"] > 0, c


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
