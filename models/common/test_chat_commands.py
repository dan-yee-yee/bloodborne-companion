import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat_commands import CLEARED, handle_command  # noqa: E402


def convo():
    return [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"}, {"role": "tool", "content": "{}"}]


def test_clear_keeps_system_prompt():
    m = convo()
    ident = id(m)
    assert handle_command(" /CLEAR ", m) == CLEARED
    assert m == [{"role": "system", "content": "sys"}] and id(m) == ident  # in place: run() holds this list


def test_clear_without_system():
    m = convo()[1:]
    assert handle_command("/clear", m) == CLEARED and m == []


def test_normal_text_untouched():
    m = convo()
    for t in ("hello", "/clearly", "clear", "/unknown"):
        assert handle_command(t, m) is None
    assert m == convo()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
