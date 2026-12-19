"""Slash commands a user can send to any chat agent (stdin or the in-game chat bridge).

All backends (mlx engine, spec-dec engine, mlx-lm, bobcat) keep the conversation only in the `messages`
list; the KV caches follow it on every generation (mlx: rolled back to the system prefix; spec-dec: trimmed to
where the new prompt stops matching). So editing `messages` in place is all a command needs to do.
"""

CLEARED = "(context cleared)"


def handle_command(text, messages):
    """If `text` is a known slash command, apply it to `messages` (in place) and return a short reply
    for the user; else return None (the text is a normal message)."""
    cmd = text.strip().lower()
    if cmd == "/clear":
        keep = 1 if messages and messages[0].get("role") == "system" else 0
        del messages[keep:]
        return CLEARED
    return None
