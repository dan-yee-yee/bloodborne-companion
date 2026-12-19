#!/usr/bin/env python3
"""Push-to-talk voice input for the game companion.

mic -> Whisper (mlx-whisper, base) -> text -> one line in chat_in.jsonl (the same file the in-game
chat bridge already reads), so the LLM side needs no change.

  python tools/voice/voice.py                 # loop: Enter = start, Enter = stop, text is sent
  python tools/voice/voice.py --dry           # print the text, do not send
  python tools/voice/voice.py --file x.wav    # transcribe a 16 kHz mono 16-bit wav instead of the mic
  python tools/voice/voice.py --daemon        # in-game Mic button: listens for presses, see below
  python tools/voice/voice.py --terms         # print the Whisper prompt built from terms.txt

--daemon: the game appends commands to <chat-dir>/voice_cmd.jsonl:
  {"cmd":"toggle"}  Mic button, or the voice key in toggle mode: start if idle, else stop
  {"cmd":"start"}   voice key down (hold mode, bbport.ini voice_key/voice_mode): ignored if listening
  {"cmd":"stop"}    voice key up: ignored if idle
Stop = stop recording, transcribe, write the text to chat_in.jsonl (the model answers as for typed
text) and to chat_out.jsonl as a "user" line (so the panel shows "you: ...").
Button state goes to chat_out.jsonl as {"role":"voice","text":"listening|transcribing|"}.

Game names: Whisper gets `initial_prompt` = terms.txt, which biases it toward those spellings.
Needs (not in the repo's venv until installed): pip install mlx-whisper sounddevice
"""
import argparse
import json
import os
import sys
import time
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DEFAULT_TERMS = os.path.join(HERE, "terms.txt")
def _main_checkout():
    """Root of the main checkout even when this file runs from a git worktree (the game's chat dir lives there)."""
    import subprocess
    try:
        common = subprocess.run(["git", "-C", REPO, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
        return os.path.dirname(common)
    except (OSError, subprocess.CalledProcessError):
        return REPO


DEFAULT_CHAT_DIR = os.environ.get("BB_CHAT_DIR") or os.path.join(_main_checkout(), "bloodborne_mac_port", "out", "macdata", "chat")
DEFAULT_MODEL = "mlx-community/whisper-base-mlx"  # UNVERIFIED repo id: check on first run
RATE = 16000
PROMPT_CHARS = 700  # Whisper keeps ~224 prompt tokens; ~3 chars/token for names, stay under


def load_terms(path=DEFAULT_TERMS):
    """Terms from the file: blank lines and # comments skipped, duplicates dropped, order kept."""
    seen, out = set(), []
    with open(path, encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if t and not t.startswith("#") and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
    return out


def build_prompt(terms, limit=PROMPT_CHARS):
    """'Bloodborne. A, B, C.' cut at `limit` chars on a whole-term boundary (earlier terms win)."""
    head = "Bloodborne game terms: "
    out, size = [], len(head) + 1
    for t in terms:
        size += len(t) + 2
        if size > limit:
            break
        out.append(t)
    return head + ", ".join(out) + "."


def send(text, chat_dir=DEFAULT_CHAT_DIR):
    """Append one chat line. Returns False (writes nothing) for empty text."""
    text = (text or "").strip()
    if not text:
        return False
    os.makedirs(chat_dir, exist_ok=True)
    with open(os.path.join(chat_dir, "chat_in.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"role": "user", "text": text, "t_sent": round(time.time(), 3)}) + "\n")  # t_sent: chat bridge logs queue delay
    return True


def read_wav(path):
    """16 kHz mono 16-bit wav -> float32 numpy array in [-1, 1]."""
    import numpy as np
    with wave.open(path, "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            sys.exit(f"{path}: need 16 kHz mono 16-bit wav")
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0


def np_silence(seconds=1):
    import numpy as np
    return np.zeros(RATE * seconds, dtype="float32")


def record(wait_start=True):
    """Enter to start (skipped if wait_start=False), Enter to stop. Returns float32 mono 16 kHz audio."""
    import numpy as np
    import sounddevice as sd
    chunks = []
    if wait_start:
        input("[Enter] to talk... ")
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", callback=lambda d, *_: chunks.append(d.copy())):
        input("recording, [Enter] to stop... ")
    return np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, dtype="float32")


def transcribe(audio, prompt, model=DEFAULT_MODEL):
    import mlx_whisper
    r = mlx_whisper.transcribe(audio, path_or_hf_repo=model, language="en", initial_prompt=prompt,
                               condition_on_previous_text=False)
    return r["text"].strip()


def out_line(role, text, chat_dir=DEFAULT_CHAT_DIR):
    """Append one {"role","text"} line to chat_out.jsonl (what the in-game panel tails)."""
    os.makedirs(chat_dir, exist_ok=True)
    with open(os.path.join(chat_dir, "chat_out.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"role": role, "text": text}) + "\n")


class MicRecorder:
    """Non-blocking recorder: start() ... stop() -> float32 mono 16 kHz audio."""

    def start(self):
        import sounddevice as sd
        # PortAudio lists devices once at init: reload so a mic switched since (AirPods -> USB)
        # is used instead of failing with PaErrorCode -9986.
        sd._terminate()
        sd._initialize()
        self.chunks = []
        self.stream = sd.InputStream(samplerate=RATE, channels=1, dtype="float32",
                                     callback=lambda d, *_: self.chunks.append(d.copy()))
        self.stream.start()

    def stop(self):
        import numpy as np
        self.stream.stop()
        self.stream.close()
        return np.concatenate(self.chunks)[:, 0] if self.chunks else np.zeros(0, dtype="float32")


class Daemon:
    """The Mic button's other half. `recorder` and `transcriber` are injected (tests use fakes)."""

    def __init__(self, chat_dir, recorder, transcriber, speed_path=None):
        self.chat_dir, self.recorder, self.transcriber = chat_dir, recorder, transcriber
        self.speed_path = speed_path  # None = timing log off
        self.listening = False

    def log_speed(self, **rec):
        if self.speed_path:
            with open(self.speed_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    def state(self, text):
        out_line("voice", text, self.chat_dir)

    def toggle(self):
        """One button press. Returns the text sent to the model, or None."""
        return self.stop() if self.listening else self.start()

    def start(self):
        """Start recording unless already listening. Returns None."""
        if not self.listening:
            try:
                self.recorder.start()
            except Exception as e:  # mic missing/busy: report it, keep the daemon alive
                self.state("")
                out_line("assistant", f"(voice: cannot open the mic: {e})", self.chat_dir)
                return None
            self.listening = True
            self.state("listening")
        return None

    def stop(self):
        """Stop, transcribe and send if listening. Returns the text sent to the model, or None."""
        if not self.listening:
            return None
        t_stop = time.time()
        audio = self.recorder.stop()
        t_rec = time.time()
        self.listening = False
        if len(audio) and max(abs(float(x)) for x in audio[:: max(1, len(audio) // 2000)]) == 0.0:
            self.state("")  # macOS hands a process without mic permission pure silence
            out_line("assistant", "(voice: the mic gave silence; allow microphone access for the terminal running voice.py)",
                     self.chat_dir)
            return None
        self.state("transcribing")
        t_tr0 = time.time()
        try:
            text = self.transcriber(audio) if len(audio) else ""
        finally:
            self.state("")
        t_tr1 = time.time()
        text = (text or "").strip()
        sent = send(text, self.chat_dir)
        t_sent = time.time()
        self.log_speed(type="voice", t_stop=round(t_stop, 3), recorder_stop_ms=round((t_rec - t_stop) * 1000, 1),
                       audio_s=round(len(audio) / 16000, 2), transcribe_ms=round((t_tr1 - t_tr0) * 1000, 1),
                       send_ms=round((t_sent - t_tr1) * 1000, 1), total_ms=round((t_sent - t_stop) * 1000, 1),
                       chars=len(text), sent=bool(sent), t_sent=round(t_sent, 3))
        if sent:
            out_line("user", text, self.chat_dir)  # shows "you: ..." in the panel
            return text
        return None


def run_daemon(chat_dir, transcriber, speed_path=None):
    cmd_path = os.path.join(chat_dir, "voice_cmd.jsonl")
    os.makedirs(chat_dir, exist_ok=True)
    size = lambda: os.path.getsize(cmd_path) if os.path.exists(cmd_path) else 0  # noqa: E731
    offset = size()  # presses from before this start are ignored
    d = Daemon(chat_dir, MicRecorder(), transcriber, speed_path)
    d.state("")
    print(f"voice daemon ready: Mic button in the in-game chat (F4). cmds: {cmd_path}. Ctrl+C quits", flush=True)
    try:
        while True:
            time.sleep(0.1)
            if size() <= offset:
                continue
            with open(cmd_path, "rb") as f:
                f.seek(offset)
                data = f.read()
            end = data.rfind(b"\n") + 1
            offset += end
            for raw in data[:end].splitlines():
                try:
                    cmd = json.loads(raw).get("cmd")
                except ValueError:
                    continue
                if cmd not in ("toggle", "start", "stop"):
                    continue
                was_listening = d.listening
                text = getattr(d, cmd)()
                if was_listening == d.listening:
                    continue  # start while listening / stop while idle
                print(f"heard: {text!r}" if text is not None else ("listening..." if d.listening else "(nothing heard)"), flush=True)
                if was_listening:
                    offset = max(offset, size())  # presses made while transcribing are dropped
    except KeyboardInterrupt:
        d.state("")
        print("\nbye")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chat-dir", default=DEFAULT_CHAT_DIR)
    ap.add_argument("--terms-file", default=DEFAULT_TERMS)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--file", help="transcribe this wav once instead of using the mic")
    ap.add_argument("--dry", action="store_true", help="print the text, do not send")
    ap.add_argument("--terms", action="store_true", help="print the Whisper prompt and exit")
    ap.add_argument("--speed", metavar="PATH", help="daemon: append per-press timing (JSONL type=voice: transcribe_ms, total_ms) to PATH")
    ap.add_argument("--daemon", action="store_true", help="serve the in-game chat panel's Mic button (see above)")
    a = ap.parse_args(argv)

    prompt = build_prompt(load_terms(a.terms_file))
    if a.terms:
        print(prompt)
        return
    if a.daemon:
        print("[voice] loading Whisper...", flush=True)
        transcribe(np_silence(), prompt, a.model)  # warm-up: download/load now, not on the first press
        run_daemon(a.chat_dir, lambda audio: transcribe(audio, prompt, a.model), a.speed)
        return
    print(f"voice ready ({'dry run' if a.dry else a.chat_dir}); Ctrl+C quits", flush=True)
    while True:
        try:
            audio = read_wav(a.file) if a.file else record()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break
        text = transcribe(audio, prompt, a.model) if len(audio) else ""
        print(f"heard: {text!r}")
        if not a.dry and send(text, a.chat_dir):
            print(f"sent to {a.chat_dir}")
        if a.file:
            break


if __name__ == "__main__":
    main()
