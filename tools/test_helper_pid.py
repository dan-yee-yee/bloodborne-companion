"""Root helpers (bb_read, bb_scan, bb_write) and reader.pid(): accept only the caller's own exact bb-probe."""
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "bbapi"))
import bb_read as R  # noqa: E402
import bb_scan as S  # noqa: E402
import bb_write as W  # noqa: E402
import reader as RD  # noqa: E402

MODS = [R, S, W]
UID, OTHER, PID = 501, 502, 1234


class Out:
    def __init__(self, stdout):
        self.stdout = stdout


def fake_ps(monkeypatch, mod, ps_out, pgrep_out=f"{PID}\n", calls=None):
    """Mock /bin/ps (ps_out) and /usr/bin/pgrep (pgrep_out) as seen by mod.subprocess.run."""
    def run(cmd, **kw):
        if calls is not None:
            calls.append(cmd)
        return Out(pgrep_out if cmd[0] == "/usr/bin/pgrep" else ps_out)
    monkeypatch.setattr(mod.subprocess, "run", run)


def as_user(monkeypatch, mod, uid=UID):
    monkeypatch.setattr(mod.os, "geteuid", lambda: uid)
    monkeypatch.setattr(mod.os, "getuid", lambda: uid)


def as_root(monkeypatch, mod, sudo_uid=str(UID)):
    monkeypatch.setattr(mod.os, "geteuid", lambda: 0)
    monkeypatch.setattr(mod.os, "getuid", lambda: 0)
    if sudo_uid is None:
        monkeypatch.delenv("SUDO_UID", raising=False)
    else:
        monkeypatch.setenv("SUDO_UID", sudo_uid)


def target(mod):
    return mod.pid if mod is W else mod.bb_probe_pid


@pytest.fixture(autouse=True)
def no_pid_arg(monkeypatch):
    for mod in MODS:
        monkeypatch.setattr(mod, "PID_ARG", None)


@pytest.mark.parametrize("mod", MODS)
@pytest.mark.parametrize("comm", ["bb-probe", "/x/y/bb-probe", "/Applications/bb-probe\n"])
def test_accepts_exact_name_same_uid(monkeypatch, mod, comm):
    as_user(monkeypatch, mod)
    fake_ps(monkeypatch, mod, f"{UID} {comm}\n")
    assert target(mod)() == PID


@pytest.mark.parametrize("mod", MODS)
@pytest.mark.parametrize("comm", ["x-bb-probe", "/a/x-bb-probe", "/x/bb-probe-evil", "bb-probe-evil"])
def test_refuses_other_names(monkeypatch, mod, comm):
    as_user(monkeypatch, mod)
    fake_ps(monkeypatch, mod, f"{UID} {comm}\n")
    with pytest.raises(SystemExit, match="refusing"):
        target(mod)()


@pytest.mark.parametrize("mod", MODS)
def test_refuses_other_uid(monkeypatch, mod):
    as_user(monkeypatch, mod)
    fake_ps(monkeypatch, mod, f"{OTHER} bb-probe\n")
    with pytest.raises(SystemExit, match="refusing"):
        target(mod)()


@pytest.mark.parametrize("mod", MODS)
def test_root_uses_sudo_uid(monkeypatch, mod):
    as_root(monkeypatch, mod, sudo_uid=str(UID))
    fake_ps(monkeypatch, mod, f"{UID} /x/bb-probe\n")
    assert target(mod)() == PID


@pytest.mark.parametrize("mod", MODS)
def test_root_without_sudo_uid_refused(monkeypatch, mod):
    as_root(monkeypatch, mod, sudo_uid=None)
    fake_ps(monkeypatch, mod, f"{UID} bb-probe\n")
    with pytest.raises(SystemExit, match="SUDO_UID"):
        target(mod)()


@pytest.mark.parametrize("mod", MODS)
def test_root_with_bad_sudo_uid_refused(monkeypatch, mod):
    as_root(monkeypatch, mod, sudo_uid="abc")
    fake_ps(monkeypatch, mod, f"{UID} bb-probe\n")
    with pytest.raises(SystemExit, match="SUDO_UID"):
        target(mod)()


@pytest.mark.parametrize("mod", MODS)
def test_empty_ps_output_refused(monkeypatch, mod):
    as_user(monkeypatch, mod)
    fake_ps(monkeypatch, mod, "")
    with pytest.raises(SystemExit, match="not running"):
        target(mod)()


@pytest.mark.parametrize("mod", MODS)
def test_default_path_uses_pgrep_with_invoking_uid(monkeypatch, mod):
    as_user(monkeypatch, mod)
    calls = []
    fake_ps(monkeypatch, mod, f"{UID} bb-probe\n", calls=calls)
    target(mod)()
    pg = [c for c in calls if c[0] == "/usr/bin/pgrep"]
    assert pg == [["/usr/bin/pgrep", "-x", "-U", str(UID), "bb-probe"]]


@pytest.mark.parametrize("mod", MODS)
def test_explicit_pid_skips_pgrep(monkeypatch, mod):
    as_user(monkeypatch, mod)
    monkeypatch.setattr(mod, "PID_ARG", 777)
    calls = []
    fake_ps(monkeypatch, mod, f"{UID} bb-probe\n", calls=calls)
    assert target(mod)() == 777
    assert not [c for c in calls if c[0] == "/usr/bin/pgrep"]


def test_bb_write_open_task_rechecks_after_task_for_pid(monkeypatch):
    as_user(monkeypatch, W)
    monkeypatch.setattr(W.libc, "task_for_pid", lambda *a: 0)
    answers = iter([f"{UID} bb-probe\n", f"{OTHER} bb-probe\n"])  # pid() check ok; recheck after task_for_pid sees a reused pid
    monkeypatch.setattr(W.subprocess, "run", lambda cmd, **kw: Out(f"{PID}\n" if cmd[0] == "/usr/bin/pgrep" else next(answers)))
    with pytest.raises(SystemExit, match="owned"):
        W.open_task()


def test_bb_write_open_task_ok(monkeypatch):
    as_user(monkeypatch, W)
    monkeypatch.setattr(W.libc, "task_for_pid", lambda *a: 0)
    fake_ps(monkeypatch, W, f"{UID} bb-probe\n")
    assert W.open_task() == 0  # task_for_pid stub leaves the out-param at its initial 0


# --- tools/bbapi/reader.py pid(): non-root, as the user ---

def test_reader_accepts_own_bb_probe(monkeypatch):
    as_user(monkeypatch, RD)
    monkeypatch.setenv("BB_PID", str(PID))
    monkeypatch.setattr(RD.bbmem, "target_pid", lambda: (PID, False))
    fake_ps(monkeypatch, RD, f"{UID} bb-probe\n")
    assert RD.pid() == PID


@pytest.mark.parametrize("ps_out", [f"{UID} x-bb-probe\n", f"{UID} /x/bb-probe-evil\n", f"{OTHER} bb-probe\n", ""])
def test_reader_refuses_mismatch(monkeypatch, ps_out):
    as_user(monkeypatch, RD)
    monkeypatch.setenv("BB_PID", str(PID))
    monkeypatch.setattr(RD.bbmem, "target_pid", lambda: (PID, False))
    fake_ps(monkeypatch, RD, ps_out)
    assert RD.pid() is None


def test_reader_skips_ps_without_bb_pid(monkeypatch):
    monkeypatch.delenv("BB_PID", raising=False)
    monkeypatch.setattr(RD.bbmem, "target_pid", lambda: (PID, False))
    calls = []
    fake_ps(monkeypatch, RD, "", calls=calls)
    assert RD.pid() == PID and calls == []
