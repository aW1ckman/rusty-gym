"""Tests the command `rusty-gym` that the package installs."""

import shutil
import signal
import subprocess
import sys
import sysconfig
from contextlib import contextmanager
from functools import partial

import numpy as np
import pytest
from rusty_gym import Batch

# Its name ends in .exe on Windows.
COMMAND = shutil.which("rusty-gym", path=sysconfig.get_path("scripts"))

# Windows sends Ctrl-C to every program of a console, so the server gets a console of its own with
# this program, which ignores the signal once the server has started. Before that it accepts the
# signal, because Git Bash starts programs with Ctrl-C switched off and the server would inherit that.
STOP_ON_WINDOWS = """
import ctypes, signal, subprocess, sys
kernel32 = ctypes.windll.kernel32
kernel32.SetConsoleCtrlHandler(None, False)
server = subprocess.Popen([sys.argv[1], "127.0.0.1:0"], stdout=subprocess.PIPE, text=True)
assert "listening on" in server.stdout.readline()
kernel32.SetConsoleCtrlHandler(None, True)
kernel32.GenerateConsoleCtrlEvent(signal.CTRL_C_EVENT, 0)
try:
    server.wait(timeout=20)
finally:
    server.kill()
"""


@contextmanager
def running_server(**options):
    server = subprocess.Popen(
        [COMMAND, "127.0.0.1:0"], stdout=subprocess.PIPE, text=True, **options
    )
    try:
        yield server, server.stdout.readline().split()[-1]
    finally:
        server.kill()
        server.communicate()


def play(address):
    with Batch("CartPole", 8, address=address) as batch:
        batch.reset(seed=5)
        steps = [batch.step(np.ones(8, dtype=np.int64)) for _ in range(30)]
        return np.stack([step.observations for step in steps])


def test_command_serves_batches():
    with running_server() as (_, address):
        np.testing.assert_array_equal(play(address), play(None))


# A shell makes programs in the background ignore Ctrl-C, which would pass on from the tests to the
# server. These two therefore set what the server starts with.
@pytest.mark.skipif(sys.platform == "win32", reason="Windows has a test of its own")
def test_ctrl_c_stops_the_command():
    normal = partial(signal.signal, signal.SIGINT, signal.SIG_DFL)
    with running_server(preexec_fn=normal) as (server, _):
        server.send_signal(signal.SIGINT)
        assert server.wait(timeout=20) == -signal.SIGINT


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no signals to ignore")
def test_ignored_ctrl_c_stays_ignored():
    ignored = partial(signal.signal, signal.SIGINT, signal.SIG_IGN)
    with running_server(preexec_fn=ignored) as (server, address):
        server.send_signal(signal.SIGINT)
        np.testing.assert_array_equal(play(address), play(None))


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows needs its own console")
def test_ctrl_c_stops_the_command_on_windows():
    subprocess.run(
        [sys.executable, "-c", STOP_ON_WINDOWS, COMMAND],
        check=True,
        timeout=60,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def test_command_reports_success_and_failure():
    shown = subprocess.run([COMMAND, "--help"], capture_output=True, text=True, timeout=60)
    assert shown.returncode == 0
    assert "rusty-gym [ADDRESS] [OPTIONS]" in shown.stdout

    refused = subprocess.run([COMMAND, "--wrong"], capture_output=True, text=True, timeout=60)
    assert refused.returncode == 1
    assert "unknown option --wrong" in refused.stderr


def test_command_has_logins(tmp_path):
    users = tmp_path / "users.txt"
    added = subprocess.run(
        [COMMAND, "add-user", str(users), "alice"], capture_output=True, text=True, timeout=60
    )
    assert added.returncode == 0, added.stderr
    assert added.stdout.startswith("alice ")
    assert "alice" in users.read_text()
