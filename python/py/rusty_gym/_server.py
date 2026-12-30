"""Runs the server as the command `rusty-gym`."""

import signal
import sys

from ._native import run_program


def main() -> None:
    # Python would keep Ctrl-C waiting until the server returns, which it never does.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    sys.exit(0 if run_program(sys.argv[1:]) else 1)
