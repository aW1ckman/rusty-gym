"""Runs the server as the command `rusty-gym`."""

import signal
import sys

from ._native import run_program


def main() -> None:
    # Python would keep Ctrl-C waiting until the server returns, which it never does.
    # A shell may have asked to ignore it, for a server in the background.
    if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    sys.exit(0 if run_program(sys.argv[1:]) else 1)
