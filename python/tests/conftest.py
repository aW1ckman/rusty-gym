import json
import shutil
import subprocess
from functools import cache
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[2]
# Rust is often installed without being on the path.
CARGO = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo")

GRID_WORLD = {"grid_size": (4, 5), "start_pos": (0, 1), "goal_pos": (3, 4), "max_steps": 20}
# The settings of the fixed runs, which reference.rs repeats. The step limits are short, so that
# every environment finishes episodes.
SETTINGS = {
    "GridWorld": GRID_WORLD,
    "CartPole": {},
    "Pong": {},
    "Pendulum": {"max_steps": 50},
    "MiniGridEmpty": {"size": 5, "max_steps": 30},
    "MiniGridDoorKey": {"size": 5, "max_steps": 40},
}
CHANGED_SETTINGS = {
    "GridWorld": {"grid_size": (4, 6)},
    "CartPole": {"gravity": 12.0},
    "Pong": {"ball_speed": 0.04},
    "Pendulum": {"gravity": 12.0},
    "MiniGridEmpty": {"max_steps": 25},
    "MiniGridDoorKey": {"max_steps": 35},
}


def fixed_actions(space, numbers):
    """Turns a whole number for each environment into an action of `space`.

    Continuous values are halves from -2 to 2, which Rust and Python both hold exactly.
    reference.rs does the same.
    """
    if space.kind == "discrete":
        return numbers % space.n
    columns = numbers[:, None] + np.arange(space.shape[0])
    return ((columns % 9 - 4) * 0.5).astype(np.float32)


def parts(observations):
    """Returns the arrays of an observation in order, whether it has one part or several."""
    return list(observations.values()) if isinstance(observations, dict) else [observations]


def assert_same_observations(actual, expected):
    """Fails unless two observations have the same parts with the same values."""
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert list(actual) == list(expected)
    for one, other in zip(parts(actual), parts(expected), strict=True):
        np.testing.assert_array_equal(one, other)


@cache
def programs() -> dict[str, str]:
    """Builds the servers and the reference program, and returns the path of each by name.

    They use the release profile, as the package does, because results are only sure to repeat
    exactly within one build. Tests start them directly, because on Windows `cargo run` stays
    between the test and the program, so killing it need not stop the program at once.
    """
    command = [
        CARGO,
        "build",
        "--quiet",
        "--release",
        "--features",
        "tls",
        "--message-format",
        "json",
    ]
    command += ["--manifest-path", str(ROOT / "Cargo.toml")]
    command += [
        "--bin",
        "rusty-gym",
        "--example",
        "python_reference",
        "--example",
        "python_custom_server",
    ]
    output = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
    messages = [json.loads(line) for line in output.splitlines()]
    return {
        message["target"]["name"]: message["executable"]
        for message in messages
        if message.get("executable")
    }


def run_reference_program(*args: str) -> bytes:
    """Runs reference.rs with `args` and returns the bytes it prints."""
    command = [programs()["python_reference"], *args]
    return subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout


@pytest.fixture
def start_server():
    """Returns a function that starts a server and returns its process and address."""
    servers = []

    def start(program: str = "rusty-gym", *args: str) -> tuple[subprocess.Popen[str], str]:
        command = [programs()[program], "127.0.0.1:0", *args]
        server = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
        servers.append(server)
        address = server.stdout.readline().split()[-1]
        return server, address

    yield start
    for server in servers:
        server.kill()
        server.communicate()


@pytest.fixture
def custom_address(start_server):
    """Starts the custom-environment server and returns its address."""
    return start_server("python_custom_server")[1]


@pytest.fixture(params=["in-process", "server"])
def address(request, start_server):
    """Runs a test twice, with None and with the address of a server."""
    return None if request.param == "in-process" else start_server()[1]
