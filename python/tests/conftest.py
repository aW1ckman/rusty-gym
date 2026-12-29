import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
# Rust is often installed without being on the path.
CARGO = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo")

GRID_WORLD = {"grid_size": (4, 5), "start_pos": (0, 1), "goal_pos": (3, 4), "max_steps": 20}
SETTINGS = {"GridWorld": GRID_WORLD, "CartPole": {}, "Pong": {}}
CHANGED_SETTINGS = {
    "GridWorld": {"grid_size": (4, 6)},
    "CartPole": {"gravity": 12.0},
    "Pong": {"ball_speed": 0.04},
}


def cargo_run(*args: str) -> list[str]:
    return [CARGO, "run", "--quiet", "--manifest-path", str(ROOT / "Cargo.toml"), *args]


@pytest.fixture
def start_server():
    """Returns a function that starts a server and returns its process and address."""
    servers = []

    def start() -> tuple[subprocess.Popen[str], str]:
        server = subprocess.Popen(cargo_run("--", "127.0.0.1:0"), stdout=subprocess.PIPE, text=True)
        servers.append(server)
        address = server.stdout.readline().split()[-1]
        return server, address

    yield start
    for server in servers:
        server.kill()
        server.communicate()


@pytest.fixture(params=["in-process", "server"])
def address(request, start_server):
    """Runs a test twice, with None and with the address of a server."""
    return None if request.param == "in-process" else start_server()[1]
