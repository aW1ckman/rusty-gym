# /// script
# requires-python = ">=3.11"
# dependencies = ["gymnasium==1.4.0", "minigrid", "numpy"]
# ///
"""Records episodes of the original environments, which the Rust tests replay.

Run from this directory with `uv run record.py`. The files are only needed again if the rules
that they cover change.
"""

from importlib.metadata import version

import gymnasium as gym
import numpy as np
from minigrid.envs import DoorKeyEnv, EmptyEnv

SYMBOLS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


class Cells:
    """Writes each kind of cell, which is three numbers, as one letter."""

    def __init__(self):
        self.symbols = {}

    def text(self, cells):
        triples = [tuple(int(value) for value in cell) for cell in cells.reshape(-1, 3)]
        return "".join(self.symbols.setdefault(t, SYMBOLS[len(self.symbols)]) for t in triples)


def grid_lines(env, actions, cells):
    """Plays one episode. Cells are listed column by column, as MiniGrid stores them."""
    core = env.unwrapped
    observation, _ = env.reset(seed=int(actions.integers(2**31)))
    x, y = core.agent_pos
    layout = cells.text(core.grid.encode())
    yield f"episode {core.width} {core.max_steps} {x} {y} {core.agent_dir} {layout}"
    yield f"start {observation['direction']} {cells.text(observation['image'])}"
    ended = False
    while not ended:
        # Moves are more likely than the other actions, so that episodes get somewhere.
        action = int(actions.choice(7, p=[0.16, 0.16, 0.36, 0.12, 0.04, 0.14, 0.02]))
        observation, reward, terminated, truncated, _ = env.step(action)
        ended = terminated or truncated
        yield (
            f"step {action} {reward!r} {int(terminated)} {int(truncated)} "
            f"{observation['direction']} {cells.text(observation['image'])}"
        )


def record_grid(name, make_envs, solved, timed_out):
    """Keeps the first episodes that reach the goal and the first that run out of steps."""
    actions = np.random.default_rng(0)
    cells = Cells()
    kept = []
    for env in make_envs:
        wanted = {"1 0": solved, "0 1": timed_out}
        while any(wanted.values()):
            lines = list(grid_lines(env, actions, cells))
            ending = " ".join(lines[-1].split()[3:5])
            if wanted[ending]:
                wanted[ending] -= 1
                kept += lines
    palette = [f"cell {letter} {a} {b} {c}" for (a, b, c), letter in cells.symbols.items()]
    save(name, f"minigrid {version('minigrid')}", palette + kept)


def record_pendulum():
    """Records single steps, each from its own state, because rounding differs between types."""
    env = gym.make("Pendulum-v1").unwrapped
    generator = np.random.default_rng(0)
    lines = []
    env.reset(seed=0)
    for _ in range(300):
        env.state = np.array([generator.uniform(-7, 7), generator.uniform(-8, 8)])
        torque = np.float32(generator.uniform(-3, 3))
        before = [float(value) for value in env.state]
        observation, reward, *_ = env.step(np.array([torque]))
        after = [float(value) for value in env.state] + [float(value) for value in observation]
        lines.append(" ".join(map(repr, [*before, float(torque), *after, float(reward)])))
    save("pendulum", f"gymnasium {version('gymnasium')}", lines)


def save(name, source, lines):
    with open(f"{name}.txt", "w", newline="\n") as file:
        file.write(f"# Recorded from {source} by record.py\n")
        file.writelines(line + "\n" for line in lines)


record_grid(
    "minigrid_empty",
    [
        EmptyEnv(size=5),
        EmptyEnv(size=8, max_steps=60),
        EmptyEnv(size=6, agent_start_pos=None, max_steps=50),
    ],
    solved=2,
    timed_out=1,
)
record_grid(
    "minigrid_doorkey",
    [DoorKeyEnv(size=5), DoorKeyEnv(size=6, max_steps=150)],
    solved=4,
    timed_out=2,
)
record_pendulum()
