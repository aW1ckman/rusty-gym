# Write an environment in Python

You write two functions, `reset` and `step`, and [Numba](https://numba.pydata.org) compiles them. A CartPole written this way runs at about 60% of the speed of the built-in one. Install Numba with the package:

```bash
pip install "rusty-gym[numba]"
```

In this environment, the agent has to repeat the number that it sees:

```python
import numpy as np
from rusty_gym import Batch, Space
from rusty_gym.numba import Environment, integers


def reset(state, rng, settings, observation):
    state.shown = integers(rng, 0, 4)
    observation[0] = state.shown


def step(state, rng, settings, action, observation):
    reward = 1.0 if action == state.shown else 0.0
    state.steps += 1
    state.shown = integers(rng, 0, 4)
    observation[0] = state.shown
    return reward, False, state.steps >= 10  # reward, terminated, truncated


repeat = Environment(
    "Repeat",
    state=[("shown", np.int64), ("steps", np.int64)],
    observation_space=Space.discrete(4),
    action_space=Space.discrete(4),
    reset=reset,
    step=step,
)
batch = Batch(repeat, 1024)
observations = batch.reset(seed=42)
```

`state` lists what one environment remembers, and all of it goes back to zero before each `reset`. `VectorEnv` takes the environment too.

The functions receive:

| Argument | What it is |
|---|---|
| `state` | The fields that you listed, to read and change |
| `rng` | The random generator of this environment |
| `settings` | The values of the settings, which can't be changed here |
| `action` | A whole number, or an array of real numbers for a continuous space |
| `observation` | An array to write into, even for a single number |

Draw random numbers with `uniform(rng, low, high)`, `integers(rng, low, high)` and `normal(rng, mean, deviation)`. NumPy's own wouldn't repeat from a seed.

The functions can use numbers, arrays, loops and most of NumPy, but not other Python libraries. An environment written in Python runs only in the process that defines it, and not on a server.

## Add settings

List the settings in a dataclass with a default for each. The spaces can then be functions of the settings.

This is the same environment. What is new is the dataclass, the argument `settings=Settings`, and `settings.numbers` and `settings.max_steps` where the numbers 4 and 10 stood:

```python
from dataclasses import dataclass

import numpy as np
from rusty_gym import Batch, Space
from rusty_gym.numba import Environment, integers


@dataclass
class Settings:
    numbers: int = 4
    max_steps: int = 10

    def __post_init__(self):
        if self.numbers < 2:
            raise ValueError("numbers must be at least 2")


def reset(state, rng, settings, observation):
    state.shown = integers(rng, 0, settings.numbers)
    observation[0] = state.shown


def step(state, rng, settings, action, observation):
    reward = 1.0 if action == state.shown else 0.0
    state.steps += 1
    state.shown = integers(rng, 0, settings.numbers)
    observation[0] = state.shown
    return reward, False, state.steps >= settings.max_steps


repeat = Environment(
    "Repeat",
    settings=Settings,
    state=[("shown", np.int64), ("steps", np.int64)],
    observation_space=lambda settings: Space.discrete(settings.numbers),
    action_space=lambda settings: Space.discrete(settings.numbers),
    reset=reset,
    step=step,
)
batch = Batch(repeat, 1024, numbers=6)
```

A setting can be an `int`, `float`, `bool` or a tuple of them. Its name can't be that of an argument of `Batch` or `VectorEnv`, such as `count` or `timeout`.

## Test a Python environment

`check_environment` plays a few episodes and raises `RuleError` for the first rule that the environment breaks. Put it in a test:

```py
from rusty_gym.numba import check_environment


def test_repeat():
    check_environment(repeat)
    check_environment(repeat, numbers=6)
```

An observation outside its space gives this, for example:

```text
RuleError: broken rule: every observation stays within its space, and every reward is finite. the first step after build, Discrete(0): part "observation" is 9, which is not below its limit of 4
```

A `Batch` doesn't check this while it steps, so a mistake like that goes unnoticed without a test.

## A grid with several observations

This larger example has an array in its state and two kinds of observation. The agent walks a grid to a gem, and sees the grid and its own column:

```python
from dataclasses import dataclass

import numpy as np
from numba import njit
from rusty_gym import Batch, Space
from rusty_gym.numba import Environment, integers


@dataclass
class Settings:
    size: int = 5
    step_reward: float = -0.01
    max_steps: int | None = None  # follows the size

    def __post_init__(self):
        if not 2 <= self.size <= 32:
            raise ValueError("size must be between 2 and 32")
        if self.max_steps is None:
            self.max_steps = 4 * self.size


def state(settings):
    return [
        ("row", np.int32),
        ("column", np.int32),
        ("steps", np.int32),
        ("grid", np.uint8, (settings.size, settings.size)),
    ]


def observation_space(settings):
    return {
        "grid": Space.byte((settings.size, settings.size), low=0, high=2),
        "column": Space.discrete(settings.size),
    }


@njit
def observe(state, observation):
    rows, columns = observation.grid.shape
    for row in range(rows):
        for column in range(columns):
            observation.grid[row, column] = state.grid[row, column]
    observation.grid[state.row, state.column] = 1
    observation.column[0] = state.column


def reset(state, rng, settings, observation):
    gem = integers(rng, 1, settings.size**2)
    state.grid[gem // settings.size, gem % settings.size] = 2
    observe(state, observation)


def step(state, rng, settings, action, observation):
    row = state.row + (1, 0, -1, 0)[action]
    column = state.column + (0, 1, 0, -1)[action]
    if 0 <= row < settings.size and 0 <= column < settings.size:
        state.row, state.column = row, column
    state.steps += 1
    found = state.grid[state.row, state.column] == 2
    observe(state, observation)
    reward = 1.0 if found else settings.step_reward
    return reward, found, state.steps >= settings.max_steps


gem_grid = Environment(
    "GemGrid",
    settings=Settings,
    state=state,
    observation_space=observation_space,
    action_space=Space.discrete(4),
    reset=reset,
    step=step,
)
batch = Batch(gem_grid, 1024, size=8)
observations = batch.reset(seed=42)
print(observations["grid"].shape, observations["column"].shape)  # (1024, 8, 8) (1024,)
```

What is new here:

- `state` is a function of the settings, because the size of the grid is a setting.
- A dictionary of spaces gives `observation` one array for each part, by name. There can be up to 16 parts.
- `max_steps` follows `size` unless it is given. Allow `None` and fill it in with `__post_init__`.
- A helper such as `observe` needs `@njit`, so that the compiled functions can call it.

Copy arrays with loops, as `observe` does. They compile faster than `observation.grid[:] = state.grid`, and ran faster too when we measured it.

The first batch waits while Numba compiles, usually for under a second. Another `size` compiles again, because it changes the shape of the arrays. Other rewards don't.

## When your environment fails

| Message | What to do |
|---|---|
| `TypeError: cannot compile step of "Repeat"` | Numba can't compile something in `step`. The rest of the message says what |
| `RuntimeError: the step function of "Repeat" raised an exception` | Python printed the exception above it. Correct it and open a new batch |
| `IndexError: index is out of bounds`, printed above that | An index lies outside an array |
| `RuleError: broken rule: the same seed and actions repeat an episode exactly` | Draw random numbers from `rng`, and not from `np.random` |
| `TypeError: no setting "number"; use numbers` | Correct the name of the setting |
| `ValueError: address is not supported for Python environments` | Leave out `address`, or [write it in Rust](rust-environments.md) to serve it |

> **Warning:** an endless loop in `reset` or `step` can't be stopped with Ctrl-C. You have to end the process.
