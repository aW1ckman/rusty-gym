# Python environments

Status: approved, not built.

A Python user can write an environment as ordinary functions and step it in batches in the same process, without Rust or a server. Numba compiles the functions, and Rust's batch loop calls the result directly. In a prototype, a CartPole written this way ran at about 70 to 80% of the speed of the built-in one.

## Scope

The compiled environments work with `Batch`, `VectorEnv` and a checker for authors' tests. The design leaves out the following, and [Room for later changes](#room-for-later-changes) says where each would fit.

- Serving a Python environment to other programs
- Environments that call ordinary Python code, such as a library that Numba cannot compile
- Whole batches that plug in, such as Atari
- Settings that differ within a batch, action masks and rendering

## Structure

```mermaid
flowchart LR
    trainer["Training code"]

    subgraph author["Written by the author, in Python"]
        functions["reset and step"]
        parts["Settings, state<br/>and spaces"]
    end

    subgraph python["rusty_gym Python package"]
        environment["Environment<br/>rusty_gym.numba"]
        batch["Batch or VectorEnv"]
        compiled["Compiled environment<br/>calls the code by address"]
    end

    subgraph library["rusty-gym library"]
        loop["BatchEnv<br/>restarts, totals, checks"]
    end

    functions --> environment
    parts --> environment
    environment -->|"passed to"| batch
    trainer --> batch
    batch --> loop
    loop -->|"steps each one"| compiled
    environment -->|"compiled by Numba"| compiled
```

| Part | File | Purpose |
|---|---|---|
| `Environment`, `uniform`, `integers`, `normal` | `python/py/rusty_gym/numba.py` | What an author uses, and the step that compiles it |
| Compiled environment | `python/src/compiled.rs` | Implements the Rust `Environment` trait by calling compiled code. Holds all the unsafe code |
| `Space.real`, `Space.byte`, `Space.discrete` | `python/src/spaces.rs` | Let Python create a space, which it can only read today |
| `Dynamic` | `src/core/layout.rs` | An observation and action whose types are known only at run time |
| `check_environment` | `src/envs/check.rs`, `python/src/lib.rs` | Runs the shared rules on a compiled environment |

Numba is an optional extra, installed with `rusty-gym[numba]`. Only `rusty_gym.numba` imports it, as `rusty_gym.gymnasium` does with Gymnasium.

## Writing an environment

In this example the agent walks a grid to a gem, and sees the grid and its own column.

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
```

It then goes where the name of a built-in environment would.

```python
batch = Batch(gem_grid, 1024, size=8)
observations = batch.reset(seed=42)  # {"grid": (1024, 8, 8), "column": (1024,)}
```

`VectorEnv(gem_grid, 1024, size=8)` works too. Nothing is registered, just as a Rust caller passes a config and not a name. A Python environment has no server yet, so passing `address` with one raises `ValueError`.

| Argument | What it is |
|---|---|
| `settings` | An optional dataclass with a default for every field |
| `state` | The fields that one environment remembers, as a NumPy structured type |
| `observation_space`, `action_space` | A `Space`, or for observations a dictionary of them |
| `reset`, `step` | The functions that Numba compiles |
| `version` | 1 unless given, and shown as `batch.env_version` |

`state` and the two spaces can also be functions of the settings, as above. Those functions and the dataclass run as ordinary Python when a batch opens, so they can use any library.

The compiled functions receive these arguments.

- `state` has the declared fields, which the function reads and changes.
- `rng` is the environment's own random generator, for `uniform`, `integers` and `normal`.
- `settings` has the values in use. Writing to one is an error when the code compiles.
- `action` is a whole number, or an array of real numbers for a continuous space.
- `observation` is an array to write into, or has one array for each part by name. A discrete part is an array of one value.

`step` returns the reward, `terminated` and `truncated`.

### Why plain functions

The main alternative is a class with `reset` and `step` methods, as in Gymnasium. Numba compiles functions. Its own support for classes manages each instance in memory by itself, so Rust could not hold the state as a plain block of bytes. Methods could be static, but the class would never have an instance and `self` would never work. Plain functions show what really runs. Reconsider if authors find the list of arguments awkward, because a class could be turned into the same `Environment`.

### Settings

A field can be an `int`, `float`, `bool` or a tuple of them, with `None` allowed for a value that follows another setting. The annotation decides the type. A misspelt name or a wrong type raises `TypeError`, as it does for a built-in environment, before the dataclass is created. `__post_init__` checks the values and fills in what follows from others, so it does the work of `check` and `resolved` in Rust. Real numbers become `float32`, as they are in Rust, and `batch.settings` shows every value in use.

## What the library does for the author

Some rules in [the environments design](environments.md) are easy to break, so the library keeps them itself.

| Rule | How it is kept |
|---|---|
| A seed repeats an episode | Rust seeds the generator before it calls `reset`, which never sees a seed |
| `reset` restores every field | The library sets the whole state to zero before each `reset`. A field left over from the last episode gave the prototype's grids a second gem |
| A step after the end is an error | The library remembers that the episode ended, and never calls `step` |
| An invalid action is an error | It is refused before `step` runs |

The generator is Xoshiro256++, as in Rust, with its four numbers held beside the state. Compiled code could use NumPy's `np.random`, but Numba keeps one generator for each thread and not for each environment, so a seed would not repeat an episode. `check_environment` finds that mistake. A NumPy `Generator` cannot pass from Rust into compiled code.

## Where the loop runs

Rust keeps the batch loop. `BatchEnv` steps compiled environments as it steps the built-in ones, so restarts, episode totals and the clamping of continuous actions exist once and behave the same.

The Rust types of an environment's actions and observations are fixed when Rust is compiled, and a Python environment's types are known only when it opens. `Dynamic` fills that gap. It is another layout beside `Array` and `Discrete`, which stores each part by the type its space names and lends one row at a time. The client for a server already keeps such a store for its replies, so that one moves to `src/core/layout.rs` and both use it.

The main alternative compiles the whole loop with Numba and leaves Rust out. It needs no unsafe code and no new layout. It was no faster, as [Measured cost](#measured-cost) shows, and it needs a second copy of every rule about restarts and totals. A server written in Rust could not run it either. Reconsider if a real environment loses much more than CartPole does to the call for each step.

## Mistakes in the author's code

| Mistake | Result |
|---|---|
| Code that Numba cannot compile | `TypeError` when the batch opens, with Numba's message |
| A space or state that is not valid | `ValueError` when the batch opens |
| An exception in `reset` or `step` | `RuntimeError`, and the batch ends |
| An index outside an array | The same, because bounds checks are always on |
| An observation outside its space | Not noticed by `Batch`, and found by `check_environment` |
| An endless loop | The call never returns, and Ctrl+C does not stop it |

An exception cannot pass from compiled code through Rust. Numba prints it instead, with the author's message and line, and returns early. Rust sees that the function did not finish and stops the loop. The batch then raises `RuntimeError`, which names the environment and points to the message above it, and every later call raises the same error. In Rust this is a new case of `BatchError`, `EnvironmentFailed`. It is needed because the present answer is a panic, which suits a fault in the library and not one in a user's script.

Bounds checks cannot be switched off. They cost little in the measurements, and without them a wrong index damages memory without an error. A helper with its own `@njit`, such as `observe`, would not have them by default. The library therefore switches them on for everything that Numba compiles while a batch opens, and compiles again any helper that ran before that.

A value too large for a byte wraps round without an error, so 300 becomes 44. The checker cannot see this when the result lies within the space.

## Testing an environment

```python
from rusty_gym.numba import check_environment

check_environment(gem_grid)
check_environment(gem_grid, size=12)
```

It runs the same rules as `check_environment` in Rust and on the compiled code, and raises `RuleError`, a kind of `AssertionError`, for the first one broken. The rules in `check.rs` take a config today. They are split so that most need only a way to build an environment. Those about settings and the size of messages stay with configs, because this design sends nothing to a server.

`reset` and `step` are ordinary functions, so an author can also call them in a debugger with a NumPy record as the state.

## When code is compiled

Code is compiled when the first batch opens, and never on import. The `Environment` keeps the result for as long as the process runs.

A different number of environments, restart mode or value of a setting uses the same code. A setting that changes the shape of the state or of a space compiles it again, because fixed shapes let the compiler produce faster code. In the prototype this took 0.4 to 1.3 seconds, or up to 3 seconds for the first one in a process. Opening the example again with other rewards took 1 ms.

Numba can also keep compiled code on disk. That saved about 0.1 seconds in a test and can leave old code in use after a helper in another file changes, so it is not used.

## Memory and threads

- Each batch owns the state of its environments and a copy of the settings, and Rust frees both when it closes.
- The compiled code stays in memory while the `Environment` or any batch that uses it exists.
- Opening a batch compiles under one lock, because Numba's compiler is not meant for two threads at once.
- Stepping releases Python's lock, so two batches can step at the same time on two threads. In the prototype, an exception was reported safely from another Python thread and from a thread that Rust started.

## Measured cost

These are median microseconds for one step of a whole batch of CartPoles from Python, with 4 real observations and bounds checks on. They come from a prototype with Numba 0.68.1 and Python 3.13 on one Linux machine (WSL2), and differences of less than about 15% are noise.

| Environments | Built-in, Rust | Compiled, Rust loop | Compiled, all in Numba |
|---|---|---|---|
| 1 | 1.1 | 1.0 | 2.9 |
| 256 | 5.3 | 7.1 | 7.7 |
| 4,096 | 80 | 100 | 95 |
| 32,768 | 563 | 800 | 731 |

The example above, with a grid of 8 by 8, took about 200 µs for 4,096 environments. Copying the grid with `observation.grid[:] = state.grid` in place of the loops took about 240 µs and twice as long to compile, so the guide for authors should recommend loops.

## Changes to the rest of the project

- `src/core/layout.rs` gains `Dynamic`, and `Layout::store` receives the spaces and not only their lengths.
- `src/core/batch.rs` gains `BatchError::EnvironmentFailed`.
- `src/envs/check.rs` is split as above.
- [The environments design](environments.md) and [the Python design](python.md) stop listing Python environments as left out, and point here.

The messages, the server, the built-in environments and their episodes stay the same.

## Build order

1. `Dynamic`, the shared store, `EnvironmentFailed` and the split checker, all in Rust and tested there with an environment that uses `Dynamic`
2. `Space` constructors, `python/src/compiled.rs` and `rusty_gym.numba`, with `Batch` and `VectorEnv` accepting an `Environment`
3. `check_environment` in Python, the README section and the changes to the other designs

## Testing

- The example above, run from the documents, and an environment with continuous actions
- The same seed and actions give the same episodes, in both restart modes and with other batches open
- Restarts and totals match those of a built-in environment with the same rules
- An exception and a wrong index in `reset` and in `step`, on the first call, during a restart and on a second thread, each followed by a later call
- Every row of the table of mistakes except the endless loop
- `check_environment` on environments that each break one rule on purpose, including one that uses `np.random`
- Other values of settings that do not compile again, and other shapes that do
- A batch that still steps after its `Environment` is deleted
- An import of `rusty_gym` without Numba installed

## Room for later changes

| Later change | Where it fits |
|---|---|
| Serving a Python environment | A registry entry that builds the same batch. The loop already runs without Python's lock. The entry type must become public, and the server needs a refusal for `EnvironmentFailed` |
| Descriptions of settings | Metadata on the fields of the dataclass, once something lists Python environments |
| Whole batches, such as Atari | They implement `Batch` themselves. `Dynamic`'s store gives them somewhere to keep observations, but creating `Observations` must still be opened to other crates |
| Settings that differ within a batch | Each environment points to its own settings and not to a shared copy, and the author's code does not change |
| Python that Numba cannot compile | The same calls by address can reach an ordinary Python function. An empty one took about 1,500 µs for 4,096 environments, so it would suit only costly environments |
