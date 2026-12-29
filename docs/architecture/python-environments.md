# Python environments

Status: built.

A Python user can write an environment as ordinary functions and step it in batches in the same process, without Rust or a server. Numba compiles the functions, and Rust's batch loop calls the result directly. A CartPole written this way runs at about 60% of the speed of the built-in one.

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
| `Environment`, `uniform`, `integers`, `normal`, `check_environment` | `python/py/rusty_gym/numba.py` | What an author uses, and the step that compiles it |
| Compiled environment | `python/src/compiled.rs` | Implements the Rust `Environment` trait by calling compiled code. Holds all the unsafe code |
| `Space.real`, `Space.byte`, `Space.discrete` | `python/src/spaces.rs` | Let Python create a space |
| `Dynamic` | `src/core/layout.rs` | An observation and action whose types are known only at run time |
| `check_built_environment` | `src/envs/check.rs` | Runs the shared rules on an environment that has no config |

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

`VectorEnv(gem_grid, 1024, size=8)` works too. Nothing is registered, just as a Rust caller passes a config and not a name. A server cannot hold a Python environment, so passing `address` with one raises `ValueError`.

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
- `rng` is the environment's own random generator, for `uniform`, `integers` and `normal`. The first two draw from `low` up to but not including `high`.
- `settings` has the values in use. Writing to one is an error when the code compiles.
- `action` is a whole number, or an array of real numbers for a continuous space.
- `observation` is an array to write into, or has one array for each part by name. A discrete part is an array of one value. There can be 16 parts. A dictionary with one part still gives `observation` that part by name, but `Batch` returns a plain array, as it does for every environment with one part.

`step` returns the reward, `terminated` and `truncated`.

### Why plain functions

The main alternative is a class with `reset` and `step` methods, as in Gymnasium. Numba compiles functions. Its own support for classes manages each instance in memory by itself, so Rust could not hold the state as a plain block of bytes. Methods could be static, but the class would never have an instance and `self` would never work. Plain functions show what really runs. Reconsider if authors find the list of arguments awkward, because a class could be turned into the same `Environment`.

### Settings

A field can be an `int`, `float`, `bool` or a tuple of them, with `None` allowed for a value that follows another setting. The annotation decides the type. A field cannot have the name of an argument of `Batch` or `VectorEnv`, such as `count` or `timeout`. A misspelt name or a wrong type raises `TypeError`, as it does for a built-in environment, before the dataclass is created. `__post_init__` checks the values and fills in what follows from others, so it does the work of `check` and `resolved` in Rust. Real numbers are rounded to `float32`, as they are in Rust, before `__post_init__` and the functions of the settings see them, so 0.1 arrives there as 0.10000000149. `batch.settings` shows every value in use.

## What the library does for the author

Some rules in [the environments design](environments.md) are easy to break, so the library keeps them itself.

| Rule | How it is kept |
|---|---|
| A seed repeats an episode | Rust seeds the generator before it calls `reset`, which never sees a seed |
| `reset` restores every field | The library sets the whole state to zero before each `reset`. In a prototype without this, a field left over from the last episode gave some grids a second gem |
| A step after the end is an error | The library remembers that the episode ended, and never calls `step` |
| An invalid action is an error | It is refused before `step` runs |

The generator is Xoshiro256++, as in Rust, with its four numbers held beside the state. Compiled code could use NumPy's `np.random`, but Numba keeps one generator for each thread and not for each environment, so a seed would not repeat an episode. `check_environment` finds that mistake. A NumPy `Generator` cannot pass from Rust into compiled code.

## Where the loop runs

Rust keeps the batch loop. `BatchEnv` steps compiled environments as it steps the built-in ones, so restarts, episode totals and the clamping of continuous actions exist once and behave the same.

The Rust types of an environment's actions and observations are fixed when Rust is compiled, and a Python environment's types are known only when it opens. `Dynamic` fills that gap. It is another layout beside `Array` and `Discrete`, which stores each part by the type its space names and lends one row at a time. The client for a server keeps its replies in the same kind of store.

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

An exception cannot pass from compiled code through Rust. Numba prints it instead, with the author's message and line, and returns early. Rust sees that the function did not finish and stops the loop. The batch then raises `RuntimeError`, which names the environment and points to the message above it, and every later call raises the same error. In Rust this is the `EnvironmentFailed` case of `BatchError`. A built-in environment that fails panics instead, which suits a fault in the library and not one in a user's script.

Bounds checks cannot be switched off. They cost little in the measurements, and without them a wrong index damages memory without an error. A helper with its own `@njit`, such as `observe`, would not have them by default. The library therefore switches them on for everything that Numba compiles while a batch opens, and compiles again any helper that was compiled before that, in this process or in Numba's cache on disk. It catches each one when Numba compiles a call to it, so it does not matter how the author's code refers to it. A helper made with `@cfunc` is the exception, and keeps whatever it was compiled with.

A value too large for a byte wraps round without an error, so 300 becomes 44. The checker cannot see this when the result lies within the space.

## Testing an environment

```python
from rusty_gym.numba import check_environment

check_environment(gem_grid)
check_environment(gem_grid, size=12)
```

It runs the same rules as `check_environment` in Rust, on the compiled code. It raises `RuleError`, a kind of `AssertionError`, for the first one broken. Only the rules about settings and the size of messages are left out, because they need a config and nothing here is sent to a server.

`reset` and `step` can use `print`, and are ordinary functions, so an author can also call them in a debugger with a NumPy record as the state.

The `cfunc` that Rust calls is only a thin wrapper, and `reset` and `step` stay compiled functions of their own. Making them part of the wrapper saved 6 to 10% of the time, but a `print` of a value then ended the process, because Numba gives a `cfunc` no way to reach Python.

## When code is compiled

Code is compiled when the first batch opens, and never on import. The `Environment` keeps the result for as long as the process runs.

A different number of environments, restart mode or value of a setting uses the same code. A setting that changes the shape of the state or of a space compiles it again, because fixed shapes let the compiler produce faster code. The example above takes about 0.5 seconds for each size, and 0.8 for the first one in a process. Opening it again with other rewards takes about a millisecond.

Numba can also keep compiled code on disk. That saved about 0.1 seconds in a test and can leave old code in use after a helper in another file changes, so it is not used.

## Memory and threads

- Each batch owns the state of its environments and a copy of the settings, and Rust frees both when it closes.
- The compiled code stays in memory while the `Environment` or any batch that uses it exists.
- Opening a batch compiles under one lock, because Numba's compiler is not meant for two threads at once.
- Stepping releases Python's lock, so two batches can step at the same time on two threads. An exception is reported safely from any thread, including one that Rust started.

## Measured cost

These are median microseconds for one step of a whole batch of CartPoles from Python, with 4 real observations and bounds checks on. They come from Numba 0.68.1 and Python 3.13 on one Linux machine (WSL2), and differences of less than about 15% are noise. The last column is from a prototype in an earlier session, when the built-in environment took 5.3, 80 and 563 µs for the last three rows.

| Environments | Built-in, Rust | Compiled, Rust loop | Compiled, all in Numba |
|---|---|---|---|
| 1 | 1.0 | 1.0 | 2.9 |
| 256 | 5.7 | 9.3 | 7.7 |
| 4,096 | 69 | 112 | 95 |
| 32,768 | 621 | 1,005 | 731 |

In that session a prototype with the loop in Rust took 7.1, 100 and 800 µs, so neither place for the loop was clearly faster.

The example above, with a grid of 8 by 8, takes about 240 µs for 4,096 environments. Copying the grid with `observation.grid[:] = state.grid` in place of the loops was about a fifth slower in a prototype and took twice as long to compile, so prefer loops.

## Testing

- The example above, run from the documents, and an environment with continuous actions
- The same seed and actions give the same episodes, in both restart modes and with other batches open
- Restarts and totals match those of a built-in environment with the same rules
- An exception and a wrong index in `reset` and in `step`, on the first call, during a restart and on a second thread, each followed by a later call
- Every row of the table of mistakes except the endless loop
- A wrong index in a helper with its own `@njit`, whether new, already used or cached on disk
- `print` and calls to Python in `reset` and `step`
- `check_environment` on environments that each break one rule on purpose, including one that uses `np.random`
- Other values of settings that do not compile again, and other shapes that do
- A batch that still steps after its `Environment` is deleted
- An import of `rusty_gym` without Numba installed

The tests also pass with Python 3.11 and Numba 0.61, the oldest versions supported, and with Python 3.14.

## Room for later changes

| Later change | Where it fits |
|---|---|
| Serving a Python environment | A registry entry that builds the same batch. The loop already runs without Python's lock. The entry type must become public, and the server needs a refusal for `EnvironmentFailed` |
| Descriptions of settings | Metadata on the fields of the dataclass, once something lists Python environments |
| Whole batches, such as Atari | They implement `Batch` themselves. `Dynamic`'s store gives them somewhere to keep observations, but creating `Observations` must still be opened to other crates |
| Settings that differ within a batch | Each environment points to its own settings and not to a shared copy, and the author's code does not change |
| Python that Numba cannot compile | The same calls by address can reach an ordinary Python function. An empty one took about 1,500 µs for 4,096 environments, so it would suit only costly environments |
