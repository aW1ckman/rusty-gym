# Guide

How to install rusty-gym, step environments from Python or Rust, write your own and run a server.

- [Install](#install)
- [Environments](#environments)
- [Step a batch from Python](#step-a-batch-from-python)
- [Use Gymnasium](#use-gymnasium)
- [Step a batch from Rust](#step-a-batch-from-rust)
- [Restart modes](#restart-modes)
- [Add your own environment in Python](#add-your-own-environment-in-python)
- [Add your own environment in Rust](#add-your-own-environment-in-rust)
- [Train an agent](#train-an-agent)
- [Use a server](#use-a-server)
- [Speed](#speed)
- [Versions](#versions)
- [Leave out MiniGrid](#leave-out-minigrid)

## Install

For Python 3.11 or later, run:

```bash
pip install rusty-gym
```

This works at once on Linux and Windows (x86-64) and on Macs with Apple silicon. Elsewhere, pip builds the package from source, which needs [Rust](https://rustup.rs) and a C compiler.

Two extras add what some sections of this guide need:

```bash
pip install "rusty-gym[gymnasium]"  # VectorEnv, for Gymnasium training code
pip install "rusty-gym[numba]"      # environments written in Python
```

For a Rust project, run:

```bash
cargo add rusty-gym
```

Add `--features tls` if you connect to a server that asks for a login.

### Install the newest code

To try changes that aren't released yet, install from GitHub. For Python, this needs Rust and a C compiler:

```bash
pip install "rusty-gym[gymnasium] @ git+https://github.com/aW1ckman/rusty-gym"
```

For Rust:

```bash
cargo add rusty-gym --git https://github.com/aW1ckman/rusty-gym
```

## Environments

| Name | Task | Actions | Observation |
|---|---|---|---|
| `CartPole` | Balance a pole on a cart | 2 | 4 numbers |
| `GridWorld` | Walk a grid to a goal | 4 | 2 numbers |
| `Pong` | Beat a scripted opponent | 3 | 6 numbers |
| `Pendulum` | Swing a pendulum upright | 1 real number | 3 numbers |
| `MiniGridEmpty` | Cross a room to a goal, seeing only what is ahead | 7 | `image` of 7 by 7 by 3 bytes, and `direction` |
| `MiniGridDoorKey` | Find a key and open a door on the way | 7 | The same |

[Built-in environments](environments.md) explains every action, observation and setting.

### Change the settings

Rewards, physics, sizes and step limits are all settings with a default, so name only what you want to change. In Python, pass them as keywords:

```python
from rusty_gym import Batch

batch = Batch("Pong", 1024, hit_reward=0.0, opponent_reaction=0.6)
print(batch.settings["hit_reward"], batch.settings["max_steps"])  # 0.0 1000
```

`batch.settings` holds every setting in use, so you can record it and open the same batch again with `Batch("Pong", 1024, **settings)`.

In Rust, fill in the rest with `..Default::default()`:

```rust
use rusty_gym::envs::pong::PongConfig;
use rusty_gym::envs::spec::BatchSpec;

let spec = BatchSpec::new(
    PongConfig {
        hit_reward: 0.0,
        opponent_reaction: 0.6,
        ..Default::default()
    },
    1024,
);
```

The settings apply to every environment in the batch, and can't change while it is open. A wrong one is refused with a message that says what is allowed:

```text
ValueError: ball_size must be above 0 and below 0.5
```

## Step a batch from Python

A `Batch` steps many copies of an environment with one call. It takes and returns NumPy arrays with one row for each environment:

```python
import numpy as np
from rusty_gym import Batch

batch = Batch("CartPole", 1024)
observations = batch.reset(seed=42)  # shape (1024, 4)
for _ in range(500):
    actions = (observations[:, 2] > 0).astype(np.int64)  # push towards the lean
    step = batch.step(actions)
    observations = step.observations
```

The same seed and actions repeat the same episodes. Without a seed, each run differs.

A step returns these fields:

| Field | Holds |
|---|---|
| `observations` | What each environment shows after the step |
| `rewards` | The reward of each environment |
| `terminated` | Whether the episode ended by the rules |
| `truncated` | Whether it reached its step limit |
| `final_indices` | Which environments finished an episode in this step |
| `final_observations` | The last observation of each finished episode |
| `final_returns`, `final_lengths` | The total reward and the number of steps of each finished episode |

### Measure finished episodes

A finished environment restarts by itself, so you never call `reset` in the loop. The `final_` fields have one row for each episode that finished in the step:

```python
import numpy as np
from rusty_gym import Batch

batch = Batch("CartPole", 1024)
batch.reset(seed=42)
lengths = []
for _ in range(100):
    step = batch.step(np.ones(1024, dtype=np.int64))
    lengths.extend(step.final_lengths)
print(f"{len(lengths)} episodes, {np.mean(lengths):.1f} steps on average")
```

```text
10412 episodes, 9.4 steps on average
```

When an episode ends, `observations` already holds the start of the next one. Use `final_observations` to estimate the value of an episode that was cut off by its step limit. If `terminated` and `truncated` are both true, the episode ended by the rules, so check `terminated` first.

[Restart modes](#restart-modes) shows how to restart one step later instead.

### Observations with several parts

An environment with several kinds of observation returns a dictionary of arrays:

```python
import numpy as np
from rusty_gym import Batch

batch = Batch("MiniGridDoorKey", 256, size=6)
observations = batch.reset(seed=1)
print(observations["image"].shape, observations["direction"].shape)  # (256, 7, 7, 3) (256,)
step = batch.step(np.full(256, 2))  # every agent moves forward
```

### Pass continuous actions

Pendulum takes real numbers, in an array with one row for each environment:

```python
import numpy as np
from rusty_gym import Batch

batch = Batch("Pendulum", 256)
batch.reset(seed=1)
torques = np.random.normal(size=(256, 1))
step = batch.step(torques)
```

A value beyond the limits counts as the nearest limit. `batch.action_space` holds the limits as `low` and `high`.

### When a step is refused

A refused step changes nothing, so you can correct the actions and carry on.

| Message | What to do |
|---|---|
| `expected 1024 actions, got 1023` | Pass one action for each environment |
| `actions are not whole numbers` | Convert them with `actions.astype(np.int64)` |
| `invalid action 2 for environment at index 0` | Use whole numbers from 0 up to the number of actions, less one |
| `actions have shape (256,)` | Continuous actions need a second dimension. For Pendulum, use `actions.reshape(-1, 1)` |
| `non-finite action for environment at index 0` | Look for NaN in your policy |

## Use Gymnasium

`VectorEnv` offers the same environments to training code written for Gymnasium. Install it with `pip install "rusty-gym[gymnasium]"`, then:

```python
from rusty_gym.gymnasium import VectorEnv

envs = VectorEnv("CartPole", 1024, max_steps=200)
observations, infos = envs.reset(seed=42)
actions = envs.action_space.sample()
observations, rewards, terminated, truncated, infos = envs.step(actions)
```

Gymnasium's vector wrappers work as usual:

```python
from gymnasium.wrappers.vector import NormalizeObservation
from rusty_gym.gymnasium import VectorEnv

envs = NormalizeObservation(VectorEnv("CartPole", 1024))
observations, infos = envs.reset(seed=42)
```

When episodes finish, `infos` has their total reward as `episode_return` and their number of steps as `episode_length`.

`VectorEnv` restarts a finished environment on the next step, as Gymnasium does, and `Batch` in the same step. If you write the training loop yourself, read [Restart modes](#restart-modes) first.

## Step a batch from Rust

This steps 1,024 CartPoles and pushes every cart to the right:

```rust
use rusty_gym::core::layout::Actions;
use rusty_gym::envs::cartpole::CartPoleConfig;
use rusty_gym::envs::spec::BatchSpec;
use rusty_gym::open::{Location, open};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let spec = BatchSpec::new(CartPoleConfig::default(), 1024);
    let mut batch = open(&spec, &Location::InProcess)?;
    batch.reset(Some(42))?;

    let actions = vec![1; batch.env_count()];
    let mut total_reward = 0.0;
    for _ in 0..500 {
        let step = batch.step(Actions::Discrete(&actions))?;
        total_reward += step.rewards.iter().sum::<f32>();
    }
    println!("total reward: {total_reward}");
    Ok(())
}
```

A step has the same fields as [in Python](#step-a-batch-from-python), and finished environments restart by themselves in the same way.

### Read the observations

Each part of an observation is one flat slice, with the values of the first environment first. Ask for a part by its name:

```rust
use rusty_gym::envs::cartpole::CartPoleConfig;
use rusty_gym::envs::spec::BatchSpec;
use rusty_gym::open::{Location, open};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let spec = BatchSpec::new(CartPoleConfig::default(), 1024);
    let mut batch = open(&spec, &Location::InProcess)?;
    let observations = batch.reset(Some(42))?;
    for cart in observations.f32("state").chunks_exact(4) {
        let pole_angle = cart[2];
        assert!(pole_angle.abs() <= 0.05);
    }
    Ok(())
}
```

CartPole, GridWorld, Pong and Pendulum have one part, `f32("state")`. The MiniGrid environments have `u8("image")` and `discrete("direction")`. Asking for a part that doesn't exist, or for the wrong type, panics.

### Pass continuous actions from Rust

Pass `Actions::Continuous` with the values of each environment, one after another:

```rust
use rusty_gym::core::layout::Actions;
use rusty_gym::envs::pendulum::PendulumConfig;
use rusty_gym::envs::spec::BatchSpec;
use rusty_gym::open::{Location, open};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let spec = BatchSpec::new(PendulumConfig::default(), 256);
    let mut batch = open(&spec, &Location::InProcess)?;
    batch.reset(Some(1))?;
    let torques = vec![0.5; 256];
    batch.step(Actions::Continuous(&torques))?;
    Ok(())
}
```

## Restart modes

A batch restarts each finished environment by itself, in one of two ways:

| | Same step | Next step |
|---|---|---|
| Python | `autoreset="same_step"` | `autoreset="next_step"` |
| Rust | `Autoreset::SameStep` | `Autoreset::NextStep` |
| Default for | `Batch` in Python, and `BatchSpec` in Rust | `VectorEnv`, as in Gymnasium |
| When an episode ends | `observations` holds the start of the next one | `observations` holds the last one of the old episode |
| On the following step | The environment acts as usual | It ignores its action, restarts, and gives a reward of 0 |

In same-step mode, every row is a real step, and a training loop has nothing to skip.

> **Warning:** in next-step mode, leave out the rows named by the previous step's `final_indices` when you train. Those environments restarted instead of acting, so learning from their rows teaches the agent something false, and no error tells you.

This loop keeps only the rows to learn from:

```python
import numpy as np
from rusty_gym import Batch

batch = Batch("CartPole", 1024, autoreset="next_step")
batch.reset(seed=42)
skip = np.empty(0, dtype=np.int64)  # nothing to skip after a reset
for _ in range(100):
    step = batch.step(np.ones(1024, dtype=np.int64))
    is_transition = np.ones(1024, dtype=bool)
    is_transition[skip] = False
    rewards = step.rewards[is_transition]
    skip = step.final_indices
```

`VectorEnv` has no `final_indices`. There, skip the rows where the previous step set `terminated` or `truncated`.

To change the mode in Rust, set `autoreset`:

```rust
use rusty_gym::core::batch::Autoreset;
use rusty_gym::envs::spec::BatchSpec;

let mut spec = BatchSpec::named("CartPole", 1024);
spec.autoreset = Autoreset::NextStep;
```

## Add your own environment in Python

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

### Add settings

List the settings in a dataclass with a default for each. The spaces can then be functions of the settings:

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

### Test a Python environment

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

### A grid with several observations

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

### When your environment fails

| Message | What to do |
|---|---|
| `TypeError: cannot compile step of "Repeat"` | Numba can't compile something in `step`. The rest of the message says what |
| `RuntimeError: the step function of "Repeat" raised an exception` | Python printed the exception above it. Correct it and open a new batch |
| `IndexError: index is out of bounds`, printed above that | An index lies outside an array |
| `RuleError: broken rule: the same seed and actions repeat an episode exactly` | Draw random numbers from `rng`, and not from `np.random` |
| `TypeError: no setting "number"; use numbers` | Correct the name of the setting |
| `ValueError: address is not supported for Python environments` | Leave out `address`, or [write it in Rust](#add-your-own-environment-in-rust) to serve it |

> **Warning:** an endless loop in `reset` or `step` can't be stopped with Ctrl-C. You have to end the process.

## Add your own environment in Rust

A server can offer an environment written in Rust to Python and Rust clients. You write its settings, how to build it, and the environment itself. Here, the agent has to repeat the number that it sees:

```rust
use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus};
use rusty_gym::core::environment::{Environment, StepError, StepOutcome};
use rusty_gym::core::layout::Discrete;
use rusty_gym::core::spaces::{ActionSpace, ObservationSpace, Space};
use rusty_gym::envs::check::check_environment;
use rusty_gym::envs::setting::{SettingError, check};
use rusty_gym::envs::spec::{BatchSpec, EnvConfig};
use rusty_gym::open::{Location, open};

rusty_gym::settings! {
    /// Settings for [`Repeat`].
    #[derive(Copy)]
    pub struct RepeatConfig {
        /// How many numbers there are. Must be at least 2.
        pub numbers: u32 = 4,
        /// Steps in each episode. Must be at least 1.
        pub max_steps: u32 = 10,
    }
}

impl EnvConfig for RepeatConfig {
    const NAME: &'static str = "Repeat";
    const VERSION: u32 = 1; // raise it when the spaces, defaults or behaviour change
    type Env = Repeat;

    fn build(&self) -> Result<Repeat, SettingError> {
        check(self.numbers >= 2, "numbers", "at least 2")?;
        check(self.max_steps >= 1, "max_steps", "at least 1")?;
        Ok(Repeat { config: *self, shown: 0, steps: 0, rng: rand::make_rng() })
    }
}

pub struct Repeat {
    config: RepeatConfig,
    shown: u32,
    steps: u32,
    rng: Xoshiro256PlusPlus,
}

impl Environment for Repeat {
    type Action = Discrete;
    type Observation = Discrete;

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(self.config.numbers)
    }

    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::single("number", Space::Discrete(self.config.numbers))
    }

    fn reset_into(&mut self, seed: Option<u64>, number: &mut u32) {
        if let Some(seed) = seed {
            self.rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        }
        self.steps = 0;
        self.shown = self.rng.random_range(0..self.config.numbers);
        *number = self.shown;
    }

    fn step_into(&mut self, action: u32, number: &mut u32) -> Result<StepOutcome, StepError> {
        if self.steps >= self.config.max_steps {
            return Err(StepError::EpisodeEnded);
        }
        if action >= self.config.numbers {
            return Err(StepError::InvalidAction);
        }
        let reward = if action == self.shown { 1.0 } else { 0.0 };
        self.steps += 1;
        self.shown = self.rng.random_range(0..self.config.numbers);
        *number = self.shown;
        let truncated = self.steps >= self.config.max_steps;
        Ok(StepOutcome { reward, terminated: false, truncated })
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    check_environment(&RepeatConfig::default())?; // better placed in a test
    let spec = BatchSpec::new(RepeatConfig { numbers: 6, ..Default::default() }, 1024);
    let mut batch = open(&spec, &Location::InProcess)?;
    batch.reset(Some(42))?;
    Ok(())
}
```

A new environment must be ready to step, and `step_into` must refuse a wrong action before it changes anything. Your project also needs the crate `rand`, which draws the random numbers:

```bash
cargo add rand
```

### Test a Rust environment

`check_environment` plays a few episodes and returns the first rule that the environment breaks, such as a seed that doesn't repeat an episode. Put it in a test:

```rust,ignore
#[test]
fn test_repeat_keeps_the_rules() {
    check_environment(&RepeatConfig::default()).unwrap();
}
```

### Offer it on a server

Add the environment to a registry, and start a server with it:

```rust,ignore
let mut registry = Registry::with_builtins();
registry.add::<RepeatConfig>()?;
Server::bind(ServerConfig::default(), registry)?.run()
```

Clients open it by name, and need none of its code:

```py
batch = Batch("Repeat", 1024, address="127.0.0.1:7450", numbers=6)
```

From Python, an environment written in Rust always runs on a server, which can be on the same machine.

[examples/maze.rs](../examples/maze.rs) is a larger example that serves itself. To try it, run this in a copy of the repository:

```bash
cargo run --example maze -- serve 127.0.0.1:7450
```

### Choose the actions and observations

The two types of an environment decide what its functions receive:

| Type | Space | `step_into` receives |
|---|---|---|
| `Action = Discrete` | `ActionSpace::Discrete` | A `u32` |
| `Action = Continuous` | `ActionSpace::Continuous` | A `&[f32]` with values inside the bounds |
| `Observation = Array<f32>` | `Space::Real` | A `&mut [f32]` to fill |
| `Observation = Array<u8>` | `Space::Byte` | A `&mut [u8]` to fill |
| `Observation = Discrete` | `Space::Discrete` | A `&mut u32` to set |
| `Observation = (Array<u8>, Discrete)` | One of each | A tuple with one of each |

A tuple can have two to four parts. [examples/maze.rs](../examples/maze.rs) has an image and a number, and [src/envs/pendulum.rs](../src/envs/pendulum.rs) has a continuous action.

### Limit the memory

A server's clients choose the settings, so limit every setting that decides how much memory an environment takes. Do it in `build`, as with `numbers` above.

If the environment keeps a `Vec`, a `Box` or anything else on the heap, also return the most bytes that it can take:

```rust,ignore
fn heap_size(&self) -> usize {
    self.cells.capacity() * std::mem::size_of::<Cell>()
}
```

Without this, a server counts too little memory for each batch and can run out, and nothing warns you.

## Train an agent

[python/examples/train.py](../python/examples/train.py) trains agents with PPO, a common reinforcement learning algorithm, in one file. It needs a copy of this repository, Rust and [uv](https://docs.astral.sh/uv/), which installs JAX for this script only:

```bash
git clone https://github.com/aW1ckman/rusty-gym
cd rusty-gym
uv run python/examples/train.py CartPole
```

It trains one agent for each of five seeds, and compares them with random play over 1,000 new episodes. It also trains on `GridWorld` and `Pong`, but not on Pendulum or MiniGrid.

| Option | Default | What it does |
|---|---|---|
| `--seeds N` | 5 | Number of agents to train |
| `--envs N` | 64, or 256 for Pong | Environments in the batch |
| `--steps N` | 500,000 for CartPole, 200,000 for GridWorld, 3,000,000 for Pong | Steps for each agent, over all its environments |
| `--discount X` | 0.99 | How much later rewards count |
| `--autoreset MODE` | `same_step` | The [restart mode](#restart-modes) |
| `--address ADDRESS` | None | Trains on a server, such as `127.0.0.1:7450` |

### Results to expect

These are the results with the default settings, as the mean and standard deviation over the five seeds:

| Environment | Measure | Trained | Random |
|---|---|---|---|
| CartPole | Steps balanced, at most 500 | 500 ± 0 | 22.3 ± 0.2 |
| GridWorld, 5 by 5 | Episodes that reach the goal | 100% ± 0 | 61% ± 2 |
| Pong | Games won | 38% ± 13 | 25% ± 1 |

Trained Pong agents lose about 5% of games, against 75% for random play. Most of the rest run out of time, because the opponent returns most balls.

### Train on a GPU

A GPU helps with large batches, because learning takes most of the time:

```bash
uv run --with "jax[cuda13]" python/examples/train.py CartPole --envs 4096 --steps 5000000
```

On one laptop with an RTX 4090, this trained at 870,000 steps a second on the GPU and 330,000 on the processor. With 16 environments, the GPU was 18 times slower than the processor.

## Use a server

A server runs environments for training code in another process or on another machine. Your code stays the same, except for the address. If you can run everything in one process, do that instead, because a server adds a delay to every step.

### Start a server

The Python package includes the server. To start it, run:

```console
$ rusty-gym
rusty-gym server listening on 127.0.0.1:7450
```

Only programs on the same machine can reach this address. Press Ctrl-C to stop the server.

Without Python, install the server with Cargo first, which needs a C compiler:

```bash
cargo install rusty-gym --features tls
```

### Connect to a server

In Python, pass the address:

```py
from rusty_gym import Batch

batch = Batch("CartPole", 1024, address="127.0.0.1:7450")
observations = batch.reset(seed=42)
```

`VectorEnv` takes the same argument:

```py
from rusty_gym.gymnasium import VectorEnv

envs = VectorEnv("CartPole", 1024, address="127.0.0.1:7450")
```

In Rust, change the location:

```rust,no_run
use rusty_gym::envs::spec::BatchSpec;
use rusty_gym::open::{Location, open};
use rusty_gym::remote::client::RemoteConfig;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let location = Location::Remote(RemoteConfig::new("127.0.0.1:7450"));
    let mut batch = open(&BatchSpec::named("CartPole", 1024), &location)?;
    batch.reset(Some(42))?;
    Ok(())
}
```

To see which environments a server offers, list them:

```py
from rusty_gym import environments

print(list(environments(address="127.0.0.1:7450")))
```

### Let other machines connect

> **Warning:** this server has no login or encryption. Anyone who can reach it can use it, and one client can take every slot, so only do this on a network where you trust everyone. Otherwise, [ask for a login](#ask-for-a-login).

To accept connections from other machines, give an address:

```bash
rusty-gym 0.0.0.0:7450
```

Clients then connect to the name or IP address of your machine, such as `address="192.168.1.20:7450"`.

### Ask for a login

With a login, each person has a token of their own, and all connections are encrypted. You need a list of users and a certificate.

**1. Add the users.** This creates `users.txt` and prints a token for each person:

```console
$ rusty-gym add-user users.txt alice bob
alice  rgym_3c5429...
bob    rgym_88b88b...
each token is shown only this once; store it safely and pass it on privately
```

**2. Get a certificate.** If your server has a domain name, use the files from a certificate authority, such as `fullchain.pem` and `privkey.pem` from Let's Encrypt.

Without a domain name, make your own. Put the name or IP address that clients will use in `subjectAltName`:

```bash
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 365 \
  -subj "/CN=rusty-gym" -addext "subjectAltName=DNS:gym.example.org,IP:203.0.113.5" \
  -addext "basicConstraints=critical,CA:FALSE" -keyout key.pem -out cert.pem
```

Give `cert.pem` to your users, and keep `key.pem` to yourself.

**3. Start the server** with both:

```bash
rusty-gym 0.0.0.0:7450 --users users.txt --cert cert.pem --key key.pem
```

**4. Connect with a token.** Keep it in an environment variable, so that it never appears in a script:

```py
from rusty_gym import Batch, Token

batch = Batch(
    "CartPole",
    1024,
    address="gym.example.org:7450",
    tls=True,  # or tls="cert.pem", if the owner made the certificate
    token=Token.from_env("RUSTY_GYM_TOKEN"),
)
```

In Rust, set the same two fields:

```rust,no_run
use rusty_gym::remote::client::{RemoteConfig, Tls, Token};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut config = RemoteConfig::new("gym.example.org:7450");
    config.tls = Tls::PublicAuthorities; // or Tls::Certificate(std::fs::read("cert.pem")?)
    config.token = Some(Token::from_env("RUSTY_GYM_TOKEN")?);
    Ok(())
}
```

A login isn't enough to open a server to the whole internet. Nothing limits its network traffic yet, and restarting it ends every batch.

### Remove a user

To take away someone's access, run:

```bash
rusty-gym remove-user users.txt alice
```

This ends their batches within about 15 seconds. The server doesn't need a restart.

### Change what each user may use

Each user may have 4 batches, 1 GiB of memory and 2 steps running at once. To change this, edit `users.txt`. A line that starts with `*` applies to everyone, and options at the end of a user's line apply to that user:

```text
*      batches=8 memory-mib=2048
alice  9f86d081...  steps-at-once=4
```

The new limits apply to batches opened from then on.

### Keep a log

A server with users logs every login, refusal and batch to stderr. To write the log to files instead, name a directory that exists:

```bash
rusty-gym 0.0.0.0:7450 --users users.txt --cert cert.pem --key key.pem --log logs
```

Each line is one event:

```text
2026-12-31T12:49:38Z login connection=1 user=carol address=127.0.0.1
2026-12-31T12:49:38Z batch-opened connection=1 user=carol address=127.0.0.1 environment=CartPole count=1024 memory-mib=1
```

The log holds the addresses of clients, so files are deleted after 14 days. To leave the addresses out, add `--log-without-addresses`.

### Server options

| Option | Default | What it does |
|---|---|---|
| `ADDRESS` | `127.0.0.1:7450` | Where the server listens |
| `--max-memory-mib N` | 4096 | Limits the memory of all batches together |
| `--idle-minutes N` | 60 | Ends a batch after this long without a request. 0 means never |
| `--users FILE` | None | Asks for a login, with the users in this file |
| `--cert FILE`, `--key FILE` | None | Encrypts connections |
| `--log WHERE` | `stderr` with `--users`, otherwise `off` | `stderr`, `off` or a directory |
| `--log-days N` | 14 | Deletes log files after this many days |
| `--log-without-addresses` | Off | Leaves the addresses of clients out of the log |

### When a connection fails

A failed connection ends the batch. In Python it raises `ConnectionError`, and so does every later call. Fix the cause and open a new batch.

| Message | What to do |
|---|---|
| `connection failed (connection refused)` | Check that the server is running and that the address and port are right |
| `this server encrypts connections` | Pass `tls=True`, or `tls="cert.pem"` if the owner made the certificate |
| `server certificate is not trusted` | Pass the `cert.pem` that the owner gave you as `tls` |
| `login required` | Pass `token` |
| `login refused` | Check the token, or ask the owner for a new one |
| `this server has no list of users` | Leave out `token` |
| `batch waited 3600s without a request` | Open a new batch. The owner can raise `--idle-minutes` |

The server may also refuse a client of another version. [Versions](#versions) says which ones work together.

## Speed

These are microseconds for one step of a whole batch of CartPoles from Python, so lower is better:

| Environments | rusty-gym | rusty-gym on a server | Gymnasium, NumPy | Gymnasium, one by one |
|---|---|---|---|---|
| 1 | 1.0 | 37 | 27 | 9.2 |
| 256 | 5.8 | 44 | 39 | 1,100 |
| 4,096 | 77 | 143 | 157 | 17,500 |
| 32,768 | 626 | 883 | 1,057 | not measured |

`VectorEnv` takes about the same as `Batch`. From Rust, a step in-process takes about 0.03, 4.3, 61 and 410 µs.

All of this ran on one laptop (Intel i9-13950HX, Linux under Windows), with the server on the same machine, rusty-gym 0.1.1 and Gymnasium 1.4.0. "NumPy" is Gymnasium's CartPole that steps all carts together, and "one by one" steps ordinary environments in turn. The rules of the two CartPoles differ slightly, so treat the comparison as a guide.

To get the most out of it:

- Run in-process where you can. A server adds a delay to every step, which matters most for small batches and grows between two machines.
- Use large batches. Each call has a fixed cost, which they share.
- One batch uses one processor core. Several batches can step at once, each on a thread of its own.

## Versions

The Rust and Python packages share one version number, written `0.y.z` until the interface settles.

- `y` rises when existing code may need a change, or when a seed gives different episodes.
- `z` rises for everything else, such as fixes and additions.

A new `y` can arrive often. To avoid surprises, allow only changes of `z` in your Python requirements. Cargo does this by itself:

```text
rusty-gym~=0.1.0
```

A client and a server work together if they have the same `y`, such as 0.1.1 and 0.1.4. Otherwise the server may refuse the client, and the message says which version it needs.

[The changelog](../CHANGELOG.md) lists what changed in each version.

## Leave out MiniGrid

The MiniGrid environments are under the Apache License 2.0 only, unlike the rest. To build a Rust project without them, turn off the default features:

```toml
[dependencies]
rusty-gym = { version = "0.1", default-features = false }
```

The download still holds their source files, but none of their code goes into your program.

The Python package includes them. To leave them out, build it from source, which needs Rust and a C compiler:

```bash
pip install rusty-gym --no-binary rusty-gym --config-settings build-args="--no-default-features"
```
