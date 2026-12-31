# Guide

This guide covers what [the README](../README.md) leaves out.

## Install

The Python package needs Python 3.11 or later.

```bash
pip install rusty-gym
```

Add `[gymnasium]` for `VectorEnv`, or `[numba]` to write environments of your own in Python. The package is ready built for Linux and Windows on Intel and AMD processors, and for Macs with Apple silicon. Elsewhere, pip builds it from source, which needs [Rust](https://rustup.rs) and a C compiler.

In a Rust project, add the library with Cargo.

```bash
cargo add rusty-gym
```

## Environments

| Name | Task | Actions | Observation |
|---|---|---|---|
| `CartPole` | Balance a pole on a cart | 2 | 4 numbers |
| `GridWorld` | Walk a grid to a goal | 4 | 2 numbers |
| `Pong` | Beat a scripted opponent | 3 | 6 numbers |
| `Pendulum` | Swing a pole upright | 1 continuous | 3 numbers |
| `MiniGridEmpty` | Cross a room to a goal, seeing only what is ahead | 7 | `image` of 7 by 7 by 3 bytes, and `direction` |
| `MiniGridDoorKey` | Find a key and open a door on the way | 7 | The same |

The MiniGrid environments are adapted from [MiniGrid](https://github.com/Farama-Foundation/Minigrid). Pendulum follows the rules of [Gymnasium's](https://github.com/Farama-Foundation/Gymnasium), which is under the MIT licence.

Rewards, physics, sizes, speeds and step limits are all settings. Each one has a default, so name only what you want to change. In Python, pass them as keywords.

```python
from rusty_gym import Batch

batch = Batch("Pong", 1024, hit_reward=0.0, opponent_reaction=0.6)
print(batch.settings)  # every setting in use, with its value
copy = Batch("Pong", 1024, **batch.settings)
```

In Rust, fill in the rest with `..Default::default()`.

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

The settings apply to every environment in the batch and stay the same while it is open. They work the same way on a server. A value that cannot work is refused with a message that says what is allowed. [The settings design](architecture/settings.md) lists every setting with its default and range.

## Step a batch from Python

`Batch` takes and returns NumPy arrays, with one row for each environment.

```python
import numpy as np
from rusty_gym import Batch

batch = Batch("CartPole", 1024)
observations = batch.reset(seed=42)
total_reward = 0.0
for _ in range(500):
    actions = (observations[:, 2] > 0).astype(np.int64)  # push towards the lean
    step = batch.step(actions)
    total_reward += step.rewards.sum()
    observations = step.observations
print("total reward:", total_reward)
```

An environment with several kinds of observation returns a dictionary of arrays. `environments` lists what there is, with every setting and its default.

```python
import numpy as np
from rusty_gym import Batch, environments

print(list(environments()))
batch = Batch("MiniGridDoorKey", 256, size=6)
observations = batch.reset(seed=1)
print(observations["image"].shape)  # (256, 7, 7, 3)
step = batch.step(np.full(256, 2))  # every agent moves forward
print(step.final_returns, step.final_lengths)  # one value for each finished episode
```

A step returns these fields. They have the same names in Rust.

| Field | Holds |
|---|---|
| `observations` | What each environment shows after the step |
| `rewards` | The reward of each environment |
| `terminated` | Whether the episode ended by the rules |
| `truncated` | Whether it reached its step limit |
| `final_indices` | Which environments finished an episode in this step |
| `final_observations` | The last observation of each finished episode |
| `final_returns`, `final_lengths` | The total reward and the number of steps of each finished episode |

A finished environment restarts by itself. In a `Batch`, `observations` then already holds the start of its next episode, and [restart modes](#restart-modes) explains the other way. Use `final_observations` to estimate the value of an episode that was cut off by its step limit. An episode can also end by the rules on its last allowed step. Both `terminated` and `truncated` may then be true, and the episode was not cut off, so check `terminated` first.

`VectorEnv` offers the same environments to code written for Gymnasium, including its wrappers.

```python
from gymnasium.wrappers.vector import NormalizeObservation
from rusty_gym.gymnasium import VectorEnv

envs = NormalizeObservation(VectorEnv("CartPole", 1024))
observations, infos = envs.reset(seed=42)
actions = envs.action_space.sample()
observations, rewards, terminated, truncated, infos = envs.step(actions)
```

## Step a batch from Rust

This example steps 1,024 CartPoles for 500 steps, and pushes every cart to the right.

```rust
use rusty_gym::core::layout::Actions;
use rusty_gym::envs::cartpole::CartPoleConfig;
use rusty_gym::envs::spec::BatchSpec;
use rusty_gym::open::{Location, open};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let spec = BatchSpec::new(CartPoleConfig::default(), 1024);
    let mut batch = open(&spec, &Location::InProcess)?;

    let _first_observations = batch.reset(Some(42))?;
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

Observations are flat slices with a row for each environment. `step.observations.f32("state")` returns the one that CartPole has, and MiniGrid has one for its image and one for its direction. The table above explains the other fields. For login and encryption, add the library with `--features tls`.

## Restart modes

A batch restarts each finished environment by itself, in one of two ways.

| | Same step | Next step |
|---|---|---|
| Rust | `Autoreset::SameStep` | `Autoreset::NextStep` |
| Python | `autoreset="same_step"` | `autoreset="next_step"` |
| Default for | `Batch` in Python | `VectorEnv`, as in Gymnasium |
| When an episode ends | `observations` already holds the start of the next one | `observations` holds the last one of the old episode |
| On the following step | The environment acts as usual | It ignores its action, restarts, and gives a reward of 0 |

In next-step mode, the rows to skip when training are the previous step's `final_indices`. Those environments restarted instead of acting, so learning from their rows teaches the agent something false. After a call to `reset` there is nothing to skip.

```python
import numpy as np
from rusty_gym import Batch

batch = Batch("CartPole", 1024, autoreset="next_step")
batch.reset(seed=42)
skip = np.empty(0, dtype=np.int64)
for _ in range(100):
    step = batch.step(np.ones(1024, dtype=np.int64))
    is_transition = np.ones(1024, dtype=bool)
    is_transition[skip] = False
    rewards = step.rewards[is_transition]  # learn only from these rows
    skip = step.final_indices
```

`VectorEnv` has no `final_indices`. There, the rows to skip are those where the previous step set `terminated` or `truncated`.

## Add your own environment in Python

[Numba](https://numba.pydata.org) compiles an environment written in Python, so it runs at about 60% of the speed of a built-in one. Install it with the package.

```bash
pip install "rusty-gym[numba]"
```

This environment asks the agent to repeat the number that it sees. `state` lists what one environment remembers, and starts at zero in every episode.

```python
from dataclasses import dataclass

import numpy as np
from rusty_gym import Batch, Space
from rusty_gym.numba import Environment, check_environment, integers


@dataclass
class Settings:
    numbers: int = 4
    max_steps: int = 10


def reset(state, rng, settings, observation):
    state.shown = integers(rng, 0, settings.numbers)
    observation[0] = state.shown


def step(state, rng, settings, action, observation):
    reward = 1.0 if action == state.shown else 0.0
    state.steps += 1
    state.shown = integers(rng, 0, settings.numbers)
    observation[0] = state.shown
    return reward, False, state.steps >= settings.max_steps  # reward, terminated, truncated


repeat = Environment(
    "Repeat",
    settings=Settings,
    state=[("shown", np.int64), ("steps", np.int64)],
    observation_space=lambda settings: Space.discrete(settings.numbers),
    action_space=lambda settings: Space.discrete(settings.numbers),
    reset=reset,
    step=step,
)
check_environment(repeat)  # better placed in a test
batch = Batch(repeat, 1024, numbers=6)
observations = batch.reset(seed=42)
```

`VectorEnv` takes it too. `reset` and `step` can use what Numba supports, which is numbers, arrays, loops and most of NumPy's functions. Draw random numbers with `uniform`, `integers` and `normal`, because NumPy's own would not repeat from a seed. The first batch waits while Numba compiles, usually for under a second.

An environment written in Python runs only in the process that defines it, and not on a server. [The Python environments design](architecture/python-environments.md) has an example with a grid, and explains settings, mistakes and speed.

## Add your own environment in Rust

An environment is a Rust struct with its settings. This is the same one as above.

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

`check_environment` plays a few episodes and reports the first rule that the environment breaks, such as a seed that does not repeat an episode.

To let others use it, add it to a registry and serve that.

```rust,ignore
let mut registry = Registry::with_builtins();
registry.add::<RepeatConfig>()?;
Server::bind(ServerConfig::default(), registry)?.run()
```

Clients open it by name and need none of its code, as in `Batch("Repeat", 1024, address="127.0.0.1:7450", numbers=6)`. From Python, an environment written in Rust always runs on a server, which can be on the same machine.

[examples/maze.rs](../examples/maze.rs) is a larger example that also serves itself. Try it with `cargo run --example maze -- serve 127.0.0.1:7450`. [The environments design](architecture/environments.md) explains the choices behind this, and covers images, continuous actions and mixed observations.

## Train an agent

[python/examples/train.py](../python/examples/train.py) trains agents with PPO, a common reinforcement learning algorithm, in one file. It uses JAX, which `uv run` installs for this script only. Run it from a copy of this repository, with Rust and [uv](https://docs.astral.sh/uv/) installed.

```bash
uv run python/examples/train.py CartPole
```

The other names are `GridWorld` and `Pong`. The script handles discrete actions and observations with one part, so it does not train on Pendulum or MiniGrid. The script trains one agent for each of five seeds, and compares them with random play over 1,000 new episodes. It also reports how the training time was divided. With `--address 127.0.0.1:7450` it trains on a server, and `--help` lists the other options.

These are the results with the default settings, as the mean and standard deviation over the five seeds.

| Environment | Measure | Trained | Random |
|---|---|---|---|
| CartPole | Steps balanced, at most 500 | 500 ± 0 | 22.3 ± 0.2 |
| GridWorld, 5 by 5 | Episodes that reach the goal | 100% ± 0 | 61% ± 2 |
| Pong | Games won | 38% ± 13 | 25% ± 1 |

Trained GridWorld agents take the shortest path, which is 8 steps. Trained Pong agents lose about 5% of games, against 75% for random play. Most of the rest run out of time, because the opponent returns most balls.

Learning takes most of the time, so a GPU helps with large batches. On one laptop with an RTX 4090, 4,096 CartPoles trained at 870,000 steps a second on the GPU and 330,000 on the processor. With 16 environments the GPU was 18 times slower.

```bash
uv run --with "jax[cuda13]" python/examples/train.py CartPole --envs 4096 --steps 5000000
```

## Use a server

The Python package brings the server as the command `rusty-gym`. Without Python, install it with Cargo, which needs a C compiler.

```bash
cargo install rusty-gym --features tls
```

Either way, this starts it.

```bash
rusty-gym
```

It listens on `127.0.0.1:7450`, which only the same machine can reach. To use the server from the example above, change only the location.

```rust,no_run
use rusty_gym::envs::cartpole::CartPoleConfig;
use rusty_gym::envs::spec::BatchSpec;
use rusty_gym::open::{Location, open};
use rusty_gym::remote::client::RemoteConfig;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let spec = BatchSpec::new(CartPoleConfig::default(), 1024);
    let location = Location::Remote(RemoteConfig::new("127.0.0.1:7450"));
    let mut batch = open(&spec, &location)?;

    // Everything after this is the same as before.
    batch.reset(Some(42))?;
    Ok(())
}
```

In Python, pass the address as `Batch("CartPole", 1024, address="127.0.0.1:7450")`. `VectorEnv` takes it too.

To accept other machines, give an address.

```bash
rusty-gym 0.0.0.0:7450
```

Started like this, the server has no login or encryption, so do it only on a network where you trust everyone. Anyone who can reach the server can use it, and one client can take all of its places. That includes the other users of a shared machine, even when the server listens only on `127.0.0.1`. In turn, connect only to servers you trust.

The server refuses a batch when all of its batches together would need more than 4 GiB of memory, and it ends a batch that has had no request for an hour. Change these limits with options.

```bash
rusty-gym 0.0.0.0:7450 --max-memory-mib 8192 --idle-minutes 120
```

### Ask for a login

A server can give each person a token and encrypt every connection. First add the people who may use it.

```bash
rusty-gym add-user users.txt alice bob
```

This prints a token for each of them, once. Give each person theirs in private. Then start the server with the list and a certificate for its name.

```bash
rusty-gym 0.0.0.0:7450 --users users.txt --cert cert.pem --key key.pem
```

[The access design](architecture/server-access.md#certificates) explains where the certificate comes from, with a command that makes one if the server has no domain name. In Python, a user passes the token and turns on `tls`.

```py
from rusty_gym import Batch, Token

batch = Batch(
    "CartPole",
    1024,
    address="gym.example.org:7450",
    tls=True,  # or the path of cert.pem, if the owner made it
    token=Token.from_env("RUSTY_GYM_TOKEN"),
)
```

In Rust, set `tls` and `token` in `RemoteConfig`. Keep tokens out of scripts and command lines, where others can see them.

`rusty-gym remove-user users.txt alice` takes access away within about 15 seconds and ends that user's batches. Each user may have 4 batches, 1 GiB of memory and 2 steps at once. Change these limits in `users.txt`, for one user at the end of their line, or for everyone on a line that starts with `*`.

```text
* batches=8 memory-mib=2048 steps-at-once=4
```

A server with a list of users also keeps a log of logins, refusals and batches, so that you can see who uses it and whose access to withdraw. It goes to stderr. To keep it in files instead, name a directory that exists.

```bash
rusty-gym 0.0.0.0:7450 --users users.txt --cert cert.pem --key key.pem --log logs
```

The server writes one file a day and deletes each after 14 days, because the log holds the addresses of clients. Change that with `--log-days`, or leave the addresses out with `--log-without-addresses`. [The log design](architecture/server-log.md) lists what is recorded, and what never is.

This is not yet enough for a server that is open to the whole internet. [The access design](architecture/server-access.md#what-must-exist-before-a-first-public-server) lists what is missing.

### Versions and lost connections

A client and a server work together if the middle number of their versions is the same, such as 0.1.1 and 0.1.4. Otherwise the server may refuse the client, and says which version it needs.

If the connection fails, the batch ends and every later call returns the same error, which is a `ConnectionError` in Python. Open a new batch to carry on.

## Speed

These are microseconds for one step of a whole batch of CartPoles from Python, so lower is better. Gymnasium has two versions of its own. One steps all carts together with NumPy, and the other steps ordinary environments one after another.

| Environments | rusty-gym | rusty-gym on a server | Gymnasium, NumPy | Gymnasium, one by one |
|---|---|---|---|---|
| 1 | 1.0 | 37 | 27 | 9.2 |
| 256 | 5.8 | 44 | 39 | 1,100 |
| 4,096 | 77 | 143 | 157 | 17,500 |
| 32,768 | 626 | 883 | 1,057 | not measured |

`VectorEnv` takes about the same as `Batch`. From Rust, a step in-process takes about 0.03, 4.3, 61 and 410 µs. All of this ran on one laptop (Intel i9-13950HX, Linux under Windows), with the server on the same machine, rusty-gym 0.1.1 and Gymnasium 1.4.0. The rules of the two CartPoles differ slightly, so treat the comparison as a guide.

Run in-process where you can. A server adds a delay to every step, which matters most for small batches, and more so between two machines. rusty-gym steps a batch on one processor core. [The server design](architecture/server.md) explains how client and server talk, and [the Python design](architecture/python.md) covers the bindings.

## Versions

The Rust and Python packages share one version number, written `0.y.z` until the interface settles.

- `y` rises when existing code may need a change, when a seed gives different episodes, or when a client and server of different versions no longer work together.
- `z` rises for everything else, such as fixes and additions.

A new `y` can therefore arrive often. To avoid surprises, allow only changes of `z`, as in `rusty-gym~=0.1.0` for Python. Cargo does this by itself.

## Leave out MiniGrid

The MiniGrid environments are under the Apache License 2.0 only, unlike the rest. To build without them, turn off the default features.

```toml
[dependencies]
rusty-gym = { version = "0.1", default-features = false }
```

The download still holds their source files, but none of their code goes into your program. The Python package includes them unless you build it from source like this.

```bash
pip install rusty-gym --no-binary rusty-gym --config-settings build-args="--no-default-features"
```
