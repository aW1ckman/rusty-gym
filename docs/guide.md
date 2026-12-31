# Guide

How to install rusty-gym, step environments from Python or Rust, and train with them.

- [Install](#install)
- [Step a batch from Python](#step-a-batch-from-python)
- [Step a batch from Rust](#step-a-batch-from-rust)
- [Environments](#environments)
- [Use Gymnasium](#use-gymnasium)
- [Restart modes](#restart-modes)
- [Add your own environment in Python](#add-your-own-environment-in-python)
- [Add your own environment in Rust](#add-your-own-environment-in-rust)
- [Train an agent](#train-an-agent)
- [Use a server](#use-a-server)
- [Speed](#speed)
- [Versions](#versions)
- [Install the newest code](#install-the-newest-code)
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

You write two functions, `reset` and `step`, and [Numba](https://numba.pydata.org) compiles them. The environment then runs in your own process, in a `Batch` or a `VectorEnv`.

[Write an environment in Python](python-environments.md) starts with a small example, then adds settings, a test and a larger grid.

## Add your own environment in Rust

You write a struct with its settings and the rules of the environment. Rust programs can use it directly, and a server can offer it to Python and Rust clients.

[Write an environment in Rust](rust-environments.md) has a complete example, and shows how to test it and offer it on a server.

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

[Use a server](server.md) shows how to start one, connect to it, set its limits and keep a log.

### Ask for a login

A server has no login or encryption unless you turn them on. Without them, anyone who can reach it can use it. [Ask for a login](server.md#ask-for-a-login) shows how to give each person a token and encrypt every connection.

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

## Install the newest code

To try changes that aren't released yet, install from GitHub. For Python, this needs Rust and a C compiler:

```bash
pip install "rusty-gym[gymnasium] @ git+https://github.com/aW1ckman/rusty-gym"
```

For Rust:

```bash
cargo add rusty-gym --git https://github.com/aW1ckman/rusty-gym
```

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
