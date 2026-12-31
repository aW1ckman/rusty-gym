# rusty-gym

Reinforcement learning environments in Rust, for training agents from Python or Rust. Step thousands of them with one call, in your own process or on a server.

## Quick start

### Python

```bash
pip install rusty-gym
```

```python
import numpy as np
from rusty_gym import Batch

batch = Batch("CartPole", 1024)
observations = batch.reset(seed=42)
for _ in range(500):
    actions = (observations[:, 2] > 0).astype(np.int64)
    step = batch.step(actions)
    observations, rewards = step.observations, step.rewards
```

### Rust

```bash
cargo add rusty-gym
```

```rust
use rusty_gym::core::layout::Actions;
use rusty_gym::envs::spec::BatchSpec;
use rusty_gym::open::{Location, open};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut batch = open(&BatchSpec::named("CartPole", 1024), &Location::InProcess)?;
    batch.reset(Some(42))?;
    for _ in 0..500 {
        let step = batch.step(Actions::Discrete(&[1; 1024]))?;
        println!("{}", step.rewards.iter().sum::<f32>());
    }
    Ok(())
}
```

## Options

```bash
pip install "rusty-gym[gymnasium]"  # use it from Gymnasium training code
pip install "rusty-gym[numba]"      # write environments in Python
cargo add rusty-gym --features tls  # log in to a server over an encrypted connection
```

The Python package needs Python 3.11 or later. It is ready built for Linux and Windows (x86-64) and for Macs with Apple silicon.

## Environments

[CartPole, GridWorld, Pong, Pendulum, MiniGridEmpty and MiniGridDoorKey](https://github.com/aW1ckman/rusty-gym/blob/main/docs/environments.md).

Rewards, sizes, speeds and step limits are all settings.

```python
from rusty_gym import Batch

batch = Batch("Pong", 1024, hit_reward=0.0, opponent_reaction=0.6)
```

## Your own environment

Write it in Python, and [Numba](https://numba.pydata.org) compiles it. In this one, the agent has to repeat the number that it sees.

```python
import numpy as np
from rusty_gym import Batch, Space
from rusty_gym.numba import Environment, integers


def reset(state, rng, settings, observation):
    state.shown = observation[0] = integers(rng, 0, 4)


def step(state, rng, settings, action, observation):
    reward = 1.0 if action == state.shown else 0.0
    state.steps += 1
    state.shown = observation[0] = integers(rng, 0, 4)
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
```

The guide shows how to [add settings and test it](https://github.com/aW1ckman/rusty-gym/blob/main/docs/guide.md#add-your-own-environment-in-python), and how to [write one in Rust](https://github.com/aW1ckman/rusty-gym/blob/main/docs/guide.md#add-your-own-environment-in-rust), which a server can offer too.

## Gymnasium

```python
from rusty_gym.gymnasium import VectorEnv

envs = VectorEnv("CartPole", 1024)
observations, infos = envs.reset(seed=42)
actions = envs.action_space.sample()
observations, rewards, terminated, truncated, infos = envs.step(actions)
```

## Server

The Python package includes the server. Without Python, install it with `cargo install rusty-gym --features tls`.

```bash
rusty-gym 127.0.0.1:7450
```

```py
batch = Batch("CartPole", 1024, address="127.0.0.1:7450")
```

There is no login or encryption by default, so let other machines connect only on a network that you trust. [The guide](https://github.com/aW1ckman/rusty-gym/blob/main/docs/guide.md#ask-for-a-login) shows how to turn both on.

## Documentation

- [Guide](https://github.com/aW1ckman/rusty-gym/blob/main/docs/guide.md)
- [Rust API](https://docs.rs/rusty-gym)
- [Training example with PPO](https://github.com/aW1ckman/rusty-gym/blob/main/python/examples/train.py)
- [Changelog](https://github.com/aW1ckman/rusty-gym/blob/main/CHANGELOG.md)

The project is at an early stage, and its interface may still change.

## Contributing

[Issues](https://github.com/aW1ckman/rusty-gym/issues) are welcome. Please report security faults [in private](https://github.com/aW1ckman/rusty-gym/blob/main/SECURITY.md).

```bash
cargo test
uv run pytest
```

## Licence

[MIT](https://github.com/aW1ckman/rusty-gym/blob/main/LICENSE-MIT) or [Apache 2.0](https://github.com/aW1ckman/rusty-gym/blob/main/LICENSE-APACHE), whichever you prefer. The MiniGrid environments are adapted from [MiniGrid](https://github.com/Farama-Foundation/Minigrid) and are under Apache 2.0 only. You can [leave them out](https://github.com/aW1ckman/rusty-gym/blob/main/docs/guide.md#leave-out-minigrid).
