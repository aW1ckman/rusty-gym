# rusty-gym

rusty-gym steps large batches of reinforcement learning environments, for people training agents. Training code uses the same Rust interface whether the environments run inside its own process or on a server. The project is at an early stage, and its interface may still change.

It includes three environments.

- GridWorld, where the agent walks a grid to a goal
- CartPole, where it balances a pole on a cart
- Pong, against a scripted opponent

## Step a batch

Add the library to `Cargo.toml`.

```toml
[dependencies]
rusty-gym = { git = "https://github.com/aW1ckman/rusty-gym" }
```

This example steps 1,024 CartPoles for 500 steps, and pushes every cart to the right.

```rust
use rusty_gym::core::batch::Autoreset;
use rusty_gym::envs::spec::{BatchSpec, EnvSpec};
use rusty_gym::open::{Location, open};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let spec = BatchSpec {
        env: EnvSpec::CartPole,
        count: 1024,
        autoreset: Autoreset::SameStep,
    };
    let mut batch = open(&spec, &Location::InProcess)?;

    let _first_observations = batch.reset(Some(42))?;
    let actions = vec![1; batch.env_count()];
    let mut total_reward = 0.0;
    for _ in 0..500 {
        let step = batch.step(&actions)?;
        total_reward += step.rewards.iter().sum::<f32>();
    }
    println!("total reward: {total_reward}");
    Ok(())
}
```

Observations are one flat slice with a row for each environment. A finished environment restarts within the same step, so `observations` already holds the start of its next episode. The last observation of the old episode is in `final_observations`, and `final_indices` says which environments finished. Use `final_observations` to estimate the value of an episode that was cut off by its step limit.

The same seed and actions repeat a run exactly on the same build and platform.

## Use a server

Start the server from a copy of this repository.

```bash
cargo run --release
```

It listens on `127.0.0.1:7450`, which only the same machine can reach. To use the server from the example above, change only the location.

```rust,no_run
use rusty_gym::core::batch::Autoreset;
use rusty_gym::envs::spec::{BatchSpec, EnvSpec};
use rusty_gym::open::{Location, open};
use rusty_gym::remote::client::RemoteConfig;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let spec = BatchSpec {
        env: EnvSpec::CartPole,
        count: 1024,
        autoreset: Autoreset::SameStep,
    };
    let location = Location::Remote(RemoteConfig::new("127.0.0.1:7450"));
    let mut batch = open(&spec, &location)?;

    // Everything after this is the same as before.
    batch.reset(Some(42))?;
    Ok(())
}
```

To accept other machines, give an address.

```bash
cargo run --release -- 0.0.0.0:7450
```

The server has no login or encryption, so do this only on a network you trust. Build the client and server from the same version, because the server refuses a client whose message version differs.

If the connection fails, the batch ends and every later call returns the same error. Open a new batch to carry on.

## Choose between them

Run in-process where you can. A server adds a delay to every step, which matters most for small batches. These are microseconds for one step of a whole batch of CartPoles, with client and server on the same machine.

| Environments | In-process | Server |
|---|---|---|
| 1 | 0.034 | 56 |
| 256 | 4.1 | 67 |
| 4,096 | 57 | 162 |
| 32,768 | 503 | 1,024 |

[The server design](docs/architecture/server.md) explains how these figures were measured, how the client and server talk, and what the server limits.

## Work on the project

```bash
cargo test
```

```bash
cargo clippy --all-targets
```
