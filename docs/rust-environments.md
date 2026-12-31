# Write an environment in Rust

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

## Test a Rust environment

`check_environment` plays a few episodes and returns the first rule that the environment breaks, such as a seed that doesn't repeat an episode. Put it in a test:

```rust,ignore
#[test]
fn test_repeat_keeps_the_rules() {
    check_environment(&RepeatConfig::default()).unwrap();
}
```

## Offer it on a server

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

## Choose the actions and observations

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

## Limit the memory

A server's clients choose the settings, so limit every setting that decides how much memory an environment takes. Do it in `build`, as with `numbers` above.

If the environment keeps a `Vec`, a `Box` or anything else on the heap, also return the most bytes that it can take:

```rust,ignore
fn heap_size(&self) -> usize {
    self.cells.capacity() * std::mem::size_of::<Cell>()
}
```

Without this, a server counts too little memory for each batch and can run out, and nothing warns you.
