# Custom environments and spaces

Status: built.

A user can write an environment in Rust, use it directly in their own program, or serve it to Rust and Python clients that do not have its code. Environments gain continuous actions and observations made of images, whole numbers and real numbers. Every batch reports the return and length of each finished episode.

One rule decides where the code lives. An environment is defined by whoever runs it. In-process that is the caller, and on a server it is the server's owner. Once a batch is open, it works the same in both places.

## Scope

This design adds the following environments, which also test the new parts.

- MiniGrid Empty and DoorKey, for observations with an image and a direction, and for layouts drawn at random
- Pendulum, for continuous actions

It leaves out the following, and [Room for later changes](#room-for-later-changes) says where each would fit.

- Environments written in Python, which have [a design of their own](python-environments.md)
- Whole batches that plug in, such as Atari or a physics engine
- Settings that differ within a batch, action masks and rendering

## Structure

```mermaid
flowchart LR
    rust["Rust program"]
    python["Python program"]

    subgraph author["Written by the environment's author"]
        config["MazeConfig<br/>name, version, settings"]
        env["Maze<br/>Environment"]
    end

    subgraph library["rusty-gym library"]
        open["open(spec, location)"]
        batch["BatchEnv<br/>any Environment"]
        remote["RemoteBatch<br/>client"]
    end

    subgraph server["Server program, built by its owner"]
        registry["Registry<br/>environments by name"]
        served["BatchEnv<br/>one per connection"]
    end

    config -->|builds| env
    rust -->|"MazeConfig"| open
    python -->|"name and settings"| open
    open -->|in-process| batch
    env --> batch
    open --> remote
    remote <-->|"name, settings, spaces"| registry
    config -->|added to| registry
    registry --> served
```

| Part | File | Purpose |
|---|---|---|
| `Environment`, `Layout`, `Array`, `Discrete`, `Continuous` | `src/core/environment.rs`, `src/core/layout.rs` | What an author implements, and the types it reads and writes |
| `Space`, `ActionSpace`, `ObservationSpace` | `src/core/spaces.rs` | Describe actions and observations as plain data |
| `Batch`, `BatchEnv`, `BatchStep`, `Actions`, `Observations` | `src/core/batch.rs` | Step many environments with one call |
| `settings!`, `Settings`, `Value`, `SettingError` | `src/envs/setting.rs` | Declare settings once, and read or change them by name |
| `EnvConfig`, `BatchSpec` | `src/envs/spec.rs` | Tie settings to an environment, and describe a batch |
| `Registry`, `EnvInfo` | `src/envs/registry.rs` | Find environments by name |
| `check_environment` | `src/envs/check.rs` | Tests an author's environment against the shared rules |

## Writing an environment

An author writes the settings, how to build the environment from them, and the environment itself.

```rust
settings! {
    /// Settings for a [`Maze`].
    pub struct MazeConfig {
        /// Cells on each side.
        pub size: usize = 8,
        /// Reward on each step before the goal.
        pub step_reward: f32 = -0.01,
    }
}

impl EnvConfig for MazeConfig {
    const NAME: &'static str = "Maze";
    const VERSION: u32 = 1;
    type Env = Maze;

    fn build(&self) -> Result<Maze, SettingError> {
        check((2..=100).contains(&self.size), "size", "between 2 and 100")?;
        Ok(Maze::new(*self))
    }
}

impl Environment for Maze {
    type Action = Discrete;
    type Observation = (Array<u8>, Discrete);

    fn action_space(&self) -> ActionSpace { /* three moves */ }
    fn observation_space(&self) -> ObservationSpace { /* "image" and "direction" */ }

    fn reset_into(&mut self, seed: Option<u64>, (image, direction): (&mut [u8], &mut u32)) {
        /* starts an episode and writes the first observation */
    }

    fn step_into(
        &mut self,
        action: u32,
        (image, direction): (&mut [u8], &mut u32),
    ) -> Result<StepOutcome, StepError> {
        /* moves, then writes the new observation */
    }
}
```

A Rust program then uses it with no server and no registration.

```rust
let spec = BatchSpec::new(MazeConfig { size: 12, ..Default::default() }, 1024);
let mut batch = open(&spec, &Location::InProcess)?;
batch.reset(Some(42))?;
let step = batch.step(Actions::Discrete(&actions))?;
```

To serve it, the owner builds a small server program.

```rust
let mut registry = Registry::with_builtins();
registry.add::<MazeConfig>()?;
Server::bind(ServerConfig::default(), registry)?.run()
```

Any Python client can open it, without Rust or the maze's code.

```python
rusty_gym.environments(address="127.0.0.1:7450")  # names, versions, settings and defaults
batch = Batch("Maze", 1024, address="127.0.0.1:7450", size=12)
```

`check_environment(&MazeConfig::default())` runs the rules that the built-in environments are tested against. It checks that a seed repeats an episode, that observations stay within their bounds and match the described spaces, and that a failed step changes nothing. It also checks that a server could describe the environment, because names, labels and settings have limits. The built-in environments are tested with the same function. `check_built_environment` runs the rules that need no config.

Some points that an author meets:

- `settings!` already derives `Debug`, `Clone` and `PartialEq`. Add others, such as `Copy`, above the struct.
- A setting that follows another one is an `Option`. `EnvConfig::resolved` fills it in, so that clients see the value in use.
- An observation has at most four parts.
- An environment with `type Action = Continuous` receives a slice of `f32`, which `BatchEnv` has already checked and moved within the bounds. It must still refuse a value that is not finite, for callers that step it directly. `src/envs/pendulum.rs` is an example.
- A server limits the memory of all its batches together. If your environment holds a `Vec`, a `Box` or anything else on the heap, return the most bytes that it can take from `heap_size`. Otherwise the server counts too little, and nothing warns you. `src/envs/minigrid/grid.rs` is an example.
- A server's clients choose the settings, so limit any setting that decides how much memory your environment takes.

## Actions and observations

`type Action` is `Discrete`, which gives `step_into` a `u32`, or `Continuous`, which gives it a slice of `f32`. `type Observation` is `Array<f32>`, `Array<u8>`, `Discrete`, or a tuple of them. Either can also be `Dynamic`, for an environment whose types are known only when it opens, such as one written in Python. The environment receives a place to write each part, already split and typed. Using the wrong type is a compile error for the author and never a failure during training. If the described spaces do not match these types, creating the batch fails.

Each part of an observation has a name, and a space that says what it holds.

| Space | Holds | Gymnasium |
|---|---|---|
| `Real` | `f32` values with a shape, bounds and optional labels | `Box`, `float32` |
| `Byte` | `u8` values with a shape and bounds | `Box`, `uint8` |
| `Discrete` | One whole number below a limit | `Discrete` |

Bounds are one pair for the whole part or one pair for each value, so that a large image does not carry thousands of equal bounds.

`BatchEnv` works for any `Environment` and keeps one block of memory for each part. The type is chosen once for each batch, so stepping has no checks on it. Callers see the parts through `Observations`, which returns a slice by name.

| Caller | CartPole | MiniGrid |
|---|---|---|
| Rust | `step.observations.f32("state")` | `step.observations.u8("image")` and `.discrete("direction")` |
| Python `Batch` | One array, `(n, 4)` | A dictionary of arrays, `(n, 7, 7, 3)` and `(n,)` |
| `VectorEnv` | `Box` | `Dict` of `Box` and `Discrete` |

An environment with one part gives a plain array in Python, so existing training code does not change. `final_observations` has the same form.

The main alternative describes the types only at run time, and gives the environment an object with methods such as `f32(0)`. It has simpler signatures and needs no `Layout` trait. It cost 1 to 2 ns for each environment step, turns an author's mistake into a panic, and makes them refer to parts by number. Reconsider it if authors find the types hard to follow.

## Actions that are out of range

| Action | Result |
|---|---|
| Discrete, not below the limit | Error, and the batch does not change |
| Continuous, not a finite number | Error, and the batch does not change |
| Continuous, finite but out of bounds | Moved to the nearest bound |

Policies for continuous control draw actions from a distribution with no limits, so values past a bound are normal, and Gymnasium's own Pendulum clips them. A value that is not a number always means a fault in the training code. `BatchEnv` does the moving, so an environment only ever sees actions within its bounds.

## Episode totals

`BatchStep` gains two slices in the same order as `final_indices`.

- `final_returns` holds the sum of the rewards of each finished episode, as `f32`. The running sum is kept as `f64`, so that long episodes do not drift.
- `final_lengths` holds the number of steps, as `u32`.

In next-step mode, the step that only restarts an environment counts towards neither. A call to `reset` discards the totals of unfinished episodes. The server sends totals only for finished episodes, so they add 8 bytes for each.

`VectorEnv` reports them as `episode_return` and `episode_length` in `infos`. The usual name `episode` is left alone, because Gymnasium's `RecordEpisodeStatistics` raises an error if something else has used it.

## Settings

`settings!` takes the struct with a default next to each field. It writes the struct, its `Default`, and the functions that list and change settings by name. The comments on the fields become the descriptions that Python shows. Messages and Python arguments work from those names, so a new setting is one line in the environment's own file. Before this design, each one was written by hand in five places.

A setting can be a `usize`, `u32`, `i32`, `i64`, `f32`, boolean, text, a pair or an `Option`. An `Option` lets a default follow another setting, as `goal_pos` does today. MiniGrid's step limit does the same, because it depends on the size.

The checks stay in the environment's file. Errors name the setting, and there are three kinds: an unknown name, a wrong type and a value that breaks a rule. Python raises `TypeError` for the first two and `ValueError` for the third, as it does now, in both locations.

The macro uses only the standard language. The alternative is a derive macro in a crate of its own, which reads more like ordinary Rust and is formatted by `rustfmt`, at the cost of a second crate and three build dependencies. Both would implement the same trait, so authors' environments could move from one to the other. Reconsider if authors struggle with the macro's syntax or errors.

## Finding an environment

A Rust caller passes a config, so the compiler finds the environment and no name is looked up. The same `BatchSpec` works for a server, which receives the name, the version and every setting.

A name is needed only when it is chosen at run time, by a server's clients or in Python. A `Registry` holds the environments by name, and `Registry::with_builtins()` starts with those in the library. `BatchSpec::named("Maze", 1024).set("size", 12)` describes a batch by name from Rust, for a server whose code the caller does not have. A registry is an ordinary value and never global, so one program can run two servers with different environments.

Each entry first checks the settings and describes the spaces, and builds the batch only when asked. The server needs that order to refuse a batch that is too large before it uses the memory.

## Messages

| Request | Body | Reply | Body |
|---|---|---|---|
| `List` | Marker, message version | `Listing` | For each environment, its name, version, and settings with defaults and descriptions |
| `Open` | Marker, message version, name, environment version if known, settings by name, count, restart mode | `Opened` | Environment version, spaces, and every setting in use |
| `Step` | One `u32` for each environment, or its `f32` values | `Stepped` | As before, with observations part by part, and the two totals |

The server describes the spaces, so a client no longer builds an environment to learn them. A typed Rust client sends every setting, as now. A client that opens by name sends only what the caller gave, and `batch.settings` shows what the server used for the rest.

There are now two kinds of version.

- The message version covers the layout of the messages, and becomes 5. Client and server must still have the same one.
- Each environment has its own version, which its author raises when its spaces, defaults or behaviour change. A typed Rust client sends the version it was built with, and the server refuses a different one. A client that opens by name accepts what the server has, and can read it from `batch.env_version`.

A new environment or setting therefore no longer changes the message version. That removes most of the reasons why clients and servers would need upgrading together, which matters once there are ready-built Python packages.

`Failed` gains codes for an unknown setting, a setting of the wrong type and a different environment version. The existing codes keep their numbers.

A client now sizes its memory from what the server describes. It therefore checks the number of parts, each shape, the bounds and the total size before it makes room, and refuses a reply that passes a fixed limit. The server does the same for settings and text.

## Changes to the other designs

- [Server](server.md) no longer leaves out custom environments, and its messages, versions and `Server::bind` change as above.
- [Settings](settings.md) replaces its fixed order of values with names. That decision was left open until something needed it. The defaults and ranges of today's settings stay as they are.
- [Python](python.md) gains `environments`, `final_returns`, `final_lengths` and `env_version`. `observation_space` and `action_space` replace `observation_len`, `action_count`, `observation_low`, `observation_high` and `observation_labels`.

GridWorld, CartPole and Pong give exactly the same episodes as before.

## New environments

| Environment | Actions | Observation | From |
|---|---|---|---|
| `MiniGridEmpty` | 7 discrete | `image` 7 by 7 by 3 bytes, and `direction` below 4 | MiniGrid's Empty |
| `MiniGridDoorKey` | 7 discrete | The same | MiniGrid's DoorKey |
| `Pendulum` | 1 continuous, from -2 to 2 | 3 real numbers | Gymnasium's Pendulum-v1 |

MiniGrid's size stops at 32, because a server's clients choose it and it decides how much memory a batch takes. All three follow the rules and defaults of the originals. Tests replay recorded steps of the originals from the same starting layout, and compare every observation and reward. A seed gives a different layout from the original, because the random generators differ. MiniGrid also returns its task as text, which never changes in these two environments, so it is left out.

## Measured cost

These are nanoseconds for each environment step in the release build on one Linux machine (WSL2), with 4,096 environments and episode totals. Each is a median.

| Environment | Before this design | Now |
|---|---|---|
| GridWorld | 7.9 | 8.4 |
| CartPole | 14.9 | 14.7 |
| Pong | 21.6 | 22.8 |
| Pendulum | | 21 |
| MiniGridEmpty | | 164 |
| MiniGridDoorKey | | 230 |

An earlier prototype compared a layout as a type with types known only at run time. At 32,768 CartPoles they took 14.3 and 16.4 ns.

## Room for later changes

| Later change | Where it fits |
|---|---|
| Whole batches, such as Atari | A registry entry produces a `Batch` and not an `Environment`, so an engine that steps many worlds at once can have its own entry. It would report its own totals and restarts. The library must first let other crates create `Observations` and add such an entry, which are both additions |
| Settings that differ within a batch | Settings have names, so `Open` can say that one of them differs. It needs its own kind of value, because a list already stands for a pair, and `batch.settings` needs a form for it |
| Action masks | Another named part of the observation, as `Array<u8>`. If masked actions are to be refused, the space must say which part is the mask, and the check that `BatchEnv` and `RemoteBatch` share must know it |
| Rendering | A method on `Environment` that writes an image and does nothing by default, with a request of its own |
| Threads within a batch | Inside `BatchEnv`. They slow down environments as cheap as these, so reconsider them with the first costly one |
