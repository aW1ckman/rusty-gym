# Environment settings

Status: built.

The client chooses the settings of an environment, such as Pong's hit reward, when it opens a batch. Every number that shapes an environment is a setting with a default, so a caller names only what it wants to change. Default settings give exactly the same episodes as before settings existed. The settings hold for the life of the batch and are the same for every environment in it.

## How settings travel

```mermaid
flowchart LR
    python["Python keywords"]
    rust["Rust caller"]
    config["PongConfig<br/>defaults plus changes"]
    open["open(spec, location)<br/>checks the settings"]
    local["BatchEnv<br/>in-process"]
    server["Server<br/>checks them again"]

    python --> config
    rust --> config
    config --> open
    open --> local
    open -->|"Open message, every value"| server
```

| Part | File | Purpose |
|---|---|---|
| `PongConfig` and the other configs | The environment's own file | Hold the settings, their defaults and their checks |
| `settings!`, `Value`, `SettingError` | `src/envs/setting.rs` | Declare settings, carry them by name, and say which one is wrong |
| `EnvConfig`, `BatchSpec` | `src/envs/spec.rs` | Name the environment and carry its settings |
| `Open` message | `src/remote/protocol/description.rs` | Sends every setting to the server |
| Keyword arguments | `python/src/arguments.rs` | Turn Python keywords into named values |

## In Rust

A batch with default settings needs no more than this.

```rust
let spec = BatchSpec::new(CartPoleConfig::default(), 1024);
```

To change a setting, name it and leave the rest to the defaults.

```rust
let spec = BatchSpec::new(PongConfig { hit_reward: 0.0, ..Default::default() }, 1024);
```

Each environment has a plain struct with public fields, declared with `settings!`. [The environments design](environments.md) shows how, and how a config leads to its environment.

`Pong::default()` gives a single environment, and `Pong::new(config)` checks the settings first. `BatchSpec::new` restarts finished environments within the same step.

## In Python

```python
batch = Batch("Pong", 1024, hit_reward=0.0)
batch.settings  # every value in use, including the defaults
```

`Batch` and `VectorEnv` keep their keyword arguments, and every setting becomes optional, including those of GridWorld. `settings` returns a new dictionary, so a training run can record exactly what it used and open the same batch again with `Batch("Pong", 1024, **settings)`.

## Settings on offer

| GridWorld | Default | Allowed |
|---|---|---|
| `grid_size` | (5, 5) | Each side from 2 to 4,294,967,295 |
| `start_pos` | (0, 0) | Inside the grid |
| `goal_pos` | The far corner | Inside the grid, and not the start |
| `max_steps` | 100 | 1 to 4,294,967,295, as everywhere |
| `goal_reward`, `timeout_reward`, `step_reward` | 1, -1, -0.01 | Any finite number |

| CartPole | Default | Allowed |
|---|---|---|
| `max_steps` | 500 | At least 1 |
| `gravity` | 9.8 | 0 to 100 |
| `cart_mass`, `pole_mass` | 1, 0.1 | 0.001 to 1,000 |
| `pole_half_length` | 0.5 | 0.01 to 100 |
| `force_magnitude` | 10 | Above 0, at most 1,000 |
| `timestep` | 0.02 | 0.0001 to 1 |
| `position_limit` | 2.4 | 0.1 to 1,000 |
| `angle_limit_degrees` | 12 | 0.1 to 180 |
| `start_range` | 0.05 | 0 to 10 |
| `step_reward`, `fall_reward` | 1, 0 | Any finite number |

| Pong | Default | Allowed |
|---|---|---|
| `max_steps` | 1,000 | At least 1 |
| `hit_reward`, `score_reward`, `concede_reward` | 0.1, 1, -1 | Any finite number |
| `ball_speed` | 0.025 | Above 0, at most 1 |
| `max_vertical_ratio`, `serve_vertical_ratio` | 0.8, 0.5 | 0 to 10, as multiples of `ball_speed` |
| `hit_angle_factor` | 0.1 | At least 0 |
| `ball_size` | 0.0125 | Above 0, below 0.5 |
| `paddle_height` | 0.0833 | Above 0, at most 1 |
| `paddle_width` | 0.025 | Above 0, below 0.5 |
| `paddle_margin` | 0.04 | At least 0, below 0.5 |
| `agent_paddle_speed`, `opponent_paddle_speed` | 0.02 | 0 to 1 |
| `opponent_reaction` | 0.4 | 0 to 1 |
| `opponent_error` | 0.835 | At least 0 |

The defaults of `paddle_height` and `opponent_error` are rounded in this table. Together, `paddle_margin`, `paddle_width` and `ball_size` must be below 0.5, so that the serve starts between the paddles.

| MiniGridEmpty and MiniGridDoorKey | Default | Allowed |
|---|---|---|
| `size` | 8 | 4 to 32, or 5 to 32 for DoorKey |
| `max_steps` | 4 or 10 times the square of `size` | At least 1 |
| `view_size` | 7 | Odd, 3 to 15 |
| `goal_reward` | 1 | Any finite number |
| `step_penalty` | 0.9 | At least 0, and `goal_reward` less this must be finite |
| `random_start`, for Empty only | No | Yes or no |

| Pendulum | Default | Allowed |
|---|---|---|
| `max_steps` | 200 | At least 1 |
| `gravity` | 10 | 0 to 100 |
| `mass`, `length` | 1, 1 | 0.001 to 1,000, 0.01 to 100 |
| `timestep` | 0.05 | 0.0001 to 1 |
| `max_torque`, `max_speed` | 2, 8 | Above 0, at most 1,000 |
| `start_angle`, `start_speed` | Pi, 1 | 0 to pi, 0 to 1,000 |
| `angle_cost`, `speed_cost`, `torque_cost` | 1, 0.1, 0.001 | 0 to 1,000 |

## Settings that depend on each other

Changing one setting should rarely force a caller to change another, so these values follow the ones they depend on.

- `goal_pos` is the far corner of whatever grid is chosen. A fixed default of (4, 4) would lie outside a smaller grid.
- `opponent_error` is a share of the furthest offset at which the opponent's paddle still touches the ball. A fixed distance would leave the opponent standing still once the paddles were made shorter. From 1 upwards it lets reachable balls pass, which makes a weaker opponent.
- Pong's vertical speeds are multiples of `ball_speed`, and a serve is never steeper than `max_vertical_ratio` allows.
- MiniGrid's step limit follows its size, and its reward falls by `step_penalty` over the whole of that limit.
- Pendulum never starts faster than `max_speed`.
- CartPole never starts beyond `position_limit` or `angle_limit_degrees`, so a low limit narrows its starting range.

The spaces follow the settings as well. MiniGrid's image has the shape of its `view_size`. CartPole's bounds are twice its limits, and Pong's come from its speeds. With unusual physics, the last step of a CartPole episode can pass those bounds, so its observation is clamped to them.

By default the ball moves exactly one paddle width in a step. A faster ball could jump over a paddle between two steps, so Pong also checks the path between them.

## Checks and errors

Each environment checks its own settings in one place. A mistake gives a `SettingError`, such as "ball_size must be above 0 and below 0.5". `open` checks before it connects, so a bad setting gives the same error in-process and remotely. The server checks again, because it cannot trust its clients, and refuses an unknown setting, a wrong type and a value out of range with a code for each.

In Python, a value out of range raises `ValueError`. An unknown setting or a wrong type raises `TypeError`, and that includes `True` or `False` in place of a number.

## Messages

`Open` carries settings by name. A config sends all of them, so the server never fills in a value of its own. A caller that opens by name sends only what it was given, and the server returns every setting in use, which `batch.settings` shows. The server refuses a name that it does not know.

## Adding a setting

A new setting is one line in the environment's `settings!`, and a check. Messages and Python need no change. Raise the environment's version, and add the setting to the tables here and to the tests.

## Room for later changes

- Different settings within one batch, for training on varied environments. This already works in-process through `BatchEnv::new`. `BatchSpec` and `Open` would need a list of values for a setting, or a range to draw from.
- Limits or fixed values set by whoever runs the server. The server's own check is the place for them. A client would then need to learn why its value was refused, or which value replaced it.

Settings do not change while a batch is open, because the same seed and actions would no longer repeat an episode. Open a new batch instead.

## Cost

An environment reads its numbers from its settings and not from constants. With 4,096 environments in the release build on one Linux machine (WSL2), a CartPole step went from about 14.4 to 15.8 ns, as the median of three runs. GridWorld stayed near 12 ns and Pong near 24.5 ns, with no difference larger than the variation between runs.
