# Built-in environments

What each environment asks of the agent, what its actions and observations mean, and every setting it has. [The guide](guide.md#environments) shows how to open one.

- [CartPole](#cartpole)
- [GridWorld](#gridworld)
- [Pong](#pong)
- [Pendulum](#pendulum)
- [MiniGridEmpty](#minigridempty)
- [MiniGridDoorKey](#minigriddoorkey)

To read the same facts in Python, use `environments` and the spaces of a batch:

```python
from rusty_gym import Batch, environments

cartpole = environments()["CartPole"]
print(cartpole.settings["gravity"])  # 9.8
print(cartpole.descriptions["gravity"])

batch = Batch("CartPole", 16)
print(batch.observation_space.labels)  # ['cart_pos', 'cart_vel', 'pole_angle', 'pole_vel']
```

In Rust, each environment has a struct with the same settings, such as `rusty_gym::envs::pong::PongConfig`.

A few things hold for all of them:

- A setting outside its allowed values raises `ValueError`, or `SettingError` in Rust.
- `max_steps` can be at most 4,294,967,295. An episode that reaches it is truncated.
- Rewards can be any finite number, unless the table says otherwise.

## CartPole

Balance a pole on a cart by pushing the cart left or right. The episode ends when the pole leans too far or the cart leaves the track.

| Action | Meaning |
|---|---|
| 0 | Push left |
| 1 | Push right |

| Observation | Meaning |
|---|---|
| 0 | Position of the cart in metres |
| 1 | Speed of the cart in m/s |
| 2 | Angle of the pole in radians, where 0 is upright |
| 3 | Angular speed of the pole in rad/s |

| Setting | Default | Allowed | What it does |
|---|---|---|---|
| `max_steps` | `500` | At least 1 | Steps in an episode |
| `gravity` | `9.8` | 0 to 100 | Gravity in m/s² |
| `cart_mass` | `1.0` | 0.001 to 1,000 | Mass of the cart in kg |
| `pole_mass` | `0.1` | 0.001 to 1,000 | Mass of the pole in kg |
| `pole_half_length` | `0.5` | 0.01 to 100 | Half the length of the pole in metres |
| `force_magnitude` | `10.0` | Above 0, at most 1,000 | Force of each push in newtons |
| `timestep` | `0.02` | 0.0001 to 1 | Seconds that pass in each step |
| `position_limit` | `2.4` | 0.1 to 1,000 | Distance from the centre that ends the episode, in metres |
| `angle_limit_degrees` | `12.0` | 0.1 to 180 | Lean that ends the episode, in degrees |
| `start_range` | `0.05` | 0 to 10 | Each of the four values starts between minus this and this |
| `step_reward` | `1.0` | Any | Reward for each step that keeps the pole up |
| `fall_reward` | `0.0` | Any | Reward for the step that ends the episode |

The cart and pole never start beyond their own limits, so a low limit narrows the starting range.

## GridWorld

Walk from one cell of a grid to another. The start and the goal are the same in every episode, so nothing here is random.

| Action | Meaning |
|---|---|
| 0 | Up, which raises `y` |
| 1 | Down |
| 2 | Left |
| 3 | Right, which raises `x` |

A move into the edge of the grid leaves the agent where it is.

| Observation | Meaning |
|---|---|
| 0 | `x` of the agent, from 0 at the left to 1 at the right |
| 1 | `y` of the agent, from 0 at the bottom to 1 at the top |

| Setting | Default | Allowed | What it does |
|---|---|---|---|
| `grid_size` | `(5, 5)` | Each side from 2 to 4,294,967,295 | Width and height in cells |
| `start_pos` | `(0, 0)` | Inside the grid | Cell where the agent starts, as `(x, y)` |
| `goal_pos` | `(4, 4)` | Inside the grid, and not the start | Cell to reach. If you leave it out, it is the far corner of any `grid_size` |
| `max_steps` | `100` | At least 1 | Steps in an episode |
| `goal_reward` | `1.0` | Any | Reward for reaching the goal |
| `timeout_reward` | `-1.0` | Any | Reward for running out of steps |
| `step_reward` | `-0.01` | Any | Reward for every other step |

## Pong

Play Pong against a scripted opponent. The agent has the left paddle, and the episode ends when either side scores.

| Action | Meaning |
|---|---|
| 0 | Stay |
| 1 | Up |
| 2 | Down |

The court is 1 wide and 1 high, with 0 at the left and at the top. Positions are those of the top left corner of the ball or paddle.

| Observation | Meaning |
|---|---|
| 0, 1 | Position of the ball, across and down |
| 2, 3 | Speed of the ball in each step, across and down |
| 4 | Height of the agent's paddle |
| 5 | Height of the opponent's paddle |

| Setting | Default | Allowed | What it does |
|---|---|---|---|
| `max_steps` | `1000` | At least 1 | Steps in an episode |
| `hit_reward` | `0.1` | Any | Reward when the agent hits the ball |
| `score_reward` | `1.0` | Any | Reward when the agent scores |
| `concede_reward` | `-1.0` | Any | Reward when the opponent scores |
| `ball_speed` | `0.025` | Above 0, at most 1 | Distance the ball moves across in each step |
| `max_vertical_ratio` | `0.8` | 0 to 10 | Fastest vertical speed, as a multiple of `ball_speed` |
| `serve_vertical_ratio` | `0.5` | 0 to 10 | The same for a serve. No effect above `max_vertical_ratio` |
| `hit_angle_factor` | `0.1` | At least 0 | How much a hit away from the middle of the paddle turns the ball |
| `ball_size` | `0.0125` | Above 0, below 0.5 | Width and height of the ball |
| `paddle_height` | `0.0833` | Above 0, at most 1 | Height of both paddles. The exact default is 20/240 |
| `paddle_width` | `0.025` | Above 0, below 0.5 | Width of both paddles |
| `paddle_margin` | `0.04` | At least 0, below 0.5 | Gap between each paddle and the wall behind it |
| `agent_paddle_speed` | `0.02` | 0 to 1 | Distance the agent's paddle moves in a step |
| `opponent_paddle_speed` | `0.02` | 0 to 1 | The same for the opponent |
| `opponent_reaction` | `0.4` | 0 to 1 | Chance that the opponent reacts in each step |
| `opponent_error` | `0.835` | At least 0 | How far off the ball the opponent lets its paddle be, as a share of the paddle's reach |

`paddle_margin`, `paddle_width` and `ball_size` must add up to less than 0.5.

To make the opponent weaker, lower `opponent_reaction` or raise `opponent_error`. From 1 upwards, `opponent_error` lets balls pass that the paddle could have reached.

## Pendulum

Swing a pendulum upright and hold it there. With the default settings, the motor is too weak to lift it in one go. The rules follow Gymnasium's Pendulum. An episode never ends early, so it is always truncated.

The action is one real number, the torque. It goes from `-max_torque` to `max_torque`, and a value beyond that counts as the nearest limit.

| Observation | Meaning |
|---|---|
| 0 | Cosine of the angle, which is 1 when upright |
| 1 | Sine of the angle |
| 2 | Angular speed in rad/s |

The reward is never above 0. In each step it is minus the sum of these three, taken before the move:

- `angle_cost` × angle², where the angle is in radians from upright
- `speed_cost` × angular speed²
- `torque_cost` × torque²

| Setting | Default | Allowed | What it does |
|---|---|---|---|
| `max_steps` | `200` | At least 1 | Steps in an episode |
| `gravity` | `10.0` | 0 to 100 | Gravity in m/s² |
| `mass` | `1.0` | 0.001 to 1,000 | Mass in kg |
| `length` | `1.0` | 0.01 to 100 | Length in metres |
| `timestep` | `0.05` | 0.0001 to 1 | Seconds that pass in each step |
| `max_torque` | `2.0` | Above 0, at most 1,000 | Strongest torque |
| `max_speed` | `8.0` | Above 0, at most 1,000 | Fastest angular speed in rad/s |
| `start_angle` | `3.1416` | 0 to pi | Furthest starting angle from upright, in radians. The default is pi, so it can start anywhere |
| `start_speed` | `1.0` | 0 to 1,000 | Fastest starting speed in rad/s. Never above `max_speed` |
| `angle_cost` | `1.0` | 0 to 1,000 | Weight of the angle in the reward |
| `speed_cost` | `0.1` | 0 to 1,000 | Weight of the speed in the reward |
| `torque_cost` | `0.001` | 0 to 1,000 | Weight of the torque in the reward |

## MiniGridEmpty

Cross an empty room to the green goal in the bottom right corner. The agent sees only the cells ahead of it. The rules follow [MiniGrid's](https://github.com/Farama-Foundation/Minigrid) Empty.

| Action | Meaning |
|---|---|
| 0 | Turn left |
| 1 | Turn right |
| 2 | Move forward |
| 3 | Pick up the key ahead |
| 4 | Put the key down in the empty cell ahead |
| 5 | Open or close the door ahead |
| 6 | Do nothing |

An observation has two parts:

| Part | Holds |
|---|---|
| `image` | What the agent sees, `view_size` by `view_size` cells with 3 bytes each |
| `direction` | Where the agent faces: 0 right, 1 down, 2 left, 3 up |

`image[column, row]` is seen from the agent, which stands in the middle of the last row and looks towards row 0. Its own cell shows what it carries. The 3 bytes of a cell are:

| Byte | Values |
|---|---|
| 0, the object | 0 not visible, 1 empty, 2 wall, 4 door, 5 key, 8 goal |
| 1, the colour | 1 green, 4 yellow, 5 grey, and 0 for an empty cell |
| 2, the state of a door | 0 open, 1 closed, 2 locked |

Reaching the goal gives `goal_reward - step_penalty × steps / max_steps`, so a faster agent earns more. Every other step gives 0.

| Setting | Default | Allowed | What it does |
|---|---|---|---|
| `size` | `8` | 4 to 32 | Cells on each side of the room, with its walls |
| `max_steps` | `256` | At least 1 | Steps in an episode. If you leave it out, it is 4 × `size`² |
| `view_size` | `7` | Odd, 3 to 15 | Cells on each side of what the agent sees |
| `random_start` | `False` | `True` or `False` | Starts in a random cell and direction, and not in the top left corner facing right |
| `goal_reward` | `1.0` | Any | Reward at the goal, before the penalty |
| `step_penalty` | `0.9` | At least 0 | Part of the reward lost by using every step |

## MiniGridDoorKey

Pick up a yellow key, unlock the door with it, and reach the goal in the room behind. The rules follow MiniGrid's DoorKey, and the rooms, the door, the key and the start differ in every episode.

The actions, observations and reward are those of [MiniGridEmpty](#minigridempty). The agent can't see through walls or a closed door, and those cells show 0 for not visible.

| Setting | Default | Allowed | What it does |
|---|---|---|---|
| `size` | `8` | 5 to 32 | Cells on each side of the grid, with its walls |
| `max_steps` | `640` | At least 1 | Steps in an episode. If you leave it out, it is 10 × `size`² |
| `view_size` | `7` | Odd, 3 to 15 | Cells on each side of what the agent sees |
| `goal_reward` | `1.0` | Any | Reward at the goal, before the penalty |
| `step_penalty` | `0.9` | At least 0 | Part of the reward lost by using every step |
