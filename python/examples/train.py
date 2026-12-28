# /// script
# requires-python = ">=3.12"
# dependencies = ["jax>=0.7", "numpy>=2", "optax>=0.2.4", "rusty-gym"]
#
# [tool.uv.sources]
# rusty-gym = { path = "../.." }
# ///
"""Trains agents on one rusty-gym environment with PPO and compares them with fixed policies.

    uv run python/examples/train.py CartPole

One agent is trained for each seed, and then plays 1,000 new episodes. The script also reports how
the training time splits between stepping the environments, choosing actions and learning.
"""

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from rusty_gym import Batch

SETTINGS: dict[str, dict[str, Any]] = {
    "CartPole": {},
    "GridWorld": {"grid_size": (5, 5), "start_pos": (0, 0), "goal_pos": (4, 4), "max_steps": 100},
    "Pong": {},
}
# Environments in the batch, and environment steps for each agent.
TRAINING_SIZE = {"CartPole": (64, 500_000), "GridWorld": (64, 200_000), "Pong": (256, 3_000_000)}

ROLLOUT_STEPS = 128
EPOCHS = 4
MINIBATCHES = 16
LEARNING_RATE = 1e-3
TRACE_DECAY = 0.95  # the lambda of generalised advantage estimation
CLIP_RANGE = 0.2
ENTROPY_WEIGHT = 0.01
VALUE_WEIGHT = 0.5
MAX_GRADIENT_NORM = 0.5
HIDDEN_SIZE = 64

EVALUATION_EPISODES = 1000
EVALUATION_SEED = 1_000_000  # far from the training seeds

Policy = Callable[[np.ndarray], np.ndarray]


# Networks


def init_mlp(key: jax.Array, sizes: list[int], output_scale: float) -> list[Any]:
    layers = []
    for i, layer_key in enumerate(jax.random.split(key, len(sizes) - 1)):
        scale = output_scale if i == len(sizes) - 2 else np.sqrt(2)
        weights = jax.nn.initializers.orthogonal(scale)(layer_key, (sizes[i], sizes[i + 1]))
        layers.append((weights, jnp.zeros(sizes[i + 1])))
    return layers


def mlp(layers: list[Any], inputs: jax.Array) -> jax.Array:
    for weights, bias in layers[:-1]:
        inputs = jnp.tanh(inputs @ weights + bias)
    weights, bias = layers[-1]
    return inputs @ weights + bias


def init_params(key: jax.Array, observation_len: int, action_count: int) -> dict[str, Any]:
    policy_key, value_key = jax.random.split(key)
    hidden = [observation_len, HIDDEN_SIZE, HIDDEN_SIZE]
    return {
        "policy": init_mlp(policy_key, [*hidden, action_count], output_scale=0.01),
        "value": init_mlp(value_key, [*hidden, 1], output_scale=1.0),
    }


def log_prob_of(logits: jax.Array, actions: jax.Array) -> jax.Array:
    return jnp.take_along_axis(jax.nn.log_softmax(logits), actions[..., None], axis=-1)[..., 0]


@jax.jit
def sample_actions(params, key, observations):
    logits = mlp(params["policy"], observations)
    actions = jax.random.categorical(key, logits)
    return actions, log_prob_of(logits, actions)


@jax.jit
def best_actions(params, observations):
    return mlp(params["policy"], observations).argmax(axis=-1)


# Learning


class Rollout(NamedTuple):
    """What happened in every environment, with one row for each step."""

    observations: np.ndarray
    next_observations: np.ndarray  # the last one of the old episode where an episode ended
    actions: np.ndarray
    log_probs: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    finished: np.ndarray  # terminated or truncated
    is_transition: np.ndarray  # false where next-step mode restarted an environment


def estimate_advantages(params, rollout: Rollout, discount: float) -> tuple[jax.Array, jax.Array]:
    """Returns the advantage of each action and the target for the value of each observation."""
    values = mlp(params["value"], rollout.observations)[..., 0]
    next_values = mlp(params["value"], rollout.next_observations)[..., 0]
    # A truncated episode could have gone on, so its last observation still has a value.
    next_values = jnp.where(rollout.terminated, 0.0, next_values)
    errors = rollout.rewards + discount * next_values - values

    def add_later_errors(advantage, row):
        error, finished = row
        advantage = error + jnp.where(finished, 0.0, discount * TRACE_DECAY * advantage)
        return advantage, advantage

    _, advantages = jax.lax.scan(
        add_later_errors, jnp.zeros_like(errors[0]), (errors, rollout.finished), reverse=True
    )
    return advantages, advantages + values


def loss(params, observations, actions, old_log_probs, advantages, targets, weights):
    def mean(x):
        return (x * weights).sum() / jnp.maximum(weights.sum(), 1.0)

    advantages = advantages - mean(advantages)
    advantages = advantages / (jnp.sqrt(mean(advantages**2)) + 1e-8)

    logits = mlp(params["policy"], observations)
    ratio = jnp.exp(log_prob_of(logits, actions) - old_log_probs)
    clipped = jnp.clip(ratio, 1 - CLIP_RANGE, 1 + CLIP_RANGE)
    policy_loss = -mean(jnp.minimum(ratio * advantages, clipped * advantages))
    value_loss = 0.5 * mean((mlp(params["value"], observations)[..., 0] - targets) ** 2)
    log_probs = jax.nn.log_softmax(logits)
    entropy = -mean((jnp.exp(log_probs) * log_probs).sum(axis=-1))
    return policy_loss + VALUE_WEIGHT * value_loss - ENTROPY_WEIGHT * entropy


@partial(jax.jit, static_argnames="optimiser")
def learn(params, optimiser_state, key, rollout: Rollout, discount, optimiser):
    advantages, targets = estimate_advantages(params, rollout, discount)
    data = (
        rollout.observations,
        rollout.actions,
        rollout.log_probs,
        advantages,
        targets,
        rollout.is_transition.astype(jnp.float32),
    )
    data = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), data)
    size = rollout.actions.size

    def learn_minibatch(state, rows):
        params, optimiser_state = state
        gradients = jax.grad(loss)(params, *(x[rows] for x in data))
        updates, optimiser_state = optimiser.update(gradients, optimiser_state)
        return (optax.apply_updates(params, updates), optimiser_state), None

    def learn_epoch(state, key):
        rows = jax.random.permutation(key, size)[: size - size % MINIBATCHES]
        return jax.lax.scan(learn_minibatch, state, rows.reshape(MINIBATCHES, -1))

    state, _ = jax.lax.scan(learn_epoch, (params, optimiser_state), jax.random.split(key, EPOCHS))
    return state


@cache  # `learn` is compiled again for each new optimiser
def make_optimiser(update_count: int) -> optax.GradientTransformation:
    learning_rate = optax.linear_schedule(LEARNING_RATE, 0.0, update_count * EPOCHS * MINIBATCHES)
    return optax.chain(
        optax.clip_by_global_norm(MAX_GRADIENT_NORM), optax.adam(learning_rate, eps=1e-5)
    )


class Scaler:
    """Shifts and scales each part of an observation by the mean and spread seen so far."""

    def __init__(self, observation_len: int) -> None:
        self.count = 0
        self.mean = np.zeros(observation_len)
        self.variance = np.ones(observation_len)

    def update(self, observations: np.ndarray) -> None:
        """Adds rows of observations, by the parallel form of Welford's method."""
        count = len(observations)
        total = self.count + count
        shift = observations.mean(axis=0, dtype=np.float64) - self.mean
        variance = observations.var(axis=0, dtype=np.float64)
        self.variance = (
            self.variance * self.count + variance * count + shift**2 * self.count * count / total
        ) / total
        self.mean = self.mean + shift * count / total
        self.count = total

    def __call__(self, observations: np.ndarray) -> np.ndarray:
        scaled = (observations - self.mean) / np.sqrt(self.variance + 1e-8)
        return np.clip(scaled, -10, 10).astype(np.float32)


# Training


@dataclass
class Trained:
    policy: Policy
    curve: list[tuple[int, float]]  # steps so far, and the mean return of recent episodes
    seconds: dict[str, float]  # by activity, without the first update, which compiles the code
    timed_steps: int


def train(
    env: str,
    seed: int,
    *,
    env_count: int,
    total_steps: int,
    discount: float,
    autoreset: str = "same_step",
    address: str | None = None,
    report: Callable[[int, float], None] = lambda steps, mean_return: None,
) -> Trained:
    """Trains one agent. `report` receives each new point of the learning curve."""
    update_count = max(total_steps // (env_count * ROLLOUT_STEPS), 1)
    optimiser = make_optimiser(update_count)
    curve: list[tuple[int, float]] = []
    recent_returns: list[np.ndarray] = []
    seconds = dict.fromkeys(["stepping", "acting", "learning", "other"], 0.0)

    with Batch(env, env_count, address=address, autoreset=autoreset, **SETTINGS[env]) as batch:
        key, init_key = jax.random.split(jax.random.key(seed))
        params = init_params(init_key, batch.observation_len, batch.action_count)
        optimiser_state = optimiser.init(params)
        scaler = Scaler(batch.observation_len)

        observations = batch.reset(seed)
        nothing = np.empty(0, dtype=np.int64)
        skip = nothing
        episode_returns = np.zeros(env_count)
        raw_observations: list[np.ndarray] = []

        for update in range(update_count):
            started = time.perf_counter()
            stepping = acting = 0.0
            rows = []
            # The scale stays fixed from choosing actions to learning from them.
            if raw_observations:
                scaler.update(np.concatenate(raw_observations))
                raw_observations.clear()
            key, *step_keys, learn_key = jax.random.split(key, ROLLOUT_STEPS + 2)
            for step_key in step_keys:
                acting_from = time.perf_counter()
                scaled = scaler(observations)
                actions, log_probs = sample_actions(params, step_key, scaled)
                # JAX returns 32-bit integers, which `Batch` would have to convert.
                actions = np.asarray(actions, dtype=np.int64)
                stepping_from = time.perf_counter()
                step = batch.step(actions)
                stepping_until = time.perf_counter()
                acting += stepping_from - acting_from
                stepping += stepping_until - stepping_from

                next_observations = step.observations.copy()
                next_observations[step.final_indices] = step.final_observations
                is_transition = np.ones(env_count, dtype=bool)
                is_transition[skip] = False
                finished = step.terminated | step.truncated
                rows.append(
                    Rollout(
                        observations=scaled,
                        next_observations=scaler(next_observations),
                        actions=actions,
                        log_probs=np.asarray(log_probs),
                        rewards=step.rewards,
                        terminated=step.terminated,
                        finished=finished,
                        is_transition=is_transition,
                    )
                )
                raw_observations.append(observations[is_transition])
                episode_returns += step.rewards
                recent_returns.append(episode_returns[finished])
                episode_returns[finished] = 0.0
                observations = step.observations
                # Those environments restart on the next step instead of acting.
                skip = step.final_indices if batch.autoreset == "next_step" else nothing

            rollout = Rollout(*map(np.stack, zip(*rows, strict=True)))
            learning_from = time.perf_counter()
            params, optimiser_state = jax.block_until_ready(
                learn(params, optimiser_state, learn_key, rollout, discount, optimiser)
            )
            learning = time.perf_counter() - learning_from

            if update > 0:
                elapsed = time.perf_counter() - started
                seconds["stepping"] += stepping
                seconds["acting"] += acting
                seconds["learning"] += learning
                seconds["other"] += elapsed - stepping - acting - learning
            if (update + 1) * 10 // update_count > update * 10 // update_count:
                returns = np.concatenate(recent_returns)
                mean_return = float(returns.mean()) if len(returns) else float("nan")
                curve.append(((update + 1) * env_count * ROLLOUT_STEPS, mean_return))
                report(*curve[-1])
                recent_returns.clear()

    return Trained(
        policy=lambda observations: np.asarray(best_actions(params, scaler(observations))),
        curve=curve,
        seconds=seconds,
        timed_steps=(update_count - 1) * env_count * ROLLOUT_STEPS,
    )


# Comparison


class Score(NamedTuple):
    """Averages over episodes. The last three are percentages that add up to 100."""

    mean_return: float
    length: float
    won: float  # ended by the rules with a positive reward
    lost: float  # ended by the rules with any other reward
    timed_out: float


def evaluate(env: str, policy: Policy, seed: int) -> Score:
    """Plays one episode in each of many environments.

    Counting only the first episode of each matters, because short episodes would otherwise be
    counted more often than long ones.
    """
    returns = np.zeros(EVALUATION_EPISODES)
    lengths = np.zeros(EVALUATION_EPISODES)
    won = np.zeros(EVALUATION_EPISODES, dtype=bool)
    lost = np.zeros(EVALUATION_EPISODES, dtype=bool)
    playing = np.ones(EVALUATION_EPISODES, dtype=bool)
    with Batch(env, EVALUATION_EPISODES, **SETTINGS[env]) as batch:
        observations = batch.reset(EVALUATION_SEED + seed)
        while playing.any():
            step = batch.step(policy(observations))
            returns += step.rewards * playing
            lengths += playing
            won |= playing & step.terminated & (step.rewards > 0)
            lost |= playing & step.terminated & (step.rewards <= 0)
            playing &= ~(step.terminated | step.truncated)
            observations = step.observations
    timed_out = ~(won | lost)
    return Score(returns.mean(), lengths.mean(), *(100 * x.mean() for x in (won, lost, timed_out)))


def random_policy(env: str, seed: int) -> Policy:
    generator = np.random.default_rng(seed)
    with Batch(env, 1, **SETTINGS[env]) as batch:
        action_count = batch.action_count
    return lambda observations: generator.integers(action_count, size=len(observations))


def follow_ball(observations: np.ndarray) -> np.ndarray:
    """Keeps the middle of Pong's paddle level with the middle of the ball."""
    ball_size, paddle_height, paddle_speed = 0.0125, 20 / 240, 0.02
    distance = (observations[:, 1] + ball_size / 2) - (observations[:, 4] + paddle_height / 2)
    stay, up, down = 0, 1, 2
    return np.select([distance < -paddle_speed / 2, distance > paddle_speed / 2], [up, down], stay)


def print_scores(name: str, scores: list[Score]) -> None:
    columns = np.array(scores)
    spread = columns.std(axis=0, ddof=1) if len(scores) > 1 else np.zeros(columns.shape[1])
    cells = [f"{m:8.2f} ± {s:<6.2f}" for m, s in zip(columns.mean(axis=0), spread, strict=True)]
    print(f"{name:<12}", *cells)


def positive_int(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError(f"{number} is too small; use at least 1")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("env", choices=SETTINGS)
    parser.add_argument("--seeds", type=positive_int, default=5, help="number of agents to train")
    parser.add_argument("--envs", type=positive_int, help="environments in the batch")
    parser.add_argument("--steps", type=positive_int, help="environment steps for each agent")
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--autoreset", choices=["same_step", "next_step"], default="same_step")
    parser.add_argument("--address", help="train on a server, such as 127.0.0.1:7450")
    args = parser.parse_args()
    default_envs, default_steps = TRAINING_SIZE[args.env]
    env_count = args.envs or default_envs

    print(f"{args.env}, {env_count} environments, learning on {jax.devices()[0]}")
    seconds = dict.fromkeys(["stepping", "acting", "learning", "other"], 0.0)
    timed_steps = 0
    scores = []
    for seed in range(args.seeds):
        print(f"seed {seed}, mean return:", end="", flush=True)
        trained = train(
            args.env,
            seed,
            env_count=env_count,
            total_steps=args.steps or default_steps,
            discount=args.discount,
            autoreset=args.autoreset,
            address=args.address,
            report=lambda _, mean_return: print(f" {mean_return:.2f}", end="", flush=True),
        )
        print()
        scores.append(evaluate(args.env, trained.policy, seed))
        timed_steps += trained.timed_steps
        for activity, spent in trained.seconds.items():
            seconds[activity] += spent

    print(
        f"\nMean ± standard deviation over {args.seeds} seeds, {EVALUATION_EPISODES} episodes each"
    )
    print(
        f"{'':<12}",
        *(f"{name:>8}{'':9}" for name in ("return", "length", "won %", "lost %", "timed out %")),
    )
    print_scores("trained", scores)
    seeds = range(args.seeds)
    print_scores("random", [evaluate(args.env, random_policy(args.env, s), s) for s in seeds])
    if args.env == "Pong":
        print_scores("follow ball", [evaluate(args.env, follow_ball, s) for s in seeds])

    total = sum(seconds.values())
    if total > 0:
        shares = ", ".join(f"{name} {100 * s / total:.1f}%" for name, s in seconds.items())
        print(f"\nTraining time: {shares}")
        print(f"Environment steps a second while training: {timed_steps / total:,.0f}")


if __name__ == "__main__":
    main()
