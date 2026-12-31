from __future__ import annotations

import contextlib
import gc
import importlib
import re
import subprocess
import sys
import threading
import types
from dataclasses import dataclass

import gymnasium
import numba
import numpy as np
import pytest
from conftest import GRID_WORLD, ROOT, assert_same_observations
from gymnasium.wrappers import vector as wrappers
from numba import njit
from numba.core.dispatcher import Dispatcher
from rusty_gym import Batch, Space
from rusty_gym.gymnasium import VectorEnv
from rusty_gym.numba import (
    Environment,
    RuleError,
    _next_u64,
    check_environment,
    integers,
    normal,
    uniform,
)


@contextlib.contextmanager
def capture_unraisable():
    """Replaces sys.unraisablehook and yields the list of captured unraisable records."""
    captured = []
    old_hook = sys.unraisablehook
    sys.unraisablehook = captured.append
    try:
        yield captured
    finally:
        sys.unraisablehook = old_hook


# --- Space constructors ---


def test_space_real_valid_forms():
    scalar = Space.real((2, 3), -1.0, 2.5)
    assert scalar.kind == "real"
    assert scalar.shape == (2, 3)
    assert scalar.dtype == np.dtype(np.float32)
    assert scalar.n is None
    assert scalar.labels == []
    np.testing.assert_array_equal(scalar.low, np.full((2, 3), -1.0, dtype=np.float32))
    np.testing.assert_array_equal(scalar.high, np.full((2, 3), 2.5, dtype=np.float32))

    # Scalar bounds equal array bounds with the same values.
    per_elem = Space.real(
        (2, 3),
        np.full((2, 3), -1.0, dtype=np.float64),
        [[2.5, 2.5, 2.5], [2.5, 2.5, 2.5]],
    )
    assert scalar == per_elem

    # Mixed scalar and array bounds, infinity, integer bounds and labels.
    mixed = Space.real(
        (2,),
        -np.inf,
        [1, np.inf],
        labels=("x", "y"),
    )
    np.testing.assert_array_equal(mixed.low, np.array([-np.inf, -np.inf], dtype=np.float32))
    np.testing.assert_array_equal(mixed.high, np.array([1.0, np.inf], dtype=np.float32))
    assert mixed.labels == ["x", "y"]

    # 0-dimensional real space.
    zero_d = Space.real((), np.int32(0), np.float32(1.0))
    assert zero_d.shape == ()
    assert zero_d.low.shape == ()
    assert zero_d.high.shape == ()


def test_space_byte_valid_forms():
    default = Space.byte((4, 5))
    assert default.kind == "byte"
    assert default.shape == (4, 5)
    assert default.dtype == np.dtype(np.uint8)
    assert default.n is None
    assert default.labels == []
    np.testing.assert_array_equal(default.low, np.zeros((4, 5), dtype=np.uint8))
    np.testing.assert_array_equal(default.high, np.full((4, 5), 255, dtype=np.uint8))

    mixed = Space.byte((2,), high=np.array([10, 20], dtype=np.int64))
    np.testing.assert_array_equal(mixed.low, np.array([0, 0], dtype=np.uint8))
    np.testing.assert_array_equal(mixed.high, np.array([10, 20], dtype=np.uint8))
    assert mixed == Space.byte((2,), [0, 0], (10, 20))


def test_space_discrete_valid_forms():
    for n in (1, 4, np.int64(7), 2**32 - 1):
        space = Space.discrete(n)
        assert space.kind == "discrete"
        assert space.shape == ()
        assert space.dtype == np.dtype(np.int64)
        assert space.n == int(n)
        assert space.low is None
        assert space.high is None
        assert space.labels == []


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        # Bad shape types and rules.
        (lambda: Space.real([2], 0.0, 1.0), TypeError, "tuple of whole numbers"),
        (lambda: Space.real(2, 0.0, 1.0), TypeError, "tuple of whole numbers"),
        (lambda: Space.real((True,), 0.0, 1.0), TypeError, "boolean"),
        (lambda: Space.real((np.bool_(True),), 0.0, 1.0), TypeError, "boolean"),
        (lambda: Space.real((1.5,), 0.0, 1.0), TypeError, "shape"),
        (lambda: Space.real((-1,), 0.0, 1.0), ValueError, "shape"),
        (lambda: Space.real((0, 2), 0.0, 1.0), ValueError, "at least one value"),
        (lambda: Space.real((2**60, 2**60), 0.0, 1.0), ValueError, "fits in usize"),
        # Bad real bounds and labels.
        (lambda: Space.real((2,), True, 1.0), TypeError, "wrong type"),
        (lambda: Space.real((2,), 0.0, np.bool_(True)), TypeError, "wrong type"),
        (lambda: Space.real((2,), np.array([True, False]), 1.0), TypeError, "wrong type"),
        (lambda: Space.real((2,), "0", 1.0), TypeError, "wrong type"),
        (lambda: Space.real((2,), None, 1.0), TypeError, "wrong type"),
        (lambda: Space.real((2,), [0.0], 1.0), ValueError, "wrong shape"),
        (lambda: Space.real((2,), np.zeros((3,)), 1.0), ValueError, "shape"),
        (lambda: Space.real((2,), 2.0, 1.0), ValueError, "at most its high bound"),
        (lambda: Space.real((2,), float("nan"), 1.0), ValueError, "not NaN"),
        (lambda: Space.real((2,), 0.0, float("nan")), ValueError, "not NaN"),
        (lambda: Space.real((2,), 0.0, 1e40), ValueError, "overflows float32"),
        (lambda: Space.real((2,), 0.0, 10**400), TypeError, "wrong type"),
        (lambda: Space.real((2,), 0.0, 1.0, labels=("only_one",)), ValueError, "one for each"),
        (lambda: Space.real((2,), 0.0, 1.0, labels="ab"), TypeError, "labels"),
        (lambda: Space.real((2,), 0.0, 1.0, labels=[1, 2]), TypeError, "labels"),
        (lambda: Space.real((2,), 0.0, 1.0, labels=None), TypeError, "labels"),
        # Bad byte bounds.
        (lambda: Space.byte((2,), 0.0, 255), TypeError, "whole number"),
        (lambda: Space.byte((2,), 0, 255.0), TypeError, "whole number"),
        (lambda: Space.byte((2,), True, 255), TypeError, "whole number"),
        (lambda: Space.byte((2,), 0, np.bool_(True)), TypeError, "whole number"),
        (lambda: Space.byte((2,), [0, 1.0], 255), TypeError, "whole number"),
        (lambda: Space.byte((2,), np.array([0.0, 1.0]), 255), TypeError, "whole number"),
        (lambda: Space.byte((2,), np.array([True, False]), 255), TypeError, "whole number"),
        (lambda: Space.byte((2,), "0", 255), TypeError, "whole number"),
        (lambda: Space.byte((2,), 0, 2**63), ValueError, "0 to 255"),
        (lambda: Space.real((2, 2), [[1, 2], [3]], 9), ValueError, "wrong shape"),
        (lambda: Space.byte((2,), -1, 255), ValueError, "0 to 255"),
        (lambda: Space.byte((2,), 0, 256), ValueError, "0 to 255"),
        (lambda: Space.byte((2,), [0, 256], 255), ValueError, "0 to 255"),
        (lambda: Space.byte((2,), np.array([-1, 0]), 255), ValueError, "0 to 255"),
        (lambda: Space.byte((2,), np.array([0, 256]), 255), ValueError, "0 to 255"),
        (lambda: Space.byte((2,), 10, 5), ValueError, "at most its high bound"),
        (lambda: Space.byte((2,), [0], 255), ValueError, "wrong shape"),
        (lambda: Space.byte((0,)), ValueError, "at least one value"),
        # Bad discrete limits.
        (lambda: Space.discrete(0), ValueError, "at least 1"),
        (lambda: Space.discrete(-1), ValueError, "out of range"),
        (lambda: Space.discrete(2**32), ValueError, "out of range"),
        (lambda: Space.discrete(True), TypeError, "boolean"),
        (lambda: Space.discrete(np.bool_(True)), TypeError, "boolean"),
        (lambda: Space.discrete(4.0), TypeError, "wrong type"),
        (lambda: Space.discrete("4"), TypeError, "wrong type"),
    ],
)
def test_space_rejects_invalid_arguments(call, error, message):
    with pytest.raises(error, match=message):
        call()


# --- Documented GemGrid example ---


def load_gem_grid_from_docs():
    text = (ROOT / "docs/python-environments.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    gem_block = next(block for block in blocks if 'Environment(\n    "GemGrid"' in block)
    # Leaves out the batch that the example opens, so that nothing is compiled yet.
    definition = gem_block.split("\nbatch = ")[0]
    namespace: dict = {}
    exec(definition, namespace)
    return namespace["gem_grid"]


def test_documented_gem_grid_runs_in_batch_and_vector_env():
    gem_grid = load_gem_grid_from_docs()
    assert gem_grid.name == "GemGrid"
    assert gem_grid.version == 1

    with Batch(gem_grid, 16, size=8) as batch:
        assert batch.env == "GemGrid"
        assert batch.env_version == 1
        assert batch.settings == {"size": 8, "step_reward": -0.01, "max_steps": 32}
        obs = batch.reset(seed=42)
        assert obs["grid"].shape == (16, 8, 8)
        assert obs["grid"].dtype == np.uint8
        assert obs["column"].shape == (16,)
        assert obs["column"].dtype == np.int64
        # Every grid starts with agent (1) at (0, 0) and exactly one gem (2).
        assert (obs["grid"][:, 0, 0] == 1).all()
        assert ((obs["grid"] == 2).sum(axis=(1, 2)) == 1).all()

        finished = 0
        for step_idx in range(100):
            actions = (step_idx + np.arange(16)) % 4
            step = batch.step(actions)
            finished += len(step.final_indices)
            assert ((step.observations["grid"] == 2).sum(axis=(1, 2)) == 1).all()
        assert finished >= 16

    vec = VectorEnv(gem_grid, 8, size=6)
    try:
        obs, infos = vec.reset(seed=7)
        assert infos == {}
        assert obs in vec.observation_space
        assert vec.settings == {"size": 6, "step_reward": -0.01, "max_steps": 24}
        for step_idx in range(60):
            obs, rewards, term, trunc, infos = vec.step((step_idx + np.arange(8)) % 4)
            assert obs in vec.observation_space
    finally:
        vec.close()


# --- Continuous action environment & VectorEnv wrappers ---


@dataclass
class PointSettings:
    max_steps: int = 10
    target: float = 2.0


def make_continuous_env():
    def reset(state, rng, settings, observation):
        state.pos[0] = uniform(rng, -0.5, 0.5)
        state.pos[1] = uniform(rng, -0.5, 0.5)
        observation[0] = state.pos[0]
        observation[1] = state.pos[1]

    def step(state, rng, settings, action, observation):
        state.pos[0] += action[0]
        state.pos[1] += action[1]
        state.steps += 1
        observation[0] = state.pos[0]
        observation[1] = state.pos[1]
        reached = state.pos[0] >= settings.target
        truncated = state.steps >= settings.max_steps
        reward = 1.0 if reached else -0.1
        return reward, reached, truncated

    return Environment(
        "Point",
        settings=PointSettings,
        state=[("pos", np.float32, (2,)), ("steps", np.int32)],
        observation_space=Space.real((2,), -100.0, 100.0, labels=("x", "y")),
        action_space=Space.real((2,), -1.0, 1.0, labels=("dx", "dy")),
        reset=reset,
        step=step,
        version=3,
    )


@pytest.mark.parametrize("autoreset", ["same_step", "next_step"])
def test_continuous_actions_clamping_and_wrappers(autoreset):
    env = make_continuous_env()
    with Batch(env, 4, autoreset=autoreset) as batch:
        assert batch.env == "Point"
        assert batch.env_version == 3
        assert isinstance(batch.observation_space, Space)
        assert batch.action_space == Space.real((2,), -1.0, 1.0, labels=("dx", "dy"))
        first = batch.reset(seed=9)
        assert (first.shape, first.dtype) == ((4, 2), np.float32)

        # Out-of-bounds finite actions are clamped to [-1, 1].
        step1 = batch.step(np.full((4, 2), 5.0, dtype=np.float32))
        np.testing.assert_allclose(step1.observations, first + 1.0, rtol=1e-6)

        # Non-finite actions are rejected without changing the batch.
        with pytest.raises(ValueError, match="non-finite"):
            batch.step(np.array([[np.nan, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]))
        step2 = batch.step(np.full((4, 2), -5.0, dtype=np.float32))
        np.testing.assert_allclose(step2.observations, step1.observations - 1.0, rtol=1e-6)

    vec = wrappers.NormalizeObservation(
        wrappers.RecordEpisodeStatistics(VectorEnv(env, 3, autoreset="next_step"))
    )
    obs, _ = vec.reset(seed=5)
    assert obs.shape == (3, 2)
    for _ in range(30):
        obs, *_ = vec.step(np.full((3, 2), 1.0, dtype=np.float32))
    assert len(vec.env.return_queue) >= 3
    vec.close()


# --- Determinism, isolation, state zeroing & restarts matching built-in GridWorld ---


@dataclass
class PyGridSettings:
    grid_size: tuple[int, int] = (5, 5)
    start_pos: tuple[int, int] = (0, 0)
    goal_pos: tuple[int, int] | None = None
    max_steps: int = 100
    goal_reward: float = 1.0
    timeout_reward: float = -1.0
    step_reward: float = -0.01

    def __post_init__(self):
        if self.goal_pos is None:
            self.goal_pos = (self.grid_size[0] - 1, self.grid_size[1] - 1)


def make_py_gridworld():
    def reset(state, rng, settings, observation):
        state.x = settings.start_pos[0]
        state.y = settings.start_pos[1]
        observation[0] = np.float32(state.x) / np.float32(settings.grid_size[0] - 1)
        observation[1] = np.float32(state.y) / np.float32(settings.grid_size[1] - 1)

    def step(state, rng, settings, action, observation):
        if action == 0 and state.y + 1 < settings.grid_size[1]:
            state.y += 1
        elif action == 1 and state.y > 0:
            state.y -= 1
        elif action == 2 and state.x > 0:
            state.x -= 1
        elif action == 3 and state.x + 1 < settings.grid_size[0]:
            state.x += 1
        state.steps += 1
        observation[0] = np.float32(state.x) / np.float32(settings.grid_size[0] - 1)
        observation[1] = np.float32(state.y) / np.float32(settings.grid_size[1] - 1)
        if state.x == settings.goal_pos[0] and state.y == settings.goal_pos[1]:
            return settings.goal_reward, True, False
        if state.steps >= settings.max_steps:
            return settings.timeout_reward, False, True
        return settings.step_reward, False, False

    return Environment(
        "PyGridWorld",
        settings=PyGridSettings,
        state=[("x", np.int64), ("y", np.int64), ("steps", np.int64)],
        observation_space=Space.real((2,), 0.0, 1.0, labels=("x", "y")),
        action_space=Space.discrete(4),
        reset=reset,
        step=step,
    )


@pytest.mark.parametrize("autoreset", ["same_step", "next_step"])
def test_restarts_and_totals_match_builtin_gridworld(autoreset):
    py_grid = make_py_gridworld()
    count = 6
    with (
        Batch(py_grid, count, autoreset=autoreset, **GRID_WORLD) as actual,
        Batch("GridWorld", count, autoreset=autoreset, **GRID_WORLD) as expected,
    ):
        assert actual.settings == expected.settings
        assert_same_observations(actual.reset(seed=42), expected.reset(seed=42))
        finished = 0
        for step_idx in range(300):
            actions = (step_idx * 3 + np.arange(count)) % 4
            got = actual.step(actions)
            want = expected.step(actions)
            assert_same_observations(got.observations, want.observations)
            np.testing.assert_array_equal(got.rewards, want.rewards)
            np.testing.assert_array_equal(got.terminated, want.terminated)
            np.testing.assert_array_equal(got.truncated, want.truncated)
            np.testing.assert_array_equal(got.final_indices, want.final_indices)
            assert_same_observations(got.final_observations, want.final_observations)
            np.testing.assert_array_equal(got.final_returns, want.final_returns)
            np.testing.assert_array_equal(got.final_lengths, want.final_lengths)
            finished += len(got.final_indices)
        assert finished > count * 3


@pytest.mark.parametrize("autoreset", ["same_step", "next_step"])
def test_same_seed_repeats_with_other_batches_open(autoreset):
    gem_grid = load_gem_grid_from_docs()
    with (
        Batch(gem_grid, 5, autoreset=autoreset) as a,
        Batch(gem_grid, 5, autoreset=autoreset) as b,
        Batch(gem_grid, 5, autoreset=autoreset) as distractor,
    ):
        obs_a = a.reset(seed=123)
        distractor.reset(seed=999)
        for _ in range(15):
            distractor.step(np.zeros(5, dtype=np.int64))
        obs_b = b.reset(seed=123)
        assert_same_observations(obs_a, obs_b)

        for step_idx in range(80):
            actions = (step_idx + np.arange(5)) % 4
            step_a = a.step(actions)
            distractor.step((step_idx + 1 + np.arange(5)) % 4)
            step_b = b.step(actions)
            assert_same_observations(step_a.observations, step_b.observations)
            np.testing.assert_array_equal(step_a.rewards, step_b.rewards)
            np.testing.assert_array_equal(step_a.terminated, step_b.terminated)
            np.testing.assert_array_equal(step_a.truncated, step_b.truncated)
            np.testing.assert_array_equal(step_a.final_indices, step_b.final_indices)

        # reset(None) carries on with the generator, so both batches still agree and differ from
        # their initial seeded observation.
        cont_a = a.reset()
        cont_b = b.reset()
        assert_same_observations(cont_a, cont_b)
        assert not np.array_equal(cont_a["grid"], obs_a["grid"])


def test_new_batches_get_random_seeds_and_reset_zeroes_state():
    def reset(state, rng, settings, observation):
        # Rely on reset zeroing `leftover` before calling us.
        observation[0] = np.float32(state.leftover)
        observation[1] = np.float32(uniform(rng, 0.0, 1.0))

    def step(state, rng, settings, action, observation):
        state.leftover = 99
        observation[0] = np.float32(state.leftover)
        observation[1] = np.float32(uniform(rng, 0.0, 1.0))
        return 0.0, True, False

    env = Environment(
        "ZeroCheck",
        state=[("leftover", np.int32)],
        observation_space=Space.real((2,), 0.0, 100.0),
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    with Batch(env, 4) as a, Batch(env, 4) as b:
        obs_a = a.reset()
        obs_b = b.reset()
        assert not np.array_equal(obs_a[:, 1], obs_b[:, 1])
        step = a.step(np.zeros(4, dtype=np.int64))
        # Final observation saw leftover == 99; restarted observation saw leftover == 0.
        np.testing.assert_array_equal(step.final_observations[:, 0], np.full(4, 99.0))
        np.testing.assert_array_equal(step.observations[:, 0], np.zeros(4))


# --- Random generator matches Rust Xoshiro256PlusPlus and distributions ---


def test_rng_matches_rust_xoshiro256plusplus():
    # First four u64 values from rand::rngs::Xoshiro256PlusPlus::seed_from_u64(42)
    # and for env 0 of BatchEnv::reset(Some(42)) (whose seed is the first draw from seed 42).
    expected_env0_u64 = [
        5745406364259058299,
        14696793783180127503,
        16686435357133497469,
        9409668163368526339,
    ]

    def step(state, rng, settings, action, observation):
        return 0.0, False, False

    # Use byte observation (32 bytes = 4 uint64s in little-endian) to read exact 64-bit outputs.
    def reset_bytes(state, rng, settings, observation):
        for i in range(4):
            val = _next_u64(rng)
            for b in range(8):
                observation[i * 8 + b] = np.uint8((val >> np.uint64(b * 8)) & np.uint64(0xFF))

    env = Environment(
        "RngExact",
        state=[("dummy", np.int8)],
        observation_space=Space.byte((32,)),
        action_space=Space.discrete(1),
        reset=reset_bytes,
        step=step,
    )
    with Batch(env, 1) as batch:
        raw = batch.reset(seed=42)
        got = [int(x) for x in np.frombuffer(raw[0].tobytes(), dtype="<u8")]
        assert got == expected_env0_u64


def test_uniform_integers_and_normal_distributions():
    @njit
    def draw_all(rng, observation):
        observation.u_int[0] = np.float32(uniform(rng, 0, 1))
        observation.u_range[0] = np.float32(uniform(rng, -2.5, 3.5))
        observation.i_val[0] = np.uint32(integers(rng, 0, 7))
        observation.i_signed[0] = np.float32(integers(rng, np.int32(-3), np.int64(4)))
        observation.n_val[0] = np.float32(normal(rng, 2.0, 3.0))
        observation.n_zero[0] = np.float32(normal(rng, 5, 0))
        observation.u_zero[0] = np.float32(uniform(rng, 4, 4))

    def reset(state, rng, settings, observation):
        draw_all(rng, observation)

    def step(state, rng, settings, action, observation):
        draw_all(rng, observation)
        return 0.0, False, False

    env = Environment(
        "DistTest",
        state=[("dummy", np.int8)],
        observation_space={
            "u_int": Space.real((1,), 0.0, 1.0),
            "u_range": Space.real((1,), -2.5, 3.5),
            "i_val": Space.discrete(7),
            "i_signed": Space.real((1,), -3.0, 4.0),
            "n_val": Space.real((1,), -100.0, 100.0),
            "n_zero": Space.real((1,), 0.0, 10.0),
            "u_zero": Space.real((1,), 0.0, 10.0),
        },
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    count = 4000
    with Batch(env, count) as batch:
        obs = batch.reset(seed=101)
        u_int = obs["u_int"][:, 0]
        assert (u_int >= 0.0).all() and (u_int < 1.0).all()
        assert abs(u_int.mean() - 0.5) < 0.02
        assert abs(u_int.std() - (1.0 / np.sqrt(12.0))) < 0.02

        u_range = obs["u_range"][:, 0]
        assert (u_range >= -2.5).all() and (u_range < 3.5).all()
        assert abs(u_range.mean() - 0.5) < 0.1
        assert abs(u_range.std() - (6.0 / np.sqrt(12.0))) < 0.1

        i_val = obs["i_val"]
        assert (i_val >= 0).all() and (i_val < 7).all()
        counts = np.bincount(i_val, minlength=7)
        assert (counts > 450).all() and (counts < 700).all()

        i_signed = obs["i_signed"][:, 0]
        assert set(i_signed.tolist()) == {-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0}

        n_val = obs["n_val"][:, 0]
        assert np.isfinite(n_val).all()
        assert abs(n_val.mean() - 2.0) < 0.15
        assert abs(n_val.std() - 3.0) < 0.15

        assert (obs["n_zero"] == 5.0).all()
        assert (obs["u_zero"] == 4.0).all()


# --- Exceptions, bounds checks, helpers & threading ---


def test_exception_in_reset_on_open_and_stops_remaining_envs():
    def reset(state, rng, settings, observation):
        raise ValueError("reset exploded")

    def step(state, rng, settings, action, observation):
        return 0.0, False, False

    env = Environment(
        "FailOpen",
        state=[("x", np.int32)],
        observation_space=Space.real((1,), 0.0, 1.0),
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    with capture_unraisable() as captured:
        with pytest.raises(
            RuntimeError,
            match='the reset function of "FailOpen" raised an exception in environment 0, '
            "which Python printed above; correct it and open a new batch",
        ):
            Batch(env, 4)
    # Only environment 0 ran compiled code; environments 1..3 were skipped after the failure.
    assert len(captured) == 1
    assert "reset exploded" in str(captured[0].exc_value)


def test_exception_in_step_and_later_calls_keep_error():
    def reset(state, rng, settings, observation):
        observation[0] = 0.0

    def step(state, rng, settings, action, observation):
        if action == 1:
            raise ValueError("bad step action 1")
        observation[0] = 1.0
        return 1.0, False, False

    env = Environment(
        "FailStep",
        state=[("x", np.int32)],
        observation_space=Space.real((1,), 0.0, 1.0),
        action_space=Space.discrete(2),
        reset=reset,
        step=step,
    )
    with Batch(env, 4) as batch:
        batch.reset(seed=1)
        with capture_unraisable() as captured:
            with pytest.raises(
                RuntimeError,
                match='the step function of "FailStep" raised an exception in environment 2',
            ) as first:
                batch.step(np.array([0, 0, 1, 1], dtype=np.int64))
        # Env 3 was skipped after env 2 failed.
        assert len(captured) == 1
        assert "bad step action 1" in str(captured[0].exc_value)

        # Every later call raises the exact same RuntimeError, even before checking actions.
        with pytest.raises(RuntimeError) as later_reset:
            batch.reset()
        assert str(later_reset.value) == str(first.value)
        for bad_actions in (np.array([0]), "not an array", np.array([0, 0, 0, 0])):
            with pytest.raises(RuntimeError) as later_step:
                batch.step(bad_actions)
            assert str(later_step.value) == str(first.value)


@pytest.mark.parametrize("autoreset", ["same_step", "next_step"])
def test_exception_in_reset_during_autoreset(autoreset):
    # Fails for one number, which a restart draws. The range is so large that the random seeds of a
    # new batch never draw it.
    def reset_second(state, rng, settings, observation):
        draw = integers(rng, 0, 2**32 - 1)
        if draw == settings.trigger:
            raise ValueError("restart boom")
        observation[0] = draw

    def step_second(state, rng, settings, action, observation):
        observation[0] = 1
        return 1.0, action == 1, False

    @dataclass
    class TriggerSettings:
        trigger: int = -1

    # First discover the second draw of env 1 for seed=5.
    probe_env = Environment(
        "RestartFail",
        settings=TriggerSettings,
        state=[("x", np.int32)],
        observation_space=Space.discrete(2**32 - 1),
        action_space=Space.discrete(2),
        reset=reset_second,
        step=step_second,
    )
    with Batch(probe_env, 3, autoreset=autoreset) as probe:
        probe.reset(seed=5)
        step = probe.step(np.array([0, 1, 0], dtype=np.int64))
        if autoreset == "next_step":
            step = probe.step(np.array([0, 0, 0], dtype=np.int64))
        trigger_val = int(step.observations[1])

    with Batch(probe_env, 3, autoreset=autoreset, trigger=trigger_val) as batch:
        batch.reset(seed=5)
        with capture_unraisable() as captured:
            if autoreset == "same_step":
                with pytest.raises(
                    RuntimeError,
                    match='the reset function of "RestartFail" raised an exception in environment 1',
                ) as err:
                    batch.step(np.array([0, 1, 0], dtype=np.int64))
            else:
                batch.step(np.array([0, 1, 0], dtype=np.int64))
                with pytest.raises(
                    RuntimeError,
                    match='the reset function of "RestartFail" raised an exception in environment 1',
                ) as err:
                    batch.step(np.array([0, 0, 0], dtype=np.int64))
        assert len(captured) == 1
        assert "restart boom" in str(captured[0].exc_value)
        with pytest.raises(RuntimeError) as again:
            batch.reset()
        assert str(again.value) == str(err.value)


def test_exception_in_reset_on_explicit_batch_reset():
    @dataclass
    class SeedFailSettings:
        bad_draw: int = -1

    def reset(state, rng, settings, observation):
        draw = integers(rng, 0, 2**32 - 1)
        if draw == settings.bad_draw:
            raise ValueError("explicit reset boom")
        observation[0] = draw

    def step(state, rng, settings, action, observation):
        return 0.0, False, False

    env = Environment(
        "ResetBoom",
        settings=SeedFailSettings,
        state=[("x", np.int32)],
        observation_space=Space.discrete(2**32 - 1),
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    with Batch(env, 2) as probe:
        bad_draw = int(probe.reset(seed=77)[1])

    with Batch(env, 2, bad_draw=bad_draw) as batch:
        with capture_unraisable() as captured:
            with pytest.raises(
                RuntimeError,
                match='the reset function of "ResetBoom" raised an exception in environment 1',
            ) as first:
                batch.reset(seed=77)
        assert len(captured) == 1
        assert "explicit reset boom" in str(captured[0].exc_value)
        with pytest.raises(RuntimeError) as later:
            batch.step(np.zeros(2, dtype=np.int64))
        assert str(later.value) == str(first.value)


def test_out_of_bounds_in_reset_and_step():
    def bad_reset(state, rng, settings, observation):
        observation[5] = 1.0

    def ok_step(state, rng, settings, action, observation):
        return 0.0, False, False

    env_r = Environment(
        "OobReset",
        state=[("x", np.int32)],
        observation_space=Space.real((2,), 0.0, 1.0),
        action_space=Space.discrete(1),
        reset=bad_reset,
        step=ok_step,
    )
    with capture_unraisable() as captured:
        with pytest.raises(RuntimeError, match='reset function of "OobReset"'):
            Batch(env_r, 2)
    assert isinstance(captured[0].exc_value, IndexError)

    def ok_reset(state, rng, settings, observation):
        observation[0] = 0.0

    def bad_step(state, rng, settings, action, observation):
        state.buf[10] = 1
        return 0.0, False, False

    env_s = Environment(
        "OobStep",
        state=[("buf", np.int32, (3,))],
        observation_space=Space.real((1,), 0.0, 1.0),
        action_space=Space.discrete(1),
        reset=ok_reset,
        step=bad_step,
    )
    with Batch(env_s, 2) as batch:
        with capture_unraisable() as captured:
            with pytest.raises(RuntimeError, match='step function of "OobStep"'):
                batch.step(np.zeros(2, dtype=np.int64))
        assert isinstance(captured[0].exc_value, IndexError)


# Numba warns about functions in a tuple.
@pytest.mark.filterwarnings("ignore::numba.core.errors.NumbaExperimentalFeatureWarning")
def test_every_helper_gets_bounds_checks():
    old_boundscheck = numba.config.BOUNDSCHECK

    # 1. Fresh @njit helper (never called before Batch opens).
    @njit
    def fresh_helper(arr, idx):
        return arr[idx]

    # 2. Precompiled @njit helper (already called with BOUNDSCHECK=0 before Batch opens).
    @njit
    def inner_precompiled(arr, idx):
        return arr[idx]

    @njit
    def outer_precompiled(arr, idx):
        return inner_precompiled(arr, idx)

    # 3. Recursive helper (calls itself).
    @njit
    def recursive_helper(arr, depth, idx):
        if depth <= 0:
            return arr[idx]
        return recursive_helper(arr, depth - 1, idx)

    # 4. Module-attribute helper.
    fake_mod = types.ModuleType("fake_helper_mod")

    @njit
    def mod_helper(arr, idx):
        return arr[idx]

    fake_mod.mod_helper = mod_helper

    # Pre-run precompiled helpers with bounds checks off to populate their signatures.
    sample = np.zeros(3, dtype=np.int32)
    outer_precompiled(sample, 0)
    recursive_helper(sample, 2, 0)
    mod_helper(sample, 0)
    assert inner_precompiled.signatures
    assert outer_precompiled.signatures
    assert recursive_helper.signatures
    assert mod_helper.signatures

    # 5. Closure helper.
    def make_closure_step():
        @njit
        def closed_helper(arr, idx):
            return arr[idx]

        closed_helper(sample, 0)

        def step(state, rng, settings, action, observation):
            observation[0] = np.float32(closed_helper(state.buf, 5))
            return 0.0, False, False

        return step

    # 6. Helpers in a tuple and as a default argument.
    @njit
    def tuple_helper(arr, idx):
        return arr[idx]

    @njit
    def default_helper(arr, idx):
        return arr[idx]

    tuple_helper(sample, 0)
    default_helper(sample, 0)
    in_tuple = (tuple_helper,)

    def step_tuple(state, rng, settings, action, observation):
        observation[0] = np.float32(in_tuple[0](state.buf, 5))
        return 0.0, False, False

    def step_default(state, rng, settings, action, observation, helper=default_helper):
        observation[0] = np.float32(helper(state.buf, 5))
        return 0.0, False, False

    # 7. Precompiled @njit step function itself.
    @njit
    def njit_reset(state, rng, settings, observation):
        observation[0] = 0.0

    @njit
    def njit_step(state, rng, settings, action, observation):
        observation[0] = np.float32(state.buf[5])
        return 0.0, False, False

    def ok_reset(state, rng, settings, observation):
        observation[0] = 0.0

    def step_fresh(state, rng, settings, action, observation):
        observation[0] = np.float32(fresh_helper(state.buf, 5))
        return 0.0, False, False

    def step_precompiled(state, rng, settings, action, observation):
        observation[0] = np.float32(outer_precompiled(state.buf, 5))
        return 0.0, False, False

    def step_recursive(state, rng, settings, action, observation):
        observation[0] = np.float32(recursive_helper(state.buf, 2, 5))
        return 0.0, False, False

    def step_module(state, rng, settings, action, observation):
        observation[0] = np.float32(fake_mod.mod_helper(state.buf, 5))
        return 0.0, False, False

    cases = [
        ("FreshHelper", ok_reset, step_fresh),
        ("TupleHelper", ok_reset, step_tuple),
        ("DefaultHelper", ok_reset, step_default),
        ("PrecompiledHelper", ok_reset, step_precompiled),
        ("RecursiveHelper", ok_reset, step_recursive),
        ("ModuleHelper", ok_reset, step_module),
        ("ClosureHelper", ok_reset, make_closure_step()),
        ("NjitStep", njit_reset, njit_step),
    ]
    for name, r_fn, s_fn in cases:
        env = Environment(
            name,
            state=[("buf", np.int32, (3,))],
            observation_space=Space.real((1,), 0.0, 10.0),
            action_space=Space.discrete(1),
            reset=r_fn,
            step=s_fn,
        )
        with Batch(env, 1) as batch:
            with capture_unraisable() as captured:
                with pytest.raises(RuntimeError, match=name):
                    batch.step(np.zeros(1, dtype=np.int64))
            assert len(captured) == 1
            assert isinstance(captured[0].exc_value, IndexError)

    assert numba.config.BOUNDSCHECK == old_boundscheck


def test_exception_on_second_thread():
    def reset(state, rng, settings, observation):
        observation[0] = 0.0

    def step(state, rng, settings, action, observation):
        if action == 0:
            raise ValueError("thread boom")
        return 0.0, False, False

    env = Environment(
        "ThreadFail",
        state=[("x", np.int32)],
        observation_space=Space.real((1,), 0.0, 1.0),
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    errors = []
    with Batch(env, 2) as batch:
        with capture_unraisable() as captured:

            def worker():
                try:
                    batch.step(np.zeros(2, dtype=np.int64))
                except RuntimeError as err:
                    errors.append(err)

            t = threading.Thread(target=worker)
            t.start()
            t.join()

        assert len(errors) == 1
        assert 'step function of "ThreadFail"' in str(errors[0])
        assert len(captured) == 1
        assert "thread boom" in str(captured[0].exc_value)

        with pytest.raises(RuntimeError) as later:
            batch.reset()
        assert str(later.value) == str(errors[0])


# --- Compile errors ---


def test_compile_errors_name_env_function_and_chain_numba_error():
    old_boundscheck = numba.config.BOUNDSCHECK

    def bad_reset(state, rng, settings, observation):
        # Object creation Numba cannot compile.
        observation[0] = len({"a": 1, "b": object()})

    def ok_step(state, rng, settings, action, observation):
        return 0.0, False, False

    env_reset = Environment(
        "BadResetEnv",
        state=[("x", np.int32)],
        observation_space=Space.real((1,), 0.0, 1.0),
        action_space=Space.discrete(1),
        reset=bad_reset,
        step=ok_step,
    )
    with pytest.raises(TypeError, match="reset.*BadResetEnv") as err:
        Batch(env_reset, 1)
    assert err.value.__cause__ is not None
    assert numba.config.BOUNDSCHECK == old_boundscheck

    def ok_reset(state, rng, settings, observation):
        observation[0] = 0.0

    def bad_step(state, rng, settings, action, observation):
        observation[0] = len({"a": object()})
        return 0.0, False, False

    env_step = Environment(
        "BadStepEnv",
        state=[("x", np.int32)],
        observation_space=Space.real((1,), 0.0, 1.0),
        action_space=Space.discrete(1),
        reset=ok_reset,
        step=bad_step,
    )
    with pytest.raises(TypeError, match="step.*BadStepEnv") as err:
        Batch(env_step, 1)
    assert err.value.__cause__ is not None

    # Missing state field: Numba raises KeyError; report field name and list fields.
    def missing_field_step(state, rng, settings, action, observation):
        state.nonexistent = 1
        return 0.0, False, False

    env_key = Environment(
        "MissingFieldEnv",
        state=[("alpha", np.int32), ("beta", np.float32)],
        observation_space=Space.real((1,), 0.0, 1.0),
        action_space=Space.discrete(1),
        reset=ok_reset,
        step=missing_field_step,
    )
    with pytest.raises(TypeError, match=r"step.*MissingFieldEnv.*nonexistent.*alpha, beta") as err:
        Batch(env_key, 1)
    assert isinstance(err.value.__cause__, KeyError)

    # Writing to a setting fails to compile.
    @dataclass
    class ImmutableSettings:
        limit: int = 5

    def write_setting_step(state, rng, settings, action, observation):
        settings.limit = 10
        return 0.0, False, False

    env_readonly = Environment(
        "ReadonlySettings",
        settings=ImmutableSettings,
        state=[("x", np.int32)],
        observation_space=Space.real((1,), 0.0, 1.0),
        action_space=Space.discrete(1),
        reset=ok_reset,
        step=write_setting_step,
    )
    with pytest.raises(TypeError, match="step.*ReadonlySettings"):
        Batch(env_readonly, 1)


# --- Caching & lifetime ---


def test_compilation_cache_reuses_same_shapes_and_recompiles_new_shapes():
    gem_grid = load_gem_grid_from_docs()
    assert len(gem_grid._compiled) == 0

    with Batch(gem_grid, 4, size=5, step_reward=-0.01):
        assert len(gem_grid._compiled) == 1

    # Different count, autoreset and setting value (not shape) -> no recompilation.
    with Batch(gem_grid, 8, size=5, step_reward=-0.05, max_steps=10, autoreset="next_step"):
        assert len(gem_grid._compiled) == 1

    # Different shape -> compiles a new entry.
    with Batch(gem_grid, 4, size=6):
        assert len(gem_grid._compiled) == 2


@pytest.mark.parametrize("compiles", [True, False])
def test_opening_a_batch_leaves_numba_as_it_was(compiles, monkeypatch):
    @njit(cache=True)
    def helper(value):
        return value + 1

    def reset(state, rng, settings, observation):
        observation[0] = helper(state.count)

    def step(state, rng, settings, action, observation):
        observation[0] = helper(state.count)
        return 0.0, False, False

    def step_that_fails(state, rng, settings, action, observation):
        return state.missing, False, False

    monkeypatch.setattr(numba.config, "BOUNDSCHECK", None)
    get_call_template, cache = Dispatcher.get_call_template, helper._cache
    env = Environment(
        "Tidy",
        state=[("count", np.int64)],
        observation_space=Space.real((1,), 0.0, 9.0),
        action_space=Space.discrete(1),
        reset=reset,
        step=step if compiles else step_that_fails,
    )
    if compiles:
        Batch(env, 1)
    else:
        with pytest.raises(TypeError, match="missing"):
            Batch(env, 1)
    assert helper.signatures
    assert numba.config.BOUNDSCHECK is None
    assert Dispatcher.get_call_template is get_call_template
    assert helper._cache is cache


def test_wrong_return_value_is_explained():
    def reset(state, rng, settings, observation):
        observation[0] = 0.0

    def two_values(state, rng, settings, action, observation):
        return 0.0, False

    def nothing(state, rng, settings, action, observation):
        observation[0] = 0.0

    for step in (two_values, nothing):
        env = Environment(
            "Short",
            state=[("unused", np.int8)],
            observation_space=Space.real((1,), 0.0, 1.0),
            action_space=Space.discrete(1),
            reset=reset,
            step=step,
        )
        with pytest.raises(TypeError, match="return the reward, terminated and truncated"):
            Batch(env, 1)


def test_helpers_are_compiled_again_only_when_needed(monkeypatch):
    @njit
    def total(values):
        return values.sum()

    def reset(state, rng, settings, observation):
        observation[0] = total(state.values)

    def step(state, rng, settings, action, observation):
        observation[0] = total(state.values)
        return 0.0, False, False

    @dataclass
    class Settings:
        size: int = 2

    env = Environment(
        "Total",
        settings=Settings,
        state=lambda settings: [("values", np.float32, (settings.size,))],
        observation_space=Space.real((1,), 0.0, 1.0),
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    recompiled = []
    recompile = Dispatcher.recompile

    def record(helper):
        recompiled.append(helper)
        recompile(helper)

    monkeypatch.setattr(Dispatcher, "recompile", record)
    total(np.zeros(3, dtype=np.float32))
    Batch(env, 1, size=2)
    assert recompiled == [total]
    Batch(env, 1, size=3)
    assert recompiled == [total]
    # A call from Python with a new type compiles the helper without bounds checks.
    total(np.zeros(3, dtype=np.int16))
    Batch(env, 1, size=4)
    assert recompiled == [total, total]


def test_helpers_cached_on_disk_get_bounds_checks(tmp_path, monkeypatch):
    (tmp_path / "cached_helper.py").write_text(
        "import numba\n"
        "import numpy as np\n"
        "\n"
        "@numba.njit(cache=True)\n"
        "def read(values, index):\n"
        "    return values[index]\n"
        "\n"
        "@numba.njit\n"
        "def call(records, index):\n"
        "    return read(records[0].values, index)\n"
        "\n"
        "def fill():\n"
        "    call(np.zeros(1, dtype=[('values', np.float32, (3,))]), 0)\n"
        "    return sum(read.stats.cache_hits.values())\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    # Another program fills the cache on disk without bounds checks. The second one shows that a
    # new process would use it.
    command = [sys.executable, "-c", "import cached_helper; print(cached_helper.fill())"]
    hits = [subprocess.check_output(command, cwd=tmp_path, text=True).strip() for _ in range(2)]
    assert hits == ["0", "1"]

    read = importlib.import_module("cached_helper").read

    def reset(state, rng, settings, observation):
        observation[0] = 0.0

    def step(state, rng, settings, action, observation):
        observation[0] = read(state.values, action + 3)
        return 0.0, False, False

    env = Environment(
        "Cached",
        state=[("values", np.float32, (3,))],
        observation_space=Space.real((1,), 0.0, 1.0),
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    with Batch(env, 1) as batch:
        with capture_unraisable() as captured:
            with pytest.raises(RuntimeError):
                batch.step(np.zeros(1, dtype=np.int64))
        assert isinstance(captured[0].exc_value, IndexError)


def test_changed_numba_variables_leave_bounds_checks_on(monkeypatch):
    def reset(state, rng, settings, observation):
        observation[0] = 0.0

    def step(state, rng, settings, action, observation):
        observation[0] = state.values[action + 3]
        return 0.0, False, False

    env = Environment(
        "Changed",
        state=[("values", np.float32, (3,))],
        observation_space=Space.real((1,), 0.0, 1.0),
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    monkeypatch.setenv("NUMBA_BOUNDSCHECK", "0")
    with Batch(env, 1) as batch:
        with capture_unraisable() as captured:
            with pytest.raises(RuntimeError):
                batch.step(np.zeros(1, dtype=np.int64))
        assert isinstance(captured[0].exc_value, IndexError)


def test_author_can_print_and_call_python(capfd):
    def reset(state, rng, settings, observation):
        print("reset", state.count)
        observation[0] = 0.0

    def step(state, rng, settings, action, observation):
        state.count += 1
        print("step", state.count)
        with numba.objmode(value="float64"):
            value = float(len("four"))
        observation[0] = value
        return 0.0, False, False

    env = Environment(
        "Talks",
        state=[("count", np.int32)],
        observation_space=Space.real((1,), 0.0, 9.0),
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    with Batch(env, 1) as batch:
        batch.step(np.zeros(1, dtype=np.int64))
        step = batch.step(np.zeros(1, dtype=np.int64))
    assert step.observations.tolist() == [[4.0]]
    assert capfd.readouterr().out.split("\n")[:3] == ["reset 0", "step 1", "step 2"]


def test_author_can_change_the_action():
    def reset(state, rng, settings, observation):
        observation[0] = 0.0

    def step(state, rng, settings, action, observation):
        action[0] *= 0.5
        observation[0] = action[0]
        return 0.0, False, False

    env = Environment(
        "Halves",
        state=[("unused", np.int32)],
        observation_space=Space.real((1,), -1.0, 1.0),
        action_space=Space.real((1,), -1.0, 1.0),
        reset=reset,
        step=step,
    )
    actions = np.array([[1.0], [-0.5]], dtype=np.float32)
    with Batch(env, 2) as batch:
        assert batch.step(actions).observations.tolist() == [[0.5], [-0.25]]
    assert actions.tolist() == [[1.0], [-0.5]]
    check_environment(env)


def test_batch_keeps_working_after_environment_is_deleted():
    env = make_continuous_env()
    batch = Batch(env, 4)
    del env
    gc.collect()

    obs = batch.reset(seed=3)
    assert obs.shape == (4, 2)
    for _ in range(15):
        step = batch.step(np.full((4, 2), 0.5, dtype=np.float32))
        assert step.observations.shape == (4, 2)
    batch.close()


# --- Settings validation, Environment.__init__, spaces/state & Batch arguments ---


def test_settings_types_round_trip_and_errors():
    @dataclass
    class AllTypes:
        limit: int = 3
        scale: float = 0.1
        flag: bool = True
        pair: tuple[int, float] = (1, 2.5)
        var: tuple[int, ...] = (1, 2)
        derived: int | None = None

        def __post_init__(self):
            if self.limit < 1:
                raise ValueError("limit must be at least 1")
            if self.derived is None:
                self.derived = self.limit * 2

    def reset(state, rng, settings, observation):
        observation[0] = np.float32(
            settings.limit
            + settings.scale
            + (1 if settings.flag else 0)
            + settings.pair[0]
            + settings.pair[1]
            + len(settings.var)
            + settings.derived
        )

    def step(state, rng, settings, action, observation):
        return 0.0, False, False

    env = Environment(
        "AllSettings",
        settings=AllTypes,
        state=[("x", np.int32)],
        observation_space=Space.real((1,), -1000.0, 1000.0),
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    with Batch(env, 1) as batch:
        assert batch.settings == {
            "limit": 3,
            "scale": 0.1,
            "flag": True,
            "pair": (1, 2.5),
            "var": (1, 2),
            "derived": 6,
        }
        assert str(batch.settings["scale"]) == "0.1"
        obs = batch.reset(seed=1)
        np.testing.assert_allclose(obs[0, 0], 3 + 0.1 + 1 + 1 + 2.5 + 2 + 6, rtol=1e-5)

        # Round-trip settings.
        with Batch(env, 1, **batch.settings) as copy:
            assert copy.settings == batch.settings

    # Whole number accepted for float; NumPy scalars accepted.
    with Batch(
        env,
        1,
        limit=np.int32(4),
        scale=2,
        flag=np.bool_(False),
        pair=(np.int64(2), np.float32(0.5)),
        var=(1, 2, 3),
    ) as batch:
        assert batch.settings["limit"] == 4
        assert batch.settings["scale"] == 2.0
        assert batch.settings["flag"] is False
        assert batch.settings["pair"] == (2, 0.5)
        assert batch.settings["var"] == (1, 2, 3)
        assert batch.settings["derived"] == 8

    # Unknown and wrong-type settings.
    with pytest.raises(TypeError, match='no setting "bogus"; use limit, scale'):
        Batch(env, 1, bogus=1)
    with pytest.raises(TypeError, match="limit has the wrong type; pass a whole number"):
        Batch(env, 1, limit=True)
    with pytest.raises(TypeError, match="limit has the wrong type; pass a whole number"):
        Batch(env, 1, limit=np.bool_(False))
    with pytest.raises(TypeError, match="limit has the wrong type; pass a whole number"):
        Batch(env, 1, limit=1.5)
    with pytest.raises(TypeError, match="scale has the wrong type; pass a number"):
        Batch(env, 1, scale=True)
    with pytest.raises(TypeError, match="flag has the wrong type; pass a boolean"):
        Batch(env, 1, flag=1)
    with pytest.raises(TypeError, match="pair has the wrong type"):
        Batch(env, 1, pair=5)
    with pytest.raises(TypeError, match="pair has the wrong type"):
        Batch(env, 1, pair=(True, 1.0))
    with pytest.raises(ValueError, match="pair must have 2 values"):
        Batch(env, 1, pair=(1,))
    with pytest.raises(ValueError, match="limit is .* out of range"):
        Batch(env, 1, limit=2**63)
    with pytest.raises(ValueError, match="scale is .* overflows float32"):
        Batch(env, 1, scale=1e40)
    with pytest.raises(ValueError, match="scale is .* overflows float32"):
        Batch(env, 1, scale=10**400)
    with pytest.raises(ValueError, match="limit must be at least 1"):
        Batch(env, 1, limit=0)


@pytest.mark.parametrize("frozen", [False, True])
def test_python_and_compiled_code_see_the_same_real_settings(frozen):
    seen = []

    @dataclass(frozen=frozen)
    class RealSettings:
        given: float = 0.1
        default: float = 0.1
        follows: float | None = None

        def __post_init__(self):
            seen.append((self.given, self.default))
            if self.given <= 0:
                raise ValueError("given must be above 0")
            if self.follows is None:
                object.__setattr__(self, "follows", self.given / 3)

    def state(settings):
        seen.append((settings.given, settings.default, settings.follows))
        return [("unused", np.int8)]

    def reset(state, rng, settings, observation):
        observation[0] = settings.given
        observation[1] = settings.default
        observation[2] = settings.follows

    def step(state, rng, settings, action, observation):
        return 0.0, False, False

    env = Environment(
        "Real",
        settings=RealSettings,
        state=state,
        observation_space=Space.real((3,), 0.0, 1.0),
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    batch = Batch(env, 1, given=0.7)
    compiled = batch.reset()[0].tolist()
    assert seen == [tuple(compiled[:2]), tuple(compiled)]
    assert compiled[0] == float(np.float32(0.7)) != 0.7
    copy = Batch(env, 1, **batch.settings)
    assert copy.settings == batch.settings
    assert copy.reset()[0].tolist() == compiled
    # Rounds to 0, so the check must see 0.
    with pytest.raises(ValueError, match="given must be above 0"):
        Batch(env, 1, given=1e-50)


def test_one_part_in_a_dictionary_keeps_its_name_for_the_author():
    def reset(state, rng, settings, observation):
        observation.only[0] = state.b

    def step(state, rng, settings, action, observation):
        state.b += 0.5
        observation.only[0] = state.b
        return 0.0, False, False

    env = Environment(
        "OnePart",
        # NumPy packs these fields without gaps, which leaves the second one unaligned.
        state=np.dtype([("a", np.int8), ("b", np.float64)]),
        observation_space={"only": Space.real((1,), 0.0, 9.0)},
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    batch = Batch(env, 2)
    assert batch.step(np.zeros(2, dtype=np.int64)).observations.tolist() == [[0.5], [0.5]]
    ((state_dtype, *_),) = env._compiled
    assert state_dtype.isalignedstruct


def test_settings_none_empty_and_post_init_recheck():
    def reset(state, rng, settings, observation):
        observation[0] = 1.0

    def step(state, rng, settings, action, observation):
        return 0.0, False, False

    no_settings = Environment(
        "NoSettings",
        state=[("x", np.int32)],
        observation_space=Space.real((1,), 0.0, 2.0),
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    with Batch(no_settings, 1) as batch:
        assert batch.settings == {}
        assert batch.reset()[0, 0] == 1.0
    with pytest.raises(TypeError, match='no setting "x"; this environment has no settings'):
        Batch(no_settings, 1, x=1)

    @dataclass
    class EmptySettings:
        pass

    empty_env = Environment(
        "EmptySettings",
        settings=EmptySettings,
        state=[("x", np.int32)],
        observation_space=Space.real((1,), 0.0, 2.0),
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    with Batch(empty_env, 1) as batch:
        assert batch.settings == {}

    @dataclass
    class StillNone:
        size: int | None = None

    still_none_env = Environment(
        "StillNone",
        settings=StillNone,
        state=[("x", np.int32)],
        observation_space=Space.real((1,), 0.0, 2.0),
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    with pytest.raises(ValueError, match="size.*None"):
        Batch(still_none_env, 1)

    @dataclass
    class MutatingPostInit:
        size: int = 5

        def __post_init__(self):
            self.size = "oops"  # type: ignore[assignment]

    mutating_env = Environment(
        "Mutating",
        settings=MutatingPostInit,
        state=[("x", np.int32)],
        observation_space=Space.real((1,), 0.0, 2.0),
        action_space=Space.discrete(1),
        reset=reset,
        step=step,
    )
    with pytest.raises(TypeError, match="size has the wrong type"):
        Batch(mutating_env, 1)


def test_environment_init_and_batch_argument_errors():
    def noop_reset(state, rng, settings, observation):
        pass

    def noop_step(state, rng, settings, action, observation):
        return 0.0, False, False

    base = dict(
        state=[("x", np.int32)],
        observation_space=Space.real((1,), 0.0, 1.0),
        action_space=Space.discrete(1),
        reset=noop_reset,
        step=noop_step,
    )

    with pytest.raises(TypeError, match="name"):
        Environment(123, **base)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        Environment("", **base)
    with pytest.raises(TypeError, match="version"):
        Environment("V", version=True, **base)
    with pytest.raises(ValueError, match="version"):
        Environment("V", version=-1, **base)
    with pytest.raises(ValueError, match="version"):
        Environment("V", version=2**32, **base)
    with pytest.raises(TypeError, match="reset"):
        Environment("R", **(base | {"reset": 1}))
    with pytest.raises(TypeError, match="step"):
        Environment("S", **(base | {"step": 1}))

    class NotDataclass:
        x: int = 1

    with pytest.raises(TypeError, match="dataclass"):
        Environment("ND", settings=NotDataclass, **base)

    @dataclass
    class MissingDefault:
        x: int

    with pytest.raises(ValueError, match="must have a default"):
        Environment("MD", settings=MissingDefault, **base)

    @dataclass
    class BadAnnotation:
        text: str = "hi"

    with pytest.raises(TypeError, match="unsupported type"):
        Environment("BA", settings=BadAnnotation, **base)

    @dataclass
    class BadTupleAnnotation:
        items: tuple[int, str] = (1, "a")

    with pytest.raises(TypeError, match="unsupported type"):
        Environment("BT", settings=BadTupleAnnotation, **base)

    @dataclass
    class TakenName:
        timeout: float = 1.0

    with pytest.raises(ValueError, match="'timeout' is an argument of Batch"):
        Environment("TN", settings=TakenName, **base)

    @dataclass
    class NamedSelf:
        self: int = 1

    with pytest.raises(ValueError, match="'self' is an argument of Batch"):
        Environment("NS", settings=NamedSelf, **base)

    @dataclass
    class NamedTls:
        tls: bool = False

    with pytest.raises(ValueError, match="'tls' is an argument of Batch"):
        Environment("NT", settings=NamedTls, **base)

    @dataclass
    class NamedToken:
        token: int = 1

    with pytest.raises(ValueError, match="'token' is an argument of Batch"):
        Environment("NK", settings=NamedToken, **base)

    env = Environment("Props", **base)
    with pytest.raises(AttributeError):
        env.name = "Other"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        env.version = 2  # type: ignore[misc]

    # Wrong env type to Batch names both choices.
    with pytest.raises(TypeError, match=r"str.*Environment"):
        Batch(123, 1)  # type: ignore[arg-type]

    # Address, count, autoreset and timeout are checked BEFORE compiling.
    compiled = []

    def tracking_state(settings):
        compiled.append(True)
        return [("x", np.int32)]

    tracked = Environment("Tracked", **(base | {"state": tracking_state}))
    with pytest.raises(ValueError, match="address is not supported"):
        Batch(tracked, 1, address="127.0.0.1:7450")
    with pytest.raises(ValueError, match="at least one environment"):
        Batch(tracked, 0)
    with pytest.raises(ValueError, match="count is -1"):
        Batch(tracked, -1)
    with pytest.raises(TypeError, match="count"):
        Batch(tracked, True)
    with pytest.raises(ValueError, match="unknown autoreset mode"):
        Batch(tracked, 1, autoreset="never")
    with pytest.raises(ValueError, match="timeout"):
        Batch(tracked, 1, timeout=-1.0)
    with pytest.raises(TypeError, match="tls"):
        Batch(tracked, 1, tls=123)
    with pytest.raises(TypeError, match="Token.from_env"):
        Batch(tracked, 1, token="not-a-token")
    assert compiled == []


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"state": []}, ValueError, "at least one field"),
        ({"state": np.int32}, ValueError, "at least one field"),
        ({"state": [("obj", object)]}, ValueError, "unsupported dtype"),
        ({"state": [("txt", "U4")]}, ValueError, "unsupported dtype"),
        ({"state": [("c", np.complex64)]}, ValueError, "unsupported dtype"),
        ({"state": [("empty", np.int32, (0,))]}, ValueError, "empty array"),
        ({"observation_space": {}}, ValueError, "at least one part"),
        ({"observation_space": {"1bad": Space.discrete(2)}}, ValueError, "field name"),
        ({"observation_space": {"class": Space.discrete(2)}}, ValueError, "field name"),
        ({"observation_space": {"_priv": Space.discrete(2)}}, ValueError, "field name"),
        (
            {"observation_space": {f"p{i}": Space.discrete(2) for i in range(17)}},
            ValueError,
            "exceeds the limit of 16",
        ),
        ({"action_space": Space.byte((2,))}, ValueError, "discrete or one-dimensional real"),
        (
            {"action_space": Space.real((2, 2), 0.0, 1.0)},
            ValueError,
            "discrete or one-dimensional real",
        ),
    ],
)
def test_invalid_spaces_and_state_fail_on_open(overrides, error, message):
    def noop_reset(state, rng, settings, observation):
        pass

    def noop_step(state, rng, settings, action, observation):
        return 0.0, False, False

    params = {
        "state": [("x", np.int32)],
        "observation_space": Space.real((1,), 0.0, 1.0),
        "action_space": Space.discrete(1),
        "reset": noop_reset,
        "step": noop_step,
        **overrides,
    }
    env = Environment("BadSpec", **params)
    with pytest.raises(error, match=message):
        Batch(env, 1)


def test_single_discrete_and_0d_real_observations():
    def reset_d(state, rng, settings, observation):
        observation[0] = np.uint32(2)

    def step_d(state, rng, settings, action, observation):
        observation[0] = np.uint32(action)
        return 0.0, False, False

    disc_env = Environment(
        "SingleDiscrete",
        state=[("x", np.int8)],
        observation_space=Space.discrete(5),
        action_space=Space.discrete(5),
        reset=reset_d,
        step=step_d,
    )
    with Batch(disc_env, 3) as batch:
        obs = batch.reset(seed=1)
        assert (obs.shape, obs.dtype) == ((3,), np.int64)
        np.testing.assert_array_equal(obs, np.array([2, 2, 2], dtype=np.int64))
        step = batch.step(np.array([0, 3, 4], dtype=np.int64))
        np.testing.assert_array_equal(step.observations, np.array([0, 3, 4], dtype=np.int64))

    def reset_0d(state, rng, settings, observation):
        observation[()] = np.float32(3.5)

    def step_0d(state, rng, settings, action, observation):
        observation[()] = np.float32(action)
        return 1.0, False, False

    scalar_env = Environment(
        "ScalarObs",
        state=[("x", np.int8)],
        observation_space=Space.real((), 0.0, 10.0),
        action_space=Space.discrete(4),
        reset=reset_0d,
        step=step_0d,
    )
    with Batch(scalar_env, 2) as batch:
        obs = batch.reset(seed=1)
        assert (obs.shape, obs.dtype) == ((2,), np.float32)
        np.testing.assert_array_equal(obs, np.array([3.5, 3.5], dtype=np.float32))
        step = batch.step(np.array([1, 2], dtype=np.int64))
        np.testing.assert_array_equal(step.observations, np.array([1.0, 2.0], dtype=np.float32))


def test_rng_helpers_reject_bad_bounds():
    def bad_uniform_reset(state, rng, settings, observation):
        observation[0] = np.float32(uniform(rng, 2.0, 1.0))

    def wide_uniform_reset(state, rng, settings, observation):
        observation[0] = np.float32(uniform(rng, -1e308, 1e308))

    def wide_normal_reset(state, rng, settings, observation):
        observation[0] = np.float32(normal(rng, 0.0, np.inf))

    def bad_integers_reset(state, rng, settings, observation):
        observation[0] = np.float32(integers(rng, 5, 5))

    def bad_normal_reset(state, rng, settings, observation):
        observation[0] = np.float32(normal(rng, 0.0, -1.0))

    def noop_step(state, rng, settings, action, observation):
        return 0.0, False, False

    for name, fn, expected_msg in [
        ("BadUniform", bad_uniform_reset, "low must be at most high"),
        ("WideUniform", wide_uniform_reset, "not too far apart"),
        ("WideNormal", wide_normal_reset, "must be finite"),
        ("BadIntegers", bad_integers_reset, "low must be less than high"),
        ("BadNormal", bad_normal_reset, "deviation must be at least 0"),
    ]:
        env = Environment(
            name,
            state=[("x", np.int8)],
            observation_space=Space.real((1,), -10.0, 10.0),
            action_space=Space.discrete(1),
            reset=fn,
            step=noop_step,
        )
        with capture_unraisable() as captured:
            with pytest.raises(RuntimeError, match=name):
                Batch(env, 1)
        assert len(captured) == 1
        assert expected_msg in str(captured[0].exc_value)


# --- Shared rules ---


@dataclass
class CheckedSettings:
    size: int = 3
    fault: int = 0


def checked_environment(continuous=False):
    """Returns an environment that breaks one rule for each value of `fault` except 0."""

    def reset(state, rng, settings, observation):
        state.start = integers(rng, 0, settings.size)
        observation.place[0] = state.start
        observation.values[:] = 0.5

    def step(state, rng, settings, action, observation):
        state.steps += 1
        observation.place[0] = (state.start + state.steps) % settings.size
        if settings.fault == 1:
            observation.place[0] = np.random.randint(0, settings.size)
        if settings.fault == 2 and state.steps == 2:
            observation.values[0] = 1.5
        elif settings.fault == 3:
            # Leaves the second value unwritten.
            observation.values[0] = 0.25
            if state.steps > 1:
                return 0.0, False, state.steps >= 5
        else:
            observation.values[:] = 0.25
        if settings.fault == 4:
            return np.nan, False, state.steps >= 5
        if settings.fault == 5 and state.steps == 3:
            raise ValueError("the author's message")
        return 1.0, False, state.steps >= 5

    return Environment(
        "Checked",
        settings=CheckedSettings,
        state=[("start", np.int64), ("steps", np.int64)],
        observation_space=lambda settings: {
            "place": Space.discrete(settings.size),
            "values": Space.real((2,), 0.0, 1.0),
        },
        action_space=Space.real((2,), -1.0, 1.0) if continuous else Space.discrete(3),
        reset=reset,
        step=step,
    )


@pytest.mark.parametrize("continuous", [False, True])
def test_sound_environments_pass_the_check(continuous):
    check_environment(checked_environment(continuous))
    check_environment(checked_environment(continuous), size=7)
    check_environment(load_gem_grid_from_docs(), size=6)


@pytest.mark.parametrize(
    ("fault", "rule", "detail"),
    [
        (1, "repeat an episode", "place"),
        (2, "stays within its space", "1.5"),
        (3, "repeat an episode", "every call writes every value"),
        (4, "every reward is finite", "NaN"),
    ],
)
def test_broken_rules_are_reported(fault, rule, detail):
    environment = checked_environment()
    with pytest.raises(RuleError) as caught:
        check_environment(environment, fault=fault)
    assert rule in caught.value.rule
    assert detail in caught.value.detail
    assert isinstance(caught.value, AssertionError)
    assert caught.value.rule in str(caught.value) and caught.value.detail in str(caught.value)


def test_check_never_steps_before_the_first_reset():
    def reset(state, rng, settings, observation):
        state.health = 10
        observation[0] = state.health

    def step(state, rng, settings, action, observation):
        state.health -= 1
        observation[0] = state.health
        return 1.0 / (state.health + 1), state.health == 1, False

    environment = Environment(
        "Health",
        state=[("health", np.int64)],
        observation_space=Space.real((1,), 1.0, 10.0),
        action_space=Space.discrete(2),
        reset=reset,
        step=step,
    )
    check_environment(environment)


def test_check_reports_exceptions_and_wrong_arguments():
    environment = checked_environment()
    with capture_unraisable() as captured:
        with pytest.raises(RuntimeError, match='step function of "Checked" raised'):
            check_environment(environment, fault=5)
    assert [str(record.exc_value) for record in captured] == ["the author's message"]
    with pytest.raises(TypeError, match='no setting "sise"; use size, fault'):
        check_environment(environment, sise=4)
    with pytest.raises(TypeError, match="pass a rusty_gym.numba.Environment"):
        check_environment("CartPole")


def test_rusty_gym_works_without_numba():
    code = """
import sys
sys.modules["numba"] = None
import rusty_gym
rusty_gym.Batch("CartPole", 1).reset()
try:
    rusty_gym.Batch(123, 1)
except TypeError as err:
    assert "str" in str(err) and "Environment" in str(err)
try:
    import rusty_gym.numba
except ImportError as err:
    print(err)
"""
    result = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)
    assert b"install rusty-gym with the numba extra" in result.stdout
