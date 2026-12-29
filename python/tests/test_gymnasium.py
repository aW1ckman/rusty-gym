import socket
import subprocess
import sys

import gymnasium
import numpy as np
import pytest
from conftest import SETTINGS
from gymnasium.vector import AutoresetMode
from gymnasium.wrappers import vector as wrappers
from rusty_gym import Batch
from rusty_gym.gymnasium import VectorEnv

GYMNASIUM_VERSION = tuple(int(part) for part in gymnasium.__version__.split(".")[:2])


@pytest.mark.parametrize("autoreset", ["same_step", "next_step"])
@pytest.mark.parametrize("env", list(SETTINGS))
def test_results_match_the_batch(env, autoreset, address):
    count = 6
    settings = SETTINGS[env] | {"address": address, "autoreset": autoreset}
    vector_env = VectorEnv(env, count, **settings)
    batch = Batch(env, count, **settings)

    observations, infos = vector_env.reset(seed=8)
    np.testing.assert_array_equal(observations, batch.reset(seed=8))
    assert infos == {}
    assert observations in vector_env.observation_space

    finished = 0
    for step_idx in range(500):
        actions = (step_idx * 2 + step_idx // 5 + np.arange(count)) % batch.action_count
        assert actions in vector_env.action_space
        observations, rewards, terminated, truncated, infos = vector_env.step(actions)
        expected = batch.step(actions)
        np.testing.assert_array_equal(observations, expected.observations)
        np.testing.assert_array_equal(rewards, expected.rewards)
        np.testing.assert_array_equal(terminated, expected.terminated)
        np.testing.assert_array_equal(truncated, expected.truncated)
        assert observations in vector_env.observation_space

        finished += len(expected.final_indices)
        if autoreset == "same_step" and len(expected.final_indices):
            rows = infos["final_obs"][infos["_final_obs"]]
            np.testing.assert_array_equal(np.stack(rows), expected.final_observations)
            np.testing.assert_array_equal(
                np.flatnonzero(infos["_final_obs"]), expected.final_indices
            )
        else:
            assert infos == {}
    assert finished > count


def first_final_infos(env):
    env.reset(seed=1)
    while True:
        *_, infos = env.step(np.array([1, 1, 1]))
        if infos:
            return infos


def test_final_infos_have_the_layout_of_gymnasium():
    ours = first_final_infos(VectorEnv("CartPole", 3, autoreset="same_step"))
    theirs = first_final_infos(
        gymnasium.make_vec(
            "CartPole-v1",
            3,
            vectorization_mode="sync",
            vector_kwargs={"autoreset_mode": AutoresetMode.SAME_STEP},
        )
    )
    assert ours.keys() == theirs.keys()
    for infos in (ours, theirs):
        assert infos["final_info"] == {}
        assert infos["final_obs"].shape == (3,)
        for present, observation in zip(infos["_final_obs"], infos["final_obs"], strict=True):
            assert (observation is not None) == present
        np.testing.assert_array_equal(infos["_final_info"], infos["_final_obs"])


def test_restart_mode_is_reported_to_gymnasium():
    assert VectorEnv("Pong", 1).metadata["autoreset_mode"] is AutoresetMode.NEXT_STEP
    same_step = VectorEnv("Pong", 1, autoreset="same_step")
    assert same_step.metadata["autoreset_mode"] is AutoresetMode.SAME_STEP


@pytest.mark.parametrize(
    "wrapper",
    [
        wrappers.NormalizeObservation,
        wrappers.FlattenObservation,
        wrappers.NormalizeReward,
        wrappers.RecordEpisodeStatistics,
    ],
)
def test_wrappers_accept_the_default_mode(wrapper):
    env = wrapper(VectorEnv("CartPole", 4))
    env.reset(seed=1)
    for step_idx in range(100):
        observations, *_ = env.step((step_idx // 2 + np.arange(4)) % 2)
    assert observations.shape == (4, 4)
    assert np.isfinite(observations).all()


@pytest.mark.parametrize(
    "autoreset",
    [
        pytest.param(
            "same_step",
            marks=pytest.mark.skipif(
                GYMNASIUM_VERSION < (1, 4), reason="Gymnasium miscounts this mode before 1.4"
            ),
        ),
        "next_step",
    ],
)
def test_episode_statistics_leave_out_restarts(autoreset):
    # Nobody reaches the goal by moving left, so every episode lasts for the step limit.
    env = wrappers.RecordEpisodeStatistics(
        VectorEnv("GridWorld", 2, autoreset=autoreset, **SETTINGS["GridWorld"])
    )
    env.reset(seed=1)
    left = np.full(2, 2)
    for _ in range(100):
        env.step(left)
    assert len(env.length_queue) >= 6
    assert set(env.length_queue) == {20}


def test_seed_can_be_a_numpy_integer():
    env = VectorEnv("CartPole", 2)
    expected, _ = env.reset(seed=7)
    observations, _ = env.reset(seed=np.int64(7))
    np.testing.assert_array_equal(observations, expected)
    assert env.np_random_seed == 7


def test_actions_can_be_a_list():
    env, batch = VectorEnv("CartPole", 2), Batch("CartPole", 2)
    env.reset(seed=1)
    batch.reset(seed=1)
    observations, *_ = env.step([1, 0])
    np.testing.assert_array_equal(observations, batch.step(np.array([1, 0])).observations)


def test_bad_arguments_are_rejected():
    with pytest.raises(ValueError, match="unknown environment"):
        VectorEnv("Chess", 1)
    env = VectorEnv("CartPole", 2)
    with pytest.raises(ValueError, match="reset_mask"):
        env.reset(options={"reset_mask": np.array([True, False])})
    with pytest.raises(ValueError, match="invalid action"):
        env.step([0, 5])
    env.reset(options={})


def test_connection_settings_reach_the_batch():
    # Nobody listens on the near end of a connection, so connecting to it fails at once. macOS
    # would ignore attempts to reach a port that is only bound.
    with socket.create_server(("127.0.0.1", 0)) as listener, socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.connect(listener.getsockname())
        with pytest.raises(ConnectionError, match="refused"):
            VectorEnv("CartPole", 1, address=f"127.0.0.1:{taken.getsockname()[1]}")
    with pytest.raises(ValueError, match="timeout is -1"):
        VectorEnv("CartPole", 1, timeout=-1.0)


def test_settings_reach_the_batch_and_observation_space():
    env = VectorEnv("CartPole", 2, position_limit=5.0, angle_limit_degrees=24.0)
    expected = Batch("CartPole", 2, position_limit=5.0, angle_limit_degrees=24.0).settings
    assert env.settings == expected
    assert env.settings["position_limit"] == 5.0
    assert env.settings["angle_limit_degrees"] == 24.0

    expected_angle = np.float32(np.deg2rad(24.0) * 2.0)
    np.testing.assert_allclose(env.single_observation_space.high[0], 10.0)
    np.testing.assert_allclose(env.single_observation_space.low[0], -10.0)
    np.testing.assert_allclose(env.single_observation_space.high[2], expected_angle)
    np.testing.assert_allclose(env.single_observation_space.low[2], -expected_angle)
    np.testing.assert_allclose(env.observation_space.high[:, 0], 10.0)
    np.testing.assert_allclose(env.observation_space.high[:, 2], expected_angle)

    returned = env.settings
    returned["position_limit"] = 99.0
    assert env.settings["position_limit"] == 5.0
    env.close()
    assert env.settings == expected


def test_close_ends_the_batch():
    env = VectorEnv("CartPole", 1)
    env.close()
    env.close()
    assert env.closed
    with pytest.raises(RuntimeError, match="closed"):
        env.step([0])


def test_numpy_batch_works_without_gymnasium():
    code = """
import sys
sys.modules["gymnasium"] = None
import rusty_gym
rusty_gym.Batch("CartPole", 1).reset()
try:
    import rusty_gym.gymnasium
except ImportError as err:
    print(err)
"""
    result = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)
    assert b"install rusty-gym with the gymnasium extra" in result.stdout
