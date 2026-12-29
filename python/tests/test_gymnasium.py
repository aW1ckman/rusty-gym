import socket
import subprocess
import sys

import gymnasium
import numpy as np
import pytest
from conftest import SETTINGS, assert_same_observations, fixed_actions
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
    assert_same_observations(observations, batch.reset(seed=8))
    assert infos == {}
    assert observations in vector_env.observation_space

    finished = 0
    for step_idx in range(500):
        numbers = step_idx * 2 + step_idx // 5 + np.arange(count)
        actions = fixed_actions(batch.action_space, numbers)
        assert actions in vector_env.action_space
        observations, rewards, terminated, truncated, infos = vector_env.step(actions)
        expected = batch.step(actions)
        assert_same_observations(observations, expected.observations)
        np.testing.assert_array_equal(rewards, expected.rewards)
        np.testing.assert_array_equal(terminated, expected.terminated)
        np.testing.assert_array_equal(truncated, expected.truncated)
        assert observations in vector_env.observation_space

        finished += len(expected.final_indices)
        if len(expected.final_indices):
            assert "episode" not in infos
            expected_mask = expected.terminated | expected.truncated
            expected_returns = np.zeros(count, dtype=np.float32)
            expected_returns[expected.final_indices] = expected.final_returns
            expected_lengths = np.zeros(count, dtype=np.int64)
            expected_lengths[expected.final_indices] = expected.final_lengths

            assert infos["episode_return"].dtype == np.float32
            assert infos["episode_length"].dtype == np.int64
            np.testing.assert_array_equal(infos["episode_return"], expected_returns)
            np.testing.assert_array_equal(infos["_episode_return"], expected_mask)
            np.testing.assert_array_equal(infos["episode_length"], expected_lengths)
            np.testing.assert_array_equal(infos["_episode_length"], expected_mask)

            if autoreset == "same_step":
                rows = infos["final_obs"][infos["_final_obs"]]
                if isinstance(expected.final_observations, dict):
                    stacked = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
                else:
                    stacked = np.stack(rows)
                assert_same_observations(stacked, expected.final_observations)
                np.testing.assert_array_equal(
                    np.flatnonzero(infos["_final_obs"]), expected.final_indices
                )
            else:
                assert "final_obs" not in infos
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
    assert ours.keys() == theirs.keys() | {
        "episode_return",
        "_episode_return",
        "episode_length",
        "_episode_length",
    }
    assert "episode" not in ours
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


@pytest.mark.parametrize("autoreset", ["same_step", "next_step"])
def test_mixed_vector_env_spaces_and_steps(autoreset, custom_address):
    count = 2
    env = VectorEnv("Mixed", count, address=custom_address, autoreset=autoreset)
    batch = Batch("Mixed", count, address=custom_address, autoreset=autoreset)

    obs_space = env.single_observation_space
    assert isinstance(obs_space, gymnasium.spaces.Dict)
    assert obs_space.spaces.keys() == {"image", "direction", "state"}
    assert isinstance(obs_space["image"], gymnasium.spaces.Box)
    assert obs_space["image"].shape == (2, 3, 2)
    assert obs_space["image"].dtype == np.uint8
    assert isinstance(obs_space["direction"], gymnasium.spaces.Discrete)
    assert obs_space["direction"].n == 4
    assert isinstance(obs_space["state"], gymnasium.spaces.Box)
    assert obs_space["state"].shape == (2,)
    assert obs_space["state"].dtype == np.float32
    assert isinstance(env.single_action_space, gymnasium.spaces.Discrete)
    assert env.single_action_space.n == 3

    observations, infos = env.reset(seed=1)
    expected_reset = batch.reset(seed=1)
    assert infos == {}
    assert observations in env.observation_space
    for key in ("image", "direction", "state"):
        np.testing.assert_array_equal(observations[key], expected_reset[key])

    actions = np.array([2, 0], dtype=np.int64)
    saw_finish = False
    for _ in range(8):
        observations, rewards, terminated, truncated, infos = env.step(actions)
        expected = batch.step(actions)
        assert observations in env.observation_space
        for key in ("image", "direction", "state"):
            np.testing.assert_array_equal(observations[key], expected.observations[key])
        np.testing.assert_array_equal(rewards, expected.rewards)
        np.testing.assert_array_equal(terminated, expected.terminated)
        np.testing.assert_array_equal(truncated, expected.truncated)

        if len(expected.final_indices):
            saw_finish = True
            assert "episode" not in infos
            finished_mask = terminated | truncated
            expected_returns = np.zeros(count, dtype=np.float32)
            expected_returns[expected.final_indices] = expected.final_returns
            expected_lengths = np.zeros(count, dtype=np.int64)
            expected_lengths[expected.final_indices] = expected.final_lengths
            np.testing.assert_array_equal(infos["episode_return"], expected_returns)
            np.testing.assert_array_equal(infos["_episode_return"], finished_mask)
            np.testing.assert_array_equal(infos["episode_length"], expected_lengths)
            np.testing.assert_array_equal(infos["_episode_length"], finished_mask)

            if autoreset == "same_step":
                assert infos["final_obs"].shape == (count,)
                for idx in range(count):
                    if finished_mask[idx]:
                        pos = int(np.flatnonzero(expected.final_indices == idx)[0])
                        final_entry = infos["final_obs"][idx]
                        assert isinstance(final_entry, dict)
                        assert final_entry in env.single_observation_space
                        for key in ("image", "direction", "state"):
                            np.testing.assert_array_equal(
                                final_entry[key], expected.final_observations[key][pos]
                            )
                    else:
                        assert infos["final_obs"][idx] is None
            else:
                assert "final_obs" not in infos
        else:
            assert infos == {}

    assert saw_finish
    env.close()
    batch.close()


@pytest.mark.parametrize("autoreset", ["same_step", "next_step"])
def test_continuous_vector_env_spaces_and_steps(autoreset, custom_address):
    count = 3
    env = VectorEnv("Continuous", count, address=custom_address, autoreset=autoreset)
    batch = Batch("Continuous", count, address=custom_address, autoreset=autoreset)

    assert isinstance(env.single_observation_space, gymnasium.spaces.Box)
    assert env.single_observation_space.shape == (2,)
    assert env.single_observation_space.dtype == np.float32
    assert isinstance(env.single_action_space, gymnasium.spaces.Box)
    assert env.single_action_space.shape == (2,)
    assert env.single_action_space.dtype == np.float32
    np.testing.assert_array_equal(
        env.single_action_space.low, np.array([-1.0, -2.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        env.single_action_space.high, np.array([2.0, 3.0], dtype=np.float32)
    )

    observations, infos = env.reset(seed=1)
    np.testing.assert_array_equal(observations, batch.reset(seed=1))
    assert infos == {}
    assert observations in env.observation_space

    # Sampled actions from Gymnasium's action space work directly.
    sampled = env.action_space.sample()
    obs_s, rew_s, term_s, trunc_s, _ = env.step(sampled)
    exp_s = batch.step(sampled)
    np.testing.assert_array_equal(obs_s, exp_s.observations)
    np.testing.assert_array_equal(rew_s, exp_s.rewards)
    np.testing.assert_array_equal(term_s, exp_s.terminated)
    np.testing.assert_array_equal(trunc_s, exp_s.truncated)

    # Out-of-bounds finite actions are clamped and trigger episode finishes.
    actions = np.array([[5.0, 10.0], [0.0, -5.0], [2.0, 1.0]], dtype=np.float32)
    saw_finish = False
    for _ in range(8):
        observations, rewards, terminated, truncated, infos = env.step(actions)
        expected = batch.step(actions)
        np.testing.assert_array_equal(observations, expected.observations)
        np.testing.assert_array_equal(rewards, expected.rewards)
        if len(expected.final_indices):
            saw_finish = True
            assert "episode" not in infos
            if autoreset == "same_step":
                rows = infos["final_obs"][infos["_final_obs"]]
                np.testing.assert_array_equal(np.stack(rows), expected.final_observations)
    assert saw_finish
    env.close()
    batch.close()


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
def test_custom_envs_with_record_episode_statistics(autoreset, custom_address):
    mixed = wrappers.RecordEpisodeStatistics(
        VectorEnv("Mixed", 2, address=custom_address, autoreset=autoreset)
    )
    mixed.reset(seed=1)
    actions = np.array([2, 0], dtype=np.int64)
    for _ in range(12):
        *_, infos = mixed.step(actions)
        if infos:
            assert "episode" in infos
            assert "episode_return" in infos
            np.testing.assert_array_equal(infos["episode"]["r"], infos["episode_return"])
            np.testing.assert_array_equal(infos["episode"]["l"], infos["episode_length"])
    assert len(mixed.return_queue) >= 4
    mixed.close()

    cont = wrappers.RecordEpisodeStatistics(
        VectorEnv("Continuous", 2, address=custom_address, autoreset=autoreset)
    )
    cont.reset(seed=1)
    cont_actions = np.array([[2.0, 1.0], [0.0, -1.0]], dtype=np.float32)
    for _ in range(12):
        *_, infos = cont.step(cont_actions)
        if infos:
            assert "episode" in infos
            assert "episode_return" in infos
            np.testing.assert_array_equal(infos["episode"]["r"], infos["episode_return"])
            np.testing.assert_array_equal(infos["episode"]["l"], infos["episode_length"])
    assert len(cont.return_queue) >= 4
    cont.close()


def test_continuous_vector_env_with_normalize_observation(custom_address):
    env = wrappers.NormalizeObservation(VectorEnv("Continuous", 3, address=custom_address))
    observations, _ = env.reset(seed=1)
    assert observations.shape == (3, 2)
    for _ in range(20):
        observations, *_ = env.step(env.action_space.sample())
    assert observations.shape == (3, 2)
    assert np.isfinite(observations).all()
    env.close()


def test_mixed_final_observations_reach_their_environments(address):
    # Every environment ends on the third step, each with its own view.
    settings = {"random_start": True, "max_steps": 3, "autoreset": "same_step", "address": address}
    vector_env = VectorEnv("MiniGridEmpty", 16, **settings)
    batch = Batch("MiniGridEmpty", 16, **settings)
    vector_env.reset(seed=4)
    batch.reset(seed=4)
    for _ in range(3):
        *_, infos = vector_env.step(np.zeros(16, dtype=np.int64))
        expected = batch.step(np.zeros(16, dtype=np.int64)).final_observations

    assert len(np.unique(expected["direction"])) > 1
    for index, final in enumerate(infos["final_obs"]):
        assert final in vector_env.single_observation_space
        np.testing.assert_array_equal(final["image"], expected["image"][index])
        assert final["direction"] == expected["direction"][index]
