import socket
import struct
import threading

import numpy as np
import pytest
from conftest import (
    CHANGED_SETTINGS,
    SETTINGS,
    fixed_actions,
    parts,
    run_reference_program,
)
from rusty_gym import Batch, EnvInfo, Space, environments

ENVS = list(SETTINGS)
MODES = ["same_step", "next_step"]
NON_DEFAULT_SETTINGS = {
    "GridWorld": {
        "grid_size": (6, 7),
        "start_pos": (1, 2),
        "goal_pos": (3, 4),
        "max_steps": 42,
        "goal_reward": 2.5,
        "timeout_reward": -2.5,
        "step_reward": -0.05,
    },
    "CartPole": {
        "max_steps": 250,
        "gravity": 12.5,
        "cart_mass": 1.5,
        "pole_mass": 0.2,
        "pole_half_length": 0.75,
        "force_magnitude": 15.0,
        "timestep": 0.01,
        "position_limit": 3.5,
        "angle_limit_degrees": 15.0,
        "start_range": 0.1,
        "step_reward": 2.0,
        "fall_reward": -1.0,
    },
    "Pong": {
        "max_steps": 500,
        "hit_reward": 0.2,
        "score_reward": 2.0,
        "concede_reward": -2.0,
        "ball_speed": 0.03,
        "max_vertical_ratio": 1.2,
        "serve_vertical_ratio": 0.7,
        "hit_angle_factor": 0.2,
        "ball_size": 0.02,
        "paddle_height": 0.1,
        "paddle_width": 0.03,
        "paddle_margin": 0.05,
        "agent_paddle_speed": 0.03,
        "opponent_paddle_speed": 0.015,
        "opponent_reaction": 0.6,
        "opponent_error": 0.5,
    },
    "Pendulum": {
        "max_steps": 150,
        "gravity": 9.5,
        "mass": 1.5,
        "length": 0.75,
        "timestep": 0.02,
        "max_torque": 1.5,
        "max_speed": 6.0,
        "start_angle": 1.5,
        "start_speed": 0.5,
        "angle_cost": 2.0,
        "speed_cost": 0.25,
        "torque_cost": 0.002,
    },
    "MiniGridEmpty": {
        "size": 6,
        "max_steps": 40,
        "view_size": 5,
        "random_start": True,
        "goal_reward": 2.5,
        "step_penalty": 0.5,
    },
    "MiniGridDoorKey": {
        "size": 6,
        "max_steps": 50,
        "view_size": 5,
        "goal_reward": 2.5,
        "step_penalty": 0.5,
    },
}


def run_reference(batch, count):
    # The count, seed and actions repeat those in reference.rs.
    results = parts(batch.reset(seed=42))
    finished = 0
    for step_idx in range(600):
        numbers = step_idx * 2 + step_idx // 7 + np.arange(count)
        step = batch.step(fixed_actions(batch.action_space, numbers))
        results += [
            *parts(step.observations),
            step.rewards,
            step.terminated,
            step.truncated,
            step.final_indices,
            *parts(step.final_observations),
            step.final_returns,
            step.final_lengths,
        ]
        finished += len(step.final_indices)
    results += parts(batch.reset())
    return b"".join(array.tobytes() for array in results), finished


@pytest.mark.parametrize("autoreset", MODES)
@pytest.mark.parametrize("env", ENVS)
def test_results_match_rust(env, autoreset, address):
    count = 5
    expected = run_reference_program(env, autoreset)
    batch = Batch(env, count, address=address, autoreset=autoreset, **SETTINGS[env])
    actual, finished = run_reference(batch, count)

    assert finished > count
    assert actual == expected


@pytest.mark.parametrize("env", ENVS)
def test_changed_setting_matches_rust(env, address):
    count = 5
    expected = run_reference_program(env, "same_step", "changed")
    batch = Batch(env, count, address=address, **CHANGED_SETTINGS[env])
    actual, finished = run_reference(batch, count)
    default_actual, _ = run_reference(Batch(env, count, address=address), count)

    assert finished > count
    assert actual == expected
    assert actual != default_actual


@pytest.mark.parametrize("env", ENVS)
def test_every_environment_opens_with_no_settings(env, address):
    with Batch(env, 2, address=address) as batch:
        observations = batch.reset(seed=1)
        spaces = parts(batch.observation_space)
        for array, space in zip(parts(observations), spaces, strict=True):
            assert (array.shape, array.dtype) == ((2, *space.shape), space.dtype)
        assert batch.settings


@pytest.mark.parametrize("env", ENVS)
def test_settings_round_trip(env):
    first = Batch(env, 1).settings
    assert Batch(env, 1, **first).settings == first

    non_default = NON_DEFAULT_SETTINGS[env]
    assert non_default.keys() == first.keys()
    for name, value in non_default.items():
        assert value != first[name]
    changed = Batch(env, 1, **non_default).settings
    assert changed == non_default
    assert Batch(env, 1, **changed).settings == changed


def test_settings_formatting_and_defaults():
    pong = Batch("Pong", 1).settings
    assert pong["hit_reward"] == 0.1
    assert str(pong["hit_reward"]) == "0.1"

    grid = Batch("GridWorld", 1)
    assert grid.settings["goal_pos"] == (4, 4)
    grid_none = Batch("GridWorld", 1, grid_size=(4, 6), goal_pos=None)
    assert grid_none.settings["goal_pos"] == (3, 5)

    for value in (10, np.int64(10), np.float32(10.5), np.float64(10.5)):
        assert Batch("CartPole", 1, gravity=value).settings["gravity"] == float(value)


@pytest.mark.parametrize("env", ENVS)
def test_every_setting_is_accepted_as_a_keyword(env):
    for name, value in NON_DEFAULT_SETTINGS[env].items():
        assert Batch(env, 1, **{name: value}).settings[name] == value


def test_settings_dictionaries_are_not_shared():
    passed = {"gravity": 12.0, "max_steps": 100}
    before = dict(passed)
    batch = Batch("CartPole", 1, **passed)
    assert passed == before

    returned = batch.settings
    returned["gravity"] = 99.0
    returned["extra"] = 1
    assert batch.settings["gravity"] == 12.0
    assert "extra" not in batch.settings


def test_arrays_have_the_documented_types():
    batch = Batch("CartPole", 3)
    observations = batch.reset(seed=1)
    assert (observations.dtype, observations.shape) == (np.float32, (3, 4))

    step = batch.step(np.zeros(3, dtype=np.int64))
    assert (step.observations.dtype, step.observations.shape) == (np.float32, (3, 4))
    assert (step.rewards.dtype, step.rewards.shape) == (np.float32, (3,))
    assert (step.terminated.dtype, step.terminated.shape) == (np.bool_, (3,))
    assert (step.truncated.dtype, step.truncated.shape) == (np.bool_, (3,))
    assert (step.final_indices.dtype, step.final_indices.shape) == (np.int64, (0,))
    assert (step.final_observations.dtype, step.final_observations.shape) == (np.float32, (0, 4))
    assert (step.final_returns.dtype, step.final_returns.shape) == (np.float32, (0,))
    assert (step.final_lengths.dtype, step.final_lengths.shape) == (np.int64, (0,))


@pytest.mark.parametrize("autoreset", MODES)
def test_properties_describe_the_batch(autoreset, address):
    batch = Batch("GridWorld", 7, address=address, autoreset=autoreset, **SETTINGS["GridWorld"])
    assert batch.env == "GridWorld"
    assert batch.env_version == 1
    assert batch.env_count == 7
    assert batch.autoreset == autoreset

    obs_space = batch.observation_space
    assert isinstance(obs_space, Space)
    assert obs_space.kind == "real"
    assert obs_space.shape == (2,)
    assert obs_space.dtype == np.dtype(np.float32)
    assert obs_space.n is None
    assert obs_space.low.dtype == np.float32
    assert obs_space.high.dtype == np.float32
    assert obs_space.low.tolist() == [0.0, 0.0]
    assert obs_space.high.tolist() == [1.0, 1.0]
    assert obs_space.labels == ["x", "y"]

    action_space = batch.action_space
    assert isinstance(action_space, Space)
    assert action_space.kind == "discrete"
    assert action_space.shape == ()
    assert action_space.dtype == np.dtype(np.int64)
    assert action_space.n == 4
    assert action_space.low is None
    assert action_space.high is None
    assert action_space.labels == []

    for removed in (
        "observation_len",
        "action_count",
        "observation_low",
        "observation_high",
        "observation_labels",
    ):
        assert not hasattr(batch, removed)

    with pytest.raises(AttributeError):
        batch.autoreset = "same_step"
    with pytest.raises(AttributeError):
        batch.settings = {}
    with pytest.raises(AttributeError):
        batch.env = "CartPole"
    with pytest.raises(AttributeError):
        obs_space.kind = "byte"


def test_same_step_is_the_default():
    assert Batch("CartPole", 1).autoreset == "same_step"


def test_next_step_rows_to_skip(address):
    count = 8
    batch = Batch("CartPole", count, address=address, autoreset="next_step")
    other = Batch("CartPole", count, address=address, autoreset="next_step")
    batch.reset(seed=3)
    other.reset(seed=3)

    skip = np.empty(0, dtype=np.int64)
    skipped = 0
    for step_idx in range(400):
        actions = (step_idx // 3 + np.arange(count)) % 2
        changed = actions.copy()
        changed[skip] = 1 - changed[skip]
        step = batch.step(actions)
        other_step = other.step(changed)

        # The two batches differ only in the actions of skipped rows, which must not matter.
        np.testing.assert_array_equal(step.observations, other_step.observations)
        assert not step.rewards[skip].any()
        assert not (step.terminated | step.truncated)[skip].any()
        skipped += len(skip)
        skip = step.final_indices
        np.testing.assert_array_equal(step.observations[skip], step.final_observations)
    assert skipped > count

    # After a reset, the environments that had just finished take ordinary steps.
    while not len(skip):
        skip = batch.step(np.ones(count, dtype=np.int64)).final_indices
    first = batch.reset(seed=4)
    step = batch.step(np.ones(count, dtype=np.int64))
    assert (step.observations[skip] != first[skip]).any(axis=1).all()
    assert step.rewards[skip].all()


def test_returned_arrays_never_change():
    batch = Batch("Pong", 4)
    first = batch.reset(seed=1)
    step = batch.step(np.zeros(4, dtype=np.int64))
    kept = [first, step.observations, step.rewards, step.terminated, step.truncated]
    copies = [array.copy() for array in kept]

    for _ in range(300):
        latest = batch.step(np.zeros(4, dtype=np.int64))
    batch.reset(seed=2)

    assert not np.array_equal(latest.observations, copies[1])
    for array, copy in zip(kept, copies, strict=True):
        np.testing.assert_array_equal(array, copy)

    # Changing a returned array or label list must not reach the batch either.
    batch.observation_space.low[:] = 9
    assert not (batch.observation_space.low == 9).any()
    batch.observation_space.high[:] = 9
    assert not (batch.observation_space.high == 9).any()
    batch.observation_space.labels.append("extra")
    assert "extra" not in batch.observation_space.labels


@pytest.mark.parametrize(
    "actions",
    [
        np.array([1, 0, 1], dtype=np.int8),
        np.array([1, 0, 1], dtype=np.uint64),
        np.array([1, 0, 1], dtype=">i8"),
        np.array([1, 9, 0, 9, 1], dtype=np.int64)[::2],
        np.array([1, 0, 1], dtype=np.int64)[::-1],
    ],
    ids=["int8", "uint64", "big-endian", "every other value", "reversed"],
)
def test_integer_arrays_are_accepted(actions):
    batch, expected = Batch("CartPole", 3), Batch("CartPole", 3)
    batch.reset(seed=5)
    expected.reset(seed=5)
    np.testing.assert_array_equal(
        batch.step(actions).observations,
        expected.step(np.array([1, 0, 1], dtype=np.int64)).observations,
    )


@pytest.mark.parametrize(
    ("actions", "error", "message"),
    [
        (np.array([True, False]), TypeError, "integer type"),
        (np.array([1.0, 0.0]), TypeError, "integer type"),
        ([1, 0], TypeError, "NumPy array"),
        (np.array([[1, 0]]), ValueError, "2 dimensions"),
        (np.array(1), ValueError, "0 dimensions"),
        (np.array([1]), ValueError, "expected 2 actions, got 1"),
        (np.array([1, 2]), ValueError, "invalid action 2 for environment at index 1"),
        (np.array([-1, 0]), ValueError, "invalid action -1 for environment at index 0"),
        (
            np.array([0, 2**64 - 1], dtype=np.uint64),
            ValueError,
            "invalid action 18446744073709551615",
        ),
    ],
)
def test_bad_actions_change_nothing(actions, error, message, address):
    batch = Batch("CartPole", 2, address=address)
    untouched = Batch("CartPole", 2, address=address)
    batch.reset(seed=6)
    untouched.reset(seed=6)

    with pytest.raises(error, match=message):
        batch.step(actions)

    good = np.array([1, 0])
    np.testing.assert_array_equal(batch.step(good).observations, untouched.step(good).observations)


@pytest.mark.parametrize(
    ("args", "settings", "error", "message"),
    [
        (("Chess", 1), {}, ValueError, 'unknown environment "Chess"'),
        (("CartPole", 0), {}, ValueError, "at least one environment"),
        (("CartPole", -1), {}, ValueError, "count is -1"),
        (("CartPole", 1.5), {}, TypeError, "count"),
        (("CartPole", 1), {"grid_size": (3, 3)}, TypeError, 'no setting "grid_size".*gravity'),
        (("CartPole", 1), {"autoreset": "never"}, ValueError, "unknown autoreset mode"),
        (("CartPole", 1), {"timeout": -1.0}, ValueError, "timeout is -1"),
        (("CartPole", 1), {"timeout": float("nan")}, ValueError, "timeout is NaN"),
        (("CartPole", 1), {"timeout": float("inf")}, ValueError, "seconds from 0 to"),
        (("CartPole", True), {}, TypeError, "count"),
        (("CartPole", np.bool_(True)), {}, TypeError, "count"),
        (("CartPole", 1), {"max_steps": True}, TypeError, "max_steps"),
        (("CartPole", 1), {"max_steps": np.bool_(False)}, TypeError, "max_steps"),
        (("CartPole", 1), {"max_steps": 1.5}, TypeError, "max_steps"),
        (("CartPole", 1), {"max_steps": 0}, ValueError, "max_steps"),
        (("CartPole", 1), {"max_steps": 10**20}, ValueError, "max_steps must be"),
        (("CartPole", 1), {"max_steps": -(10**20)}, ValueError, "max_steps must be"),
        (("CartPole", 1), {"max_steps": np.uint64(2**63)}, ValueError, "max_steps must be"),
        (("CartPole", 1), {"gravity": True}, TypeError, "gravity"),
        (("CartPole", 1), {"gravity": False}, TypeError, "gravity"),
        (("CartPole", 1), {"gravity": np.bool_(True)}, TypeError, "gravity"),
        (("CartPole", 1), {"gravity": "9.8"}, TypeError, "gravity"),
        (("CartPole", 1), {"gravity": None}, TypeError, "gravity"),
        (("CartPole", 1), {"gravity": float("nan")}, ValueError, "gravity"),
        (("CartPole", 1), {"gravity": float("inf")}, ValueError, "gravity"),
        (("CartPole", 1), {"gravity": 1e40}, ValueError, "gravity"),
        (("CartPole", 1), {"gravity": -1.0}, ValueError, "gravity"),
        (("Pong", 1), {"gravity": 9.8}, TypeError, 'no setting "gravity".*ball_speed'),
        (("Pong", 1), {"hit_reward": float("nan")}, ValueError, "hit_reward"),
        (("Pong", 1), {"hit_reward": float("inf")}, ValueError, "hit_reward"),
        (("Pong", 1), {"hit_reward": float("-inf")}, ValueError, "hit_reward"),
        (("Pong", 1), {"hit_reward": 1e40}, ValueError, "hit_reward"),
        (("Pong", 1), {"hit_reward": -1e40}, ValueError, "hit_reward"),
        (("Pong", 1), {"hit_reward": 10**400}, ValueError, "hit_reward"),
        (("Pong", 1), {"ball_speed": 0.0}, ValueError, "ball_speed"),
        (
            ("GridWorld", 1),
            {"gird": 1},
            TypeError,
            'no setting "gird".*grid_size',
        ),
        (("GridWorld", 1), {"grid_size": (1, 5)}, ValueError, "grid_size"),
        (
            ("GridWorld", 1),
            {"grid_size": (-4, 5)},
            ValueError,
            "grid_size",
        ),
        (("GridWorld", 1), {"grid_size": 5}, TypeError, "grid_size"),
        (
            ("GridWorld", 1),
            {"grid_size": (True, 5)},
            TypeError,
            "grid_size",
        ),
        (
            ("GridWorld", 1),
            {"grid_size": (5, np.bool_(False))},
            TypeError,
            "grid_size",
        ),
        (
            ("GridWorld", 1),
            {"goal_pos": (1, np.bool_(True))},
            TypeError,
            "goal_pos",
        ),
        (("GridWorld", 1), {"goal_pos": (1,)}, ValueError, "goal_pos"),
        (("GridWorld", 1), {"goal_pos": (0, 0)}, ValueError, "goal_pos"),
        (("GridWorld", 1), {"step_reward": 1e40}, ValueError, "step_reward"),
    ],
)
def test_bad_arguments_are_rejected(args, settings, error, message):
    with pytest.raises(error, match=message):
        Batch(*args, **settings)


@pytest.mark.parametrize("seed", [-1, 2**64])
def test_seeds_outside_64_bits_are_rejected(seed):
    batch = Batch("CartPole", 1)
    with pytest.raises(ValueError, match="seed is"):
        batch.reset(seed=seed)
    assert batch.reset(seed=2**64 - 1).shape == (1, 4)


def test_closed_batch_cannot_be_used(address):
    with Batch("CartPole", 2, address=address) as batch:
        batch.reset(seed=1)
    with pytest.raises(RuntimeError, match="closed"):
        batch.reset()
    with pytest.raises(RuntimeError, match="closed"):
        batch.step(np.zeros(2, dtype=np.int64))
    batch.close()
    assert batch.env_count == 2
    assert batch.settings["gravity"] == 9.8


def test_with_block_keeps_the_error():
    with pytest.raises(KeyError), Batch("CartPole", 1):
        raise KeyError


def test_lost_server_ends_the_batch(start_server):
    server, address = start_server()
    batch = Batch("CartPole", 2, address=address)
    batch.reset(seed=1)
    server.kill()
    server.wait()

    with pytest.raises(ConnectionError) as first:
        batch.step(np.zeros(2, dtype=np.int64))
    with pytest.raises(ConnectionError) as later:
        batch.reset()
    assert str(later.value) == str(first.value)
    # The lost connection comes before a mistake in the actions.
    for actions in (np.zeros(1, dtype=np.int64), np.array([-1, 0])):
        with pytest.raises(ConnectionError) as later:
            batch.step(actions)
        assert str(later.value) == str(first.value)

    with pytest.raises(ConnectionError):
        Batch("CartPole", 2, address=address)


class StallingServer:
    """Opens a CartPole batch and then never answers. The layout is in protocol/mod.rs."""

    def __init__(self):
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.address = f"127.0.0.1:{self.listener.getsockname()[1]}"
        self.got_request = threading.Event()
        self.release = threading.Event()
        self.thread = threading.Thread(target=self.serve)
        self.thread.start()

    def serve(self):
        connection, _ = self.listener.accept()
        with self.listener, connection:
            self.receive(connection)
            opened = struct.pack(
                "<III5sBIIIfIfIBII",
                1,
                1,
                5,
                b"state",
                0,
                1,
                4,
                1,
                -1.0,
                1,
                1.0,
                0,
                0,
                2,
                0,
            )
            connection.sendall(struct.pack("<IB", len(opened), 129) + opened)
            self.receive(connection)
            self.got_request.set()
            self.release.wait(timeout=30)

    @staticmethod
    def receive(connection):
        length, _kind = struct.unpack("<IB", connection.recv(5, socket.MSG_WAITALL))
        connection.recv(length, socket.MSG_WAITALL)


@pytest.fixture
def stalling_server():
    server = StallingServer()
    yield server
    server.release.set()
    server.thread.join()


def test_late_reply_raises_connection_error(stalling_server):
    batch = Batch("CartPole", 1, address=stalling_server.address, timeout=0.2)
    with pytest.raises(ConnectionError, match="timed out"):
        batch.step(np.zeros(1, dtype=np.int64))


@pytest.mark.parametrize("name", ["reset", "step"])
def test_second_thread_is_refused(name, stalling_server):
    batch = Batch("CartPole", 1, address=stalling_server.address, timeout=10.0)
    calls = {"reset": batch.reset, "step": lambda: batch.step(np.zeros(1, dtype=np.int64))}
    errors = []

    def call_first():
        try:
            calls[name]()
        except ConnectionError as err:
            errors.append(err)

    first = threading.Thread(target=call_first)
    first.start()
    # This thread only gets to run if the first call has released the interpreter.
    assert stalling_server.got_request.wait(timeout=20)
    for call in (*calls.values(), batch.close):
        with pytest.raises(RuntimeError, match="another thread"):
            call()

    stalling_server.release.set()
    first.join()
    assert len(errors) == 1
    batch.close()


def expected_mixed_obs(step: int, total: int, direction: int) -> dict[str, np.ndarray]:
    base = (step * 16 + total) & 0xFF
    image = ((base + np.arange(12, dtype=np.uint16)) & 0xFF).astype(np.uint8).reshape(2, 3, 2)
    return {
        "image": image,
        "direction": np.int64(direction),
        "state": np.array([min(float(step), 100.0), min(float(total), 200.0)], dtype=np.float32),
    }


def test_custom_spaces_cover_every_kind_and_bound_form(custom_address):
    mixed = Batch("Mixed", 2, address=custom_address)
    assert mixed.env == "Mixed"
    assert mixed.env_version == 2
    assert mixed.settings == {"max_steps": 4, "base_reward": 0.5}

    obs_space = mixed.observation_space
    assert isinstance(obs_space, dict)
    assert list(obs_space) == ["image", "direction", "state"]

    # Byte part with 3D shape and bounds given once.
    image = obs_space["image"]
    assert isinstance(image, Space)
    assert image.kind == "byte"
    assert image.shape == (2, 3, 2)
    assert image.dtype == np.dtype(np.uint8)
    assert image.n is None
    assert image.low.dtype == np.uint8
    assert image.high.dtype == np.uint8
    np.testing.assert_array_equal(image.low, np.zeros((2, 3, 2), dtype=np.uint8))
    np.testing.assert_array_equal(image.high, np.full((2, 3, 2), 255, dtype=np.uint8))
    assert image.labels == []

    # Discrete part.
    direction = obs_space["direction"]
    assert isinstance(direction, Space)
    assert direction.kind == "discrete"
    assert direction.shape == ()
    assert direction.dtype == np.dtype(np.int64)
    assert direction.n == 4
    assert direction.low is None
    assert direction.high is None
    assert direction.labels == []

    # Real part with bounds given for each value and labels.
    state = obs_space["state"]
    assert isinstance(state, Space)
    assert state.kind == "real"
    assert state.shape == (2,)
    assert state.dtype == np.dtype(np.float32)
    assert state.n is None
    assert state.low.dtype == np.float32
    assert state.high.dtype == np.float32
    np.testing.assert_array_equal(state.low, np.array([-10.0, -5.0], dtype=np.float32))
    np.testing.assert_array_equal(state.high, np.array([100.0, 200.0], dtype=np.float32))
    assert state.labels == ["step", "total"]

    # Mutating returned space dictionary, bounds or labels must not affect the batch.
    obs_space.clear()
    assert list(mixed.observation_space) == ["image", "direction", "state"]
    image.low[...] = 7
    assert (mixed.observation_space["image"].low == 0).all()
    state.labels.append("extra")
    assert mixed.observation_space["state"].labels == ["step", "total"]
    with pytest.raises(AttributeError):
        image.n = 2

    # Continuous environment: single Real part with bounds given once and no labels,
    # and Continuous action space with per-value bounds and labels.
    cont = Batch("Continuous", 3, address=custom_address)
    assert cont.env == "Continuous"
    assert cont.env_version == 3
    assert cont.settings == {"max_steps": 3, "reward_scale": 1.0}

    cont_obs = cont.observation_space
    assert isinstance(cont_obs, Space)
    assert cont_obs.kind == "real"
    assert cont_obs.shape == (2,)
    assert cont_obs.dtype == np.dtype(np.float32)
    assert cont_obs.n is None
    np.testing.assert_array_equal(cont_obs.low, np.array([-100.0, -100.0], dtype=np.float32))
    np.testing.assert_array_equal(cont_obs.high, np.array([100.0, 100.0], dtype=np.float32))
    assert cont_obs.labels == []

    cont_act = cont.action_space
    assert isinstance(cont_act, Space)
    assert cont_act.kind == "real"
    assert cont_act.shape == (2,)
    assert cont_act.dtype == np.dtype(np.float32)
    assert cont_act.n is None
    np.testing.assert_array_equal(cont_act.low, np.array([-1.0, -2.0], dtype=np.float32))
    np.testing.assert_array_equal(cont_act.high, np.array([2.0, 3.0], dtype=np.float32))
    assert cont_act.labels == ["x", "y"]


@pytest.mark.parametrize("autoreset", MODES)
def test_mixed_observations_in_reset_step_and_finals(autoreset, custom_address):
    batch = Batch("Mixed", 2, address=custom_address, autoreset=autoreset)
    initial = batch.reset(seed=1)
    assert isinstance(initial, dict)
    assert list(initial) == ["image", "direction", "state"]
    assert (initial["image"].dtype, initial["image"].shape) == (np.uint8, (2, 2, 3, 2))
    assert (initial["direction"].dtype, initial["direction"].shape) == (np.int64, (2,))
    assert (initial["state"].dtype, initial["state"].shape) == (np.float32, (2, 2))

    zero_obs = expected_mixed_obs(0, 0, 0)
    for key in ("image", "direction", "state"):
        for env_idx in range(2):
            np.testing.assert_array_equal(initial[key][env_idx], zero_obs[key])

    # Env 0 takes action 2 each step: terminates on step 3 (total 6 >= 5), return = 3 * 2.5 = 7.5.
    # Env 1 takes action 0 each step: truncates on step 4 (max_steps = 4), return = 4 * 0.5 = 2.0.
    actions = np.array([2, 0], dtype=np.int64)
    step1 = batch.step(actions)
    assert list(step1.observations) == ["image", "direction", "state"]
    assert list(step1.final_observations) == ["image", "direction", "state"]
    assert (step1.final_observations["image"].dtype, step1.final_observations["image"].shape) == (
        np.uint8,
        (0, 2, 3, 2),
    )
    assert (
        step1.final_observations["direction"].dtype,
        step1.final_observations["direction"].shape,
    ) == (np.int64, (0,))
    assert (step1.final_observations["state"].dtype, step1.final_observations["state"].shape) == (
        np.float32,
        (0, 2),
    )
    np.testing.assert_array_equal(step1.rewards, np.array([2.5, 0.5], dtype=np.float32))

    # Step 2: neither finished.
    step2 = batch.step(actions)
    assert len(step2.final_indices) == 0

    # Step 3: env 0 terminates at step=3, total=6, direction=(3+3+3)%4=1.
    step3 = batch.step(actions)
    np.testing.assert_array_equal(step3.terminated, np.array([True, False]))
    np.testing.assert_array_equal(step3.truncated, np.array([False, False]))
    np.testing.assert_array_equal(step3.final_indices, np.array([0], dtype=np.int64))
    np.testing.assert_array_equal(step3.final_returns, np.array([7.5], dtype=np.float32))
    np.testing.assert_array_equal(step3.final_lengths, np.array([3], dtype=np.int64))

    env0_final = expected_mixed_obs(3, 6, 1)
    env1_step3 = expected_mixed_obs(3, 0, 3)
    for key in ("image", "direction", "state"):
        np.testing.assert_array_equal(step3.final_observations[key][0], env0_final[key])
        np.testing.assert_array_equal(step3.observations[key][1], env1_step3[key])
        expected_env0_obs = zero_obs[key] if autoreset == "same_step" else env0_final[key]
        np.testing.assert_array_equal(step3.observations[key][0], expected_env0_obs)

    # Step 4: env 1 truncates at step=4, total=0, direction=0.
    # In next_step mode, env 0 ignores its action and restarts with reward 0.
    step4 = batch.step(actions)
    np.testing.assert_array_equal(step4.terminated, np.array([False, False]))
    np.testing.assert_array_equal(step4.truncated, np.array([False, True]))
    np.testing.assert_array_equal(step4.final_indices, np.array([1], dtype=np.int64))
    np.testing.assert_array_equal(step4.final_returns, np.array([2.0], dtype=np.float32))
    np.testing.assert_array_equal(step4.final_lengths, np.array([4], dtype=np.int64))
    expected_r0 = 2.5 if autoreset == "same_step" else 0.0
    np.testing.assert_array_equal(step4.rewards, np.array([expected_r0, 0.5], dtype=np.float32))

    env1_final = expected_mixed_obs(4, 0, 0)
    env0_step4 = expected_mixed_obs(1, 2, 3) if autoreset == "same_step" else zero_obs
    for key in ("image", "direction", "state"):
        np.testing.assert_array_equal(step4.final_observations[key][0], env1_final[key])
        np.testing.assert_array_equal(step4.observations[key][0], env0_step4[key])


def test_stored_mixed_arrays_never_change(custom_address):
    batch = Batch("Mixed", 2, address=custom_address)
    first = batch.reset(seed=1)
    actions = np.array([2, 0], dtype=np.int64)
    batch.step(actions)
    batch.step(actions)
    step3 = batch.step(actions)

    kept = [
        first["image"],
        first["direction"],
        first["state"],
        step3.observations["image"],
        step3.observations["direction"],
        step3.observations["state"],
        step3.final_observations["image"],
        step3.final_observations["direction"],
        step3.final_observations["state"],
        step3.final_returns,
        step3.final_lengths,
    ]
    copies = [array.copy() for array in kept]

    for _ in range(10):
        latest = batch.step(np.array([1, 2], dtype=np.int64))
    batch.reset(seed=2)

    assert not np.array_equal(latest.observations["image"], copies[3])
    for array, copy in zip(kept, copies, strict=True):
        np.testing.assert_array_equal(array, copy)


@pytest.mark.parametrize(
    "actions",
    [
        np.array([[1.0, -1.0], [0.5, 2.0], [-1.0, 0.0]], dtype=np.float16),
        np.array([[1.0, -1.0], [0.5, 2.0], [-1.0, 0.0]], dtype=np.float32),
        np.array([[1.0, -1.0], [0.5, 2.0], [-1.0, 0.0]], dtype=np.float64),
        np.array([[1.0, -1.0], [0.5, 2.0], [-1.0, 0.0]], dtype=np.longdouble),
        np.array([[1.0, -1.0], [0.5, 2.0], [-1.0, 0.0]], dtype=">f4"),
        np.array([[1.0, -1.0], [0.5, 2.0], [-1.0, 0.0]], dtype=">f8"),
        np.asfortranarray(np.array([[1.0, -1.0], [0.5, 2.0], [-1.0, 0.0]], dtype=np.float32)),
        np.asfortranarray(np.array([[1.0, -1.0], [0.5, 2.0], [-1.0, 0.0]], dtype=np.float64)),
        np.array([[1.0, 0.5, -1.0], [-1.0, 2.0, 0.0]], dtype=np.float32).T,
        np.array(
            [
                [1.0, 9.0, -1.0],
                [9.0, 9.0, 9.0],
                [0.5, 9.0, 2.0],
                [9.0, 9.0, 9.0],
                [-1.0, 9.0, 0.0],
            ],
            dtype=np.float64,
        )[::2, ::2],
        np.array([[-1.0, 0.0], [0.5, 2.0], [1.0, -1.0]], dtype=np.float32)[::-1],
    ],
    ids=[
        "float16",
        "float32",
        "float64",
        "longdouble",
        "big-endian-f4",
        "big-endian-f8",
        "fortran-f32",
        "fortran-f64",
        "transposed",
        "strided",
        "reversed",
    ],
)
def test_continuous_float_arrays_are_accepted(actions, custom_address):
    batch = Batch("Continuous", 3, address=custom_address)
    batch.reset(seed=1)
    step = batch.step(actions)
    expected = np.array([[1.0, -1.0], [0.5, 2.0], [-1.0, 0.0]], dtype=np.float32)
    np.testing.assert_array_equal(step.observations, expected)
    np.testing.assert_array_equal(
        step.rewards, np.array([1.0 - 2.0, 0.5 + 4.0, -1.0], dtype=np.float32)
    )


@pytest.mark.parametrize(
    "dtype",
    [
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        ">i4",
        ">u8",
    ],
)
def test_continuous_integer_arrays_are_accepted(dtype, custom_address):
    batch = Batch("Continuous", 2, address=custom_address)
    batch.reset(seed=1)
    actions = np.array([[1, 2], [0, 3]], dtype=dtype)
    step = batch.step(actions)
    np.testing.assert_array_equal(step.observations, np.array([[1.0, 2.0], [0.0, 3.0]], np.float32))
    np.testing.assert_array_equal(step.rewards, np.array([5.0, 6.0], dtype=np.float32))


def test_continuous_out_of_bounds_finite_actions_are_clamped(custom_address):
    batch = Batch("Continuous", 3, address=custom_address)
    batch.reset(seed=1)
    # Action bounds are low=[-1.0, -2.0], high=[2.0, 3.0].
    f32_max = float(np.finfo(np.float32).max)
    actions = np.array(
        [[-5.0, 10.0], [100.0, -100.0], [f32_max, -f32_max]],
        dtype=np.float64,
    )
    step = batch.step(actions)
    expected = np.array([[-1.0, 3.0], [2.0, -2.0], [2.0, -2.0]], dtype=np.float32)
    np.testing.assert_array_equal(step.observations, expected)
    np.testing.assert_array_equal(step.rewards, np.array([5.0, -2.0, -2.0], dtype=np.float32))


def _continuous_bad_action_cases():
    cases = [
        (np.array([[True, False], [False, True], [True, True]]), TypeError, "real or whole"),
        (np.zeros((3, 2), dtype=np.complex64), TypeError, "real or whole"),
        (np.zeros((3, 2), dtype=np.complex128), TypeError, "real or whole"),
        (np.full((3, 2), "1.0"), TypeError, "real or whole"),
        (np.full((3, 2), b"1"), TypeError, "real or whole"),
        (np.zeros((3, 2), dtype=object), TypeError, "real or whole"),
        ([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], TypeError, "NumPy array"),
        (0.0, TypeError, "NumPy array"),
        (None, TypeError, "NumPy array"),
        (np.array(1.0), ValueError, r"\(3, 2\)"),
        (np.zeros(3, dtype=np.float32), ValueError, r"\(3, 2\)"),
        (np.zeros(6, dtype=np.float32), ValueError, r"\(3, 2\)"),
        (np.zeros((3, 2, 1), dtype=np.float32), ValueError, r"\(3, 2\)"),
        (np.zeros((2, 2), dtype=np.float32), ValueError, r"\(3, 2\)"),
        (np.zeros((4, 2), dtype=np.float32), ValueError, r"\(3, 2\)"),
        (np.zeros((3, 1), dtype=np.float32), ValueError, r"\(3, 2\)"),
        (np.zeros((3, 3), dtype=np.float32), ValueError, r"\(3, 2\)"),
        (np.zeros((2, 3), dtype=np.float32), ValueError, r"\(3, 2\)"),
        (np.array([[0.0, np.nan], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32), ValueError, "finite"),
        (np.array([[0.0, 0.0], [np.inf, 0.0], [0.0, 0.0]], dtype=np.float32), ValueError, "finite"),
        (
            np.array([[0.0, 0.0], [0.0, 0.0], [0.0, -np.inf]], dtype=np.float16),
            ValueError,
            "finite",
        ),
        (np.array([[1e40, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float64), ValueError, "finite"),
        (np.array([[0.0, -1e40], [0.0, 0.0], [0.0, 0.0]], dtype=">f8"), ValueError, "finite"),
        (
            np.array([[0.0, 0.0], [np.finfo(np.float64).max, 0.0], [0.0, 0.0]], dtype=np.float64),
            ValueError,
            "finite",
        ),
    ]
    if np.finfo(np.longdouble).max > np.finfo(np.float64).max:
        overflow = np.zeros((3, 2), dtype=np.longdouble)
        overflow[0, 1] = np.longdouble("1e400")
        cases.append((overflow, ValueError, "finite"))
    return cases


@pytest.mark.parametrize(("actions", "error", "message"), _continuous_bad_action_cases())
def test_bad_continuous_actions_change_nothing(actions, error, message, custom_address):
    batch = Batch("Continuous", 3, address=custom_address)
    untouched = Batch("Continuous", 3, address=custom_address)
    batch.reset(seed=1)
    untouched.reset(seed=1)

    first_action = np.array([[0.5, 0.25], [1.0, -0.5], [-0.25, 1.0]], dtype=np.float32)
    batch.step(first_action)
    untouched.step(first_action)

    with pytest.raises(error, match=message):
        batch.step(actions)

    next_action = np.array([[0.25, 0.5], [-0.5, 1.0], [0.75, -0.25]], dtype=np.float32)
    actual = batch.step(next_action)
    expected = untouched.step(next_action)
    np.testing.assert_array_equal(actual.observations, expected.observations)
    np.testing.assert_array_equal(actual.rewards, expected.rewards)


@pytest.mark.parametrize("autoreset", MODES)
@pytest.mark.parametrize("env", ENVS)
def test_episode_totals_match_running_sums(env, autoreset, address):
    count = 5
    batch = Batch(env, count, address=address, autoreset=autoreset, **SETTINGS[env])
    batch.reset(seed=9)

    running_returns = np.zeros(count, dtype=np.float64)
    running_lengths = np.zeros(count, dtype=np.int64)
    skip = np.empty(0, dtype=np.int64)
    finished_total = 0

    for step_idx in range(500):
        numbers = step_idx * 3 + np.arange(count)
        step = batch.step(fixed_actions(batch.action_space, numbers))
        active = np.ones(count, dtype=bool)
        active[skip] = False

        running_returns[active] += step.rewards[active].astype(np.float64)
        running_lengths[active] += 1

        indices = step.final_indices
        assert step.final_returns.dtype == np.float32
        assert step.final_lengths.dtype == np.int64
        np.testing.assert_array_equal(
            step.final_returns, running_returns[indices].astype(np.float32)
        )
        np.testing.assert_array_equal(step.final_lengths, running_lengths[indices])

        running_returns[indices] = 0.0
        running_lengths[indices] = 0
        finished_total += len(indices)
        skip = indices if autoreset == "next_step" else np.empty(0, dtype=np.int64)

    assert finished_total > count

    # Reset discards unfinished episode totals.
    batch.reset(seed=10)
    running_returns.fill(0.0)
    running_lengths.fill(0)
    skip = np.empty(0, dtype=np.int64)
    saw_finish = False
    for step_idx in range(500):
        numbers = step_idx + np.arange(count)
        step = batch.step(fixed_actions(batch.action_space, numbers))
        active = np.ones(count, dtype=bool)
        active[skip] = False
        running_returns[active] += step.rewards[active].astype(np.float64)
        running_lengths[active] += 1
        indices = step.final_indices
        np.testing.assert_array_equal(
            step.final_returns, running_returns[indices].astype(np.float32)
        )
        np.testing.assert_array_equal(step.final_lengths, running_lengths[indices])
        if len(indices):
            saw_finish = True
            break
        skip = indices if autoreset == "next_step" else np.empty(0, dtype=np.int64)
    assert saw_finish


@pytest.mark.parametrize("autoreset", MODES)
def test_continuous_episode_totals_match_running_sums(autoreset, custom_address):
    count = 2
    batch = Batch("Continuous", count, address=custom_address, autoreset=autoreset)
    batch.reset(seed=1)

    # Env 0 pushes x=2.0, y=1.0 -> terminates in 2 steps (pos x=4.0 >= 3.0), reward 4.0/step.
    # Env 1 pushes x=0.5, y=-1.0 -> truncates in 3 steps, reward -1.5/step.
    actions = np.array([[2.0, 1.0], [0.5, -1.0]], dtype=np.float32)
    running_returns = np.zeros(count, dtype=np.float64)
    running_lengths = np.zeros(count, dtype=np.int64)
    skip = np.empty(0, dtype=np.int64)
    finished = 0

    for _ in range(12):
        step = batch.step(actions)
        active = np.ones(count, dtype=bool)
        active[skip] = False
        running_returns[active] += step.rewards[active].astype(np.float64)
        running_lengths[active] += 1

        indices = step.final_indices
        np.testing.assert_array_equal(
            step.final_returns, running_returns[indices].astype(np.float32)
        )
        np.testing.assert_array_equal(step.final_lengths, running_lengths[indices])
        running_returns[indices] = 0.0
        running_lengths[indices] = 0
        finished += len(indices)
        skip = indices if autoreset == "next_step" else np.empty(0, dtype=np.int64)

    assert finished >= 6


def test_environments_lists_builtins(address):
    listed = environments(address=address)
    assert list(listed) == [
        "CartPole",
        "GridWorld",
        "MiniGridDoorKey",
        "MiniGridEmpty",
        "Pendulum",
        "Pong",
    ]
    for name, info in listed.items():
        assert isinstance(info, EnvInfo)
        assert info.name == name
        assert info.version == 1
        assert info.settings == Batch(name, 1, address=address).settings
        assert info.descriptions.keys() == info.settings.keys()
        assert all(isinstance(desc, str) and desc for desc in info.descriptions.values())

    assert "far corner" in listed["GridWorld"].descriptions["goal_pos"]

    # EnvInfo is read-only and returns new dictionaries each time.
    grid = listed["GridWorld"]
    with pytest.raises(AttributeError):
        grid.version = 2
    settings_copy = grid.settings
    settings_copy["max_steps"] = 999
    assert grid.settings["max_steps"] != 999
    desc_copy = grid.descriptions
    desc_copy["max_steps"] = "changed"
    assert grid.descriptions["max_steps"] != "changed"


def test_environments_in_process_matches_server(start_server):
    _, server_address = start_server()
    assert environments() == environments(address=server_address)


def test_environments_lists_custom_server(custom_address):
    listed = environments(address=custom_address)
    assert list(listed) == ["Continuous", "Mixed"]

    mixed = listed["Mixed"]
    assert mixed.name == "Mixed"
    assert mixed.version == 2
    assert mixed.settings == {"max_steps": 4, "base_reward": 0.5}
    assert mixed.descriptions == {
        "max_steps": "Steps before an episode ends.",
        "base_reward": "Reward added on every step.",
    }

    cont = listed["Continuous"]
    assert cont.name == "Continuous"
    assert cont.version == 3
    assert cont.settings == {"max_steps": 3, "reward_scale": 1.0}
    assert cont.descriptions == {
        "max_steps": "Steps before an episode ends.",
        "reward_scale": "Multiplier applied to each step's reward.",
    }


def test_environments_errors_and_gil_release():
    with pytest.raises(ValueError, match="timeout is -1"):
        environments(timeout=-1.0)
    with pytest.raises(ValueError, match="timeout is NaN"):
        environments(timeout=float("nan"))

    # Stalling listener accepts the connection and never replies, verifying timeout and GIL release.
    accepted = threading.Event()
    release = threading.Event()
    listener = socket.create_server(("127.0.0.1", 0))
    addr = f"127.0.0.1:{listener.getsockname()[1]}"

    def stall():
        conn, _ = listener.accept()
        with listener, conn:
            accepted.set()
            release.wait(timeout=10)

    server_thread = threading.Thread(target=stall)
    server_thread.start()

    errors = []

    def call_environments():
        try:
            environments(address=addr, timeout=0.3)
        except ConnectionError as err:
            errors.append(err)

    client_thread = threading.Thread(target=call_environments)
    client_thread.start()
    # This thread only runs while `environments` has released the interpreter.
    assert accepted.wait(timeout=5)
    client_thread.join(timeout=5)
    release.set()
    server_thread.join(timeout=5)

    assert len(errors) == 1
    assert "timed out" in str(errors[0])


def test_array_that_holds_itself_is_refused():
    loop = np.empty((), dtype=object)
    loop[()] = loop
    with pytest.raises(ValueError, match="gravity is nested too deeply"):
        Batch("CartPole", 1, gravity=loop)


def test_settings_too_large_to_send_are_a_value_error():
    # Nothing listens at the address, so a request that was sent would fail in another way.
    with pytest.raises(ValueError, match="too large to send"):
        Batch("CartPole", 1, address="127.0.0.1:1", gravity="g" * 5000)
