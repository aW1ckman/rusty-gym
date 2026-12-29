import socket
import struct
import subprocess
import threading

import numpy as np
import pytest
from conftest import CHANGED_SETTINGS, SETTINGS, cargo_run
from rusty_gym import Batch

ENVS = list(SETTINGS)
MODES = ["same_step", "next_step"]
NON_DEFAULT_SETTINGS = {
    "GridWorld": {
        "grid_size": (6, 7),
        "start_pos": (1, 2),
        "goal_pos": (4, 5),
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
}


def run_reference(batch, count):
    # The count, seed and actions repeat those in reference.rs.
    results = [batch.reset(seed=42)]
    finished = 0
    for step_idx in range(600):
        actions = (step_idx * 2 + step_idx // 7 + np.arange(count)) % batch.action_count
        step = batch.step(actions)
        results += [
            step.observations,
            step.rewards,
            step.terminated,
            step.truncated,
            step.final_indices,
            step.final_observations,
        ]
        finished += len(step.final_indices)
    results.append(batch.reset())
    return b"".join(array.tobytes() for array in results), finished


@pytest.mark.parametrize("autoreset", MODES)
@pytest.mark.parametrize("env", ENVS)
def test_results_match_rust(env, autoreset, address):
    count = 5
    expected = subprocess.run(
        cargo_run("--example", "python_reference", "--", env, autoreset),
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    batch = Batch(env, count, address=address, autoreset=autoreset, **SETTINGS[env])
    actual, finished = run_reference(batch, count)

    assert finished > count
    assert actual == expected


@pytest.mark.parametrize("env", ENVS)
def test_changed_setting_matches_rust(env, address):
    count = 5
    expected = subprocess.run(
        cargo_run("--example", "python_reference", "--", env, "same_step", "changed"),
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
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
        assert observations.shape == (2, batch.observation_len)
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
    defaults = Batch(env, 1).settings
    for name, value in defaults.items():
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


@pytest.mark.parametrize("autoreset", MODES)
def test_properties_describe_the_batch(autoreset, address):
    batch = Batch("GridWorld", 7, address=address, autoreset=autoreset, **SETTINGS["GridWorld"])
    assert batch.env_count == 7
    assert batch.observation_len == 2
    assert batch.action_count == 4
    assert batch.autoreset == autoreset
    assert batch.observation_low.tolist() == [0.0, 0.0]
    assert batch.observation_high.tolist() == [1.0, 1.0]
    assert batch.observation_labels == ["x", "y"]
    with pytest.raises(AttributeError):
        batch.autoreset = "same_step"
    with pytest.raises(AttributeError):
        batch.settings = {}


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

    # Changing a returned array must not reach the batch either.
    batch.observation_low[:] = 9
    assert not (batch.observation_low == 9).any()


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
            SETTINGS["GridWorld"] | {"gird": 1},
            TypeError,
            'no setting "gird".*grid_size',
        ),
        (("GridWorld", 1), SETTINGS["GridWorld"] | {"grid_size": (1, 5)}, ValueError, "grid_size"),
        (
            ("GridWorld", 1),
            SETTINGS["GridWorld"] | {"grid_size": (-4, 5)},
            ValueError,
            "grid_size is",
        ),
        (("GridWorld", 1), SETTINGS["GridWorld"] | {"grid_size": 5}, TypeError, "grid_size"),
        (
            ("GridWorld", 1),
            SETTINGS["GridWorld"] | {"grid_size": (True, 5)},
            TypeError,
            "grid_size",
        ),
        (
            ("GridWorld", 1),
            SETTINGS["GridWorld"] | {"grid_size": (5, np.bool_(False))},
            TypeError,
            "grid_size",
        ),
        (
            ("GridWorld", 1),
            SETTINGS["GridWorld"] | {"goal_pos": (1, np.bool_(True))},
            TypeError,
            "goal_pos",
        ),
        (("GridWorld", 1), SETTINGS["GridWorld"] | {"goal_pos": (1,)}, ValueError, "goal_pos is"),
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
    """Opens a CartPole batch and then never answers. The layout is in protocol.rs."""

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
            connection.sendall(struct.pack("<IBII", 8, 129, 4, 2))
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
