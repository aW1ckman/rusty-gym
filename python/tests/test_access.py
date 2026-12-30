import copy
import pickle
import subprocess
import sys
import time
import traceback

import numpy as np
import pytest
from conftest import ROOT, assert_same_observations, programs
from rusty_gym import Batch, Token, environments
from rusty_gym.gymnasium import VectorEnv

TLS_DIR = ROOT / "tests/data/tls"
SERVER_CERT = TLS_DIR / "server.pem"
SERVER_KEY = TLS_DIR / "server.key"
OTHER_CERT = TLS_DIR / "renewed.pem"


class _StrPath:
    """Minimal os.PathLike[str] wrapper to test custom path-like objects."""

    def __init__(self, path: str) -> None:
        self._path = path

    def __fspath__(self) -> str:
        return self._path


class _BytesPath:
    """os.PathLike returning bytes, which tls and Token.from_file must reject."""

    def __fspath__(self) -> bytes:
        return b"cert.pem"


def _add_users(users_file, *names: str) -> dict[str, str]:
    result = subprocess.run(
        [programs()["rusty-gym"], "add-user", str(users_file), *names],
        check=True,
        capture_output=True,
        text=True,
    )
    tokens = {}
    for line in result.stdout.splitlines():
        name, token = line.split()
        tokens[name] = token
    assert "only this once" in result.stderr
    for token in tokens.values():
        assert token not in result.stderr
    return tokens


@pytest.fixture
def tls_server(tmp_path, start_server):
    users_file = tmp_path / "users.txt"
    tokens = _add_users(users_file, "alice", "bob")
    server, address = start_server(
        "rusty-gym",
        "--users",
        str(users_file),
        "--cert",
        str(SERVER_CERT),
        "--key",
        str(SERVER_KEY),
    )
    return server, address, users_file, tokens


def test_tls_batch_vector_env_and_environments_match_in_process(tls_server, tmp_path, monkeypatch):
    _, address, _, tokens = tls_server
    monkeypatch.setenv("RUSTY_GYM_TEST_TOKEN", tokens["alice"])
    token_file = tmp_path / "alice.token"
    token_file.write_text(f"  {tokens['alice']}\n")

    tok_env = Token.from_env("RUSTY_GYM_TEST_TOKEN")
    tok_file = Token.from_file(token_file)
    tok_pathlike = Token.from_file(_StrPath(str(token_file)))

    # environments() matches in-process with Path, str and custom PathLike.
    expected_envs = environments()
    for tls_arg, tok in [
        (SERVER_CERT, tok_env),
        (str(SERVER_CERT), tok_file),
        (_StrPath(str(SERVER_CERT)), tok_pathlike),
    ]:
        assert environments(address=address, tls=tls_arg, token=tok) == expected_envs

    # Batch over TLS matches in-process byte for byte.
    with (
        Batch("CartPole", 4) as local,
        Batch("CartPole", 4, address=address, tls=SERVER_CERT, token=tok_env) as remote,
    ):
        assert_same_observations(remote.reset(seed=17), local.reset(seed=17))
        for step_idx in range(50):
            actions = (step_idx + np.arange(4)) % 2
            got = remote.step(actions)
            want = local.step(actions)
            assert_same_observations(got.observations, want.observations)
            np.testing.assert_array_equal(got.rewards, want.rewards)
            np.testing.assert_array_equal(got.terminated, want.terminated)
            np.testing.assert_array_equal(got.truncated, want.truncated)
            np.testing.assert_array_equal(got.final_indices, want.final_indices)
            assert_same_observations(got.final_observations, want.final_observations)

    # VectorEnv over TLS matches in-process and keeps neither tls nor token.
    local_vec = VectorEnv("CartPole", 4)
    remote_vec = VectorEnv("CartPole", 4, address=address, tls=SERVER_CERT, token=tok_file)
    try:
        assert "tls" not in vars(remote_vec)
        assert "token" not in vars(remote_vec)
        assert not any(isinstance(v, Token) for v in vars(remote_vec).values())

        got_obs, got_info = remote_vec.reset(seed=19)
        want_obs, want_info = local_vec.reset(seed=19)
        assert got_info == want_info
        assert_same_observations(got_obs, want_obs)
        for step_idx in range(50):
            actions = (step_idx + np.arange(4)) % 2
            got_step = remote_vec.step(actions)
            want_step = local_vec.step(actions)
            assert_same_observations(got_step[0], want_step[0])
            np.testing.assert_array_equal(got_step[1], want_step[1])
            np.testing.assert_array_equal(got_step[2], want_step[2])
            np.testing.assert_array_equal(got_step[3], want_step[3])
    finally:
        local_vec.close()
        remote_vec.close()


def test_tls_refusals_and_untrusted_certificates(tls_server):
    _, address, _, tokens = tls_server
    good = Token(tokens["alice"])
    wrong = Token("rgym_" + "0" * 64)

    # No token.
    with pytest.raises(ConnectionError, match="login required"):
        Batch("CartPole", 1, address=address, tls=SERVER_CERT)
    with pytest.raises(ConnectionError, match="login required"):
        VectorEnv("CartPole", 1, address=address, tls=SERVER_CERT)
    with pytest.raises(ConnectionError, match="login required"):
        environments(address=address, tls=SERVER_CERT)

    # Wrong token.
    with pytest.raises(ConnectionError, match="login refused"):
        Batch("CartPole", 1, address=address, tls=SERVER_CERT, token=wrong)
    with pytest.raises(ConnectionError, match="login refused"):
        VectorEnv("CartPole", 1, address=address, tls=SERVER_CERT, token=wrong)
    with pytest.raises(ConnectionError, match="login refused"):
        environments(address=address, tls=SERVER_CERT, token=wrong)

    # Untrusted certificate.
    with pytest.raises(ConnectionError):
        Batch("CartPole", 1, address=address, tls=OTHER_CERT, token=good)
    with pytest.raises(ConnectionError):
        environments(address=address, tls=OTHER_CERT, token=good)

    # tls=True trusts only public authorities, not this self-signed certificate.
    with pytest.raises(ConnectionError):
        Batch("CartPole", 1, address=address, tls=True, token=good)
    with pytest.raises(ConnectionError):
        environments(address=address, tls=True, token=good)


def test_user_removed_while_batch_is_open(tls_server):
    _, address, users_file, tokens = tls_server
    alice = Token(tokens["alice"])
    bob = Token(tokens["bob"])

    with (
        Batch("CartPole", 2, address=address, tls=SERVER_CERT, token=alice) as alice_batch,
        Batch("CartPole", 2, address=address, tls=SERVER_CERT, token=bob) as bob_batch,
    ):
        alice_batch.reset(seed=1)
        bob_batch.reset(seed=1)
        alice_batch.step(np.zeros(2, dtype=np.int64))

        subprocess.run(
            [programs()["rusty-gym"], "remove-user", str(users_file), "alice"],
            check=True,
        )

        # The server checks the users file every 5 seconds and applies a change after two matching
        # readings, so alice's batch is ended within about 15 seconds.
        deadline = time.monotonic() + 20.0
        withdrawn_err = None
        while time.monotonic() < deadline:
            try:
                alice_batch.step(np.zeros(2, dtype=np.int64))
            except ConnectionError as err:
                withdrawn_err = err
                break
            time.sleep(0.2)

        assert withdrawn_err is not None, "removed user was not disconnected before deadline"
        # Windows loses the reason if it arrives just as the client sends its next step.
        assert "withdrawn" in str(withdrawn_err) or (
            sys.platform == "win32" and "connection failed" in str(withdrawn_err)
        )

        # Later calls keep returning the same ConnectionError, and new connections are refused.
        with pytest.raises(ConnectionError) as again:
            alice_batch.reset()
        assert str(again.value) == str(withdrawn_err)
        with pytest.raises(ConnectionError, match="login refused"):
            Batch("CartPole", 1, address=address, tls=SERVER_CERT, token=alice)

        # Bob is unaffected.
        bob_batch.step(np.zeros(2, dtype=np.int64))


def test_unencrypted_token_for_remote_address_fails_immediately():
    tok = Token("rgym_" + "a" * 64)
    # 192.0.2.1 is reserved for documentation (TEST-NET-1); any real connect attempt would hang.
    remote = "192.0.2.1:7450"

    for call in [
        lambda: Batch("CartPole", 1, address=remote, timeout=30.0, token=tok),
        lambda: VectorEnv("CartPole", 1, address=remote, timeout=30.0, token=tok),
        lambda: environments(address=remote, timeout=30.0, token=tok),
    ]:
        start = time.monotonic()
        with pytest.raises(ValueError, match="without encryption"):
            call()
        assert time.monotonic() - start < 1.0


def test_token_and_tls_validation_and_ignored_without_address(tmp_path):
    missing = tmp_path / "missing.txt"
    with pytest.raises(FileNotFoundError) as err:
        Token.from_file(missing)
    assert str(missing) in str(err.value)

    with pytest.raises(OSError) as err:
        Token.from_file(tmp_path)
    assert str(tmp_path) in str(err.value)

    for bad_path in (123, None, b"token.txt", _BytesPath()):
        with pytest.raises(TypeError):
            Token.from_file(bad_path)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="not set"):
        Token.from_env("RUSTY_GYM_DEFINITELY_UNSET_VAR_987654")

    for bad_text in ("", "   \n\t ", "a" * 513, "has space", "bad\x00char"):
        with pytest.raises(ValueError):
            Token(bad_text)

    for non_str in (123, None, b"rgym_abc"):
        with pytest.raises(TypeError):
            Token(non_str)  # type: ignore[arg-type]

    tok = Token("rgym_" + "b" * 64)
    with pytest.raises(AttributeError):
        tok.extra = 1  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        pickle.dumps(tok)
    with pytest.raises(TypeError):
        copy.copy(tok)
    with pytest.raises(TypeError):
        copy.deepcopy(tok)

    # Missing certificate file raises OSError of the right kind with the path when address is set.
    missing_cert = tmp_path / "no-such-cert.pem"
    with pytest.raises(FileNotFoundError) as err:
        Batch("CartPole", 1, address="127.0.0.1:7450", tls=missing_cert)
    assert str(missing_cert) in str(err.value)

    with pytest.raises(FileNotFoundError) as err:
        environments(address="127.0.0.1:7450", tls=missing_cert)
    assert str(missing_cert) in str(err.value)

    huge_cert = tmp_path / "huge.pem"
    huge_cert.write_bytes(b"\n" * (1024 * 1024 + 1))
    with pytest.raises(OSError, match="large"):
        environments(address="127.0.0.1:7450", tls=huge_cert)

    # Without an address, tls and token are ignored (file is not read), but types are checked.
    with Batch("CartPole", 1, tls=missing_cert, token=tok) as batch:
        assert batch.env == "CartPole"
    assert environments(tls=missing_cert, token=tok) == environments()

    for bad_tls in (None, 0, 1, b"cert.pem", _BytesPath(), object()):
        with pytest.raises(TypeError):
            Batch("CartPole", 1, tls=bad_tls)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            environments(tls=bad_tls)  # type: ignore[arg-type]

    for bad_token in ("rgym_secret_string", b"rgym_secret_bytes", 42):
        with pytest.raises(TypeError) as err:
            Batch("CartPole", 1, token=bad_token)  # type: ignore[arg-type]
        msg = str(err.value)
        assert "Token.from_env" in msg and "Token.from_file" in msg
        assert "rgym_secret" not in msg

        with pytest.raises(TypeError) as err:
            environments(token=bad_token)  # type: ignore[arg-type]
        msg = str(err.value)
        assert "Token.from_env" in msg and "Token.from_file" in msg
        assert "rgym_secret" not in msg


def test_distinctive_token_never_leaks(tls_server, tmp_path, monkeypatch):
    _, address, _, tokens = tls_server
    canary = "rgym_canary_7f9e2b4a_distinctive_secret_xyz"
    pieces = [canary, "canary_7f9e2b4a", "distinctive_secret"]

    def assert_clean(text: str) -> None:
        for piece in pieces:
            assert piece not in text, f"token leaked in: {text}"

    # Load from env and file so the secret is not held as a Python str in the calling frame below.
    monkeypatch.setenv("RUSTY_GYM_CANARY_TOKEN", canary)
    token_file = tmp_path / "canary.token"
    token_file.write_text(canary + "\n")
    tok = Token.from_env("RUSTY_GYM_CANARY_TOKEN")
    tok_from_file = Token.from_file(token_file)

    assert repr(tok) == "Token(hidden)"
    assert str(tok) == "Token(hidden)"
    assert repr(tok_from_file) == "Token(hidden)"
    assert str(tok_from_file) == "Token(hidden)"

    # Errors from invalid Token construction.
    for bad in (f"{canary} extra", canary * 20, f"{canary}\x01"):
        with pytest.raises(ValueError) as err:
            Token(bad)
        assert_clean(str(err.value))
        assert_clean(repr(err.value))

    # TypeError when passing the raw string instead of a Token.
    with pytest.raises(TypeError) as err:
        Batch("CartPole", 1, token=canary)  # type: ignore[arg-type]
    assert_clean(str(err.value))

    # ValueError for unencrypted remote address.
    with pytest.raises(ValueError) as err:
        Batch("CartPole", 1, address="192.0.2.1:7450", token=tok)
    assert_clean(str(err.value))

    # ConnectionError for wrong token on Batch and environments.
    with pytest.raises(ConnectionError) as err:
        Batch("CartPole", 1, address=address, tls=SERVER_CERT, token=tok)
    assert_clean(str(err.value))

    with pytest.raises(ConnectionError) as err:
        environments(address=address, tls=SERVER_CERT, token=tok)
    assert_clean(str(err.value))

    # settings and vars() of a VectorEnv opened with a valid token.
    valid_token = tokens["alice"]
    monkeypatch.setenv("RUSTY_GYM_VALID_TOKEN", valid_token)
    valid_tok = Token.from_env("RUSTY_GYM_VALID_TOKEN")
    vec = VectorEnv("CartPole", 2, address=address, tls=SERVER_CERT, token=valid_tok)
    try:
        assert valid_token not in repr(vec.settings)
        assert valid_token not in repr(vars(vec))
        assert valid_token not in repr(vec._batch.settings)
    finally:
        vec.close()

    # Formatted traceback with capture_locals=True never reveals the token text when the frame
    # holds only Token objects loaded from env or file.
    def capture_traceback_with_token_locals(path) -> str:
        local_token = Token.from_env("RUSTY_GYM_CANARY_TOKEN")
        local_file_token = Token.from_file(path)
        try:
            Batch("CartPole", 1, address="192.0.2.1:7450", token=local_token)
        except ValueError as exc:
            assert local_file_token is not None
            return "".join(
                traceback.TracebackException.from_exception(exc, capture_locals=True).format()
            )
        pytest.fail("expected ValueError")  # pragma: no cover

    formatted = capture_traceback_with_token_locals(token_file)
    assert "Token(hidden)" in formatted
    assert_clean(formatted)
