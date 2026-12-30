# Python bindings

Status: built.

Python training code can open a batch in its own process or on a server, and use it through NumPy arrays or through Gymnasium. Both ways lead to the same Rust code, so the same seed and actions give the same results as in Rust.

## Scope

The bindings wrap the interface in [the server design](server.md) and use its Rust client, so Python has no second copy of the messages. [A design of their own](python-environments.md) covers environments written in Python. The bindings leave out the following.

- `gymnasium.make_vec` and single Gymnasium environments
- Resetting only some of the environments in a batch
- Starting a server from Python
- Ready-built packages on PyPI

## Structure

```mermaid
flowchart LR
    numpy["Training loop<br/>with NumPy"]
    gym["Gymnasium<br/>training code"]

    subgraph package["rusty_gym Python package"]
        adaptor["VectorEnv<br/>Python, needs Gymnasium"]
        batch["Batch<br/>compiled, needs NumPy"]
    end

    subgraph library["rusty-gym library"]
        open["open(spec, location)"]
        local["BatchEnv<br/>in-process"]
        remote["RemoteBatch<br/>client"]
    end

    server["rusty-gym server"]

    gym --> adaptor
    adaptor --> batch
    numpy --> batch
    batch --> open
    open --> local
    open --> remote
    remote <-->|TCP| server
```

| Part | File | Purpose |
|---|---|---|
| `Batch`, `BatchStep` | `python/src/lib.rs` | Turn NumPy arrays and Python errors into Rust ones and back |
| `VectorEnv` | `python/py/rusty_gym/gymnasium.py` | Presents a `Batch` as a Gymnasium vector environment |
| `Space` | `python/src/spaces.rs` | Describes observations and actions, and converts both to NumPy |
| `Environment` | `python/py/rusty_gym/numba.py`, `python/src/compiled.rs` | Compiles and runs an environment written in Python |
| Argument checks | `python/src/arguments.rs` | Turn names, settings and time limits into Rust types |
| Type hints | `python/py/rusty_gym/_native.pyi` | Describe the compiled classes to editors and type checkers |
| `Autoreset` | `src/core/batch.rs` | Chooses when a finished environment restarts |
| Package settings | `pyproject.toml` | Tell pip and uv how to build the package |

## Python interface

```python
class Batch:
    def __init__(
        self,
        env: str | Environment,         # a name from environments(), or one written in Python
        count: int,
        *,
        address: str | None = None,     # None runs in-process
        timeout: float = 30.0,          # seconds for a whole call, used only with an address
        tls: bool | str | PathLike = False,  # True, or the path of a certificate to trust
        token: Token | None = None,     # says who the user is
        autoreset: str = "same_step",   # or "next_step"
        **settings,                     # all optional, such as hit_reward for Pong
    ) -> None: ...

    # Read-only
    env_count: int
    env: str                            # name and version of the environment
    env_version: int
    autoreset: str                      # "same_step" or "next_step"
    settings: dict                      # every setting in use, as a new dictionary
    observation_space: Space | dict[str, Space]
    action_space: Space

    def reset(self, seed: int | None = None) -> Observations: ...
    def step(self, actions: np.ndarray) -> BatchStep: ...
    def close(self) -> None: ...        # also called at the end of a `with` block


class BatchStep:
    observations: Observations          # one array, or a dictionary with one for each part
    rewards: np.ndarray                 # float32, (env_count,)
    terminated: np.ndarray              # bool, (env_count,)
    truncated: np.ndarray               # bool, (env_count,)
    final_indices: np.ndarray           # int64, (finished,)
    final_observations: Observations    # the same, with a row for each finished episode
    final_returns: np.ndarray           # float32, (finished,)
    final_lengths: np.ndarray           # int64, (finished,)


class Space:                            # one part of an observation, or an action
    kind: str                           # "real", "byte" or "discrete"
    shape: tuple[int, ...]
    dtype: np.dtype                     # float32, uint8 or int64
    n: int | None                       # the limit of a discrete space
    low: np.ndarray | None
    high: np.ndarray | None
    labels: list[str]

    # Static methods that create one
    def real(shape, low, high, *, labels=()) -> Space: ...
    def byte(shape, low=0, high=255) -> Space: ...
    def discrete(n) -> Space: ...


def environments(
    *,
    address: str | None = None,
    timeout: float = 30.0,
    tls: bool | str | PathLike = False,
    token: Token | None = None,
) -> dict[str, EnvInfo]: ...
# EnvInfo holds the name, version, default settings and their descriptions


class Token:                            # prints as Token(hidden)
    def __init__(self, text: str) -> None: ...

    # Static methods that keep the text out of Python
    def from_env(name: str) -> Token: ...
    def from_file(path: str | PathLike) -> Token: ...


# In rusty_gym.gymnasium
class VectorEnv(gymnasium.vector.VectorEnv):
    def __init__(
        self,
        env: str | Environment,
        num_envs: int,
        *,
        address: str | None = None,
        timeout: float = 30.0,
        tls: bool | str | PathLike = False,
        token: Token | None = None,
        autoreset: str = "next_step",
        **settings,
    ) -> None: ...
```

`tls` and `token` are for servers that ask for a login, which [the access design](server-access.md) covers. `Batch` follows the Rust interface name for name. An observation with one part is an array of shape `(env_count, *shape)`, and one with several is a dictionary of them. [The environments design](environments.md) describes the parts. `VectorEnv` follows Gymnasium, and its `reset` rejects any `options`. Every setting has a default, and a misspelt one raises `TypeError` with a list of the right names. `settings` also exists on `VectorEnv`. [The settings design](settings.md) lists them all. Code that is handed a `Batch` can read `autoreset` to find out which mode it uses. `VectorEnv` reports its mode in `metadata["autoreset_mode"]`, where Gymnasium expects it.

Both classes are public. Offering only `VectorEnv` would leave one interface to document, but it would make every user install Gymnasium. It would also lose the compact `final_observations`, because Gymnasium puts the last observations in an array of Python objects. Reconsider if nobody uses `Batch` directly.

## Restarting finished environments

`BatchEnv` restarts a finished environment within the same step. Gymnasium's own vector environments wait until the next step, and four of its observation wrappers, including `NormalizeObservation`, refuse anything that restarts within the same step. An adaptor cannot imitate the wait, because `BatchEnv` always moves every environment. The choice therefore belongs in Rust.

```rust
pub enum Autoreset {
    SameStep,
    NextStep,
}

pub struct BatchSpec {
    pub count: usize,
    pub autoreset: Autoreset,
    // and the environment
}

impl<E: Environment> BatchEnv<E> {
    pub fn new(
        envs: Vec<E>,
        autoreset: Autoreset,
    ) -> Result<Self, BatchCreateError>;
}
```

| | `SameStep` | `NextStep` |
|---|---|---|
| `observations` when an episode ends | Start of the next episode | Last observation of the old one |
| The following step | An ordinary step | Ignores the action, restarts, and gives a reward of 0 and no flags |
| `final_observations` | Last observation of each finished episode | The same |

An ignored action must still be valid, so that one check covers every step. `final_observations` means the same in both modes, which leaves the reply from the server unchanged. `Open` carries one byte for the mode.

In next-step mode, the rows to skip are the previous step's `final_indices`. Those environments restarted instead of acting, so their rows are not transitions and must stay out of the training data. After a call to `reset` there is nothing to skip.

```python
batch.reset(seed=42)
skip = np.empty(0, dtype=np.int64)
while training:
    step = batch.step(actions)
    is_transition = np.ones(batch.env_count, dtype=bool)
    is_transition[skip] = False
    ...  # learn only from the rows where is_transition is true
    skip = step.final_indices
```

The docstring of `Batch.step`, the comment on `Autoreset::NextStep` and the README all state this rule, because a loop that misses it trains on false data without an error.

`Batch` defaults to the same step, as `BatchSpec::new` does in Rust, because every row is then a real step and a custom loop has nothing to skip. `VectorEnv` defaults to the next step, as Gymnasium does. The cost is two defaults in one package, which the documentation has to state next to both classes.

## Arrays and actions

Every call returns new arrays, which the caller owns and may keep. Returning views of Rust's buffers would save up to about 10 µs a step at 4,096 environments, but a stored observation would change on the next step without an error.

For discrete actions, `step` accepts a one-dimensional array of any integer type. Booleans and floats raise `TypeError`. A wrong length, a negative number or an action that is too large raises `ValueError`. For continuous actions, it accepts an array of shape `(env_count, k)` of floats or integers. A wrong shape or a value that is not finite raises `ValueError`, and a finite value out of bounds is moved to the bound. A refused call does not change the batch.

## Threads

Python lets one thread run at a time, under a lock. The bindings release that lock while Rust opens, resets or steps a batch. Other threads can then run during a wait for the server, and two batches can step at once on two threads. A Python thread that computes without pause can still delay each step by several milliseconds, because Python hands the lock back slowly.

Two threads cannot use one batch at the same time. The second call raises `RuntimeError` at once. In a prototype, making it wait froze both threads for good, because each held a lock that the other needed.

## Errors

| Cause | Python error |
|---|---|
| Invalid count, setting value, seed or action | `ValueError` |
| Wrong type, or an unknown setting | `TypeError` |
| Any `ConnectionError` in Rust | `ConnectionError`, with the same message |
| A token that would travel unencrypted, or a text that cannot be a token | `ValueError` |
| A certificate or token file that cannot be read | `OSError`, such as `FileNotFoundError` |
| A closed batch, or one in use by another thread | `RuntimeError` |
| An exception in an environment written in Python | `RuntimeError`, and the same on later calls |
| A panic in Rust | `pyo3_runtime.PanicException`, and `RuntimeError` on later calls |

A failed connection ends the batch, and later calls raise the same error, as in Rust. Python's built-in `ConnectionError` is enough while callers only need to open a new batch. If they need to tell a full server from a lost one, a subclass can be added without breaking existing code.

## Building and installing

The bindings are a second crate in a Cargo workspace. The root package stays the default, so `cargo test` and `cargo run` do not need Python, and the Rust library gains no dependency. The new crate uses PyO3 for the bindings and `numpy` for the arrays, and maturin builds the package.

`pyproject.toml` is at the root of the repository, so this command is enough on a machine with Rust and a C compiler. The compiler is for the encryption library, and most installations of Rust already have one.

```bash
pip install "rusty-gym[gymnasium] @ git+https://github.com/aW1ckman/rusty-gym"
```

Without `[gymnasium]`, only NumPy is installed with it. `[numba]` adds what environments written in Python need. The package needs Python 3.11 or later, and Gymnasium 1.1 or later for `VectorEnv`. Before version 1.4, Gymnasium's `RecordEpisodeStatistics` miscounts episodes in same-step mode. The same layout can build ready-made packages later. At that point people will upgrade clients and servers at different times, so the exact version match in the messages should be reconsidered.

## Measured cost

These figures are the median microseconds for one step of a whole batch of CartPoles. They come from the release build on one Linux machine (WSL2), with any server on the same machine. The Rust column was measured in an earlier run, so small differences from it mean nothing.

| Environments | Rust | `Batch` | `Batch` on a server | `VectorEnv`, next step | `VectorEnv`, same step |
|---|---|---|---|---|---|
| 1 | 0.02 | 0.76 | 40 | 0.77 | 1.1 |
| 256 | 4.3 | 4.7 | 46 | 4.7 | 12 |
| 4,096 | 56 | 68 | 145 | 66 | 138 |

Same-step mode is slower in Gymnasium because each finished environment needs its own Python object. In-process Rust callers pay at most about 0.6 ns for each environment step to have the choice of modes, close to the variation between identical runs.

Gymnasium's `SyncVectorEnv` took about 1,000 µs for 256 of its own CartPoles. Its rules differ slightly from these, so the comparison only shows the scale.

## Testing

Python tests use pytest and start a real server on a free port. A small Rust program, `python/tests/reference.rs`, prints the results that the Python ones must match byte for byte. The tests cover the following.

- The same results as Rust for a fixed seed and actions, for every environment, both restart modes and both locations
- The same again with a changed setting, and a round trip of every setting through `settings`
- The `autoreset` property in both modes, in-process and on a server
- In next-step mode, a reward of 0, no flags and an ignored action in the rows named by the previous step's `final_indices`, and an ordinary first step after a `reset`
- Stored arrays that stay the same after later steps
- Rejected actions, including negative and floating-point ones, that leave the batch unchanged
- The same error on every call after the server stops, and errors after `close` or from a second thread
- Gymnasium wrappers over `VectorEnv`, including `NormalizeObservation`
- An import of `rusty_gym` without Gymnasium installed

Rust tests cover the next-step mode in `BatchEnv` and over a connection.
