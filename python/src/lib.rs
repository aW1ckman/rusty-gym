//! Python classes over the `rusty_gym` library. `docs/architecture/python.md` holds the design.

mod arguments;
mod compiled;
mod spaces;

use std::{
    ffi::OsString,
    io,
    process::ExitCode,
    sync::{Mutex, MutexGuard, TryLockError},
};

use numpy::{
    Element, IntoPyArray, PyArray1, PyArrayDescrMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArray, PyUntypedArrayMethods, ToPyArray,
};
use pyo3::{
    exceptions::{PyConnectionError, PyRuntimeError, PyTypeError, PyValueError},
    intern,
    prelude::*,
    types::{PyDict, PyString},
};
use rusty_gym::{
    core::{
        batch::{self, Autoreset, BatchCreateError, BatchError, ConnectionError, RefusalCode},
        layout::Actions,
        spaces::ActionSpace,
    },
    envs::{
        registry,
        setting::{SettingError, Value},
        spec::BatchSpecError,
    },
    open::{self, Location, OpenError, open},
    program,
    remote::client::{self, Tls, TokenError},
};

use arguments::{TlsArg, TokenArg};
use compiled::{CompiledBatch, CompiledEnvironment, CompiledOpenError};
use spaces::Space;

/// Secret login token for a rusty-gym server. Never shown by `repr` or `str`.
///
/// Prefer `Token.from_env` or `Token.from_file` over passing a literal string to `Token(text)`,
/// so the token never appears in source code or tracebacks.
#[pyclass(frozen, module = "rusty_gym")]
pub(crate) struct Token(client::Token);

impl Token {
    pub(crate) fn clone_inner(&self) -> client::Token {
        self.0.clone()
    }
}

#[pymethods]
impl Token {
    #[new]
    fn new(text: &Bound<'_, PyAny>) -> PyResult<Self> {
        let text = text.cast::<PyString>().map_err(|_| {
            PyTypeError::new_err(
                "token text must be a string; create a Token with Token.from_env or Token.from_file",
            )
        })?;
        let text = text
            .to_str()
            .map_err(|_| token_error(TokenError::NotPrintable))?;
        client::Token::new(text).map(Token).map_err(token_error)
    }

    /// Reads a token from the environment variable `name`.
    /// Raises ValueError if the variable is not set or does not hold a valid token.
    #[staticmethod]
    fn from_env(name: &str) -> PyResult<Self> {
        client::Token::from_env(name)
            .map(Token)
            .map_err(token_error)
    }

    /// Reads a token from the file at `path`, trimming surrounding white space.
    /// Raises OSError if the file cannot be read, and ValueError if its contents are not a valid
    /// token.
    #[staticmethod]
    fn from_file(path: &Bound<'_, PyAny>) -> PyResult<Self> {
        let path = arguments::path(path, "path")?;
        client::Token::from_file(&path)
            .map(Token)
            .map_err(token_error)
    }

    fn __repr__(&self) -> &'static str {
        "Token(hidden)"
    }

    fn __str__(&self) -> &'static str {
        "Token(hidden)"
    }
}

fn token_error(err: TokenError) -> PyErr {
    match err {
        TokenError::File { kind, .. } => io::Error::new(kind, err.to_string()).into(),
        _ => PyValueError::new_err(err.to_string()),
    }
}

/// Description of one registered environment, its version, default settings and their descriptions.
#[pyclass(frozen, eq, module = "rusty_gym")]
#[derive(PartialEq)]
struct EnvInfo {
    #[pyo3(get)]
    name: String,
    #[pyo3(get)]
    version: u32,
    settings: Vec<(String, Value)>,
    descriptions: Vec<(String, String)>,
}

impl From<registry::EnvInfo> for EnvInfo {
    fn from(info: registry::EnvInfo) -> Self {
        let mut settings = Vec::with_capacity(info.settings.len());
        let mut descriptions = Vec::with_capacity(info.settings.len());
        for setting in info.settings {
            settings.push((setting.name.clone(), setting.default));
            descriptions.push((setting.name, setting.description));
        }
        EnvInfo {
            name: info.name,
            version: info.version,
            settings,
            descriptions,
        }
    }
}

#[pymethods]
impl EnvInfo {
    /// Default value of each setting, as a new dictionary.
    #[getter]
    fn settings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        arguments::settings_dict(py, &self.settings)
    }

    /// Description of each setting, as a new dictionary.
    #[getter]
    fn descriptions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (name, description) in &self.descriptions {
            dict.set_item(name, description)?;
        }
        Ok(dict)
    }
}

/// Lists the built-in environments, or the environments registered on the server at `address`.
///
/// `timeout` limits the call as a whole, including connecting, encryption and logging in, in
/// seconds. `tls=True` encrypts the connection and trusts the public certificate authorities;
/// passing a path trusts only the PEM certificate in that file. `token` is a `Token` for a server
/// with a list of users; prefer `Token.from_env` over writing a token in a script. `timeout`,
/// `tls` and `token` are ignored without an address, though their types are still checked.
///
/// Returns a dictionary mapping each environment name to its `EnvInfo`.
/// Raises ValueError if `timeout` is out of range or a token would be sent unencrypted to another
/// machine, TypeError if an argument has the wrong type, OSError if a certificate file cannot be
/// read, and ConnectionError if the server cannot be reached or refuses the request.
#[pyfunction]
#[pyo3(signature = (*, address=None, timeout=30.0, tls=TlsArg::Off, token=TokenArg::none()))]
fn environments<'py>(
    py: Python<'py>,
    address: Option<String>,
    timeout: f64,
    tls: TlsArg,
    token: TokenArg,
) -> PyResult<Bound<'py, PyDict>> {
    let location = arguments::location(address, timeout, tls, token)?;
    let tls_off = is_tls_off(&location);
    let infos = py
        .detach(|| open::environments(&location))
        .map_err(|err| connection_error(err, tls_off))?;
    let dict = PyDict::new(py);
    for info in infos {
        let name = info.name.clone();
        dict.set_item(name, Py::new(py, EnvInfo::from(info))?)?;
    }
    Ok(dict)
}

/// Steps many copies of one environment with a single call.
///
/// `env` names an environment, such as "CartPole", "GridWorld" or "Pong", or any environment
/// served at `address`, or is a `rusty_gym.numba.Environment` (which runs in this process only,
/// with `address=None`). Call `environments()` to list the available built-in or served names
/// and settings. Every environment setting is optional and passed by keyword, so
/// `Batch("GridWorld", 64)` is valid. `settings` returns a dictionary of every setting with its
/// value, and `Batch(env, count, **other.settings)` opens a batch like another one.
/// The batch runs in this process, or on the server at `address`, such as "127.0.0.1:7450".
/// `timeout` limits each call to the server as a whole, including connecting, encryption and
/// logging in, in seconds. `tls=True` encrypts the connection and trusts the public certificate
/// authorities; passing a path trusts only the PEM certificate in that file. `token` is a `Token`
/// for a server with a list of users; prefer `Token.from_env` over writing a token in a script.
/// `timeout`, `tls` and `token` are ignored without an address, though their types are still
/// checked.
///
/// `autoreset` chooses when a finished environment restarts. With "same_step", the default,
/// `observations` already holds the start of the next episode, and every row is a real step.
/// With "next_step", the environment restarts on the following step. `step` says which rows to
/// skip then.
///
/// Raises ValueError or TypeError if an argument is wrong, OSError if a certificate file cannot
/// be read, ConnectionError if the server cannot be reached or refuses the batch, and
/// RuntimeError if a Python environment raises an exception while opening. A batch cannot be used
/// by two threads at once.
#[pyclass(frozen, module = "rusty_gym")]
struct Batch {
    state: Mutex<State>,
    #[pyo3(get)]
    env: String,
    #[pyo3(get)]
    env_version: u32,
    #[pyo3(get)]
    env_count: usize,
    observation_parts: Vec<(String, Space)>,
    action_space: ActionSpace,
    action_space_py: Space,
    autoreset: Autoreset,
    settings: Vec<(String, Value)>,
}

struct State {
    // `None` once the batch is closed.
    batch: Option<Box<dyn batch::Batch>>,
    actions: ActionBuffer,
    // Remembered so later calls return the same error with its type, even before checking actions.
    fatal_error: Option<BatchError>,
}

enum ActionBuffer {
    Discrete(Vec<u32>),
    Continuous(Vec<f32>),
}

/// Results from one call to `Batch.step`. Each array is new and belongs to the caller.
///
/// `observations` and `final_observations` hold one array of shape `(n, *shape)` for a single
/// observation part, or a dictionary of such arrays for several parts.
/// `final_indices` names the environments whose episodes ended in this step. `final_observations`,
/// `final_returns` and `final_lengths` describe those finished episodes in the same order. Use
/// `final_observations` to estimate the value of a truncated episode.
#[pyclass(frozen, get_all, module = "rusty_gym")]
struct BatchStep {
    observations: Py<PyAny>,
    rewards: Py<PyArray1<f32>>,
    terminated: Py<PyArray1<bool>>,
    truncated: Py<PyArray1<bool>>,
    final_indices: Py<PyArray1<i64>>,
    final_observations: Py<PyAny>,
    final_returns: Py<PyArray1<f32>>,
    final_lengths: Py<PyArray1<i64>>,
}

#[pymethods]
impl Batch {
    #[new]
    #[pyo3(signature = (env, count, *, address=None, timeout=30.0, tls=TlsArg::Off, token=TokenArg::none(), autoreset="same_step", **settings))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        env: &Bound<'_, PyAny>,
        count: &Bound<'_, PyAny>,
        address: Option<String>,
        timeout: f64,
        tls: TlsArg,
        token: TokenArg,
        autoreset: &str,
        settings: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let (batch, autoreset_mode, fallback_name): (Box<dyn batch::Batch>, Autoreset, String) =
            if env.is_instance_of::<PyString>() {
                let env_name: String = env.extract()?;
                let spec = arguments::batch_spec(&env_name, count, autoreset, settings)?;
                let location = arguments::location(address, timeout, tls, token)?;
                let tls_off = is_tls_off(&location);
                let batch = py
                    .detach(|| open(&spec, &location))
                    .map_err(|err| open_error(err, tls_off))?;
                (batch, spec.autoreset, env_name)
            } else if is_numba_environment(py, env)? {
                let count: usize = arguments::whole_numbers(count, "count")?;
                if count == 0 {
                    return Err(PyValueError::new_err(BatchCreateError::Empty.to_string()));
                }
                if u32::try_from(count).is_err() {
                    return Err(PyValueError::new_err(
                        BatchCreateError::TooManyEnvironments { count }.to_string(),
                    ));
                }
                let autoreset_mode = arguments::autoreset(autoreset)?;
                let _location = arguments::location(None, timeout, tls, token)?;
                if address.is_some() {
                    return Err(PyValueError::new_err(
                        "address is not supported for Python environments; omit address to run in this process",
                    ));
                }
                let given = match settings {
                    Some(dict) => dict.copy()?,
                    None => PyDict::new(py),
                };
                let compiled_obj = env.call_method1(intern!(py, "_compile"), (given,))?;
                let compiled = compiled_obj.cast::<CompiledEnvironment>().map_err(|_| {
                    PyTypeError::new_err("environment._compile must return a CompiledEnvironment")
                })?;
                let shared = compiled.get().shared();
                let batch = py
                    .detach(|| CompiledBatch::new(shared, count, autoreset_mode))
                    .map_err(compiled_open_error)?;
                let fallback_name = batch::Batch::env(&batch)
                    .map(|desc| desc.name.clone())
                    .unwrap_or_default();
                (Box::new(batch), autoreset_mode, fallback_name)
            } else {
                return Err(PyTypeError::new_err(
                    "env has the wrong type; pass an environment name (str) or a rusty_gym.numba.Environment",
                ));
            };

        let (env_name, env_version, settings) = match batch.env() {
            Some(desc) => (desc.name.clone(), desc.version, desc.settings.clone()),
            None => (fallback_name, 0, Vec::new()),
        };
        let observation_parts = spaces::observation_parts(batch.observation_space(), &env_name)?;
        let action_space = batch.action_space().clone();
        let action_space_py = Space::from_action(&action_space, &env_name)?;
        let action_buffer = match &action_space {
            ActionSpace::Discrete(_) => ActionBuffer::Discrete(Vec::new()),
            ActionSpace::Continuous { .. } => ActionBuffer::Continuous(Vec::new()),
            _ => unreachable!("Space::from_action rejected unknown action spaces"),
        };

        Ok(Batch {
            env: env_name,
            env_version,
            env_count: batch.env_count(),
            observation_parts,
            action_space,
            action_space_py,
            autoreset: autoreset_mode,
            settings,
            state: Mutex::new(State {
                batch: Some(batch),
                actions: action_buffer,
                fatal_error: None,
            }),
        })
    }

    /// Space of one environment's observation: a `Space` for one part, or a new `dict[str, Space]`
    /// in order for several parts.
    #[getter]
    fn observation_space<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        spaces::observation_space_to_py(py, &self.observation_parts)
    }

    /// Space of one environment's action.
    #[getter]
    fn action_space(&self) -> Space {
        self.action_space_py.clone()
    }

    /// When a finished environment restarts, as "same_step" or "next_step".
    #[getter]
    fn autoreset(&self) -> &'static str {
        arguments::autoreset_name(self.autoreset)
    }

    /// Every setting of the environment with its value, as a new dictionary.
    #[getter]
    fn settings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        arguments::settings_dict(py, &self.settings)
    }

    /// Starts a new episode in every environment and returns the first observations.
    ///
    /// A seed makes the episodes repeatable. Without one, each environment carries on with its
    /// own random numbers.
    /// Raises ValueError if the seed is negative or needs more than 64 bits, ConnectionError if
    /// the connection fails, and RuntimeError if the batch is closed, in use or its environment
    /// failed.
    #[pyo3(signature = (seed=None))]
    fn reset<'py>(
        &self,
        py: Python<'py>,
        seed: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let seed: Option<u64> = seed
            .map(|seed| arguments::whole_numbers(seed, "seed"))
            .transpose()?;
        let mut state = self.lock()?;
        let State {
            batch, fatal_error, ..
        } = &mut *state;
        let batch = batch.as_deref_mut().ok_or_else(closed)?;
        if let Some(err) = fatal_error.as_ref() {
            return Err(self.batch_error(None, err.clone()));
        }
        let observations = py.detach(|| batch.reset(seed)).map_err(|err| {
            if is_fatal(&err) {
                *fatal_error = Some(err.clone());
            }
            self.batch_error(None, err)
        })?;
        spaces::observations_to_py(py, observations, self.env_count)
    }

    /// Steps every environment with the matching action and returns a BatchStep.
    ///
    /// For a discrete action space, `actions` is a one-dimensional array of whole numbers below
    /// `action_space.n`, with one for each environment. For a continuous action space, `actions`
    /// is a two-dimensional array of shape `(env_count, k)` holding finite floats or whole
    /// numbers. Finite values outside the action bounds are clipped by the batch.
    ///
    /// With autoreset="next_step", skip the rows named by the previous step's `final_indices`
    /// when training. Those environments ignored their action and restarted, so their rows are
    /// not transitions. After a call to `reset` there is nothing to skip.
    ///
    /// Raises TypeError if `actions` has the wrong type, and ValueError if its shape or a value
    /// is wrong. The batch is then unchanged. Raises ConnectionError if the connection fails,
    /// which ends the batch, and RuntimeError if the batch is closed, in use or its environment
    /// failed.
    fn step(&self, py: Python<'_>, actions: &Bound<'_, PyAny>) -> PyResult<BatchStep> {
        let mut state = self.lock()?;
        let State {
            batch,
            actions: buffer,
            fatal_error,
        } = &mut *state;
        let batch = batch.as_deref_mut().ok_or_else(closed)?;
        if let Some(err) = fatal_error.as_ref() {
            return Err(self.batch_error(None, err.clone()));
        }

        match (&self.action_space, &mut *buffer) {
            (ActionSpace::Discrete(_), ActionBuffer::Discrete(values)) => {
                read_discrete_actions(actions, values)?;
            }
            (ActionSpace::Continuous { low, .. }, ActionBuffer::Continuous(values)) => {
                read_continuous_actions(actions, self.env_count, low.len(), values)?;
            }
            _ => unreachable!("action buffer matches action space"),
        }

        let step = py
            .detach(|| {
                let actions = match &*buffer {
                    ActionBuffer::Discrete(values) => Actions::Discrete(values),
                    ActionBuffer::Continuous(values) => Actions::Continuous(values),
                };
                batch.step(actions)
            })
            .map_err(|err| {
                if is_fatal(&err) {
                    *fatal_error = Some(err.clone());
                }
                self.batch_error(Some(actions), err)
            })?;

        let final_indices: Vec<i64> = step.final_indices.iter().map(|&i| i as i64).collect();
        let final_lengths: Vec<i64> = step.final_lengths.iter().map(|&l| i64::from(l)).collect();
        let finished = step.final_indices.len();
        Ok(BatchStep {
            observations: spaces::observations_to_py(py, step.observations, self.env_count)?
                .unbind(),
            rewards: step.rewards.to_pyarray(py).unbind(),
            terminated: step.terminated.to_pyarray(py).unbind(),
            truncated: step.truncated.to_pyarray(py).unbind(),
            final_indices: final_indices.into_pyarray(py).unbind(),
            final_observations: spaces::observations_to_py(py, step.final_observations, finished)?
                .unbind(),
            final_returns: step.final_returns.to_pyarray(py).unbind(),
            final_lengths: final_lengths.into_pyarray(py).unbind(),
        })
    }

    /// Ends the batch and frees its environments or its connection. Closing twice does nothing.
    /// Raises RuntimeError if another thread is using the batch.
    fn close(&self) -> PyResult<()> {
        let mut state = match self.state.try_lock() {
            Ok(state) => state,
            // A `with` block closes the batch after a panic, and must not hide it.
            Err(TryLockError::Poisoned(err)) => err.into_inner(),
            Err(TryLockError::WouldBlock) => return Err(in_use()),
        };
        state.batch = None;
        Ok(())
    }

    fn __enter__(this: Py<Self>) -> Py<Self> {
        this
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, _args: &Bound<'_, PyAny>) -> PyResult<()> {
        self.close()
    }
}

impl Batch {
    // Never waits for the lock. The thread that holds it also needs the interpreter to finish, and
    // the caller of this function has that, so waiting would stop both for good.
    fn lock(&self) -> PyResult<MutexGuard<'_, State>> {
        self.state.try_lock().map_err(|err| match err {
            TryLockError::WouldBlock => in_use(),
            TryLockError::Poisoned(_) => {
                PyRuntimeError::new_err("batch failed in an earlier call; open a new batch")
            }
        })
    }

    // Reports the action as the caller gave it, because `read_discrete_actions` may have replaced
    // values that did not fit in `u32`.
    fn batch_error(&self, actions: Option<&Bound<'_, PyAny>>, err: BatchError) -> PyErr {
        match err {
            BatchError::InvalidAction { index, .. } => {
                let limit = match self.action_space {
                    ActionSpace::Discrete(limit) => limit,
                    _ => unreachable!("InvalidAction is only returned for discrete spaces"),
                };
                if let Some(actions) = actions {
                    match actions.get_item(index) {
                        Ok(action) => PyValueError::new_err(format!(
                            "invalid action {action} for environment at index {index}; use whole numbers from 0 to {}",
                            limit - 1
                        )),
                        Err(err) => err,
                    }
                } else {
                    PyValueError::new_err(err.to_string())
                }
            }
            BatchError::WrongActionCount { .. }
            | BatchError::WrongActionKind
            | BatchError::NonFiniteAction { .. } => PyValueError::new_err(err.to_string()),
            BatchError::Connection(_) => PyConnectionError::new_err(err.to_string()),
            BatchError::EnvironmentFailed { message } => PyRuntimeError::new_err(message),
            err => PyRuntimeError::new_err(err.to_string()),
        }
    }
}

fn is_fatal(err: &BatchError) -> bool {
    matches!(
        err,
        BatchError::Connection(_) | BatchError::EnvironmentFailed { .. }
    )
}

// Checks whether `env` is a `rusty_gym.numba.Environment` without importing `numba`.
fn is_numba_environment(py: Python<'_>, env: &Bound<'_, PyAny>) -> PyResult<bool> {
    let modules = py
        .import(intern!(py, "sys"))?
        .getattr(intern!(py, "modules"))?;
    let Some(numba_mod) = modules
        .call_method1(intern!(py, "get"), (intern!(py, "rusty_gym.numba"),))
        .ok()
        .filter(|obj| !obj.is_none())
    else {
        return Ok(false);
    };
    let Ok(env_cls) = numba_mod.getattr(intern!(py, "Environment")) else {
        return Ok(false);
    };
    env.is_instance(&env_cls)
}

fn compiled_open_error(err: CompiledOpenError) -> PyErr {
    match err {
        CompiledOpenError::Create(err) => PyValueError::new_err(err.to_string()),
        CompiledOpenError::Failed(message) => PyRuntimeError::new_err(message),
    }
}

fn is_tls_off(location: &Location) -> bool {
    matches!(location, Location::Remote(config) if config.tls == Tls::Off)
}

fn connection_error(err: ConnectionError, tls_off: bool) -> PyErr {
    match err {
        ConnectionError::Insecure { message } if tls_off => PyValueError::new_err(message),
        err => PyConnectionError::new_err(err.to_string()),
    }
}

fn open_error(err: OpenError, tls_off: bool) -> PyErr {
    match err {
        OpenError::Spec(BatchSpecError::Environment(
            err @ (SettingError::Unknown { .. } | SettingError::WrongType { .. }),
        )) => PyTypeError::new_err(err.to_string()),
        OpenError::Spec(err) => PyValueError::new_err(err.to_string()),
        OpenError::Connection(
            ref inner @ ConnectionError::Refused {
                code: RefusalCode::UnknownSetting | RefusalCode::WrongSettingType,
                ref message,
            },
        ) => PyTypeError::new_err(if message.is_empty() {
            inner.to_string()
        } else {
            message.clone()
        }),
        OpenError::Connection(
            ref inner @ ConnectionError::Refused {
                code: RefusalCode::UnknownEnvironment | RefusalCode::InvalidSettings,
                ref message,
            },
        ) => PyValueError::new_err(if message.is_empty() {
            inner.to_string()
        } else {
            message.clone()
        }),
        OpenError::Connection(err) => connection_error(err, tls_off),
        err => PyRuntimeError::new_err(err.to_string()),
    }
}

fn in_use() -> PyErr {
    PyRuntimeError::new_err("batch is in use by another thread; open one batch for each thread")
}

fn closed() -> PyErr {
    PyRuntimeError::new_err("batch is closed; open a new batch")
}

// Fills `buffer` with discrete `actions`. A number that does not fit becomes one that no
// environment allows, so that the batch itself decides which error comes first.
fn read_discrete_actions(actions: &Bound<'_, PyAny>, buffer: &mut Vec<u32>) -> PyResult<()> {
    let py = actions.py();
    let array = actions
        .cast::<PyUntypedArray>()
        .map_err(|_| wrong_discrete_actions_type())?;
    let kind = array.dtype().kind();
    if kind != b'i' && kind != b'u' {
        return Err(wrong_discrete_actions_type());
    }
    if array.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "actions have {} dimensions; pass a one-dimensional array",
            array.ndim()
        )));
    }

    buffer.clear();
    if let Ok(array) = actions.extract::<PyReadonlyArray1<'_, i64>>()
        && let Ok(slice) = array.as_slice()
    {
        fill_discrete(buffer, slice);
        return Ok(());
    }

    let require = py
        .import(intern!(py, "numpy"))?
        .getattr(intern!(py, "require"))?;
    if kind == b'u' {
        let array = require.call1((actions, u64::get_dtype(py), ["C", "A"]))?;
        fill_discrete(
            buffer,
            array.extract::<PyReadonlyArray1<'_, u64>>()?.as_slice()?,
        );
    } else {
        let array = require.call1((actions, i64::get_dtype(py), ["C", "A"]))?;
        fill_discrete(
            buffer,
            array.extract::<PyReadonlyArray1<'_, i64>>()?.as_slice()?,
        );
    }
    Ok(())
}

// Fills `buffer` with continuous `actions` of shape `(rows, cols)`.
// Values that overflow `f32` become non-finite without triggering NumPy overflow warnings, so the
// batch reports them as `ValueError`.
fn read_continuous_actions(
    actions: &Bound<'_, PyAny>,
    rows: usize,
    cols: usize,
    buffer: &mut Vec<f32>,
) -> PyResult<()> {
    let py = actions.py();
    let array = actions
        .cast::<PyUntypedArray>()
        .map_err(|_| wrong_continuous_actions_type())?;
    let dtype = array.dtype();
    let kind = dtype.kind();
    if kind != b'f' && kind != b'i' && kind != b'u' {
        return Err(wrong_continuous_actions_type());
    }
    let shape = array.shape();
    if shape != [rows, cols] {
        return Err(PyValueError::new_err(format!(
            "actions have shape {}; pass a two-dimensional array of shape ({rows}, {cols})",
            spaces::format_shape(shape)
        )));
    }

    buffer.clear();
    // `as_slice` also accepts Fortran-contiguous arrays in column-major order, so require C order.
    if array.is_c_contiguous() {
        if let Ok(array) = actions.extract::<PyReadonlyArray2<'_, f32>>()
            && let Ok(slice) = array.as_slice()
        {
            buffer.extend_from_slice(slice);
            return Ok(());
        }
        if let Ok(array) = actions.extract::<PyReadonlyArray2<'_, f64>>()
            && let Ok(slice) = array.as_slice()
        {
            buffer.extend(slice.iter().map(|&value| value as f32));
            return Ok(());
        }
    }

    let numpy = py.import(intern!(py, "numpy"))?;
    let require = numpy.getattr(intern!(py, "require"))?;
    match kind {
        b'f' if dtype.itemsize() <= 4 => {
            let array = require.call1((actions, f32::get_dtype(py), ["C", "A"]))?;
            buffer.extend_from_slice(array.extract::<PyReadonlyArray2<'_, f32>>()?.as_slice()?);
        }
        b'f' if dtype.itemsize() == 8 => {
            let array = require.call1((actions, f64::get_dtype(py), ["C", "A"]))?;
            let slice = array.extract::<PyReadonlyArray2<'_, f64>>()?;
            buffer.extend(slice.as_slice()?.iter().map(|&value| value as f32));
        }
        b'f' => {
            // `longdouble` can overflow `f32` during NumPy casting; silence the cast warning so
            // the non-finite `f32` reaches validation cleanly.
            let kwargs = PyDict::new(py);
            kwargs.set_item(intern!(py, "over"), intern!(py, "ignore"))?;
            let errstate = numpy.call_method(intern!(py, "errstate"), (), Some(&kwargs))?;
            errstate.call_method0(intern!(py, "__enter__"))?;
            let result: PyResult<()> = (|| {
                let array = require.call1((actions, f32::get_dtype(py), ["C", "A"]))?;
                let slice = array.extract::<PyReadonlyArray2<'_, f32>>()?;
                buffer.extend_from_slice(slice.as_slice()?);
                Ok(())
            })();
            let exit =
                errstate.call_method1(intern!(py, "__exit__"), (py.None(), py.None(), py.None()));
            result?;
            exit?;
        }
        b'u' => {
            let array = require.call1((actions, u64::get_dtype(py), ["C", "A"]))?;
            let slice = array.extract::<PyReadonlyArray2<'_, u64>>()?;
            buffer.extend(slice.as_slice()?.iter().map(|&value| value as f32));
        }
        b'i' => {
            let array = require.call1((actions, i64::get_dtype(py), ["C", "A"]))?;
            let slice = array.extract::<PyReadonlyArray2<'_, i64>>()?;
            buffer.extend(slice.as_slice()?.iter().map(|&value| value as f32));
        }
        _ => unreachable!("checked kind above"),
    }
    Ok(())
}

fn fill_discrete<T: Copy + TryInto<u32>>(buffer: &mut Vec<u32>, actions: &[T]) {
    buffer.extend(
        actions
            .iter()
            .map(|&action| action.try_into().unwrap_or(u32::MAX)),
    );
}

fn wrong_discrete_actions_type() -> PyErr {
    PyTypeError::new_err("actions are not whole numbers; pass a NumPy array of an integer type")
}

fn wrong_continuous_actions_type() -> PyErr {
    PyTypeError::new_err(
        "actions are not real or whole numbers; pass a NumPy array of a floating-point or integer type",
    )
}

/// Runs the server program with `args`, and returns whether it succeeded.
///
/// Serves until the process ends, unless `args` ask for something else. Python handles no signal
/// meanwhile, so the caller must first give Ctrl-C its default meaning.
#[pyfunction]
fn run_program(py: Python<'_>, args: Vec<OsString>) -> bool {
    py.detach(|| program::run(args.into_iter()) == ExitCode::SUCCESS)
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Batch>()?;
    module.add_class::<BatchStep>()?;
    module.add_class::<Space>()?;
    module.add_class::<EnvInfo>()?;
    module.add_class::<Token>()?;
    module.add_class::<CompiledEnvironment>()?;
    module.add("MAX_OBSERVATION_PARTS", compiled::MAX_OBSERVATION_PARTS)?;
    module.add_function(wrap_pyfunction!(run_program, module)?)?;
    module.add_function(wrap_pyfunction!(environments, module)?)
}
