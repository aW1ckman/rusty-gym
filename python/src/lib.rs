//! Python classes over the `rusty_gym` library. `docs/architecture/python.md` holds the design.

mod arguments;

use std::sync::{Mutex, MutexGuard, TryLockError};

use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArrayDescrMethods, PyReadonlyArray1,
    PyUntypedArray, PyUntypedArrayMethods, ToPyArray, ndarray::ArrayView2,
};
use pyo3::{
    exceptions::{
        PyConnectionError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
    },
    intern,
    prelude::*,
    types::PyDict,
};
use rusty_gym::{
    core::{
        batch::{self, Autoreset, BatchError, ConnectionError, RefusalCode},
        layout::Actions,
        spaces::{ActionSpace, Space},
    },
    envs::{
        setting::{SettingError, Value},
        spec::BatchSpecError,
    },
    open::{Location, OpenError, open},
    remote::client::RemoteConfig,
};

/// Steps many copies of one environment with a single call.
///
/// `env` is "CartPole", "GridWorld" or "Pong". Every environment setting is optional and passed
/// by keyword, so `Batch("GridWorld", 64)` is valid. `settings` returns a dictionary of every
/// setting with its value, and `Batch(env, count, **other.settings)` opens a batch like another
/// one.
/// The batch runs in this process, or on the server at `address`, such as "127.0.0.1:7450".
/// `timeout` limits each exchange with the server, in seconds.
///
/// `autoreset` chooses when a finished environment restarts. With "same_step", the default,
/// `observations` already holds the start of the next episode, and every row is a real step.
/// With "next_step", the environment restarts on the following step. `step` says which rows to
/// skip then.
///
/// Raises ValueError or TypeError if an argument is wrong, and ConnectionError if the server
/// cannot be reached or refuses the batch. A batch cannot be used by two threads at once.
#[pyclass(frozen, module = "rusty_gym")]
struct Batch {
    state: Mutex<State>,
    #[pyo3(get)]
    env_count: usize,
    #[pyo3(get)]
    observation_len: usize,
    #[pyo3(get)]
    action_count: usize,
    #[pyo3(get)]
    observation_labels: Vec<String>,
    observation_low: Vec<f32>,
    observation_high: Vec<f32>,
    part_name: String,
    autoreset: Autoreset,
    settings: Vec<(String, Value)>,
}

struct State {
    // `None` once the batch is closed.
    batch: Option<Box<dyn batch::Batch>>,
    actions: Vec<u32>,
}

/// Results from one call to `Batch.step`. Each array is new and belongs to the caller.
///
/// `final_indices` names the environments whose episodes ended in this step, and
/// `final_observations` holds the last observation of each, in the same order. Use those to
/// estimate the value of a truncated episode.
#[pyclass(frozen, get_all, module = "rusty_gym")]
struct BatchStep {
    observations: Py<PyArray2<f32>>,
    rewards: Py<PyArray1<f32>>,
    terminated: Py<PyArray1<bool>>,
    truncated: Py<PyArray1<bool>>,
    final_indices: Py<PyArray1<i64>>,
    final_observations: Py<PyArray2<f32>>,
}

#[pymethods]
impl Batch {
    #[new]
    #[pyo3(signature = (env, count, *, address=None, timeout=30.0, autoreset="same_step", **settings))]
    fn new(
        py: Python<'_>,
        env: &str,
        count: &Bound<'_, PyAny>,
        address: Option<String>,
        timeout: f64,
        autoreset: &str,
        settings: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let spec = arguments::batch_spec(env, count, autoreset, settings)?;
        let timeout = arguments::timeout(timeout)?;
        let location = match address {
            Some(address) => Location::Remote(RemoteConfig { address, timeout }),
            None => Location::InProcess,
        };

        let batch = py.detach(|| open(&spec, &location)).map_err(open_error)?;
        let unsupported = || {
            PyNotImplementedError::new_err(format!(
                "{env} has spaces that the Python bindings do not support; use it from Rust"
            ))
        };
        let (part_name, observation_len, observation_low, observation_high, observation_labels) =
            match batch.observation_space().parts.as_slice() {
                [part] => match &part.space {
                    Space::Real {
                        shape,
                        low,
                        high,
                        labels,
                    } if shape.len() == 1 => {
                        let len = part.space.len();
                        let low = if low.len() == 1 {
                            vec![low[0]; len]
                        } else {
                            low.clone()
                        };
                        let high = if high.len() == 1 {
                            vec![high[0]; len]
                        } else {
                            high.clone()
                        };
                        (part.name.clone(), len, low, high, labels.clone())
                    }
                    _ => return Err(unsupported()),
                },
                _ => return Err(unsupported()),
            };
        let &ActionSpace::Discrete(action_count) = batch.action_space() else {
            return Err(unsupported());
        };

        let settings = batch
            .env()
            .map(|desc| desc.settings.clone())
            .unwrap_or_default();

        Ok(Batch {
            env_count: batch.env_count(),
            observation_len,
            action_count: action_count as usize,
            observation_labels,
            observation_low,
            observation_high,
            part_name,
            autoreset: spec.autoreset,
            settings,
            state: Mutex::new(State {
                batch: Some(batch),
                actions: Vec::new(),
            }),
        })
    }

    /// The lowest value of each part of an observation.
    #[getter]
    fn observation_low<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice(py, &self.observation_low)
    }

    /// The highest value of each part of an observation.
    #[getter]
    fn observation_high<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice(py, &self.observation_high)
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
    /// the connection fails, and RuntimeError if the batch is closed or in use.
    #[pyo3(signature = (seed=None))]
    fn reset<'py>(
        &self,
        py: Python<'py>,
        seed: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let seed: Option<u64> = seed
            .map(|seed| arguments::whole_numbers(seed, "seed"))
            .transpose()?;
        let mut state = self.lock()?;
        let batch = state.batch.as_deref_mut().ok_or_else(closed)?;
        let observations = py
            .detach(|| batch.reset(seed))
            .map_err(|err| PyConnectionError::new_err(err.to_string()))?;
        self.rows(py, observations.f32(&self.part_name))
    }

    /// Steps every environment with the matching action and returns a BatchStep.
    ///
    /// `actions` is a one-dimensional array of whole numbers below `action_count`, with one for
    /// each environment.
    ///
    /// With autoreset="next_step", skip the rows named by the previous step's `final_indices`
    /// when training. Those environments ignored their action and restarted, so their rows are
    /// not transitions. After a call to `reset` there is nothing to skip.
    ///
    /// Raises TypeError if `actions` does not hold whole numbers, and ValueError if its shape or
    /// a value is wrong. The batch is then unchanged. Raises ConnectionError if the connection
    /// fails, which ends the batch, and RuntimeError if the batch is closed or in use.
    fn step(&self, py: Python<'_>, actions: &Bound<'_, PyAny>) -> PyResult<BatchStep> {
        let mut state = self.lock()?;
        let State {
            batch,
            actions: buffer,
        } = &mut *state;
        let batch = batch.as_deref_mut().ok_or_else(closed)?;
        read_actions(actions, buffer)?;

        let step = py
            .detach(|| batch.step(Actions::Discrete(buffer)))
            .map_err(|err| self.step_error(actions, err))?;

        let final_indices: Vec<i64> = step.final_indices.iter().map(|&i| i as i64).collect();
        Ok(BatchStep {
            observations: self
                .rows(py, step.observations.f32(&self.part_name))?
                .unbind(),
            rewards: step.rewards.to_pyarray(py).unbind(),
            terminated: step.terminated.to_pyarray(py).unbind(),
            truncated: step.truncated.to_pyarray(py).unbind(),
            final_indices: final_indices.into_pyarray(py).unbind(),
            final_observations: self
                .rows(py, step.final_observations.f32(&self.part_name))?
                .unbind(),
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

    fn rows<'py>(&self, py: Python<'py>, values: &[f32]) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let shape = (values.len() / self.observation_len, self.observation_len);
        let rows = ArrayView2::from_shape(shape, values)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        Ok(rows.to_pyarray(py))
    }

    // Reports the action as the caller gave it, because `read_actions` may have replaced it.
    fn step_error(&self, actions: &Bound<'_, PyAny>, err: BatchError) -> PyErr {
        match err {
            BatchError::InvalidAction { index, .. } => match actions.get_item(index) {
                Ok(action) => PyValueError::new_err(format!(
                    "invalid action {action} for environment at index {index}; use whole numbers from 0 to {}",
                    self.action_count - 1
                )),
                Err(err) => err,
            },
            BatchError::WrongActionCount { .. }
            | BatchError::WrongActionKind
            | BatchError::NonFiniteAction { .. } => PyValueError::new_err(err.to_string()),
            BatchError::Connection(_) => PyConnectionError::new_err(err.to_string()),
        }
    }
}

fn open_error(err: OpenError) -> PyErr {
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
        OpenError::Connection(err) => PyConnectionError::new_err(err.to_string()),
    }
}

fn in_use() -> PyErr {
    PyRuntimeError::new_err("batch is in use by another thread; open one batch for each thread")
}

fn closed() -> PyErr {
    PyRuntimeError::new_err("batch is closed; open a new batch")
}

// Fills `buffer` with `actions`. A number that does not fit becomes one that no environment allows,
// so that the batch itself decides which error comes first.
fn read_actions(actions: &Bound<'_, PyAny>, buffer: &mut Vec<u32>) -> PyResult<()> {
    let py = actions.py();
    let array = actions
        .cast::<PyUntypedArray>()
        .map_err(|_| wrong_actions_type())?;
    let kind = array.dtype().kind();
    if kind != b'i' && kind != b'u' {
        return Err(wrong_actions_type());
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
        fill(buffer, slice);
        return Ok(());
    }

    let require = py
        .import(intern!(py, "numpy"))?
        .getattr(intern!(py, "require"))?;
    if kind == b'u' {
        let array = require.call1((actions, u64::get_dtype(py), ["C", "A"]))?;
        fill(
            buffer,
            array.extract::<PyReadonlyArray1<'_, u64>>()?.as_slice()?,
        );
    } else {
        let array = require.call1((actions, i64::get_dtype(py), ["C", "A"]))?;
        fill(
            buffer,
            array.extract::<PyReadonlyArray1<'_, i64>>()?.as_slice()?,
        );
    }
    Ok(())
}

fn fill<T: Copy + TryInto<u32>>(buffer: &mut Vec<u32>, actions: &[T]) {
    buffer.extend(
        actions
            .iter()
            .map(|&action| action.try_into().unwrap_or(u32::MAX)),
    );
}

fn wrong_actions_type() -> PyErr {
    PyTypeError::new_err("actions are not whole numbers; pass a NumPy array of an integer type")
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Batch>()?;
    module.add_class::<BatchStep>()
}
