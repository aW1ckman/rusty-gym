//! Turns the arguments of `Batch` into the types that the library opens a batch with.

use std::time::Duration;

use pyo3::{
    exceptions::{PyOverflowError, PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use rusty_gym::{core::batch::Autoreset, envs::spec::EnvSpec};

/// Reads whole numbers from `value`, which `name` describes in errors.
/// Fails with `ValueError` if a number is negative or too large or a pair has the wrong length, and with `TypeError` if `value`
/// has the wrong type.
pub(crate) fn whole_numbers<'py, T>(value: &Bound<'py, PyAny>, name: &str) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py, Error: Into<PyErr>>,
{
    value.extract::<T>().map_err(|err| {
        let err: PyErr = err.into();
        let py = value.py();
        if err.is_instance_of::<PyOverflowError>(py) {
            PyValueError::new_err(format!(
                "{name} is {value}, which is out of range; use whole numbers that are not negative and fit in 64 bits"
            ))
        } else if err.is_instance_of::<PyValueError>(py) {
            PyValueError::new_err(format!("{name} is {value}; {}", err.value(py)))
        } else if err.is_instance_of::<PyTypeError>(py) {
            PyTypeError::new_err(format!("{name} has the wrong type; {}", err.value(py)))
        } else {
            err
        }
    })
}

/// Reads the restart mode from its Python name.
/// Fails with `ValueError` if the name is unknown.
pub(crate) fn autoreset(name: &str) -> PyResult<Autoreset> {
    match name {
        "same_step" => Ok(Autoreset::SameStep),
        "next_step" => Ok(Autoreset::NextStep),
        _ => Err(PyValueError::new_err(format!(
            "unknown autoreset mode {name:?}; use \"same_step\" or \"next_step\""
        ))),
    }
}

/// Returns the Python name of a restart mode, which [`autoreset`] reads back.
pub(crate) fn autoreset_name(autoreset: Autoreset) -> &'static str {
    match autoreset {
        Autoreset::SameStep => "same_step",
        Autoreset::NextStep => "next_step",
    }
}

/// Reads a time limit in seconds.
/// Fails with `ValueError` if it is negative, not finite or too large.
pub(crate) fn timeout(seconds: f64) -> PyResult<Duration> {
    Duration::try_from_secs_f64(seconds).map_err(|_| {
        PyValueError::new_err(format!(
            "timeout is {seconds}, which is out of range; use a number of seconds from 0 to {}",
            u64::MAX
        ))
    })
}

/// Reads an environment from its name and keyword settings.
/// Fails with `ValueError` if the name is unknown or a number is out of range, and with
/// `TypeError` if a setting is unknown, missing or of the wrong type.
pub(crate) fn env_spec(name: &str, settings: Option<&Bound<'_, PyDict>>) -> PyResult<EnvSpec> {
    match name {
        "CartPole" => {
            check_names(name, settings, &[])?;
            Ok(EnvSpec::CartPole)
        }
        "Pong" => {
            check_names(name, settings, &[])?;
            Ok(EnvSpec::Pong)
        }
        "GridWorld" => {
            check_names(
                name,
                settings,
                &["grid_size", "start_pos", "goal_pos", "max_steps"],
            )?;
            Ok(EnvSpec::GridWorld {
                grid_size: setting(name, settings, "grid_size")?,
                start_pos: setting(name, settings, "start_pos")?,
                goal_pos: setting(name, settings, "goal_pos")?,
                max_steps: setting(name, settings, "max_steps")?,
            })
        }
        _ => Err(PyValueError::new_err(format!(
            "unknown environment {name:?}; use \"CartPole\", \"GridWorld\" or \"Pong\""
        ))),
    }
}

fn check_names(env: &str, settings: Option<&Bound<'_, PyDict>>, known: &[&str]) -> PyResult<()> {
    let Some(settings) = settings else {
        return Ok(());
    };
    for key in settings.keys() {
        let key: String = key.extract()?;
        if !known.contains(&key.as_str()) {
            let hint = if known.is_empty() {
                "it takes none".to_string()
            } else {
                format!("use {}", known.join(", "))
            };
            return Err(PyTypeError::new_err(format!(
                "{env} has no setting {key:?}; {hint}"
            )));
        }
    }
    Ok(())
}

fn setting<'py, T>(env: &str, settings: Option<&Bound<'py, PyDict>>, name: &str) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py, Error: Into<PyErr>>,
{
    let value = match settings {
        Some(settings) => settings.get_item(name)?,
        None => None,
    };
    let value = value.ok_or_else(|| {
        PyTypeError::new_err(format!(
            "{env} is missing the setting {name:?}; pass it as a keyword"
        ))
    })?;
    whole_numbers(&value, name)
}
