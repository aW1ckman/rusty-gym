//! Turns the arguments of `Batch` into the types that the library opens a batch with.

use std::time::Duration;

use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::{
    exceptions::{PyOverflowError, PyTypeError, PyValueError},
    intern,
    prelude::*,
    types::{
        PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyList, PySequence, PyString, PyTuple,
    },
};
use rusty_gym::{
    core::batch::Autoreset,
    envs::{setting::Value, spec::BatchSpec},
};

// Guards against cyclic Python lists such as `a = []; a.append(a)` without preventing the
// protocol from reporting its own depth limit on valid non-cyclic lists.
const MAX_PYTHON_DEPTH: usize = 16;

/// Reads whole numbers from `value`, which `name` describes in errors.
/// Fails with `ValueError` if a number is negative or too large, and with `TypeError` if `value`
/// is a boolean or has the wrong type.
pub(crate) fn whole_numbers<'py, T>(value: &Bound<'py, PyAny>, name: &str) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py, Error: Into<PyErr>>,
{
    if is_bool(value)? {
        return Err(PyTypeError::new_err(format!(
            "{name} has the wrong type; pass a whole number, not a boolean"
        )));
    }
    extract_whole(value, name)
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

/// Builds a named [`BatchSpec`] from Python arguments without inspecting the environment.
/// Fails with `ValueError` if `count`, `autoreset` or a number is out of range, and with
/// `TypeError` if `count` or a setting has an unsupported Python type.
pub(crate) fn batch_spec(
    env: &str,
    count: &Bound<'_, PyAny>,
    autoreset_mode: &str,
    settings: Option<&Bound<'_, PyDict>>,
) -> PyResult<BatchSpec> {
    let mut spec = BatchSpec::named(env, whole_numbers(count, "count")?);
    spec.autoreset = autoreset(autoreset_mode)?;
    if let Some(dict) = settings {
        for (key, value) in dict.iter() {
            let name: String = key.extract()?;
            let converted = python_to_value(&value, &name, 0)?;
            spec = spec.set(name, converted);
        }
    }
    Ok(spec)
}

/// Converts a Python dictionary of settings into `(name, Value)` pairs in order.
/// Fails with `ValueError` if a number or nesting depth is out of range, and with `TypeError` if
/// a setting has an unsupported Python type.
pub(crate) fn settings_from_dict(dict: &Bound<'_, PyDict>) -> PyResult<Vec<(String, Value)>> {
    let mut result = Vec::with_capacity(dict.len());
    for (key, value) in dict.iter() {
        let name: String = key.extract()?;
        let converted = python_to_value(&value, &name, 0)?;
        result.push((name, converted));
    }
    Ok(result)
}

/// Returns a new Python dictionary holding every setting in `settings` by name.
pub(crate) fn settings_dict<'py>(
    py: Python<'py>,
    settings: &[(String, Value)],
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, value) in settings {
        dict.set_item(name, value_to_python(py, value)?)?;
    }
    Ok(dict)
}

fn python_to_value(value: &Bound<'_, PyAny>, name: &str, depth: usize) -> PyResult<Value> {
    let py = value.py();
    if value.is_none() {
        return Ok(Value::None);
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(Value::Flag(value.extract::<bool>()?));
    }
    if value.is_instance_of::<PyString>() {
        return Ok(Value::Text(value.extract::<String>()?));
    }
    if value.is_instance_of::<PyInt>() {
        return int_to_value(value, name);
    }
    if value.is_instance_of::<PyFloat>() {
        return Ok(Value::Real(value.extract::<f32>()?));
    }
    if value.is_instance_of::<PyTuple>() || value.is_instance_of::<PyList>() {
        return sequence_to_value(value, name, depth);
    }
    if let Ok(array) = value.cast::<PyUntypedArray>() {
        if array.ndim() == 0 {
            // An object array can hold itself.
            check_depth(name, depth)?;
            let scalar = value.call_method0(intern!(py, "item"))?;
            return python_to_value(&scalar, name, depth + 1);
        }
        return sequence_to_value(value, name, depth);
    }
    let numpy_generic = py
        .import(intern!(py, "numpy"))?
        .getattr(intern!(py, "generic"))?;
    if value.is_instance(&numpy_generic)? {
        let scalar = value.call_method0(intern!(py, "item"))?;
        return python_to_value(&scalar, name, depth);
    }
    if !value.is_instance_of::<PyBytes>()
        && !value.is_instance_of::<PyByteArray>()
        && !value.is_instance_of::<PyDict>()
        && value.cast::<PySequence>().is_ok()
    {
        return sequence_to_value(value, name, depth);
    }
    Err(PyTypeError::new_err(format!(
        "{name} has the wrong type; pass a supported setting value"
    )))
}

fn int_to_value(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Value> {
    let py = value.py();
    match value.extract::<i64>() {
        Ok(whole) => Ok(Value::Whole(whole)),
        Err(err) if err.is_instance_of::<PyOverflowError>(py) => {
            value.extract::<f32>().map(Value::Real).map_err(|err| {
                if err.is_instance_of::<PyOverflowError>(py) {
                    PyValueError::new_err(format!(
                        "{name} is {value}, which is out of range; use a smaller number"
                    ))
                } else {
                    err
                }
            })
        }
        Err(err) => Err(err),
    }
}

fn check_depth(name: &str, depth: usize) -> PyResult<()> {
    if depth >= MAX_PYTHON_DEPTH {
        return Err(PyValueError::new_err(format!(
            "{name} is nested too deeply; use shallower sequences"
        )));
    }
    Ok(())
}

fn sequence_to_value(value: &Bound<'_, PyAny>, name: &str, depth: usize) -> PyResult<Value> {
    check_depth(name, depth)?;
    let mut items = Vec::new();
    for item in value.try_iter()? {
        items.push(python_to_value(&item?, name, depth + 1)?);
    }
    Ok(Value::List(items))
}

fn value_to_python<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    match value {
        Value::None => Ok(py.None().into_bound(py)),
        Value::Flag(flag) => Ok(PyBool::new(py, *flag).to_owned().into_any()),
        Value::Whole(whole) => Ok(whole.into_pyobject(py)?.into_any()),
        Value::Real(real) => Ok(f32_for_python(*real).into_pyobject(py)?.into_any()),
        Value::Text(text) => Ok(text.into_pyobject(py)?.into_any()),
        Value::List(items) => {
            let mut converted = Vec::with_capacity(items.len());
            for item in items {
                converted.push(value_to_python(py, item)?);
            }
            Ok(PyTuple::new(py, converted)?.into_any())
        }
        _ => Err(PyTypeError::new_err(
            "unsupported setting value kind; upgrade rusty_gym",
        )),
    }
}

fn is_bool(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_instance_of::<PyBool>() {
        return Ok(true);
    }
    if value.is_exact_instance_of::<PyInt>() || value.is_exact_instance_of::<PyFloat>() {
        return Ok(false);
    }
    if let Ok(array) = value.cast::<PyUntypedArray>() {
        return Ok(array.dtype().kind() == b'b');
    }
    let py = value.py();
    let numpy_bool = py
        .import(intern!(py, "numpy"))?
        .getattr(intern!(py, "bool_"))?;
    value.is_instance(&numpy_bool)
}

fn extract_whole<'py, T>(value: &Bound<'py, PyAny>, name: &str) -> PyResult<T>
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

// Goes through the shortest decimal text so `0.1_f32` becomes Python's `0.1` instead of
// `0.10000000149011612`, while still rounding back to the same `f32`.
fn f32_for_python(value: f32) -> f64 {
    value
        .to_string()
        .parse::<f64>()
        .expect("f32 decimal text parses as f64")
}
