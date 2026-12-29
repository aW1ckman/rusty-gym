//! Read-only Python descriptions of observation and action spaces, and conversions between
//! Rust observations and NumPy arrays.

use numpy::{
    Element, IntoPyArray, PyArray1, PyArrayDescr, PyArrayDyn, ToPyArray,
    ndarray::{ArrayD, ArrayViewD, IxDyn},
};
use pyo3::{
    exceptions::{PyNotImplementedError, PyRuntimeError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use rusty_gym::core::{
    layout::{Observations, PartData},
    spaces::{ActionSpace, ObservationSpace, Space as RustSpace},
};

/// Describes one part of an observation or an action space.
///
/// `kind` is "real", "byte" or "discrete". `shape` is the shape for one environment, and `()` for
/// a discrete space. `dtype` is the NumPy type of its values: float32, uint8 or int64.
/// `n` is the limit for a discrete space and None otherwise. `low` and `high` are new NumPy arrays
/// of `shape` for real and byte spaces, and None for a discrete space. `labels` names each value,
/// or is empty if there are none.
#[pyclass(frozen, eq, module = "rusty_gym")]
#[derive(Clone)]
pub(crate) struct Space {
    data: SpaceData,
}

#[derive(Clone)]
enum SpaceData {
    Real {
        shape: Vec<usize>,
        low: Vec<f32>,
        high: Vec<f32>,
        labels: Vec<String>,
    },
    Byte {
        shape: Vec<usize>,
        low: Vec<u8>,
        high: Vec<u8>,
    },
    Discrete {
        n: u32,
    },
}

impl PartialEq for Space {
    fn eq(&self, other: &Self) -> bool {
        match (&self.data, &other.data) {
            (
                SpaceData::Real {
                    shape: s1,
                    low: l1,
                    high: h1,
                    labels: lab1,
                },
                SpaceData::Real {
                    shape: s2,
                    low: l2,
                    high: h2,
                    labels: lab2,
                },
            ) => {
                let len = s1.iter().copied().product();
                s1 == s2 && lab1 == lab2 && bounds_eq(l1, l2, len) && bounds_eq(h1, h2, len)
            }
            (
                SpaceData::Byte {
                    shape: s1,
                    low: l1,
                    high: h1,
                },
                SpaceData::Byte {
                    shape: s2,
                    low: l2,
                    high: h2,
                },
            ) => {
                let len = s1.iter().copied().product();
                s1 == s2 && bounds_eq(l1, l2, len) && bounds_eq(h1, h2, len)
            }
            (SpaceData::Discrete { n: n1 }, SpaceData::Discrete { n: n2 }) => n1 == n2,
            _ => false,
        }
    }
}

fn bounds_eq<T: PartialEq>(left: &[T], right: &[T], len: usize) -> bool {
    (0..len).all(|i| {
        let a = if left.len() == 1 { &left[0] } else { &left[i] };
        let b = if right.len() == 1 {
            &right[0]
        } else {
            &right[i]
        };
        a == b
    })
}

impl Space {
    /// Builds a Python `Space` from a Rust observation part space.
    /// Fails with `NotImplementedError` if the space kind is unknown to these bindings.
    pub(crate) fn from_observation(space: &RustSpace, env: &str) -> PyResult<Self> {
        let data = match space {
            RustSpace::Real {
                shape,
                low,
                high,
                labels,
            } => SpaceData::Real {
                shape: shape.clone(),
                low: low.clone(),
                high: high.clone(),
                labels: labels.clone(),
            },
            RustSpace::Byte { shape, low, high } => SpaceData::Byte {
                shape: shape.clone(),
                low: low.clone(),
                high: high.clone(),
            },
            RustSpace::Discrete(n) => SpaceData::Discrete { n: *n },
            _ => return Err(unsupported(env)),
        };
        Ok(Space { data })
    }

    /// Builds a Python `Space` from a Rust action space.
    /// Fails with `NotImplementedError` if the action space kind is unknown to these bindings.
    pub(crate) fn from_action(space: &ActionSpace, env: &str) -> PyResult<Self> {
        let data = match space {
            ActionSpace::Discrete(n) => SpaceData::Discrete { n: *n },
            ActionSpace::Continuous { low, high, labels } => SpaceData::Real {
                shape: vec![low.len()],
                low: low.clone(),
                high: high.clone(),
                labels: labels.clone(),
            },
            _ => return Err(unsupported(env)),
        };
        Ok(Space { data })
    }
}

#[pymethods]
impl Space {
    /// "real", "byte" or "discrete".
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.data {
            SpaceData::Real { .. } => "real",
            SpaceData::Byte { .. } => "byte",
            SpaceData::Discrete { .. } => "discrete",
        }
    }

    /// Shape of one environment's part or action, or () for a discrete space.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        match &self.data {
            SpaceData::Real { shape, .. } | SpaceData::Byte { shape, .. } => {
                PyTuple::new(py, shape)
            }
            SpaceData::Discrete { .. } => Ok(PyTuple::empty(py)),
        }
    }

    /// NumPy dtype of values in this space: float32, uint8 or int64.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDescr> {
        match &self.data {
            SpaceData::Real { .. } => f32::get_dtype(py),
            SpaceData::Byte { .. } => u8::get_dtype(py),
            SpaceData::Discrete { .. } => i64::get_dtype(py),
        }
    }

    /// Exclusive upper limit for a discrete space, or None otherwise.
    #[getter]
    fn n(&self) -> Option<u32> {
        match &self.data {
            SpaceData::Discrete { n } => Some(*n),
            SpaceData::Real { .. } | SpaceData::Byte { .. } => None,
        }
    }

    /// Lowest allowed value at each position, as a new array of `shape`, or None for discrete.
    #[getter]
    fn low<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        match &self.data {
            SpaceData::Real { shape, low, .. } => {
                Ok(Some(bounds_array(py, shape, low)?.into_any()))
            }
            SpaceData::Byte { shape, low, .. } => {
                Ok(Some(bounds_array(py, shape, low)?.into_any()))
            }
            SpaceData::Discrete { .. } => Ok(None),
        }
    }

    /// Highest allowed value at each position, as a new array of `shape`, or None for discrete.
    #[getter]
    fn high<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        match &self.data {
            SpaceData::Real { shape, high, .. } => {
                Ok(Some(bounds_array(py, shape, high)?.into_any()))
            }
            SpaceData::Byte { shape, high, .. } => {
                Ok(Some(bounds_array(py, shape, high)?.into_any()))
            }
            SpaceData::Discrete { .. } => Ok(None),
        }
    }

    /// Names for each value, or an empty list if there are none.
    #[getter]
    fn labels(&self) -> Vec<String> {
        match &self.data {
            SpaceData::Real { labels, .. } => labels.clone(),
            SpaceData::Byte { .. } | SpaceData::Discrete { .. } => Vec::new(),
        }
    }
}

/// Converts every part of `observation_space` into `(name, Space)` pairs in order.
/// Fails with `NotImplementedError` if any part uses an unsupported space kind.
pub(crate) fn observation_parts(
    observation_space: &ObservationSpace,
    env: &str,
) -> PyResult<Vec<(String, Space)>> {
    observation_space
        .parts
        .iter()
        .map(|part| {
            Ok((
                part.name.clone(),
                Space::from_observation(&part.space, env)?,
            ))
        })
        .collect()
}

/// Returns a `Space` for a single-part observation space, or a new `dict[str, Space]` in order
/// for several parts.
pub(crate) fn observation_space_to_py<'py>(
    py: Python<'py>,
    parts: &[(String, Space)],
) -> PyResult<Bound<'py, PyAny>> {
    if let [(_, space)] = parts {
        return Ok(Py::new(py, space.clone())?.into_bound(py).into_any());
    }
    let dict = PyDict::new(py);
    for (name, space) in parts {
        dict.set_item(name, Py::new(py, space.clone())?)?;
    }
    Ok(dict.into_any())
}

/// Copies `observations` for `rows` environments into a new NumPy array (for one part) or a new
/// dictionary of NumPy arrays in part order (for several parts).
/// Fails with `RuntimeError` if a part slice does not match its described shape.
pub(crate) fn observations_to_py<'py>(
    py: Python<'py>,
    observations: Observations<'_>,
    rows: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if observations.space().parts.len() == 1 {
        let (part, data) = observations
            .parts()
            .next()
            .expect("validated observation space has at least one part");
        return part_to_py(py, rows, &part.space, data);
    }
    let dict = PyDict::new(py);
    for (part, data) in observations.parts() {
        dict.set_item(&part.name, part_to_py(py, rows, &part.space, data)?)?;
    }
    Ok(dict.into_any())
}

fn part_to_py<'py>(
    py: Python<'py>,
    rows: usize,
    space: &RustSpace,
    data: PartData<'_>,
) -> PyResult<Bound<'py, PyAny>> {
    match (space, data) {
        (RustSpace::Real { shape, .. }, PartData::Real(values)) => {
            Ok(batch_array(py, rows, shape, values)?.into_any())
        }
        (RustSpace::Byte { shape, .. }, PartData::Byte(values)) => {
            Ok(batch_array(py, rows, shape, values)?.into_any())
        }
        (RustSpace::Discrete(_), PartData::Discrete(values)) => {
            let converted: Vec<i64> = values.iter().map(|&value| i64::from(value)).collect();
            let array: Bound<'py, PyArray1<i64>> = converted.into_pyarray(py);
            Ok(array.into_any())
        }
        _ => Err(PyRuntimeError::new_err(
            "observation data does not match its space; upgrade rusty_gym",
        )),
    }
}

fn batch_array<'py, T: Element + Copy>(
    py: Python<'py>,
    rows: usize,
    shape: &[usize],
    values: &[T],
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    let mut full_shape = Vec::with_capacity(shape.len() + 1);
    full_shape.push(rows);
    full_shape.extend_from_slice(shape);
    let view = ArrayViewD::from_shape(IxDyn(&full_shape), values)
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
    Ok(view.to_pyarray(py))
}

fn bounds_array<'py, T: Element + Copy>(
    py: Python<'py>,
    shape: &[usize],
    bounds: &[T],
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    if bounds.len() == 1 {
        Ok(ArrayD::from_elem(IxDyn(shape), bounds[0]).into_pyarray(py))
    } else {
        let view = ArrayViewD::from_shape(IxDyn(shape), bounds)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        Ok(view.to_pyarray(py))
    }
}

fn unsupported(env: &str) -> PyErr {
    PyNotImplementedError::new_err(format!(
        "{env} has spaces that the Python bindings do not support; upgrade rusty_gym or use it from Rust"
    ))
}
