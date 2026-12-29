//! Read-only Python descriptions of observation and action spaces, and conversions between
//! Rust observations and NumPy arrays.

use numpy::{
    Element, IntoPyArray, PyArray1, PyArrayDescr, PyArrayDescrMethods, PyArrayDyn,
    PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods, ToPyArray,
    ndarray::{ArrayD, ArrayViewD, IxDyn},
};
use pyo3::{
    exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError},
    intern,
    prelude::*,
    types::{PyDict, PyTuple},
};
use rusty_gym::core::{
    layout::{Observations, PartData},
    spaces::{ActionSpace, ObservationSpace, Part, Space as RustSpace},
};

use crate::arguments;

/// Describes one part of an observation or an action space.
///
/// `kind` is "real", "byte" or "discrete". `shape` is the shape for one environment, and `()` for
/// a discrete space. `dtype` is the NumPy type of its values: float32, uint8 or int64.
/// `n` is the limit for a discrete space and None otherwise. `low` and `high` are new NumPy arrays
/// of `shape` for real and byte spaces, and None for a discrete space. `labels` names each value,
/// or is empty if there are none.
#[pyclass(frozen, eq, from_py_object, module = "rusty_gym")]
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

    /// Converts this Python `Space` into a Rust observation part space.
    pub(crate) fn to_rust(&self) -> RustSpace {
        match &self.data {
            SpaceData::Real {
                shape,
                low,
                high,
                labels,
            } => RustSpace::Real {
                shape: shape.clone(),
                low: low.clone(),
                high: high.clone(),
                labels: labels.clone(),
            },
            SpaceData::Byte { shape, low, high } => RustSpace::Byte {
                shape: shape.clone(),
                low: low.clone(),
                high: high.clone(),
            },
            SpaceData::Discrete { n } => RustSpace::Discrete(*n),
        }
    }

    /// Converts this Python `Space` into a validated Rust [`ActionSpace`].
    /// Fails with `ValueError` unless this space is discrete, or real with one dimension.
    pub(crate) fn to_action_space(&self) -> PyResult<ActionSpace> {
        let action_space = match &self.data {
            SpaceData::Discrete { n } => ActionSpace::Discrete(*n),
            SpaceData::Real {
                shape,
                low,
                high,
                labels,
            } => {
                let &[dim] = shape.as_slice() else {
                    return Err(PyValueError::new_err(
                        "action space must be discrete or one-dimensional real; pass Space.discrete(...) or Space.real((n,), ...)",
                    ));
                };
                let low = if low.len() == 1 {
                    vec![low[0]; dim]
                } else {
                    low.clone()
                };
                let high = if high.len() == 1 {
                    vec![high[0]; dim]
                } else {
                    high.clone()
                };
                ActionSpace::Continuous {
                    low,
                    high,
                    labels: labels.clone(),
                }
            }
            SpaceData::Byte { .. } => {
                return Err(PyValueError::new_err(
                    "action space must be discrete or one-dimensional real; pass Space.discrete(...) or Space.real((n,), ...)",
                ));
            }
        };
        action_space
            .validate()
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok(action_space)
    }
}

#[pymethods]
impl Space {
    /// Creates a real-valued space of `shape` with float32 bounds `low` and `high`.
    ///
    /// `low` and `high` may each be a single number or an array of `shape`. `labels` may be
    /// empty or hold one name for each value. A one-dimensional real space can also be used for
    /// continuous actions.
    #[staticmethod]
    #[pyo3(signature = (shape, low, high, *, labels=Vec::new()))]
    fn real(
        shape: &Bound<'_, PyAny>,
        low: &Bound<'_, PyAny>,
        high: &Bound<'_, PyAny>,
        labels: Vec<String>,
    ) -> PyResult<Self> {
        let shape = read_shape(shape)?;
        let (low, high) = same_length(
            read_real_bounds(low, &shape, "low")?,
            read_real_bounds(high, &shape, "high")?,
        );
        let space = RustSpace::Real {
            shape,
            low,
            high,
            labels,
        };
        space
            .validate("space")
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Space::from_observation(&space, "space")
    }

    /// Creates a byte space of `shape` with uint8 bounds `low` and `high`, defaulting to 0 and
    /// 255.
    ///
    /// `low` and `high` may each be a whole number from 0 to 255 or an array of `shape`.
    #[staticmethod]
    #[pyo3(signature = (shape, low=None, high=None), text_signature = "(shape, low=0, high=255)")]
    fn byte(
        shape: &Bound<'_, PyAny>,
        low: Option<&Bound<'_, PyAny>>,
        high: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let shape = read_shape(shape)?;
        let bounds = |given: Option<&Bound<'_, PyAny>>, default, name| match given {
            Some(value) => read_byte_bounds(value, &shape, name),
            None => Ok(vec![default]),
        };
        let (low, high) = same_length(bounds(low, 0, "low")?, bounds(high, 255, "high")?);
        let space = RustSpace::Byte { shape, low, high };
        space
            .validate("space")
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Space::from_observation(&space, "space")
    }

    /// Creates a discrete space holding whole numbers from 0 to `n - 1`.
    #[staticmethod]
    fn discrete(n: &Bound<'_, PyAny>) -> PyResult<Self> {
        let limit: u64 = arguments::whole_numbers(n, "n")?;
        let limit = u32::try_from(limit).map_err(|_| {
            PyValueError::new_err(format!(
                "n is {limit}, which is out of range; use at most {}",
                u32::MAX
            ))
        })?;
        let space = RustSpace::Discrete(limit);
        space
            .validate("space")
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Space::from_observation(&space, "space")
    }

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

/// Builds and validates a Rust [`ObservationSpace`] from `(name, Space)` pairs in order.
/// Fails with `ValueError` if any rule of [`ObservationSpace::validate`] is broken.
pub(crate) fn observation_space_from_py(parts: &[(String, Space)]) -> PyResult<ObservationSpace> {
    let space = ObservationSpace {
        parts: parts
            .iter()
            .map(|(name, space)| Part {
                name: name.clone(),
                space: space.to_rust(),
            })
            .collect(),
    };
    space
        .validate()
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(space)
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

/// Gives both bounds one value for each position if either has that, as the Rust spaces expect.
fn same_length<T: Copy>(mut low: Vec<T>, mut high: Vec<T>) -> (Vec<T>, Vec<T>) {
    if low.len() == 1 {
        low = vec![low[0]; high.len()];
    } else if high.len() == 1 {
        high = vec![high[0]; low.len()];
    }
    (low, high)
}

fn read_shape(shape: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let tuple = shape.cast::<PyTuple>().map_err(|_| {
        PyTypeError::new_err("shape has the wrong type; pass a tuple of whole numbers")
    })?;
    tuple
        .iter()
        .map(|size| arguments::whole_numbers(&size, "shape"))
        .collect()
}

/// Reads one bound, or one for each value of `shape`, as an array of `T`.
/// Fails with `TypeError` unless NumPy gives the values one of `kinds`, and with `ValueError` if
/// they have another shape.
fn read_bounds<T: Element + Copy>(
    value: &Bound<'_, PyAny>,
    shape: &[usize],
    name: &str,
    kinds: &[u8],
    expected: &str,
) -> PyResult<Vec<T>> {
    let py = value.py();
    let wrong_shape = || {
        PyValueError::new_err(format!(
            "{name} has the wrong shape; pass one bound or an array of shape {}",
            format_shape(shape)
        ))
    };
    // NumPy refuses nested lists of uneven lengths.
    let array = py
        .import(intern!(py, "numpy"))?
        .call_method1(intern!(py, "asarray"), (value,))
        .map_err(|_| wrong_shape())?;
    let array = array.cast::<PyUntypedArray>()?;
    if !kinds.contains(&array.dtype().kind()) {
        return Err(PyTypeError::new_err(format!(
            "{name} has the wrong type; pass {expected} or an array of them"
        )));
    }
    if array.ndim() != 0 && array.shape() != shape {
        return Err(wrong_shape());
    }
    let array = array.call_method1(intern!(py, "astype"), (T::get_dtype(py),))?;
    let array = array.extract::<PyReadonlyArrayDyn<'_, T>>()?;
    Ok(array.as_array().iter().copied().collect())
}

fn read_real_bounds(value: &Bound<'_, PyAny>, shape: &[usize], name: &str) -> PyResult<Vec<f32>> {
    read_bounds::<f64>(value, shape, name, b"fiu", "a number")?
        .into_iter()
        .map(|wide| {
            let bound = wide as f32;
            if wide.is_finite() && bound.is_infinite() {
                return Err(PyValueError::new_err(format!(
                    "{name} is {wide:e}, which overflows float32; use a smaller number or infinity"
                )));
            }
            Ok(bound)
        })
        .collect()
}

fn read_byte_bounds(value: &Bound<'_, PyAny>, shape: &[usize], name: &str) -> PyResult<Vec<u8>> {
    read_bounds::<i64>(value, shape, name, b"iu", "a whole number from 0 to 255")?
        .into_iter()
        .map(|wide| {
            u8::try_from(wide).map_err(|_| {
                PyValueError::new_err(format!(
                    "{name} is out of range; use whole numbers from 0 to 255"
                ))
            })
        })
        .collect()
}

/// Writes a shape as Python does.
pub(crate) fn format_shape(shape: &[usize]) -> String {
    match shape {
        [] => "()".to_string(),
        [only] => format!("({only},)"),
        dims => {
            let parts: Vec<String> = dims.iter().map(usize::to_string).collect();
            format!("({})", parts.join(", "))
        }
    }
}
