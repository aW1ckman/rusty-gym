//! Turns the arguments of `Batch` into the types that the library opens a batch with.

use std::time::Duration;

use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::{
    exceptions::{PyOverflowError, PyTypeError, PyValueError},
    intern,
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyInt},
};
use rusty_gym::{
    core::batch::Autoreset,
    envs::{cartpole::CartPoleConfig, gridworld::GridWorldConfig, pong::PongConfig, spec::EnvSpec},
};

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

/// Reads an environment from its name and optional keyword settings, without changing `settings`.
/// Fails with `ValueError` if the name is unknown or a number is out of range, and with
/// `TypeError` if a setting is unknown or of the wrong type.
pub(crate) fn env_spec(name: &str, settings: Option<&Bound<'_, PyDict>>) -> PyResult<EnvSpec> {
    match name {
        "GridWorld" => {
            let defaults = GridWorldConfig::default();
            let mut reader = Settings::new("GridWorld", settings)?;
            let config = GridWorldConfig {
                grid_size: reader.pair("grid_size", defaults.grid_size)?,
                start_pos: reader.pair("start_pos", defaults.start_pos)?,
                goal_pos: reader.optional_pair("goal_pos", defaults.goal_pos)?,
                max_steps: reader.whole("max_steps", defaults.max_steps)?,
                goal_reward: reader.real("goal_reward", defaults.goal_reward)?,
                timeout_reward: reader.real("timeout_reward", defaults.timeout_reward)?,
                step_reward: reader.real("step_reward", defaults.step_reward)?,
            };
            reader.finish()?;
            Ok(EnvSpec::GridWorld(config))
        }
        "CartPole" => {
            let defaults = CartPoleConfig::default();
            let mut reader = Settings::new("CartPole", settings)?;
            let config = CartPoleConfig {
                max_steps: reader.whole("max_steps", defaults.max_steps)?,
                gravity: reader.real("gravity", defaults.gravity)?,
                cart_mass: reader.real("cart_mass", defaults.cart_mass)?,
                pole_mass: reader.real("pole_mass", defaults.pole_mass)?,
                pole_half_length: reader.real("pole_half_length", defaults.pole_half_length)?,
                force_magnitude: reader.real("force_magnitude", defaults.force_magnitude)?,
                timestep: reader.real("timestep", defaults.timestep)?,
                position_limit: reader.real("position_limit", defaults.position_limit)?,
                angle_limit_degrees: reader
                    .real("angle_limit_degrees", defaults.angle_limit_degrees)?,
                start_range: reader.real("start_range", defaults.start_range)?,
                step_reward: reader.real("step_reward", defaults.step_reward)?,
                fall_reward: reader.real("fall_reward", defaults.fall_reward)?,
            };
            reader.finish()?;
            Ok(EnvSpec::CartPole(config))
        }
        "Pong" => {
            let defaults = PongConfig::default();
            let mut reader = Settings::new("Pong", settings)?;
            let config = PongConfig {
                max_steps: reader.whole("max_steps", defaults.max_steps)?,
                hit_reward: reader.real("hit_reward", defaults.hit_reward)?,
                score_reward: reader.real("score_reward", defaults.score_reward)?,
                concede_reward: reader.real("concede_reward", defaults.concede_reward)?,
                ball_speed: reader.real("ball_speed", defaults.ball_speed)?,
                max_vertical_ratio: reader
                    .real("max_vertical_ratio", defaults.max_vertical_ratio)?,
                serve_vertical_ratio: reader
                    .real("serve_vertical_ratio", defaults.serve_vertical_ratio)?,
                hit_angle_factor: reader.real("hit_angle_factor", defaults.hit_angle_factor)?,
                ball_size: reader.real("ball_size", defaults.ball_size)?,
                paddle_height: reader.real("paddle_height", defaults.paddle_height)?,
                paddle_width: reader.real("paddle_width", defaults.paddle_width)?,
                paddle_margin: reader.real("paddle_margin", defaults.paddle_margin)?,
                agent_paddle_speed: reader
                    .real("agent_paddle_speed", defaults.agent_paddle_speed)?,
                opponent_paddle_speed: reader
                    .real("opponent_paddle_speed", defaults.opponent_paddle_speed)?,
                opponent_reaction: reader.real("opponent_reaction", defaults.opponent_reaction)?,
                opponent_error: reader.real("opponent_error", defaults.opponent_error)?,
            };
            reader.finish()?;
            Ok(EnvSpec::Pong(config))
        }
        _ => Err(PyValueError::new_err(format!(
            "unknown environment {name:?}; use \"CartPole\", \"GridWorld\" or \"Pong\""
        ))),
    }
}

/// Returns a new Python dictionary holding every setting of `spec` by name.
pub(crate) fn settings_dict<'py>(py: Python<'py>, spec: &EnvSpec) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    match *spec {
        EnvSpec::GridWorld(config) => {
            let GridWorldConfig {
                grid_size,
                start_pos,
                goal_pos: _,
                max_steps,
                goal_reward,
                timeout_reward,
                step_reward,
            } = config;
            dict.set_item("grid_size", grid_size)?;
            dict.set_item("start_pos", start_pos)?;
            dict.set_item("goal_pos", config.goal())?;
            dict.set_item("max_steps", max_steps)?;
            dict.set_item("goal_reward", f32_for_python(goal_reward))?;
            dict.set_item("timeout_reward", f32_for_python(timeout_reward))?;
            dict.set_item("step_reward", f32_for_python(step_reward))?;
        }
        EnvSpec::CartPole(config) => {
            let CartPoleConfig {
                max_steps,
                gravity,
                cart_mass,
                pole_mass,
                pole_half_length,
                force_magnitude,
                timestep,
                position_limit,
                angle_limit_degrees,
                start_range,
                step_reward,
                fall_reward,
            } = config;
            dict.set_item("max_steps", max_steps)?;
            dict.set_item("gravity", f32_for_python(gravity))?;
            dict.set_item("cart_mass", f32_for_python(cart_mass))?;
            dict.set_item("pole_mass", f32_for_python(pole_mass))?;
            dict.set_item("pole_half_length", f32_for_python(pole_half_length))?;
            dict.set_item("force_magnitude", f32_for_python(force_magnitude))?;
            dict.set_item("timestep", f32_for_python(timestep))?;
            dict.set_item("position_limit", f32_for_python(position_limit))?;
            dict.set_item("angle_limit_degrees", f32_for_python(angle_limit_degrees))?;
            dict.set_item("start_range", f32_for_python(start_range))?;
            dict.set_item("step_reward", f32_for_python(step_reward))?;
            dict.set_item("fall_reward", f32_for_python(fall_reward))?;
        }
        EnvSpec::Pong(config) => {
            let PongConfig {
                max_steps,
                hit_reward,
                score_reward,
                concede_reward,
                ball_speed,
                max_vertical_ratio,
                serve_vertical_ratio,
                hit_angle_factor,
                ball_size,
                paddle_height,
                paddle_width,
                paddle_margin,
                agent_paddle_speed,
                opponent_paddle_speed,
                opponent_reaction,
                opponent_error,
            } = config;
            dict.set_item("max_steps", max_steps)?;
            dict.set_item("hit_reward", f32_for_python(hit_reward))?;
            dict.set_item("score_reward", f32_for_python(score_reward))?;
            dict.set_item("concede_reward", f32_for_python(concede_reward))?;
            dict.set_item("ball_speed", f32_for_python(ball_speed))?;
            dict.set_item("max_vertical_ratio", f32_for_python(max_vertical_ratio))?;
            dict.set_item("serve_vertical_ratio", f32_for_python(serve_vertical_ratio))?;
            dict.set_item("hit_angle_factor", f32_for_python(hit_angle_factor))?;
            dict.set_item("ball_size", f32_for_python(ball_size))?;
            dict.set_item("paddle_height", f32_for_python(paddle_height))?;
            dict.set_item("paddle_width", f32_for_python(paddle_width))?;
            dict.set_item("paddle_margin", f32_for_python(paddle_margin))?;
            dict.set_item("agent_paddle_speed", f32_for_python(agent_paddle_speed))?;
            dict.set_item(
                "opponent_paddle_speed",
                f32_for_python(opponent_paddle_speed),
            )?;
            dict.set_item("opponent_reaction", f32_for_python(opponent_reaction))?;
            dict.set_item("opponent_error", f32_for_python(opponent_error))?;
        }
    }
    Ok(dict)
}

struct Settings<'py> {
    env: &'static str,
    remaining: Option<Bound<'py, PyDict>>,
    known: Vec<&'static str>,
}

impl<'py> Settings<'py> {
    fn new(env: &'static str, settings: Option<&Bound<'py, PyDict>>) -> PyResult<Self> {
        Ok(Settings {
            env,
            remaining: settings.map(|dict| dict.copy()).transpose()?,
            known: Vec::new(),
        })
    }

    fn take(&mut self, name: &'static str) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.known.push(name);
        let Some(remaining) = &self.remaining else {
            return Ok(None);
        };
        let value = remaining.get_item(name)?;
        if value.is_some() {
            remaining.del_item(name)?;
        }
        Ok(value)
    }

    fn whole(&mut self, name: &'static str, default: usize) -> PyResult<usize> {
        match self.take(name)? {
            Some(value) => whole_numbers(&value, name),
            None => Ok(default),
        }
    }

    fn pair(&mut self, name: &'static str, default: (usize, usize)) -> PyResult<(usize, usize)> {
        match self.take(name)? {
            Some(value) => whole_pair(&value, name),
            None => Ok(default),
        }
    }

    fn optional_pair(
        &mut self,
        name: &'static str,
        default: Option<(usize, usize)>,
    ) -> PyResult<Option<(usize, usize)>> {
        match self.take(name)? {
            Some(value) if value.is_none() => Ok(default),
            Some(value) => Ok(Some(whole_pair(&value, name)?)),
            None => Ok(default),
        }
    }

    fn real(&mut self, name: &'static str, default: f32) -> PyResult<f32> {
        match self.take(name)? {
            Some(value) => real_number(&value, name),
            None => Ok(default),
        }
    }

    fn finish(self) -> PyResult<()> {
        let Some(remaining) = self.remaining else {
            return Ok(());
        };
        if let Some(key) = remaining.keys().iter().next() {
            let key: String = key.extract()?;
            return Err(PyTypeError::new_err(format!(
                "{} has no setting {key:?}; use {}",
                self.env,
                self.known.join(", ")
            )));
        }
        Ok(())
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

fn whole_pair(value: &Bound<'_, PyAny>, name: &str) -> PyResult<(usize, usize)> {
    let (first, second): (Bound<'_, PyAny>, Bound<'_, PyAny>) = extract_whole(value, name)?;
    Ok((whole_numbers(&first, name)?, whole_numbers(&second, name)?))
}

fn real_number(value: &Bound<'_, PyAny>, name: &str) -> PyResult<f32> {
    if is_bool(value)? {
        return Err(PyTypeError::new_err(format!(
            "{name} has the wrong type; pass a real number, not a boolean"
        )));
    }
    // Values above f32::MAX become infinity here and are rejected by the library's own checks.
    value.extract::<f32>().map_err(|err| {
        let py = value.py();
        if err.is_instance_of::<PyOverflowError>(py) {
            PyValueError::new_err(format!(
                "{name} is {value}, which is out of range; use a finite real number"
            ))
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
