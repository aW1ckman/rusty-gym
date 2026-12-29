//! Prints the results of a fixed run as raw bytes, for the Python tests to compare with theirs.
//! Takes the environment, the restart mode and an optional "changed" flag as arguments.

use std::{
    env,
    error::Error,
    io::{self, Write},
};

use rusty_gym::{
    core::{
        batch::Autoreset,
        layout::{Actions, Observations, PartData},
        spaces::ActionSpace,
    },
    envs::{
        cartpole::CartPoleConfig,
        gridworld::GridWorldConfig,
        minigrid::{door_key::MiniGridDoorKeyConfig, empty::MiniGridEmptyConfig},
        pendulum::PendulumConfig,
        pong::PongConfig,
        spec::BatchSpec,
    },
};

const COUNT: usize = 5;
const SEED: u64 = 42;
const STEPS: usize = 600;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let changed = match args.get(2).map(String::as_str) {
        None | Some("default") => false,
        Some("changed") => true,
        Some(other) => return Err(format!("unknown variant {other}").into()),
    };
    let mut spec = match (args[0].as_str(), changed) {
        ("GridWorld", false) => BatchSpec::new(
            GridWorldConfig {
                grid_size: (4, 5),
                start_pos: (0, 1),
                goal_pos: Some((3, 4)),
                max_steps: 20,
                ..Default::default()
            },
            COUNT,
        ),
        ("GridWorld", true) => BatchSpec::new(
            GridWorldConfig {
                grid_size: (4, 6),
                ..Default::default()
            },
            COUNT,
        ),
        ("CartPole", false) => BatchSpec::new(CartPoleConfig::default(), COUNT),
        ("CartPole", true) => BatchSpec::new(
            CartPoleConfig {
                gravity: 12.0,
                ..Default::default()
            },
            COUNT,
        ),
        ("Pong", false) => BatchSpec::new(PongConfig::default(), COUNT),
        ("Pong", true) => BatchSpec::new(
            PongConfig {
                ball_speed: 0.04,
                ..Default::default()
            },
            COUNT,
        ),
        ("Pendulum", false) => BatchSpec::new(
            PendulumConfig {
                max_steps: 50,
                ..Default::default()
            },
            COUNT,
        ),
        ("Pendulum", true) => BatchSpec::new(
            PendulumConfig {
                gravity: 12.0,
                ..Default::default()
            },
            COUNT,
        ),
        ("MiniGridEmpty", false) => BatchSpec::new(
            MiniGridEmptyConfig {
                size: 5,
                max_steps: Some(30),
                ..Default::default()
            },
            COUNT,
        ),
        ("MiniGridEmpty", true) => BatchSpec::new(
            MiniGridEmptyConfig {
                max_steps: Some(25),
                ..Default::default()
            },
            COUNT,
        ),
        ("MiniGridDoorKey", false) => BatchSpec::new(
            MiniGridDoorKeyConfig {
                size: 5,
                max_steps: Some(40),
                ..Default::default()
            },
            COUNT,
        ),
        ("MiniGridDoorKey", true) => BatchSpec::new(
            MiniGridDoorKeyConfig {
                max_steps: Some(35),
                ..Default::default()
            },
            COUNT,
        ),
        (other, _) => return Err(format!("unknown environment {other}").into()),
    };
    spec.autoreset = match args[1].as_str() {
        "same_step" => Autoreset::SameStep,
        "next_step" => Autoreset::NextStep,
        other => return Err(format!("unknown restart mode {other}").into()),
    };
    let mut batch = spec.build()?;
    let action_space = batch.action_space().clone();

    let mut out = Vec::new();
    write_observations(&mut out, batch.reset(Some(SEED))?);
    for step_idx in 0..STEPS {
        let numbers = (0..COUNT).map(|env_idx| step_idx * 2 + step_idx / 7 + env_idx);
        let (mut discrete, mut continuous) = (Vec::new(), Vec::new());
        let actions = match &action_space {
            &ActionSpace::Discrete(limit) => {
                discrete.extend(numbers.map(|number| number as u32 % limit));
                Actions::Discrete(&discrete)
            }
            ActionSpace::Continuous { low, .. } => {
                // The same halves as `fixed_actions` in conftest.py.
                for number in numbers {
                    continuous.extend(
                        (0..low.len()).map(|value| (((number + value) % 9) as f32 - 4.0) * 0.5),
                    );
                }
                Actions::Continuous(&continuous)
            }
            _ => return Err("unknown kind of action space".into()),
        };
        let step = batch.step(actions)?;
        write_observations(&mut out, step.observations);
        write_floats(&mut out, step.rewards);
        out.extend(step.terminated.iter().map(|&flag| u8::from(flag)));
        out.extend(step.truncated.iter().map(|&flag| u8::from(flag)));
        for &index in step.final_indices {
            out.extend_from_slice(&(index as i64).to_ne_bytes());
        }
        write_observations(&mut out, step.final_observations);
        write_floats(&mut out, step.final_returns);
        for &length in step.final_lengths {
            out.extend_from_slice(&i64::from(length).to_ne_bytes());
        }
    }
    write_observations(&mut out, batch.reset(None)?);
    io::stdout().write_all(&out)?;
    Ok(())
}

/// Writes every part in order, in the bytes of the NumPy type that Python gives it.
fn write_observations(out: &mut Vec<u8>, observations: Observations<'_>) {
    for (part, data) in observations.parts() {
        match data {
            PartData::Real(values) => write_floats(out, values),
            PartData::Byte(values) => out.extend_from_slice(values),
            // NumPy holds discrete values as int64.
            PartData::Discrete(values) => {
                for &value in values {
                    out.extend_from_slice(&i64::from(value).to_ne_bytes());
                }
            }
            _ => panic!(
                "part {:?} has a type that this program cannot write",
                part.name
            ),
        }
    }
}

fn write_floats(out: &mut Vec<u8>, values: &[f32]) {
    for value in values {
        out.extend_from_slice(&value.to_ne_bytes());
    }
}
