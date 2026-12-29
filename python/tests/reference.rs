//! Prints the results of a fixed run as raw bytes, for the Python tests to compare with theirs.
//! Takes the environment, the restart mode and an optional "changed" flag as arguments.

use std::{
    env,
    error::Error,
    io::{self, Write},
};

use rusty_gym::{
    core::{batch::Autoreset, layout::Actions, spaces::ActionSpace},
    envs::{
        cartpole::CartPoleConfig, gridworld::GridWorldConfig, pong::PongConfig, spec::BatchSpec,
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
        (other, _) => return Err(format!("unknown environment {other}").into()),
    };
    spec.autoreset = match args[1].as_str() {
        "same_step" => Autoreset::SameStep,
        "next_step" => Autoreset::NextStep,
        other => return Err(format!("unknown restart mode {other}").into()),
    };
    let mut batch = spec.build()?;
    let &ActionSpace::Discrete(action_count) = batch.action_space() else {
        return Err("expected a discrete action space".into());
    };

    let mut out = Vec::new();
    write_floats(&mut out, batch.reset(Some(SEED))?.f32("state"));
    for step_idx in 0..STEPS {
        let actions: Vec<u32> = (0..COUNT)
            .map(|env_idx| ((step_idx * 2 + step_idx / 7 + env_idx) as u32) % action_count)
            .collect();
        let step = batch.step(Actions::Discrete(&actions))?;
        write_floats(&mut out, step.observations.f32("state"));
        write_floats(&mut out, step.rewards);
        out.extend(step.terminated.iter().map(|&flag| u8::from(flag)));
        out.extend(step.truncated.iter().map(|&flag| u8::from(flag)));
        for &index in step.final_indices {
            out.extend_from_slice(&(index as i64).to_ne_bytes());
        }
        write_floats(&mut out, step.final_observations.f32("state"));
        write_floats(&mut out, step.final_returns);
        for &length in step.final_lengths {
            out.extend_from_slice(&i64::from(length).to_ne_bytes());
        }
    }
    write_floats(&mut out, batch.reset(None)?.f32("state"));
    io::stdout().write_all(&out)?;
    Ok(())
}

fn write_floats(out: &mut Vec<u8>, values: &[f32]) {
    for value in values {
        out.extend_from_slice(&value.to_ne_bytes());
    }
}
