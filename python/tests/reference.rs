//! Prints the results of a fixed run as raw bytes, for the Python tests to compare with theirs.
//! Takes the environment and the restart mode as arguments.

use std::{
    env,
    error::Error,
    io::{self, Write},
};

use rusty_gym::{
    core::{
        batch::{Autoreset, Batch},
        spaces::Space,
    },
    envs::spec::{BatchSpec, EnvSpec},
};

const COUNT: usize = 5;
const SEED: u64 = 42;
const STEPS: usize = 600;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let env = match args[0].as_str() {
        "GridWorld" => EnvSpec::GridWorld {
            grid_size: (4, 5),
            start_pos: (0, 1),
            goal_pos: (3, 4),
            max_steps: 20,
        },
        "CartPole" => EnvSpec::CartPole,
        "Pong" => EnvSpec::Pong,
        other => return Err(format!("unknown environment {other}").into()),
    };
    let autoreset = match args[1].as_str() {
        "same_step" => Autoreset::SameStep,
        "next_step" => Autoreset::NextStep,
        other => return Err(format!("unknown restart mode {other}").into()),
    };
    let mut batch = BatchSpec {
        env,
        count: COUNT,
        autoreset,
    }
    .build()?;
    let Space::Discrete(action_count) = batch.action_space() else {
        return Err("expected a discrete action space".into());
    };

    let mut out = Vec::new();
    write_floats(&mut out, batch.reset(Some(SEED))?);
    for step_idx in 0..STEPS {
        let actions: Vec<usize> = (0..COUNT)
            .map(|env_idx| (step_idx * 2 + step_idx / 7 + env_idx) % action_count)
            .collect();
        let step = batch.step(&actions)?;
        write_floats(&mut out, step.observations);
        write_floats(&mut out, step.rewards);
        out.extend(step.terminated.iter().map(|&flag| u8::from(flag)));
        out.extend(step.truncated.iter().map(|&flag| u8::from(flag)));
        for &index in step.final_indices {
            out.extend_from_slice(&(index as i64).to_le_bytes());
        }
        write_floats(&mut out, step.final_observations);
    }
    write_floats(&mut out, batch.reset(None)?);
    io::stdout().write_all(&out)?;
    Ok(())
}

fn write_floats(out: &mut Vec<u8>, values: &[f32]) {
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
}
