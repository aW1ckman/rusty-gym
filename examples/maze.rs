//! A custom environment from start to finish: a square maze with a few random walls.
//!
//! `cargo run --example maze` plays it with random actions in this process.
//! `cargo run --example maze -- serve 127.0.0.1:7450` serves it with the built-in environments.
//! `cargo test --example maze` tests it.

use std::{env, error::Error};

use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus};
use rusty_gym::{
    core::{
        environment::{Environment, StepError, StepOutcome},
        layout::{Actions, Array, Discrete},
        spaces::{ActionSpace, ObservationSpace, Space},
    },
    envs::{
        registry::Registry,
        setting::{SettingError, check},
        spec::{BatchSpec, EnvConfig},
    },
    open::{Location, open},
    remote::server::{Server, ServerConfig},
    settings,
};

// Every number that shapes the environment is a setting. The doc comments are what clients see
// when they list it.
settings! {
    /// Settings for a [`Maze`].
    pub struct MazeConfig {
        /// Cells on each side. Must be between 3 and 32.
        pub size: usize = 8,
        /// Share of the inner cells that are walls, from 0 to 1.
        pub wall_share: f32 = 0.2,
        /// Steps before an episode is cut short. Must be at least 1.
        pub max_steps: u32 = 100,
        /// Reward on each step that does not reach the goal. Must be finite.
        pub step_reward: f32 = -0.01,
    }
}

impl EnvConfig for MazeConfig {
    // Clients open the environment by this name.
    const NAME: &'static str = "Maze";
    // Raise this when the defaults, the spaces or the rules change.
    const VERSION: u32 = 1;
    type Env = Maze;

    fn build(&self) -> Result<Maze, SettingError> {
        // A server's clients choose the settings, so limit whatever decides how much memory or
        // time one environment takes.
        check((3..=32).contains(&self.size), "size", "between 3 and 32")?;
        check(
            (0.0..=1.0).contains(&self.wall_share),
            "wall_share",
            "between 0 and 1",
        )?;
        check(self.max_steps >= 1, "max_steps", "at least 1")?;
        check(self.step_reward.is_finite(), "step_reward", "finite")?;

        let mut maze = Maze {
            config: self.clone(),
            walls: vec![false; self.size * self.size],
            agent: (0, 0),
            heading: 0,
            steps: 0,
            done: false,
            rng: rand::make_rng(),
        };
        // A new environment must be ready to step.
        maze.start();
        Ok(maze)
    }
}

const FREE: u8 = 0;
const WALL: u8 = 1;
const GOAL: u8 = 2;
const AGENT: u8 = 3;

/// Walk from the top-left corner to the bottom-right one.
pub struct Maze {
    config: MazeConfig,
    walls: Vec<bool>,
    /// Column and row, with row 0 at the top.
    agent: (usize, usize),
    heading: u32,
    steps: u32,
    done: bool,
    // Each environment draws from its own generator, so that a seed repeats its episodes.
    rng: Xoshiro256PlusPlus,
}

impl Maze {
    // Restores everything that a step can change, except the generator.
    fn start(&mut self) {
        let size = self.config.size;
        self.agent = (0, 0);
        self.heading = 1;
        self.steps = 0;
        self.done = false;

        // The top row and the right column stay free, so the goal can always be reached.
        let inner = (size - 1) * (size - 1);
        let count = (self.config.wall_share * inner as f32) as usize;
        self.walls.fill(false);
        let mut placed = 0;
        while placed < count {
            let cell = self.rng.random_range(1..size) * size + self.rng.random_range(0..size - 1);
            if !self.walls[cell] {
                self.walls[cell] = true;
                placed += 1;
            }
        }
    }

    // Writes every value, because the buffer may still hold an older observation.
    fn write(&self, (cells, heading): (&mut [u8], &mut u32)) {
        let size = self.config.size;
        assert_eq!(cells.len(), size * size, "cells has the wrong length");
        for (cell, &wall) in cells.iter_mut().zip(&self.walls) {
            *cell = if wall { WALL } else { FREE };
        }
        cells[size * size - 1] = GOAL;
        cells[self.agent.1 * size + self.agent.0] = AGENT;
        *heading = self.heading;
    }
}

impl Environment for Maze {
    // The kinds of action and observation. Their shapes and bounds are in the spaces below.
    type Action = Discrete;
    type Observation = (Array<u8>, Discrete);

    /// Up, right, down and left.
    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(4)
    }

    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::new([
            (
                "cells",
                Space::Byte {
                    shape: vec![self.config.size, self.config.size],
                    low: vec![FREE],
                    high: vec![AGENT],
                },
            ),
            // The direction of the last move, whether or not a wall stopped it.
            ("heading", Space::Discrete(4)),
        ])
    }

    // Everything that a maze keeps on the heap. A server counts it towards its memory limit.
    fn heap_size(&self) -> usize {
        self.walls.capacity() * size_of::<bool>()
    }

    fn reset_into(&mut self, seed: Option<u64>, observation: (&mut [u8], &mut u32)) {
        // Without a seed, the generator carries on, so the next maze differs.
        if let Some(seed) = seed {
            self.rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        }
        self.start();
        self.write(observation);
    }

    fn step_into(
        &mut self,
        action: u32,
        observation: (&mut [u8], &mut u32),
    ) -> Result<StepOutcome, StepError> {
        // Refuse before changing anything, so that a failed step has no effect.
        if self.done {
            return Err(StepError::EpisodeEnded);
        }
        let size = self.config.size;
        let (x, y) = self.agent;
        let target = match action {
            0 => y.checked_sub(1).map(|y| (x, y)),
            1 => (x + 1 < size).then_some((x + 1, y)),
            2 => (y + 1 < size).then_some((x, y + 1)),
            3 => x.checked_sub(1).map(|x| (x, y)),
            _ => return Err(StepError::InvalidAction),
        };
        if let Some((x, y)) = target
            && !self.walls[y * size + x]
        {
            self.agent = (x, y);
        }
        self.heading = action;
        self.steps += 1;

        // `terminated` is an end by the rules, and `truncated` one by the step limit.
        let terminated = self.agent == (size - 1, size - 1);
        let truncated = !terminated && self.steps >= self.config.max_steps;
        self.done = terminated || truncated;
        self.write(observation);
        Ok(StepOutcome {
            reward: if terminated {
                1.0
            } else {
                self.config.step_reward
            },
            terminated,
            truncated,
        })
    }
}

/// Prints the mean return and length of the episodes that random actions finish.
fn play() -> Result<(), Box<dyn Error>> {
    const COUNT: usize = 64;
    let spec = BatchSpec::new(MazeConfig::default(), COUNT);
    let mut batch = open(&spec, &Location::InProcess)?;
    batch.reset(Some(1))?;

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2);
    let mut actions = [0u32; COUNT];
    let (mut episodes, mut total_return, mut total_length) = (0u32, 0.0f64, 0u64);
    for _ in 0..1000 {
        actions.fill_with(|| rng.random_range(0..4));
        let step = batch.step(Actions::Discrete(&actions))?;
        episodes += step.final_returns.len() as u32;
        total_return += step
            .final_returns
            .iter()
            .map(|&r| f64::from(r))
            .sum::<f64>();
        total_length += step
            .final_lengths
            .iter()
            .map(|&l| u64::from(l))
            .sum::<u64>();
    }

    println!(
        "{episodes} episodes, mean return {:.3}, mean length {:.1}",
        total_return / f64::from(episodes),
        total_length as f64 / f64::from(episodes),
    );
    Ok(())
}

/// Serves the built-in environments and this one until the program is stopped.
fn serve(address: &str) -> Result<(), Box<dyn Error>> {
    let mut registry = Registry::with_builtins();
    registry.add::<MazeConfig>()?;
    let config = ServerConfig {
        address: address.to_string(),
        ..ServerConfig::default()
    };
    let server = Server::bind(config, registry)?;
    println!("maze server listening on {}", server.local_addr()?);
    server.run()
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        [] => play(),
        ["serve", address] => serve(address),
        _ => Err("unknown arguments; pass none, or serve and an address".into()),
    }
}

#[cfg(test)]
mod tests {
    use rusty_gym::envs::check::check_environment;

    use super::*;

    #[test]
    fn test_maze_keeps_the_shared_rules() {
        assert_eq!(check_environment(&MazeConfig::default()), Ok(()));
        let crowded = MazeConfig {
            size: 3,
            wall_share: 1.0,
            ..MazeConfig::default()
        };
        assert_eq!(check_environment(&crowded), Ok(()));
    }

    #[test]
    fn test_heap_size_covers_the_walls() {
        let config = MazeConfig {
            size: 12,
            ..MazeConfig::default()
        };
        let maze = config.build().unwrap();
        assert!(maze.heap_size() >= size_of_val(maze.walls.as_slice()));
    }
}
