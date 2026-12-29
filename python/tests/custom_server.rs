//! Small server with two custom environments for the Python tests.
//!
//! `Mixed` has a three-dimensional `Byte` part, a `Discrete` part and a `Real` part.
//! `Continuous` has two continuous actions with different bounds.

use std::{env, error::Error};

use rusty_gym::{
    core::{
        environment::{Environment, StepError, StepOutcome},
        layout::{Array, Continuous, Discrete},
        spaces::{ActionSpace, ObservationSpace, Space},
    },
    envs::{
        registry::Registry,
        setting::{SettingError, check},
        spec::EnvConfig,
    },
    remote::server::{Server, ServerConfig},
    settings,
};

settings! {
    /// Settings for the mixed-observation test environment.
    #[derive(Copy)]
    struct MixedConfig {
        /// Steps before an episode ends.
        pub max_steps: u32 = 4,
        /// Reward added on every step.
        pub base_reward: f32 = 0.5,
    }
}

struct MixedEnv {
    config: MixedConfig,
    step: u32,
    total: u32,
    direction: u32,
    done: bool,
}

impl MixedEnv {
    fn new(config: MixedConfig) -> Self {
        MixedEnv {
            config,
            step: 0,
            total: 0,
            direction: 0,
            done: false,
        }
    }

    fn write(&self, (image, direction, state): (&mut [u8], &mut u32, &mut [f32])) {
        let base = (self.step as u8)
            .wrapping_mul(16)
            .wrapping_add(self.total as u8);
        for (index, pixel) in image.iter_mut().enumerate() {
            *pixel = base.wrapping_add(index as u8);
        }
        *direction = self.direction;
        state[0] = (self.step as f32).min(100.0);
        state[1] = (self.total as f32).min(200.0);
    }
}

impl EnvConfig for MixedConfig {
    const NAME: &'static str = "Mixed";
    const VERSION: u32 = 2;
    type Env = MixedEnv;

    fn build(&self) -> Result<Self::Env, SettingError> {
        check(self.max_steps >= 1, "max_steps", "at least 1")?;
        check(
            self.base_reward.is_finite(),
            "base_reward",
            "a finite number",
        )?;
        Ok(MixedEnv::new(*self))
    }
}

impl Environment for MixedEnv {
    type Action = Discrete;
    type Observation = (Array<u8>, Discrete, Array<f32>);

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(3)
    }

    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::new([
            (
                "image",
                Space::Byte {
                    shape: vec![2, 3, 2],
                    low: vec![0],
                    high: vec![255],
                },
            ),
            ("direction", Space::Discrete(4)),
            (
                "state",
                Space::Real {
                    shape: vec![2],
                    low: vec![-10.0, -5.0],
                    high: vec![100.0, 200.0],
                    labels: vec!["step".to_string(), "total".to_string()],
                },
            ),
        ])
    }

    fn reset_into(&mut self, _seed: Option<u64>, obs: (&mut [u8], &mut u32, &mut [f32])) {
        self.step = 0;
        self.total = 0;
        self.direction = 0;
        self.done = false;
        self.write(obs);
    }

    fn step_into(
        &mut self,
        action: u32,
        obs: (&mut [u8], &mut u32, &mut [f32]),
    ) -> Result<StepOutcome, StepError> {
        if self.done {
            return Err(StepError::EpisodeEnded);
        }
        if action >= 3 {
            return Err(StepError::InvalidAction);
        }
        self.step += 1;
        self.total += action;
        self.direction = (self.direction + action + 1) % 4;
        let terminated = self.total >= 5;
        let truncated = self.step >= self.config.max_steps;
        self.done = terminated || truncated;
        self.write(obs);
        Ok(StepOutcome {
            reward: self.config.base_reward + action as f32,
            terminated,
            truncated,
        })
    }
}

settings! {
    /// Settings for the continuous-action test environment.
    #[derive(Copy)]
    struct ContinuousConfig {
        /// Steps before an episode ends.
        pub max_steps: u32 = 3,
        /// Multiplier applied to each step's reward.
        pub reward_scale: f32 = 1.0,
    }
}

struct ContinuousEnv {
    config: ContinuousConfig,
    pos: [f32; 2],
    step: u32,
    done: bool,
}

impl ContinuousEnv {
    fn new(config: ContinuousConfig) -> Self {
        ContinuousEnv {
            config,
            pos: [0.0, 0.0],
            step: 0,
            done: false,
        }
    }
}

impl EnvConfig for ContinuousConfig {
    const NAME: &'static str = "Continuous";
    const VERSION: u32 = 3;
    type Env = ContinuousEnv;

    fn build(&self) -> Result<Self::Env, SettingError> {
        check(self.max_steps >= 1, "max_steps", "at least 1")?;
        check(
            self.reward_scale.is_finite(),
            "reward_scale",
            "a finite number",
        )?;
        Ok(ContinuousEnv::new(*self))
    }
}

impl Environment for ContinuousEnv {
    type Action = Continuous;
    type Observation = Array<f32>;

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Continuous {
            low: vec![-1.0, -2.0],
            high: vec![2.0, 3.0],
            labels: vec!["x".to_string(), "y".to_string()],
        }
    }

    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::single(
            "state",
            Space::Real {
                shape: vec![2],
                low: vec![-100.0],
                high: vec![100.0],
                labels: vec![],
            },
        )
    }

    fn reset_into(&mut self, _seed: Option<u64>, obs: &mut [f32]) {
        self.pos = [0.0, 0.0];
        self.step = 0;
        self.done = false;
        obs.copy_from_slice(&self.pos);
    }

    fn step_into(&mut self, action: &[f32], obs: &mut [f32]) -> Result<StepOutcome, StepError> {
        if self.done {
            return Err(StepError::EpisodeEnded);
        }
        if action.len() != 2 || action.iter().any(|value| !value.is_finite()) {
            return Err(StepError::InvalidAction);
        }
        self.step += 1;
        self.pos[0] = (self.pos[0] + action[0]).clamp(-100.0, 100.0);
        self.pos[1] = (self.pos[1] + action[1]).clamp(-100.0, 100.0);
        let terminated = self.pos[0] >= 3.0;
        let truncated = self.step >= self.config.max_steps;
        self.done = terminated || truncated;
        obs.copy_from_slice(&self.pos);
        Ok(StepOutcome {
            reward: (action[0] + 2.0 * action[1]) * self.config.reward_scale,
            terminated,
            truncated,
        })
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut config = ServerConfig {
        address: env::args()
            .nth(1)
            .unwrap_or_else(|| "127.0.0.1:0".to_string()),
        ..ServerConfig::default()
    };
    if config.address.is_empty() {
        config.address = "127.0.0.1:0".to_string();
    }

    let mut registry = Registry::new();
    registry.add::<MixedConfig>()?;
    registry.add::<ContinuousConfig>()?;

    let server = Server::bind(config, registry)?;
    let address = server.local_addr()?;
    println!("rusty-gym server listening on {address}");
    server.run()
}
