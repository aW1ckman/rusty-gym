// SPDX-License-Identifier: Apache-2.0
//
// Adapted from MiniGrid, and changed by rewriting it in Rust for rusty-gym.
// https://github.com/Farama-Foundation/Minigrid
// Copyright 2019 Maxime Chevalier-Boisvert and the MiniGrid contributors.
//
// Unlike the rest of rusty-gym, this file is only under the Apache License 2.0. See LICENSE-APACHE.

use rand::{SeedableRng, rngs::Xoshiro256PlusPlus};

use crate::core::{
    environment::{Environment, StepError, StepOutcome},
    layout::{Array, Discrete},
    spaces::{ActionSpace, ObservationSpace},
};
use crate::envs::minigrid::grid::{Cell, GridWorldState, validate_common};
use crate::envs::setting::SettingError;
use crate::envs::spec::EnvConfig;
use crate::settings;

const MIN_SIZE: usize = 4;

settings! {
    /// Settings for a [`MiniGridEmpty`] environment.
    #[derive(Copy)]
    pub struct MiniGridEmptyConfig {
        /// Width and height of the square grid in cells, including walls. Must be between 4 and 32.
        pub size: usize = 8,
        /// Maximum steps per episode before truncation, or `None` for `4 * size * size`.
        /// Must be between 1 and 4294967295 when given.
        pub max_steps: Option<usize> = None,
        /// Side length of the agent's square view in cells. Must be an odd number between 3 and 15.
        pub view_size: usize = 7,
        /// Whether the agent starts at a random empty cell and direction instead of `(1, 1)` facing right.
        pub random_start: bool = false,
        /// Base reward for reaching the goal. Must be finite.
        pub goal_reward: f32 = 1.0,
        /// Share of the step fraction subtracted from `goal_reward` at the goal.
        /// Must be finite and at least 0.
        pub step_penalty: f32 = 0.9,
    }
}

impl MiniGridEmptyConfig {
    /// Returns the step limit, resolving `None` to `4 * size * size`.
    pub fn resolved_max_steps(&self) -> usize {
        self.max_steps
            .unwrap_or_else(|| 4usize.saturating_mul(self.size).saturating_mul(self.size))
    }

    /// Checks that every setting is within its allowed range.
    /// Fails with a [`SettingError`] naming the first invalid setting.
    pub fn validate(&self) -> Result<(), SettingError> {
        validate_common(
            self.size,
            MIN_SIZE,
            "between 4 and 32",
            self.max_steps,
            self.view_size,
            self.goal_reward,
            self.step_penalty,
        )
    }
}

impl EnvConfig for MiniGridEmptyConfig {
    const NAME: &'static str = "MiniGridEmpty";
    const VERSION: u32 = 1;
    type Env = MiniGridEmpty;

    fn build(&self) -> Result<Self::Env, SettingError> {
        MiniGridEmpty::new(*self)
    }

    fn resolved(&self) -> Self {
        MiniGridEmptyConfig {
            max_steps: Some(self.resolved_max_steps()),
            ..*self
        }
    }
}

/// Empty square room with a goal in the bottom-right corner, following MiniGrid's `EmptyEnv`.
pub struct MiniGridEmpty {
    config: MiniGridEmptyConfig,
    world: GridWorldState,
    rng: Xoshiro256PlusPlus,
}

impl MiniGridEmpty {
    /// Creates a new `MiniGridEmpty` from `config`, already reset and ready to step.
    /// Fails with a [`SettingError`] if `config` is invalid.
    pub fn new(config: MiniGridEmptyConfig) -> Result<Self, SettingError> {
        config.validate()?;
        let world = GridWorldState::new(
            config.size,
            config.view_size,
            true,
            config.resolved_max_steps(),
            config.goal_reward,
            config.step_penalty,
        );
        let mut env = MiniGridEmpty {
            config,
            world,
            rng: rand::make_rng(),
        };
        env.reset(None);
        Ok(env)
    }

    fn generate_layout(&mut self) {
        let size = self.config.size;
        self.world.reset_with_walls();
        self.world.set(size - 2, size - 2, Cell::Goal);
        if self.config.random_start {
            self.world.place_agent((0, 0), (size, size), &mut self.rng);
        } else {
            self.world.set_agent((1, 1), 0);
        }
    }
}

impl Default for MiniGridEmpty {
    fn default() -> Self {
        Self::new(MiniGridEmptyConfig::default()).expect("default MiniGridEmptyConfig is valid")
    }
}

impl Environment for MiniGridEmpty {
    type Action = Discrete;
    type Observation = (Array<u8>, Discrete);

    fn action_space(&self) -> ActionSpace {
        GridWorldState::action_space()
    }

    fn observation_space(&self) -> ObservationSpace {
        self.world.observation_space()
    }

    fn heap_size(&self) -> usize {
        self.world.heap_size()
    }

    fn reset_into(&mut self, seed: Option<u64>, observation: (&mut [u8], &mut u32)) {
        self.world.assert_obs_len(observation.0);
        if let Some(seed) = seed {
            self.rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        }
        self.generate_layout();
        self.world.write_observation(observation);
    }

    fn step_into(
        &mut self,
        action: u32,
        observation: (&mut [u8], &mut u32),
    ) -> Result<StepOutcome, StepError> {
        self.world.step_into(action, observation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envs::minigrid::grid::{MiniGridAction, test_support::replay_recorded_file};
    use crate::envs::setting::MAX_STEPS_RULE;

    #[test]
    fn test_recorded_episodes_match_minigrid() {
        replay_recorded_file(
            "minigrid_empty.txt",
            |size, max_steps| {
                MiniGridEmpty::new(MiniGridEmptyConfig {
                    size,
                    max_steps: Some(max_steps),
                    ..Default::default()
                })
                .unwrap()
            },
            |env, cells, pos, dir| env.world.load_recorded(cells, pos, dir),
            |env| {
                let mut image = vec![0u8; env.config.view_size * env.config.view_size * 3];
                let mut dir = 0u32;
                env.world.write_observation((&mut image, &mut dir));
                (image, dir)
            },
        );
    }

    #[test]
    fn test_goal_on_last_step_sets_both_flags() {
        // In a 4x4 grid the agent starts at (1, 1) facing right, and the goal is at (2, 2).
        // Shortest path: Forward (2, 1), Right (dir 1), Forward (2, 2) -> 3 steps.
        let mut env = MiniGridEmpty::new(MiniGridEmptyConfig {
            size: 4,
            max_steps: Some(3),
            ..Default::default()
        })
        .unwrap();
        env.reset(Some(0));
        let s1 = env.step(MiniGridAction::Forward as u32).unwrap();
        assert!(!s1.terminated && !s1.truncated);
        assert_eq!(s1.reward, 0.0);
        let s2 = env.step(MiniGridAction::Right as u32).unwrap();
        assert!(!s2.terminated && !s2.truncated);
        assert_eq!(s2.reward, 0.0);
        let s3 = env.step(MiniGridAction::Forward as u32).unwrap();
        assert!(s3.terminated);
        assert!(s3.truncated);
        assert!((s3.reward - 0.1).abs() < 1e-6);
        assert_eq!(env.step(0), Err(StepError::EpisodeEnded));
    }

    #[test]
    fn test_random_start_covers_interior_and_avoids_goal_and_walls() {
        let size = 4;
        let mut env = MiniGridEmpty::new(MiniGridEmptyConfig {
            size,
            random_start: true,
            ..Default::default()
        })
        .unwrap();
        let mut positions = std::collections::HashSet::new();
        let mut dirs = std::collections::HashSet::new();
        for seed in 0..200 {
            env.reset(Some(seed));
            let pos = env.world.agent_pos();
            assert!(pos.0 >= 1 && pos.0 <= size - 2);
            assert!(pos.1 >= 1 && pos.1 <= size - 2);
            assert_ne!(pos, (size - 2, size - 2));
            positions.insert(pos);
            dirs.insert(env.world.agent_dir());
        }
        assert_eq!(positions.len(), 3);
        assert_eq!(dirs.len(), 4);
    }

    #[test]
    fn test_new_environments_vary() {
        let env_a = MiniGridEmpty::new(MiniGridEmptyConfig {
            random_start: true,
            ..Default::default()
        })
        .unwrap();
        let env_b = MiniGridEmpty::new(MiniGridEmptyConfig {
            random_start: true,
            ..Default::default()
        })
        .unwrap();
        assert_ne!(env_a.rng, env_b.rng);
    }

    #[test]
    fn test_bad_settings_are_rejected() {
        let assert_bad = |config: MiniGridEmptyConfig, setting: &str, rule: &str| {
            let expected = SettingError::Invalid {
                setting: setting.to_string(),
                rule: rule.to_string(),
            };
            assert_eq!(config.validate(), Err(expected.clone()), "{config:?}");
            assert_eq!(
                MiniGridEmpty::new(config).err(),
                Some(expected),
                "{config:?}"
            );
        };

        for bad_size in [0, 1, 2, 3, 33] {
            assert_bad(
                MiniGridEmptyConfig {
                    size: bad_size,
                    ..Default::default()
                },
                "size",
                "between 4 and 32",
            );
        }
        assert_bad(
            MiniGridEmptyConfig {
                max_steps: Some(0),
                ..Default::default()
            },
            "max_steps",
            MAX_STEPS_RULE,
        );
        for bad_view in [0, 1, 2, 4, 6, 14, 16, 17] {
            assert_bad(
                MiniGridEmptyConfig {
                    view_size: bad_view,
                    ..Default::default()
                },
                "view_size",
                "an odd number between 3 and 15",
            );
        }
        for bad_reward in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_bad(
                MiniGridEmptyConfig {
                    goal_reward: bad_reward,
                    ..Default::default()
                },
                "goal_reward",
                "finite",
            );
        }
        for bad_penalty in [-0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_bad(
                MiniGridEmptyConfig {
                    step_penalty: bad_penalty,
                    ..Default::default()
                },
                "step_penalty",
                "finite and at least 0",
            );
        }

        for good_size in [4, 8, 32] {
            assert!(
                MiniGridEmpty::new(MiniGridEmptyConfig {
                    size: good_size,
                    ..Default::default()
                })
                .is_ok()
            );
        }
        for good_view in [3, 5, 7, 9, 11, 13, 15] {
            assert!(
                MiniGridEmpty::new(MiniGridEmptyConfig {
                    view_size: good_view,
                    ..Default::default()
                })
                .is_ok()
            );
        }
    }

    #[test]
    fn test_each_setting_has_an_effect() {
        let trace = |config: MiniGridEmptyConfig| {
            let mut env = MiniGridEmpty::new(config).unwrap();
            let space = env.observation_space();
            let start = env.reset(Some(7));
            // Walk right 6 times, turn right, walk down 6 times to reach (6, 6) in an 8x8 grid.
            let actions = [2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2];
            let mut steps = Vec::new();
            for action in actions {
                if env.world.is_terminal() {
                    break;
                }
                steps.push(env.step(action).unwrap());
            }
            (space, start, steps)
        };

        let baseline = trace(MiniGridEmptyConfig::default());
        assert!(baseline.2.last().unwrap().terminated);

        type Edit = fn(&mut MiniGridEmptyConfig);
        let variants: [(Edit, &str); 6] = [
            (|c| c.size = 6, "size"),
            (|c| c.max_steps = Some(5), "max_steps"),
            (|c| c.view_size = 5, "view_size"),
            (|c| c.random_start = true, "random_start"),
            (|c| c.goal_reward = 2.0, "goal_reward"),
            (|c| c.step_penalty = 0.0, "step_penalty"),
        ];

        for (set, name) in variants {
            let mut config = MiniGridEmptyConfig::default();
            set(&mut config);
            assert_ne!(
                trace(config),
                baseline,
                "changing {name} had no effect on episode or space"
            );
        }
    }

    #[test]
    fn test_rewards_that_overflow_are_rejected() {
        let config = MiniGridEmptyConfig {
            goal_reward: -3e38,
            step_penalty: 3e38,
            ..Default::default()
        };
        let err = config.validate().unwrap_err();
        assert!(err.to_string().starts_with("step_penalty must be"), "{err}");
    }
}
