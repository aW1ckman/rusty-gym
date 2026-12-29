use crate::core::{
    environment::{Environment, StepError, StepOutcome},
    layout::{Array, Discrete},
    spaces::{ActionSpace, ObservationSpace, Space},
};
use crate::envs::setting::{SettingError, check, check_max_steps};
use crate::envs::spec::EnvConfig;
use crate::settings;

const OBS_LABELS: [&str; 2] = ["x", "y"];

settings! {
    /// Settings for a [`GridWorld`] environment.
    #[derive(Copy)]
    pub struct GridWorldConfig {
        /// Width and height of the grid in cells. Each must be between 2 and 4294967295.
        pub grid_size: (usize, usize) = (5, 5),
        /// Starting `(x, y)` cell in grid coordinates. Must lie inside `grid_size`.
        pub start_pos: (usize, usize) = (0, 0),
        /// Goal `(x, y)` cell in grid coordinates, or `None` for the far corner
        /// `(grid_size.0 - 1, grid_size.1 - 1)`. Must lie inside `grid_size` and differ from
        /// `start_pos`.
        pub goal_pos: Option<(usize, usize)> = None,
        /// Maximum steps per episode before truncation. Must be between 1 and 4294967295.
        pub max_steps: usize = 100,
        /// Reward given on reaching the goal. Must be finite.
        pub goal_reward: f32 = 1.0,
        /// Reward given when an episode reaches `max_steps` without reaching the goal. Must be finite.
        pub timeout_reward: f32 = -1.0,
        /// Reward given on any other step. Must be finite.
        pub step_reward: f32 = -0.01,
    }
}

impl GridWorldConfig {
    /// Returns the goal cell, resolving `None` to the far corner `(grid_size.0 - 1, grid_size.1 - 1)`.
    /// On an unvalidated config with a zero side, each zero axis saturates to 0 rather than underflowing.
    pub fn goal(&self) -> (usize, usize) {
        self.goal_pos.unwrap_or((
            self.grid_size.0.saturating_sub(1),
            self.grid_size.1.saturating_sub(1),
        ))
    }

    /// Checks that every setting is within its allowed range.
    /// Fails with a [`SettingError`] naming the first invalid setting.
    pub fn validate(&self) -> Result<(), SettingError> {
        check(
            [self.grid_size.0, self.grid_size.1]
                .iter()
                .all(|&side| side >= 2 && u32::try_from(side).is_ok()),
            "grid_size",
            "between 2 and 4294967295 on each axis",
        )?;
        check(
            self.start_pos.0 < self.grid_size.0 && self.start_pos.1 < self.grid_size.1,
            "start_pos",
            "inside grid_size",
        )?;
        let goal = self.goal();
        check(
            goal.0 < self.grid_size.0 && goal.1 < self.grid_size.1,
            "goal_pos",
            "inside grid_size",
        )?;
        check(
            goal != self.start_pos,
            "goal_pos",
            "different from start_pos",
        )?;
        check_max_steps(self.max_steps)?;
        check(self.goal_reward.is_finite(), "goal_reward", "finite")?;
        check(self.timeout_reward.is_finite(), "timeout_reward", "finite")?;
        check(self.step_reward.is_finite(), "step_reward", "finite")?;
        Ok(())
    }
}

impl EnvConfig for GridWorldConfig {
    const NAME: &'static str = "GridWorld";
    const VERSION: u32 = 1;
    type Env = GridWorld;

    fn build(&self) -> Result<Self::Env, SettingError> {
        GridWorld::new(*self)
    }

    fn resolved(&self) -> Self {
        GridWorldConfig {
            goal_pos: Some(self.goal()),
            ..*self
        }
    }
}

pub struct GridWorld {
    config: GridWorldConfig,
    agent_pos: (usize, usize),
    steps: usize,
    terminated: bool,
    truncated: bool,
}

impl Default for GridWorld {
    fn default() -> Self {
        Self::new(GridWorldConfig::default()).expect("default GridWorldConfig is valid")
    }
}

impl GridWorld {
    /// Creates a new `GridWorld` from `config`, already reset and ready to step.
    /// Fails with a [`SettingError`] if `config` is invalid.
    pub fn new(config: GridWorldConfig) -> Result<Self, SettingError> {
        config.validate()?;
        Ok(GridWorld {
            config,
            agent_pos: config.start_pos,
            steps: 0,
            terminated: false,
            truncated: false,
        })
    }

    fn is_terminal(&self) -> bool {
        self.terminated || self.truncated
    }

    fn write_observation(&self, observation: &mut [f32]) {
        observation.copy_from_slice(&[
            self.agent_pos.0 as f32 / (self.config.grid_size.0 - 1) as f32,
            self.agent_pos.1 as f32 / (self.config.grid_size.1 - 1) as f32,
        ]);
    }
}

impl Environment for GridWorld {
    type Action = Discrete;
    type Observation = Array<f32>;

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(4)
    }

    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::single(
            "state",
            Space::Real {
                shape: vec![OBS_LABELS.len()],
                low: vec![0.0, 0.0],
                high: vec![1.0, 1.0],
                labels: OBS_LABELS.map(String::from).into(),
            },
        )
    }

    fn reset_into(&mut self, _seed: Option<u64>, observation: &mut [f32]) {
        assert_eq!(
            observation.len(),
            OBS_LABELS.len(),
            "observation slice has the wrong length"
        );
        self.agent_pos = self.config.start_pos;
        self.steps = 0;
        self.terminated = false;
        self.truncated = false;

        self.write_observation(observation);
    }

    fn step_into(
        &mut self,
        action: u32,
        observation: &mut [f32],
    ) -> Result<StepOutcome, StepError> {
        assert_eq!(
            observation.len(),
            OBS_LABELS.len(),
            "observation slice has the wrong length"
        );
        if self.is_terminal() {
            return Err(StepError::EpisodeEnded);
        }
        let reward;
        let grid_action =
            GridWorldAction::try_from(action).map_err(|_| StepError::InvalidAction)?;

        self.steps += 1;
        match grid_action {
            GridWorldAction::Left => self.agent_pos.0 = self.agent_pos.0.saturating_sub(1),
            GridWorldAction::Right => {
                self.agent_pos.0 = (self.agent_pos.0 + 1).min(self.config.grid_size.0 - 1)
            }
            GridWorldAction::Up => {
                self.agent_pos.1 = (self.agent_pos.1 + 1).min(self.config.grid_size.1 - 1)
            }
            GridWorldAction::Down => self.agent_pos.1 = self.agent_pos.1.saturating_sub(1),
        }

        if self.agent_pos == self.config.goal() {
            reward = self.config.goal_reward;
            self.terminated = true;
        } else if self.steps >= self.config.max_steps {
            reward = self.config.timeout_reward;
            self.truncated = true;
        } else {
            reward = self.config.step_reward;
        }

        self.write_observation(observation);

        Ok(StepOutcome {
            reward,
            terminated: self.terminated,
            truncated: self.truncated,
        })
    }
}

/// Moves of one cell. `Up` raises y and `Right` raises x.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridWorldAction {
    Up = 0,
    Down = 1,
    Left = 2,
    Right = 3,
}

impl TryFrom<u32> for GridWorldAction {
    type Error = ();

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(GridWorldAction::Up),
            1 => Ok(GridWorldAction::Down),
            2 => Ok(GridWorldAction::Left),
            3 => Ok(GridWorldAction::Right),
            _ => Err(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envs::setting::MAX_STEPS_RULE;

    #[test]
    fn test_reset() {
        let mut env = GridWorld {
            agent_pos: (3, 2),
            steps: 10,
            terminated: true,
            truncated: true,
            ..Default::default()
        };
        env.reset(None);
        assert_eq!(env.agent_pos, (0, 0));
        assert_eq!(env.steps, 0);
        assert!(!env.terminated);
        assert!(!env.truncated);
    }

    #[test]
    fn test_seed_is_ignored() {
        let mut env = GridWorld::default();
        let mut start = vec![0.0; OBS_LABELS.len()];
        env.write_observation(&mut start);

        for seed in [Some(1), Some(2), None] {
            let res = env.step(3).unwrap();
            assert_ne!(res.observation, start);
            assert_eq!(env.reset(seed), start);
        }
    }

    #[test]
    fn test_step_valid() {
        let mut env = GridWorld::default();
        let result = env.step(3).unwrap();
        assert_eq!(result.observation, vec![0.25, 0.0]);
        assert_eq!(result.reward, -0.01);
        assert!(!result.terminated);
        assert!(!result.truncated);
    }

    #[test]
    fn test_step_boundary_left() {
        let mut env = GridWorld::default();
        let result = env.step(2).unwrap();
        assert_eq!(result.observation, vec![0.0, 0.0]);
        assert_eq!(result.reward, -0.01);
        assert!(!result.terminated);
        assert!(!result.truncated);
    }

    #[test]
    fn test_step_boundary_right() {
        let mut env = GridWorld::default();
        env.step(3).unwrap();
        env.step(3).unwrap();
        env.step(3).unwrap();
        env.step(3).unwrap();
        let result = env.step(3).unwrap();
        assert_eq!(result.observation, vec![1.0, 0.0]);
        assert_eq!(result.reward, -0.01);
        assert!(!result.terminated);
        assert!(!result.truncated);
    }

    #[test]
    fn test_step_boundary_down() {
        let mut env = GridWorld::default();
        let result = env.step(1).unwrap();
        assert_eq!(result.observation, vec![0.0, 0.0]);
        assert_eq!(result.reward, -0.01);
        assert!(!result.terminated);
        assert!(!result.truncated);
    }

    #[test]
    fn test_step_boundary_up() {
        let mut env = GridWorld::default();
        env.step(0).unwrap();
        env.step(0).unwrap();
        env.step(0).unwrap();
        env.step(0).unwrap();
        let result = env.step(0).unwrap();
        assert_eq!(result.observation, vec![0.0, 1.0]);
        assert_eq!(result.reward, -0.01);
        assert!(!result.terminated);
        assert!(!result.truncated);
    }

    #[test]
    fn test_goal_reached() {
        let mut env = GridWorld::new(GridWorldConfig {
            grid_size: (2, 2),
            ..Default::default()
        })
        .unwrap();
        env.step(0).unwrap();
        let result = env.step(3).unwrap();
        assert!(result.terminated);
        assert_eq!(result.reward, 1.0);
        assert_eq!(env.step(0), Err(StepError::EpisodeEnded));
    }

    #[test]
    fn test_step_count_threshold() {
        let mut env = GridWorld::new(GridWorldConfig {
            max_steps: 4,
            ..Default::default()
        })
        .unwrap();
        env.step(0).unwrap();
        env.step(1).unwrap();
        env.step(2).unwrap();
        let result = env.step(3).unwrap();
        assert!(result.truncated);
        assert_eq!(result.reward, -1.0);
        assert_eq!(env.step(0), Err(StepError::EpisodeEnded));
    }

    #[test]
    fn test_default_goal_is_far_corner() {
        let config = GridWorldConfig {
            grid_size: (8, 8),
            ..Default::default()
        };
        assert_eq!(config.goal(), (7, 7));

        let mut env = GridWorld::new(config).unwrap();
        for _ in 0..7 {
            let res = env.step(GridWorldAction::Right as u32).unwrap();
            assert!(!res.terminated);
        }
        for _ in 0..6 {
            let res = env.step(GridWorldAction::Up as u32).unwrap();
            assert!(!res.terminated);
        }
        let last = env.step(GridWorldAction::Up as u32).unwrap();
        assert!(last.terminated);
        assert_eq!(last.observation, vec![1.0, 1.0]);
    }

    #[test]
    fn test_goal_saturates_on_zero_grid() {
        let config = GridWorldConfig {
            grid_size: (0, 0),
            ..Default::default()
        };
        assert_eq!(config.goal(), (0, 0));
    }

    #[test]
    fn test_bad_settings_are_rejected() {
        let assert_bad = |config: GridWorldConfig, setting: &str, rule: &str| {
            let expected = SettingError::Invalid {
                setting: setting.to_string(),
                rule: rule.to_string(),
            };
            assert_eq!(config.validate(), Err(expected.clone()), "{config:?}");
            assert_eq!(GridWorld::new(config).err(), Some(expected), "{config:?}");
        };

        type Setter = fn(&mut GridWorldConfig, f32);
        type Case = (
            Setter,
            &'static str,
            &'static str,
            &'static [f32],
            &'static [f32],
        );
        let cases: [Case; 3] = [
            (
                |c, v| c.goal_reward = v,
                "goal_reward",
                "finite",
                &[],
                &[-100.0, 0.0, 100.0],
            ),
            (
                |c, v| c.timeout_reward = v,
                "timeout_reward",
                "finite",
                &[],
                &[-100.0, 0.0, 100.0],
            ),
            (
                |c, v| c.step_reward = v,
                "step_reward",
                "finite",
                &[],
                &[-100.0, 0.0, 100.0],
            ),
        ];

        for (set, name, rule, bad, good) in cases {
            for &v in bad
                .iter()
                .chain(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY])
            {
                let mut config = GridWorldConfig::default();
                set(&mut config, v);
                assert_bad(config, name, rule);
            }
            for &v in good {
                let mut config = GridWorldConfig::default();
                set(&mut config, v);
                assert_eq!(config.validate(), Ok(()), "{config:?}");
                assert!(GridWorld::new(config).is_ok(), "{config:?}");
            }
        }

        type Edit = fn(&mut GridWorldConfig);
        let other: [(Edit, &str, &str); 11] = [
            (
                |c| c.grid_size = (0, 5),
                "grid_size",
                "between 2 and 4294967295 on each axis",
            ),
            (
                |c| c.grid_size = (1, 5),
                "grid_size",
                "between 2 and 4294967295 on each axis",
            ),
            (
                |c| c.grid_size = (5, 0),
                "grid_size",
                "between 2 and 4294967295 on each axis",
            ),
            (
                |c| c.grid_size = (5, 1),
                "grid_size",
                "between 2 and 4294967295 on each axis",
            ),
            (|c| c.start_pos = (5, 0), "start_pos", "inside grid_size"),
            (|c| c.start_pos = (0, 5), "start_pos", "inside grid_size"),
            (
                |c| c.goal_pos = Some((5, 0)),
                "goal_pos",
                "inside grid_size",
            ),
            (
                |c| c.goal_pos = Some((0, 5)),
                "goal_pos",
                "inside grid_size",
            ),
            (
                |c| {
                    c.start_pos = (2, 2);
                    c.goal_pos = Some((2, 2));
                },
                "goal_pos",
                "different from start_pos",
            ),
            (
                |c| {
                    c.start_pos = (4, 4);
                    c.goal_pos = None;
                },
                "goal_pos",
                "different from start_pos",
            ),
            (|c| c.max_steps = 0, "max_steps", MAX_STEPS_RULE),
        ];

        for (set, name, rule) in other {
            let mut config = GridWorldConfig::default();
            set(&mut config);
            assert_bad(config, name, rule);
        }
    }

    #[test]
    fn test_new_accepts_valid_grid() {
        let mut env = GridWorld::new(GridWorldConfig {
            grid_size: (2, 3),
            start_pos: (1, 0),
            goal_pos: Some((0, 2)),
            max_steps: 10,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(env.reset(None), vec![1.0, 0.0]);
        env.step(2).unwrap();
        env.step(0).unwrap();
        let result = env.step(0).unwrap();
        assert!(result.terminated);
        assert_eq!(result.reward, 1.0);
    }

    #[test]
    fn test_each_setting_has_an_effect() {
        let trace = |config: GridWorldConfig| {
            let mut env = GridWorld::new(config).unwrap();
            let space = env.observation_space();
            let mut episodes = Vec::new();
            // Episode 1 walks straight to (4, 4); episode 2 stays at the wall until timeout.
            let sequences: [&[u32]; 2] = [&[3, 3, 3, 3, 0, 0, 0, 0], &[2; 105]];
            for actions in sequences {
                let start = env.reset(Some(1));
                let mut steps = Vec::new();
                for &action in actions {
                    if env.is_terminal() {
                        break;
                    }
                    steps.push(env.step(action).unwrap());
                }
                episodes.push((start, steps));
            }
            (space, episodes)
        };

        let baseline = trace(GridWorldConfig::default());
        type Edit = fn(&mut GridWorldConfig);
        let variants: [(Edit, &str); 7] = [
            (|c| c.grid_size = (6, 5), "grid_size"),
            (|c| c.start_pos = (1, 0), "start_pos"),
            (|c| c.goal_pos = Some((1, 0)), "goal_pos"),
            (|c| c.max_steps = 5, "max_steps"),
            (|c| c.goal_reward = 2.5, "goal_reward"),
            (|c| c.timeout_reward = -2.5, "timeout_reward"),
            (|c| c.step_reward = -0.05, "step_reward"),
        ];

        for (set, name) in variants {
            let mut config = GridWorldConfig::default();
            set(&mut config);
            assert_ne!(
                trace(config),
                baseline,
                "changing {name} had no effect on episode or space"
            );
        }
    }
}
