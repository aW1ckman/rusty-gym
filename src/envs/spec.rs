use std::fmt;

use crate::core::{
    batch::{Autoreset, BatchCreateError, BatchEnv},
    environment::Environment,
};
use crate::envs::{
    cartpole::{CartPole, CartPoleConfig},
    gridworld::{GridWorld, GridWorldConfig},
    pong::{Pong, PongConfig},
    setting::SettingError,
};

/// Plain-data description of a built-in environment and its settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EnvSpec {
    GridWorld(GridWorldConfig),
    CartPole(CartPoleConfig),
    Pong(PongConfig),
}

impl From<GridWorldConfig> for EnvSpec {
    fn from(config: GridWorldConfig) -> Self {
        EnvSpec::GridWorld(config)
    }
}

impl From<CartPoleConfig> for EnvSpec {
    fn from(config: CartPoleConfig) -> Self {
        EnvSpec::CartPole(config)
    }
}

impl From<PongConfig> for EnvSpec {
    fn from(config: PongConfig) -> Self {
        EnvSpec::Pong(config)
    }
}

/// Plain-data description of a batch of identical environments.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchSpec {
    pub env: EnvSpec,
    pub count: usize,
    /// When a finished environment restarts.
    pub autoreset: Autoreset,
}

/// Errors returned when validating or building a batch from a [`BatchSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchSpecError {
    Environment(SettingError),
    Batch(BatchCreateError),
}

impl fmt::Display for BatchSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BatchSpecError::Environment(err) => err.fmt(f),
            BatchSpecError::Batch(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for BatchSpecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            BatchSpecError::Environment(err) => err.source(),
            BatchSpecError::Batch(err) => err.source(),
        }
    }
}

impl EnvSpec {
    /// Returns the name of the environment this specification builds, matching [`Environment::name`].
    pub fn name(&self) -> &'static str {
        match self {
            EnvSpec::GridWorld(_) => "GridWorld",
            EnvSpec::CartPole(_) => "CartPole",
            EnvSpec::Pong(_) => "Pong",
        }
    }

    /// Builds one environment from this specification, ready to step.
    /// Fails with a [`SettingError`] if the environment settings are invalid.
    pub fn build(&self) -> Result<Box<dyn Environment>, SettingError> {
        match *self {
            EnvSpec::GridWorld(config) => Ok(Box::new(GridWorld::new(config)?)),
            EnvSpec::CartPole(config) => Ok(Box::new(CartPole::new(config)?)),
            EnvSpec::Pong(config) => Ok(Box::new(Pong::new(config)?)),
        }
    }
}

impl BatchSpec {
    /// `count` environments that restart within the same step.
    pub fn new(env: impl Into<EnvSpec>, count: usize) -> Self {
        BatchSpec {
            env: env.into(),
            count,
            autoreset: Autoreset::SameStep,
        }
    }

    /// Checks the batch count, then builds one environment to check its settings and returns it.
    /// Fails if `count` is zero, if `count` does not fit in a `u32`, or if building the
    /// environment fails.
    pub fn validate(&self) -> Result<Box<dyn Environment>, BatchSpecError> {
        if self.count == 0 {
            return Err(BatchSpecError::Batch(BatchCreateError::Empty));
        }
        if u32::try_from(self.count).is_err() {
            return Err(BatchSpecError::Batch(
                BatchCreateError::TooManyEnvironments { count: self.count },
            ));
        }
        self.env.build().map_err(BatchSpecError::Environment)
    }

    /// Builds a [`BatchEnv`] of `count` environments whose first is `first`.
    /// Expects `first` to come from [`Self::validate`], which has checked the count.
    /// Fails if building another environment fails or if [`BatchEnv::new`] rejects them.
    pub(crate) fn build_from(
        &self,
        first: Box<dyn Environment>,
    ) -> Result<BatchEnv, BatchSpecError> {
        let mut envs = Vec::with_capacity(self.count);
        envs.push(first);
        for _ in 1..self.count {
            envs.push(self.env.build().map_err(BatchSpecError::Environment)?);
        }
        BatchEnv::new(envs, self.autoreset).map_err(BatchSpecError::Batch)
    }

    /// Validates this specification and builds a [`BatchEnv`] containing `count` environments.
    /// Fails if validation fails or if [`BatchEnv::new`] rejects the built environments.
    pub fn build(&self) -> Result<BatchEnv, BatchSpecError> {
        let first = self.validate()?;
        self.build_from(first)
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;
    use crate::core::{batch::Batch, spaces::Space};
    use crate::envs::gridworld::GridWorldAction;

    #[test]
    fn test_grid_world_settings_are_used() {
        let spec = EnvSpec::from(GridWorldConfig {
            grid_size: (4, 6),
            start_pos: (1, 2),
            goal_pos: Some((2, 3)),
            max_steps: 7,
            ..Default::default()
        });

        let mut env = spec.build().unwrap();
        assert_eq!(env.reset(None), vec![1.0 / 3.0, 2.0 / 5.0]);

        let first = env.step(GridWorldAction::Right as usize).unwrap();
        assert!(!first.terminated);
        assert!(!first.truncated);
        assert_eq!(first.observation, vec![2.0 / 3.0, 2.0 / 5.0]);

        let second = env.step(GridWorldAction::Up as usize).unwrap();
        assert!(second.terminated);
        assert!(!second.truncated);
        assert_eq!(second.observation, vec![2.0 / 3.0, 3.0 / 5.0]);

        let mut second_env = spec.build().unwrap();
        for _ in 0..6 {
            let res = second_env.step(GridWorldAction::Left as usize).unwrap();
            assert!(!res.terminated);
            assert!(!res.truncated);
        }
        let last = second_env.step(GridWorldAction::Left as usize).unwrap();
        assert!(!last.terminated);
        assert!(last.truncated);
    }

    fn check_spec_matches_hand<F>(env_spec: EnvSpec, autoreset: Autoreset, make_env: F)
    where
        F: Fn() -> Box<dyn Environment>,
    {
        const COUNT: usize = 5;
        const SEED: u64 = 11;
        const STEPS: usize = 1500;

        let mut from_spec = BatchSpec {
            env: env_spec,
            count: COUNT,
            autoreset,
        }
        .build()
        .unwrap();
        let mut by_hand =
            BatchEnv::new((0..COUNT).map(|_| make_env()).collect(), autoreset).unwrap();

        assert_eq!(from_spec.env_count(), by_hand.env_count());
        assert_eq!(from_spec.observation_len(), by_hand.observation_len());
        assert_eq!(from_spec.observation_bounds(), by_hand.observation_bounds());
        assert_eq!(from_spec.action_space(), by_hand.action_space());

        let Space::Discrete(num_actions) = from_spec.action_space() else {
            panic!("expected discrete action space");
        };

        assert_eq!(
            from_spec.reset(Some(SEED)).unwrap(),
            by_hand.reset(Some(SEED)).unwrap()
        );

        let mut any_finished = false;
        for step_idx in 0..STEPS {
            let actions: Vec<usize> = (0..COUNT)
                .map(|env_idx| ((step_idx % 2) * 3 + env_idx + step_idx) % num_actions)
                .collect();
            let step_spec = from_spec.step(&actions).unwrap();
            let step_hand = by_hand.step(&actions).unwrap();
            assert_eq!(step_spec, step_hand);
            if !step_spec.final_indices.is_empty() {
                any_finished = true;
            }
        }

        assert!(any_finished, "expected at least one episode to finish");
    }

    #[test]
    fn test_specs_match_batches_built_by_hand() {
        let grid_cfg = GridWorldConfig {
            grid_size: (4, 4),
            start_pos: (0, 0),
            goal_pos: Some((3, 3)),
            max_steps: 20,
            ..Default::default()
        };
        let cart_cfg = CartPoleConfig {
            gravity: 12.0,
            ..Default::default()
        };
        let pong_cfg = PongConfig {
            hit_reward: 0.0,
            ..Default::default()
        };
        for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
            check_spec_matches_hand(grid_cfg.into(), autoreset, || {
                Box::new(GridWorld::new(grid_cfg).unwrap())
            });
            check_spec_matches_hand(cart_cfg.into(), autoreset, || {
                Box::new(CartPole::new(cart_cfg).unwrap())
            });
            check_spec_matches_hand(pong_cfg.into(), autoreset, || {
                Box::new(Pong::new(pong_cfg).unwrap())
            });
        }
    }

    #[test]
    fn test_bad_specs_are_rejected() {
        let zero = BatchSpec::new(CartPoleConfig::default(), 0);
        assert_eq!(
            zero.validate().err(),
            Some(BatchSpecError::Batch(BatchCreateError::Empty))
        );
        assert_eq!(
            zero.build().err(),
            Some(BatchSpecError::Batch(BatchCreateError::Empty))
        );

        #[cfg(target_pointer_width = "64")]
        {
            let too_many_count = u32::MAX as usize + 1;
            let too_many = BatchSpec::new(CartPoleConfig::default(), too_many_count);
            let expected = Some(BatchSpecError::Batch(
                BatchCreateError::TooManyEnvironments {
                    count: too_many_count,
                },
            ));
            assert_eq!(too_many.validate().err(), expected);
            assert_eq!(too_many.build().err(), expected);
        }

        let bad_grid = GridWorldConfig {
            grid_size: (5, 5),
            start_pos: (2, 2),
            goal_pos: Some((2, 2)),
            max_steps: 10,
            ..Default::default()
        };
        let expected_setting_err = bad_grid.validate().unwrap_err();
        let bad_settings = BatchSpec::new(bad_grid, 2);
        let expected_env_err = Some(BatchSpecError::Environment(expected_setting_err));
        assert_eq!(bad_settings.validate().err(), expected_env_err);
        assert_eq!(bad_settings.build().err(), expected_env_err);

        let zero_and_bad = BatchSpec::new(bad_grid, 0);
        assert_eq!(
            zero_and_bad.validate().err(),
            Some(BatchSpecError::Batch(BatchCreateError::Empty))
        );
        assert_eq!(
            zero_and_bad.build().err(),
            Some(BatchSpecError::Batch(BatchCreateError::Empty))
        );
    }

    #[test]
    fn test_spec_errors_show_the_cause() {
        let inner = SettingError {
            setting: "goal_pos",
            rule: "different from start_pos",
        };
        let wrapped = BatchSpecError::Environment(inner);
        assert_eq!(wrapped.to_string(), inner.to_string());
        assert!(wrapped.source().is_none());
    }

    #[test]
    fn test_spec_names_match_environment_names() {
        let specs = [
            EnvSpec::from(GridWorldConfig::default()),
            EnvSpec::from(CartPoleConfig::default()),
            EnvSpec::from(PongConfig::default()),
        ];
        for spec in specs {
            let env = spec.build().unwrap();
            assert_eq!(spec.name(), env.name());
        }
    }

    // Changing a default changes the episodes of everyone who leaves it out, so `VERSION` in
    // `src/remote/protocol.rs` must rise with it.
    #[test]
    fn test_defaults_are_fixed() {
        assert_eq!(
            GridWorldConfig::default(),
            GridWorldConfig {
                grid_size: (5, 5),
                start_pos: (0, 0),
                goal_pos: None,
                max_steps: 100,
                goal_reward: 1.0,
                timeout_reward: -1.0,
                step_reward: -0.01,
            }
        );
        assert_eq!(
            CartPoleConfig::default(),
            CartPoleConfig {
                max_steps: 500,
                gravity: 9.8,
                cart_mass: 1.0,
                pole_mass: 0.1,
                pole_half_length: 0.5,
                force_magnitude: 10.0,
                timestep: 0.02,
                position_limit: 2.4,
                angle_limit_degrees: 12.0,
                start_range: 0.05,
                step_reward: 1.0,
                fall_reward: 0.0,
            }
        );
        assert_eq!(
            PongConfig::default(),
            PongConfig {
                max_steps: 1000,
                hit_reward: 0.1,
                score_reward: 1.0,
                concede_reward: -1.0,
                ball_speed: 0.025,
                max_vertical_ratio: 0.8,
                serve_vertical_ratio: 0.5,
                hit_angle_factor: 0.1,
                ball_size: 0.0125,
                paddle_height: 20.0 / 240.0,
                paddle_width: 0.025,
                paddle_margin: 0.04,
                agent_paddle_speed: 0.02,
                opponent_paddle_speed: 0.02,
                opponent_reaction: 0.4,
                opponent_error: 0.83478254,
            }
        );
    }
}
