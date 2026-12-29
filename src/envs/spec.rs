use std::fmt;

use crate::core::{
    batch::{Autoreset, Batch, BatchCreateError, BatchEnv},
    environment::Environment,
    spaces::{ActionSpace, ObservationSpace},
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
#[derive(Debug, Clone, PartialEq, Eq)]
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

/// One built environment produced while validating a [`BatchSpec`].
pub(crate) enum BuiltEnv {
    GridWorld(GridWorld),
    CartPole(CartPole),
    Pong(Pong),
}

impl BuiltEnv {
    pub(crate) fn observation_space(&self) -> ObservationSpace {
        match self {
            BuiltEnv::GridWorld(env) => env.observation_space(),
            BuiltEnv::CartPole(env) => env.observation_space(),
            BuiltEnv::Pong(env) => env.observation_space(),
        }
    }

    pub(crate) fn action_space(&self) -> ActionSpace {
        match self {
            BuiltEnv::GridWorld(env) => env.action_space(),
            BuiltEnv::CartPole(env) => env.action_space(),
            BuiltEnv::Pong(env) => env.action_space(),
        }
    }
}

impl EnvSpec {
    /// Returns the name of the environment this specification builds.
    pub fn name(&self) -> &'static str {
        match self {
            EnvSpec::GridWorld(_) => "GridWorld",
            EnvSpec::CartPole(_) => "CartPole",
            EnvSpec::Pong(_) => "Pong",
        }
    }

    /// Builds one environment from this specification, ready to step.
    /// Fails with a [`SettingError`] if the environment settings are invalid.
    pub(crate) fn build_one(&self) -> Result<BuiltEnv, SettingError> {
        match *self {
            EnvSpec::GridWorld(config) => Ok(BuiltEnv::GridWorld(GridWorld::new(config)?)),
            EnvSpec::CartPole(config) => Ok(BuiltEnv::CartPole(CartPole::new(config)?)),
            EnvSpec::Pong(config) => Ok(BuiltEnv::Pong(Pong::new(config)?)),
        }
    }
}

fn build_typed<E: Environment + 'static>(
    first: E,
    count: usize,
    autoreset: Autoreset,
    mut make: impl FnMut() -> Result<E, SettingError>,
) -> Result<Box<dyn Batch>, BatchSpecError> {
    let mut envs = Vec::with_capacity(count);
    envs.push(first);
    for _ in 1..count {
        envs.push(make().map_err(BatchSpecError::Environment)?);
    }
    let batch = BatchEnv::new(envs, autoreset).map_err(BatchSpecError::Batch)?;
    Ok(Box::new(batch))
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

    /// Checks the batch count and environment settings by building one environment.
    /// Fails if `count` is zero, if `count` does not fit in a `u32`, or if building the
    /// environment fails.
    pub fn validate(&self) -> Result<(), BatchSpecError> {
        self.validate_one().map(|_| ())
    }

    /// Checks the batch count, then builds one environment to check its settings and returns it.
    /// Fails if `count` is zero, if `count` does not fit in a `u32`, or if building the
    /// environment fails.
    pub(crate) fn validate_one(&self) -> Result<BuiltEnv, BatchSpecError> {
        if self.count == 0 {
            return Err(BatchSpecError::Batch(BatchCreateError::Empty));
        }
        if u32::try_from(self.count).is_err() {
            return Err(BatchSpecError::Batch(
                BatchCreateError::TooManyEnvironments { count: self.count },
            ));
        }
        self.env.build_one().map_err(BatchSpecError::Environment)
    }

    /// Builds a [`Batch`] of `count` environments whose first is `first`.
    /// Expects `first` to come from [`Self::validate_one`], which has checked the count.
    /// Fails if building another environment fails or if [`BatchEnv::new`] rejects them.
    pub(crate) fn build_from(&self, first: BuiltEnv) -> Result<Box<dyn Batch>, BatchSpecError> {
        match (self.env, first) {
            (EnvSpec::GridWorld(config), BuiltEnv::GridWorld(first)) => {
                build_typed(first, self.count, self.autoreset, || GridWorld::new(config))
            }
            (EnvSpec::CartPole(config), BuiltEnv::CartPole(first)) => {
                build_typed(first, self.count, self.autoreset, || CartPole::new(config))
            }
            (EnvSpec::Pong(config), BuiltEnv::Pong(first)) => {
                build_typed(first, self.count, self.autoreset, || Pong::new(config))
            }
            _ => unreachable!("first environment must match the BatchSpec"),
        }
    }

    /// Validates this specification and builds a [`Batch`] containing `count` environments.
    /// Fails if validation fails or if [`BatchEnv::new`] rejects the built environments.
    pub fn build(&self) -> Result<Box<dyn Batch>, BatchSpecError> {
        let first = self.validate_one()?;
        self.build_from(first)
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;
    use crate::core::{layout::Actions, spaces::ActionSpace};
    use crate::envs::gridworld::GridWorldAction;

    #[test]
    fn test_grid_world_settings_are_used() {
        let spec = BatchSpec::new(
            GridWorldConfig {
                grid_size: (4, 6),
                start_pos: (1, 2),
                goal_pos: Some((2, 3)),
                max_steps: 7,
                ..Default::default()
            },
            1,
        );

        let mut batch = spec.build().unwrap();
        assert_eq!(
            batch.reset(None).unwrap().f32("state"),
            &[1.0 / 3.0, 2.0 / 5.0]
        );

        let first = batch
            .step(Actions::Discrete(&[GridWorldAction::Right as u32]))
            .unwrap();
        assert_eq!(first.terminated, &[false]);
        assert_eq!(first.truncated, &[false]);
        assert_eq!(first.observations.f32("state"), &[2.0 / 3.0, 2.0 / 5.0]);

        let second = batch
            .step(Actions::Discrete(&[GridWorldAction::Up as u32]))
            .unwrap();
        assert_eq!(second.terminated, &[true]);
        assert_eq!(second.truncated, &[false]);
        assert_eq!(
            second.final_observations.f32("state"),
            &[2.0 / 3.0, 3.0 / 5.0]
        );

        let mut second_batch = spec.build().unwrap();
        for _ in 0..6 {
            let res = second_batch
                .step(Actions::Discrete(&[GridWorldAction::Left as u32]))
                .unwrap();
            assert_eq!(res.terminated, &[false]);
            assert_eq!(res.truncated, &[false]);
        }
        let last = second_batch
            .step(Actions::Discrete(&[GridWorldAction::Left as u32]))
            .unwrap();
        assert_eq!(last.terminated, &[false]);
        assert_eq!(last.truncated, &[true]);
    }

    fn check_spec_matches_hand<E, F>(env_spec: EnvSpec, autoreset: Autoreset, make_env: F)
    where
        E: Environment,
        F: Fn() -> E,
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
        assert_eq!(from_spec.observation_space(), by_hand.observation_space());
        assert_eq!(from_spec.action_space(), by_hand.action_space());

        let &ActionSpace::Discrete(num_actions) = from_spec.action_space() else {
            panic!("expected discrete action space");
        };

        assert_eq!(
            from_spec.reset(Some(SEED)).unwrap(),
            by_hand.reset(Some(SEED)).unwrap()
        );

        let mut any_finished = false;
        for step_idx in 0..STEPS {
            let actions: Vec<u32> = (0..COUNT)
                .map(|env_idx| (((step_idx % 2) * 3 + env_idx + step_idx) as u32) % num_actions)
                .collect();
            let step_spec = from_spec.step(Actions::Discrete(&actions)).unwrap();
            let step_hand = by_hand.step(Actions::Discrete(&actions)).unwrap();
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
                GridWorld::new(grid_cfg).unwrap()
            });
            check_spec_matches_hand(cart_cfg.into(), autoreset, || {
                CartPole::new(cart_cfg).unwrap()
            });
            check_spec_matches_hand(pong_cfg.into(), autoreset, || Pong::new(pong_cfg).unwrap());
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
    fn test_spec_names() {
        assert_eq!(
            EnvSpec::from(GridWorldConfig::default()).name(),
            "GridWorld"
        );
        assert_eq!(EnvSpec::from(CartPoleConfig::default()).name(), "CartPole");
        assert_eq!(EnvSpec::from(PongConfig::default()).name(), "Pong");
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
