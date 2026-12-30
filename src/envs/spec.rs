use std::{fmt, sync::Arc};

use crate::core::{
    batch::{
        Autoreset, Batch, BatchCreateError, BatchEnv, EnvDescription, batch_memory,
        validate_env_spaces,
    },
    environment::Environment,
    spaces::{ActionSpace, ObservationSpace},
};
use crate::envs::{
    registry::Registry,
    setting::{SettingError, Settings, Value},
};

/// Ties settings to the environment that they build.
pub trait EnvConfig: Settings {
    const NAME: &'static str;
    /// Raised when the spaces, defaults or behaviour change.
    const VERSION: u32;
    type Env: Environment + 'static;

    /// Checks the settings and builds one environment, reset and ready to step.
    fn build(&self) -> Result<Self::Env, SettingError>;

    /// Replaces settings that follow others by the values in use, such as GridWorld's `goal_pos`.
    fn resolved(&self) -> Self {
        self.clone()
    }
}

/// First stage of opening a batch: settings are validated and one environment has been built,
/// so spaces and resolved settings are known before allocating the full batch.
pub(crate) trait PreparedBatch {
    fn env_description(&self) -> &EnvDescription;
    fn raw_settings(&self) -> Vec<(String, Value)>;
    fn observation_space(&self) -> &ObservationSpace;
    fn action_space(&self) -> &ActionSpace;
    fn memory(&self, count: usize) -> u64;
    fn build(
        self: Box<Self>,
        count: usize,
        autoreset: Autoreset,
    ) -> Result<Box<dyn Batch>, BatchSpecError>;
}

struct PreparedConfig<C: EnvConfig> {
    config: C,
    first: C::Env,
    observation_space: ObservationSpace,
    action_space: ActionSpace,
    description: EnvDescription,
}

impl<C: EnvConfig> PreparedBatch for PreparedConfig<C> {
    fn env_description(&self) -> &EnvDescription {
        &self.description
    }

    fn raw_settings(&self) -> Vec<(String, Value)> {
        self.config
            .list()
            .into_iter()
            .map(|(name, value)| (name.to_string(), value))
            .collect()
    }

    fn observation_space(&self) -> &ObservationSpace {
        &self.observation_space
    }

    fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }

    fn memory(&self, count: usize) -> u64 {
        batch_memory(
            &self.first,
            count,
            &self.observation_space,
            &self.action_space,
        )
    }

    fn build(
        self: Box<Self>,
        count: usize,
        autoreset: Autoreset,
    ) -> Result<Box<dyn Batch>, BatchSpecError> {
        let PreparedConfig {
            config,
            first,
            description,
            ..
        } = *self;
        let mut envs = Vec::with_capacity(count);
        envs.push(first);
        for _ in 1..count {
            envs.push(config.build().map_err(BatchSpecError::Environment)?);
        }
        let batch = BatchEnv::new(envs, autoreset)
            .map_err(BatchSpecError::Batch)?
            .with_env(description);
        Ok(Box::new(batch))
    }
}

/// Validates `config`, builds one environment and checks its spaces.
pub(crate) fn prepare_config<C: EnvConfig>(
    config: C,
) -> Result<Box<dyn PreparedBatch>, BatchSpecError> {
    let first = config.build().map_err(BatchSpecError::Environment)?;
    let (observation_space, action_space) =
        validate_env_spaces(&first).map_err(BatchSpecError::Batch)?;
    let description = EnvDescription {
        name: C::NAME.to_string(),
        version: C::VERSION,
        settings: config
            .resolved()
            .list()
            .into_iter()
            .map(|(name, value)| (name.to_string(), value))
            .collect(),
    };
    Ok(Box::new(PreparedConfig {
        config,
        first,
        observation_space,
        action_space,
        description,
    }))
}

trait TypedConfig: Send + Sync {
    fn name(&self) -> &'static str;
    fn version(&self) -> u32;
    fn prepare(
        &self,
        overrides: &[(String, Value)],
    ) -> Result<Box<dyn PreparedBatch>, BatchSpecError>;
}

impl<C: EnvConfig> TypedConfig for C {
    fn name(&self) -> &'static str {
        C::NAME
    }

    fn version(&self) -> u32 {
        C::VERSION
    }

    fn prepare(
        &self,
        overrides: &[(String, Value)],
    ) -> Result<Box<dyn PreparedBatch>, BatchSpecError> {
        let mut config = self.clone();
        for (setting, value) in overrides {
            config
                .set(setting, value)
                .map_err(BatchSpecError::Environment)?;
        }
        prepare_config(config)
    }
}

#[derive(Clone)]
enum EnvTarget {
    Typed {
        config: Arc<dyn TypedConfig>,
        overrides: Vec<(String, Value)>,
    },
    Named {
        name: String,
        settings: Vec<(String, Value)>,
    },
}

/// Description of a batch of identical environments, either from a config or by name.
#[derive(Clone)]
pub struct BatchSpec {
    env: EnvTarget,
    pub count: usize,
    /// When a finished environment restarts.
    pub autoreset: Autoreset,
}

impl fmt::Debug for BatchSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("BatchSpec");
        match &self.env {
            EnvTarget::Typed { config, overrides } => {
                s.field("name", &config.name())
                    .field("version", &config.version())
                    .field("overrides", overrides);
            }
            EnvTarget::Named { name, settings } => {
                s.field("name", name).field("settings", settings);
            }
        }
        s.field("count", &self.count)
            .field("autoreset", &self.autoreset)
            .finish()
    }
}

/// Errors returned when validating or building a batch from a [`BatchSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum BatchSpecError {
    UnknownEnvironment {
        name: String,
        known: Vec<String>,
    },
    Environment(SettingError),
    Batch(BatchCreateError),
    /// The settings do not fit in a message to a server.
    TooLarge {
        reason: String,
    },
}

impl fmt::Display for BatchSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BatchSpecError::UnknownEnvironment { name, known } => {
                if known.is_empty() {
                    write!(
                        f,
                        "unknown environment {name:?}; no environments are registered"
                    )
                } else {
                    write!(f, "unknown environment {name:?}; use {}", known.join(", "))
                }
            }
            BatchSpecError::Environment(err) => err.fmt(f),
            BatchSpecError::Batch(err) => err.fmt(f),
            BatchSpecError::TooLarge { reason } => {
                write!(f, "settings are too large to send to a server: {reason}")
            }
        }
    }
}

impl std::error::Error for BatchSpecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            BatchSpecError::UnknownEnvironment { .. } | BatchSpecError::TooLarge { .. } => None,
            BatchSpecError::Environment(err) => err.source(),
            BatchSpecError::Batch(err) => err.source(),
        }
    }
}

/// Information prepared from a [`BatchSpec`] before connecting to a remote server.
pub(crate) enum RemoteSpec {
    Typed {
        name: &'static str,
        version: u32,
        settings: Vec<(String, Value)>,
        observation_space: ObservationSpace,
        action_space: ActionSpace,
    },
    Named {
        name: String,
        settings: Vec<(String, Value)>,
    },
}

fn upsert_setting(list: &mut Vec<(String, Value)>, setting: String, value: Value) {
    if let Some((_, existing)) = list.iter_mut().find(|(key, _)| *key == setting) {
        *existing = value;
    } else {
        list.push((setting, value));
    }
}

impl BatchSpec {
    /// Describes `count` environments built from `config` that restart within the same step.
    pub fn new<C: EnvConfig>(config: C, count: usize) -> Self {
        BatchSpec {
            env: EnvTarget::Typed {
                config: Arc::new(config),
                overrides: Vec::new(),
            },
            count,
            autoreset: Autoreset::SameStep,
        }
    }

    /// Describes an environment by name, for a server or a registry that has it.
    pub fn named(name: impl Into<String>, count: usize) -> Self {
        BatchSpec {
            env: EnvTarget::Named {
                name: name.into(),
                settings: Vec::new(),
            },
            count,
            autoreset: Autoreset::SameStep,
        }
    }

    /// Changes one setting. The name and type are checked when the batch opens.
    pub fn set(mut self, setting: impl Into<String>, value: impl Into<Value>) -> Self {
        let setting = setting.into();
        let value = value.into();
        match &mut self.env {
            EnvTarget::Typed { overrides, .. } => upsert_setting(overrides, setting, value),
            EnvTarget::Named { settings, .. } => upsert_setting(settings, setting, value),
        }
        self
    }

    /// Checks that `count` is non-zero and fits in a `u32`.
    pub(crate) fn check_count(&self) -> Result<(), BatchSpecError> {
        if self.count == 0 {
            return Err(BatchSpecError::Batch(BatchCreateError::Empty));
        }
        if u32::try_from(self.count).is_err() {
            return Err(BatchSpecError::Batch(
                BatchCreateError::TooManyEnvironments { count: self.count },
            ));
        }
        Ok(())
    }

    /// Prepares this specification in-process. A typed spec never touches `registry`; a named spec
    /// looks up the environment in `registry` (or built-ins if `None`).
    pub(crate) fn prepare_in_process(
        &self,
        registry: Option<&Registry>,
    ) -> Result<Box<dyn PreparedBatch>, BatchSpecError> {
        self.check_count()?;
        match &self.env {
            EnvTarget::Typed { config, overrides } => config.prepare(overrides),
            EnvTarget::Named { name, settings } => match registry {
                Some(reg) => reg.prepare_named(name, settings),
                None => Registry::with_builtins().prepare_named(name, settings),
            },
        }
    }

    /// Validates `count` and, for a typed spec, builds one environment before connecting to a
    /// server so bad settings fail the same way as in-process.
    pub(crate) fn prepare_remote(&self) -> Result<RemoteSpec, BatchSpecError> {
        self.check_count()?;
        match &self.env {
            EnvTarget::Typed { config, overrides } => {
                let prepared = config.prepare(overrides)?;
                Ok(RemoteSpec::Typed {
                    name: config.name(),
                    version: config.version(),
                    settings: prepared.raw_settings(),
                    observation_space: prepared.observation_space().clone(),
                    action_space: prepared.action_space().clone(),
                })
            }
            EnvTarget::Named { name, settings } => Ok(RemoteSpec::Named {
                name: name.clone(),
                settings: settings.clone(),
            }),
        }
    }

    /// Checks the batch count and environment settings by building one environment.
    /// Fails if `count` is zero, if `count` does not fit in a `u32`, if a named environment is not
    /// built in, or if building the environment fails.
    pub fn validate(&self) -> Result<(), BatchSpecError> {
        self.prepare_in_process(None).map(|_| ())
    }

    /// Validates this specification and builds a [`Batch`] containing `count` environments.
    /// Uses built-in environments for a named spec.
    /// Fails if validation fails or if [`BatchEnv::new`] rejects the built environments.
    pub fn build(&self) -> Result<Box<dyn Batch>, BatchSpecError> {
        let prepared = self.prepare_in_process(None)?;
        prepared.build(self.count, self.autoreset)
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;
    use crate::core::{layout::Actions, spaces::ActionSpace};
    #[cfg(feature = "minigrid")]
    use crate::envs::minigrid::{
        door_key::{MiniGridDoorKey, MiniGridDoorKeyConfig},
        empty::{MiniGridEmpty, MiniGridEmptyConfig},
    };
    use crate::envs::{
        cartpole::{CartPole, CartPoleConfig},
        gridworld::{GridWorld, GridWorldAction, GridWorldConfig},
        pendulum::{Pendulum, PendulumConfig},
        pong::{Pong, PongConfig},
    };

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

    fn check_spec_matches_hand<C, F>(config: C, autoreset: Autoreset, make_env: F)
    where
        C: EnvConfig,
        F: Fn() -> C::Env,
    {
        const COUNT: usize = 5;
        const SEED: u64 = 11;
        const STEPS: usize = 1500;

        let mut spec = BatchSpec::new(config, COUNT);
        spec.autoreset = autoreset;
        let mut from_spec = spec.build().unwrap();
        let mut by_hand =
            BatchEnv::new((0..COUNT).map(|_| make_env()).collect(), autoreset).unwrap();

        assert_eq!(from_spec.env_count(), by_hand.env_count());
        assert_eq!(from_spec.observation_space(), by_hand.observation_space());
        assert_eq!(from_spec.action_space(), by_hand.action_space());
        assert!(from_spec.env().is_some());
        assert!(by_hand.env().is_none());

        assert_eq!(
            from_spec.reset(Some(SEED)).unwrap(),
            by_hand.reset(Some(SEED)).unwrap()
        );

        let mut any_finished = false;
        let action_space = from_spec.action_space().clone();
        for step_idx in 0..STEPS {
            let (step_spec, step_hand) = match &action_space {
                ActionSpace::Discrete(num_actions) => {
                    let actions: Vec<u32> = (0..COUNT)
                        .map(|env_idx| {
                            (((step_idx % 2) * 3 + env_idx + step_idx) as u32) % *num_actions
                        })
                        .collect();
                    (
                        from_spec.step(Actions::Discrete(&actions)).unwrap(),
                        by_hand.step(Actions::Discrete(&actions)).unwrap(),
                    )
                }
                ActionSpace::Continuous { low, high, .. } => {
                    let mut actions = Vec::with_capacity(COUNT * low.len());
                    for env_idx in 0..COUNT {
                        let t = ((step_idx + env_idx) % 5) as f32 / 4.0;
                        for (&lo, &hi) in low.iter().zip(high) {
                            actions.push(lo + (hi - lo) * t);
                        }
                    }
                    (
                        from_spec.step(Actions::Continuous(&actions)).unwrap(),
                        by_hand.step(Actions::Continuous(&actions)).unwrap(),
                    )
                }
            };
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
        let pendulum_cfg = PendulumConfig {
            max_steps: 40,
            ..Default::default()
        };
        #[cfg(feature = "minigrid")]
        let empty_cfg = MiniGridEmptyConfig {
            size: 5,
            max_steps: Some(30),
            random_start: true,
            ..Default::default()
        };
        #[cfg(feature = "minigrid")]
        let doorkey_cfg = MiniGridDoorKeyConfig {
            size: 5,
            max_steps: Some(30),
            ..Default::default()
        };
        for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
            check_spec_matches_hand(grid_cfg, autoreset, || GridWorld::new(grid_cfg).unwrap());
            check_spec_matches_hand(cart_cfg, autoreset, || CartPole::new(cart_cfg).unwrap());
            check_spec_matches_hand(pong_cfg, autoreset, || Pong::new(pong_cfg).unwrap());
            check_spec_matches_hand(pendulum_cfg, autoreset, || {
                Pendulum::new(pendulum_cfg).unwrap()
            });
            #[cfg(feature = "minigrid")]
            check_spec_matches_hand(empty_cfg, autoreset, || {
                MiniGridEmpty::new(empty_cfg).unwrap()
            });
            #[cfg(feature = "minigrid")]
            check_spec_matches_hand(doorkey_cfg, autoreset, || {
                MiniGridDoorKey::new(doorkey_cfg).unwrap()
            });
        }
    }

    #[test]
    fn test_set_overrides_both_typed_and_named_specs() {
        let typed = BatchSpec::new(CartPoleConfig::default(), 2)
            .set("gravity", 15.0f32)
            .set("max_steps", 25);
        let typed_batch = typed.build().unwrap();
        let typed_env = typed_batch.env().unwrap();
        assert_eq!(typed_env.name, "CartPole");
        assert_eq!(typed_env.version, 1);
        assert!(
            typed_env
                .settings
                .contains(&("gravity".to_string(), Value::Real(15.0)))
        );
        assert!(
            typed_env
                .settings
                .contains(&("max_steps".to_string(), Value::Whole(25)))
        );

        let named = BatchSpec::named("CartPole", 2)
            .set("gravity", 10)
            .set("gravity", 15.0f32)
            .set("max_steps", 25);
        let named_batch = named.build().unwrap();
        assert_eq!(named_batch.env(), Some(typed_env));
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

        let unknown = BatchSpec::named("Chess", 2);
        assert_eq!(
            unknown.build().err(),
            Some(BatchSpecError::UnknownEnvironment {
                name: "Chess".to_string(),
                known: [
                    "CartPole",
                    "GridWorld",
                    #[cfg(feature = "minigrid")]
                    "MiniGridDoorKey",
                    #[cfg(feature = "minigrid")]
                    "MiniGridEmpty",
                    "Pendulum",
                    "Pong",
                ]
                .map(str::to_string)
                .to_vec(),
            })
        );
    }

    #[test]
    fn test_spec_errors_show_the_cause() {
        let inner = SettingError::Invalid {
            setting: "goal_pos".to_string(),
            rule: "different from start_pos".to_string(),
        };
        let wrapped = BatchSpecError::Environment(inner.clone());
        assert_eq!(wrapped.to_string(), inner.to_string());
        assert!(wrapped.source().is_none());

        let unknown = BatchSpecError::UnknownEnvironment {
            name: "Chess".to_string(),
            known: vec!["CartPole".to_string(), "Pong".to_string()],
        };
        assert_eq!(
            unknown.to_string(),
            "unknown environment \"Chess\"; use CartPole, Pong"
        );
    }

    // Changing a default changes the episodes of everyone who leaves it out, so the environment's
    // `VERSION` must rise with it.
    #[test]
    fn test_defaults_are_fixed() {
        assert_eq!(GridWorldConfig::NAME, "GridWorld");
        assert_eq!(GridWorldConfig::VERSION, 1);
        assert_eq!(CartPoleConfig::NAME, "CartPole");
        assert_eq!(CartPoleConfig::VERSION, 1);
        assert_eq!(PongConfig::NAME, "Pong");
        assert_eq!(PongConfig::VERSION, 1);
        assert_eq!(PendulumConfig::NAME, "Pendulum");
        assert_eq!(PendulumConfig::VERSION, 1);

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
        assert_eq!(
            PendulumConfig::default(),
            PendulumConfig {
                max_steps: 200,
                gravity: 10.0,
                mass: 1.0,
                length: 1.0,
                timestep: 0.05,
                max_torque: 2.0,
                max_speed: 8.0,
                start_angle: std::f32::consts::PI,
                start_speed: 1.0,
                angle_cost: 1.0,
                speed_cost: 0.1,
                torque_cost: 0.001,
            }
        );
    }

    #[cfg(feature = "minigrid")]
    #[test]
    fn test_minigrid_defaults_are_fixed() {
        assert_eq!(MiniGridEmptyConfig::NAME, "MiniGridEmpty");
        assert_eq!(MiniGridEmptyConfig::VERSION, 1);
        assert_eq!(MiniGridDoorKeyConfig::NAME, "MiniGridDoorKey");
        assert_eq!(MiniGridDoorKeyConfig::VERSION, 1);

        assert_eq!(
            MiniGridEmptyConfig::default(),
            MiniGridEmptyConfig {
                size: 8,
                max_steps: None,
                view_size: 7,
                random_start: false,
                goal_reward: 1.0,
                step_penalty: 0.9,
            }
        );
        assert_eq!(
            MiniGridDoorKeyConfig::default(),
            MiniGridDoorKeyConfig {
                size: 8,
                max_steps: None,
                view_size: 7,
                goal_reward: 1.0,
                step_penalty: 0.9,
            }
        );
    }
}
