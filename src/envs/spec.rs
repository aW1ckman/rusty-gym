use std::fmt;

use crate::core::{
    batch::{Autoreset, BatchCreateError, BatchEnv},
    environment::Environment,
};
use crate::envs::{
    cartpole::CartPole,
    gridworld::{GridWorld, GridWorldError},
    pong::Pong,
};

/// Plain-data description of a built-in environment and its settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvSpec {
    GridWorld {
        grid_size: (usize, usize),
        start_pos: (usize, usize),
        goal_pos: (usize, usize),
        max_steps: usize,
    },
    CartPole,
    Pong,
}

/// Plain-data description of a batch of identical environments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchSpec {
    pub env: EnvSpec,
    pub count: usize,
    /// When a finished environment restarts.
    pub autoreset: Autoreset,
}

/// Errors returned when building an environment from an [`EnvSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvSpecError {
    GridWorld(GridWorldError),
}

impl fmt::Display for EnvSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EnvSpecError::GridWorld(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for EnvSpecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            EnvSpecError::GridWorld(err) => err.source(),
        }
    }
}

/// Errors returned when validating or building a batch from a [`BatchSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchSpecError {
    Environment(EnvSpecError),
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
            EnvSpec::GridWorld { .. } => "GridWorld",
            EnvSpec::CartPole => "CartPole",
            EnvSpec::Pong => "Pong",
        }
    }

    /// Builds one environment from this specification, ready to step.
    /// Fails if the environment settings are invalid.
    pub fn build(&self) -> Result<Box<dyn Environment>, EnvSpecError> {
        match *self {
            EnvSpec::GridWorld {
                grid_size,
                start_pos,
                goal_pos,
                max_steps,
            } => Ok(Box::new(
                GridWorld::new(grid_size, start_pos, goal_pos, max_steps)
                    .map_err(EnvSpecError::GridWorld)?,
            )),
            EnvSpec::CartPole => Ok(Box::new(CartPole::new())),
            EnvSpec::Pong => Ok(Box::new(Pong::new())),
        }
    }
}

impl BatchSpec {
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
        let spec = EnvSpec::GridWorld {
            grid_size: (4, 6),
            start_pos: (1, 2),
            goal_pos: (2, 3),
            max_steps: 7,
        };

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
        for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
            check_spec_matches_hand(
                EnvSpec::GridWorld {
                    grid_size: (4, 4),
                    start_pos: (0, 0),
                    goal_pos: (3, 3),
                    max_steps: 20,
                },
                autoreset,
                || Box::new(GridWorld::new((4, 4), (0, 0), (3, 3), 20).unwrap()),
            );
            check_spec_matches_hand(EnvSpec::CartPole, autoreset, || Box::new(CartPole::new()));
            check_spec_matches_hand(EnvSpec::Pong, autoreset, || Box::new(Pong::new()));
        }
    }

    #[test]
    fn test_bad_specs_are_rejected() {
        let zero = BatchSpec {
            env: EnvSpec::CartPole,
            count: 0,
            autoreset: Autoreset::SameStep,
        };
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
            let too_many = BatchSpec {
                env: EnvSpec::CartPole,
                count: too_many_count,
                autoreset: Autoreset::SameStep,
            };
            let expected = Some(BatchSpecError::Batch(
                BatchCreateError::TooManyEnvironments {
                    count: too_many_count,
                },
            ));
            assert_eq!(too_many.validate().err(), expected);
            assert_eq!(too_many.build().err(), expected);
        }

        let bad_grid = EnvSpec::GridWorld {
            grid_size: (5, 5),
            start_pos: (2, 2),
            goal_pos: (2, 2),
            max_steps: 10,
        };
        let bad_settings = BatchSpec {
            env: bad_grid,
            count: 2,
            autoreset: Autoreset::SameStep,
        };
        let expected_env_err = Some(BatchSpecError::Environment(EnvSpecError::GridWorld(
            GridWorldError::StartIsGoal,
        )));
        assert_eq!(bad_settings.validate().err(), expected_env_err);
        assert_eq!(bad_settings.build().err(), expected_env_err);

        let zero_and_bad = BatchSpec {
            env: bad_grid,
            count: 0,
            autoreset: Autoreset::SameStep,
        };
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
        let inner = GridWorldError::StartIsGoal;
        let wrapped = BatchSpecError::Environment(EnvSpecError::GridWorld(inner));
        assert_eq!(wrapped.to_string(), inner.to_string());
        assert!(wrapped.source().is_none());
    }

    #[test]
    fn test_spec_names_match_environment_names() {
        let specs = [
            EnvSpec::GridWorld {
                grid_size: (4, 4),
                start_pos: (0, 0),
                goal_pos: (3, 3),
                max_steps: 20,
            },
            EnvSpec::CartPole,
            EnvSpec::Pong,
        ];
        for spec in specs {
            let env = spec.build().unwrap();
            assert_eq!(spec.name(), env.name());
        }
    }
}
