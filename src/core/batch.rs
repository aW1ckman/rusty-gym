use std::{fmt, io};

use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus};

use crate::core::{environment::Environment, spaces::Space};

/// Interface for stepping a batch of environments together.
pub trait Batch: Send {
    /// Returns the number of environments in the batch.
    fn env_count(&self) -> usize;

    /// Returns the number of values in each environment's observation.
    fn observation_len(&self) -> usize;

    /// Returns the observation bounds shared by every environment in the batch.
    fn observation_bounds(&self) -> Space;

    /// Returns the action space shared by every environment in the batch.
    fn action_space(&self) -> Space;

    /// Resets every environment in the batch and returns their first observations.
    /// `Some(seed)` reseeds the batch so that episodes can be repeated. `None` resets each
    /// environment without reseeding it.
    /// Fails with [`BatchError::Connection`] if the connection fails. A connection error ends the
    /// batch, and every later call to `reset` or `step` returns the same error.
    fn reset(&mut self, seed: Option<u64>) -> Result<&[f32], BatchError>;

    /// Steps every environment in order with the matching action in `actions`.
    /// Fails if `actions.len()` differs from `env_count()` or any action is outside
    /// `action_space()`, leaving every environment unchanged.
    /// Fails with [`BatchError::Connection`] if the connection fails. A connection error ends the
    /// batch, and every later call to `reset` or `step` returns the same error, before checking
    /// `actions`.
    /// Finished environments are recorded in `final_indices` and `final_observations`. They are
    /// reset without a seed, in this step or the next one as the batch's [`Autoreset`] says.
    fn step(&mut self, actions: &[usize]) -> Result<BatchStep<'_>, BatchError>;
}

/// When a [`Batch`] restarts an environment whose episode has ended.
///
/// `final_indices` and `final_observations` describe the finished episodes in both modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Autoreset {
    /// Restarts within the step that ends the episode, so `observations` already holds the start of
    /// the next one. Every row is then a real step.
    SameStep,
    /// Leaves the last observation in `observations` and restarts on the next step. That step
    /// ignores the environment's action and gives a reward of 0 and no flags. Its row is not a
    /// transition, so training code must skip the rows named by the previous step's
    /// `final_indices`. After a call to [`Batch::reset`] there is nothing to skip.
    NextStep,
}

/// Steps a group of environments in-process, reusing buffers and restarting finished episodes.
///
/// Calling [`Batch::reset`] with `Some(seed)` draws one seed per environment from a single
/// generator, so batches with neighbouring seeds share no episodes, and never fails.
/// Calling [`Batch::step`] panics if an environment refuses an action that its own
/// `action_space` allows.
pub struct BatchEnv {
    envs: Vec<Box<dyn Environment>>,
    autoreset: Autoreset,
    obs_len: usize,
    num_actions: usize,
    observations: Vec<f32>,
    rewards: Vec<f32>,
    terminated: Vec<bool>,
    truncated: Vec<bool>,
    final_indices: Vec<usize>,
    final_observations: Vec<f32>,
}

/// Results from one call to [`Batch::step`].
///
/// With [`Autoreset::SameStep`], `observations` holds the first observation of the next episode for
/// each finished environment. Estimate the value of a truncated episode from
/// `final_observations`, which holds its last observation in both modes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchStep<'a> {
    pub observations: &'a [f32],
    pub rewards: &'a [f32],
    pub terminated: &'a [bool],
    pub truncated: &'a [bool],
    pub final_indices: &'a [usize],
    pub final_observations: &'a [f32],
}

/// Errors returned when creating a batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchCreateError {
    Empty,
    /// Returned from a `BatchSpec` whose count does not fit in a `u32`; `BatchEnv::new` never
    /// returns this.
    TooManyEnvironments {
        count: usize,
    },
    UnsupportedActionSpace,
    MismatchedSpaces {
        index: usize,
    },
}

impl fmt::Display for BatchCreateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BatchCreateError::Empty => {
                write!(
                    f,
                    "batch has no environments; pass at least one environment"
                )
            }
            BatchCreateError::TooManyEnvironments { count } => {
                write!(
                    f,
                    "batch count {count} exceeds the maximum of {}; use at most {} environments",
                    u32::MAX,
                    u32::MAX
                )
            }
            BatchCreateError::UnsupportedActionSpace => {
                write!(
                    f,
                    "action space is not discrete; use environments with a `Space::Discrete` action space"
                )
            }
            BatchCreateError::MismatchedSpaces { index } => {
                write!(
                    f,
                    "environment at index {index} has different spaces from environment 0; batch only environments with matching spaces"
                )
            }
        }
    }
}

impl std::error::Error for BatchCreateError {}

/// Errors returned when a remote batch cannot talk to its server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectionError {
    Lost(io::ErrorKind),
    TimedOut,
    Refused { code: RefusalCode, message: String },
    InvalidReply,
}

impl fmt::Display for ConnectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConnectionError::Lost(kind) => {
                write!(
                    f,
                    "connection failed ({kind}); check the server and open a new batch"
                )
            }
            ConnectionError::TimedOut => {
                write!(
                    f,
                    "connection timed out; check the server or raise the timeout and open a new batch"
                )
            }
            ConnectionError::Refused { message, .. } => {
                if message.is_empty() {
                    write!(
                        f,
                        "server refused the request; check the request and open a new batch"
                    )
                } else {
                    write!(f, "server refused the request: {message}")
                }
            }
            ConnectionError::InvalidReply => {
                write!(
                    f,
                    "server sent an invalid reply; check that client and server match and open a new batch"
                )
            }
        }
    }
}

impl std::error::Error for ConnectionError {}

/// Errors returned when resetting or stepping a [`Batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BatchError {
    WrongActionCount { expected: usize, got: usize },
    InvalidAction { index: usize, action: usize },
    Connection(ConnectionError),
}

impl fmt::Display for BatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BatchError::WrongActionCount { expected, got } => {
                write!(
                    f,
                    "expected {expected} actions, got {got}; pass one action per environment"
                )
            }
            BatchError::InvalidAction { index, action } => {
                write!(
                    f,
                    "invalid action {action} for environment at index {index}; choose one that `action_space` allows"
                )
            }
            BatchError::Connection(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for BatchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            BatchError::Connection(err) => err.source(),
            BatchError::WrongActionCount { .. } | BatchError::InvalidAction { .. } => None,
        }
    }
}

/// Why a server refused a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefusalCode {
    WrongVersion,
    UnknownEnvironment,
    InvalidSettings,
    BatchTooLarge,
    ServerFull,
    InvalidRequest,
}

pub(crate) fn validate_actions(
    actions: &[usize],
    env_count: usize,
    num_actions: usize,
) -> Result<(), BatchError> {
    if actions.len() != env_count {
        return Err(BatchError::WrongActionCount {
            expected: env_count,
            got: actions.len(),
        });
    }

    for (index, &action) in actions.iter().enumerate() {
        if action >= num_actions {
            return Err(BatchError::InvalidAction { index, action });
        }
    }

    Ok(())
}

impl BatchEnv {
    /// Creates a new batch from `envs` and resets every environment without a seed.
    /// `autoreset` chooses when a finished environment restarts.
    /// Fails if `envs` is empty, if environment 0 does not have a `Space::Discrete` action space,
    /// or if any later environment has a different `action_space`, `observation_bounds` or
    /// `observation_len` from environment 0.
    pub fn new(
        envs: Vec<Box<dyn Environment>>,
        autoreset: Autoreset,
    ) -> Result<Self, BatchCreateError> {
        if envs.is_empty() {
            return Err(BatchCreateError::Empty);
        }

        let action_space = envs[0].action_space();
        let Space::Discrete(num_actions) = action_space else {
            return Err(BatchCreateError::UnsupportedActionSpace);
        };
        let obs_bounds = envs[0].observation_bounds();
        let obs_len = envs[0].observation_len();

        for (index, env) in envs.iter().enumerate().skip(1) {
            if env.action_space() != action_space
                || env.observation_bounds() != obs_bounds
                || env.observation_len() != obs_len
            {
                return Err(BatchCreateError::MismatchedSpaces { index });
            }
        }

        let count = envs.len();
        let mut batch = BatchEnv {
            envs,
            autoreset,
            obs_len,
            num_actions,
            observations: vec![0.0; count * obs_len],
            rewards: vec![0.0; count],
            terminated: vec![false; count],
            truncated: vec![false; count],
            final_indices: Vec::with_capacity(count),
            final_observations: Vec::with_capacity(count * obs_len),
        };
        batch.reset_all(None);
        Ok(batch)
    }

    fn reset_all(&mut self, seed: Option<u64>) -> &[f32] {
        // Draw seeds from one generator instead of using `seed + index`,
        // because batches with neighbouring seeds would share most of their episodes.
        let mut seeds = seed.map(Xoshiro256PlusPlus::seed_from_u64);
        for (i, env) in self.envs.iter_mut().enumerate() {
            let start = i * self.obs_len;
            let obs_row = &mut self.observations[start..start + self.obs_len];
            env.reset_into(seeds.as_mut().map(|rng| rng.random()), obs_row);
        }
        // Otherwise `NextStep` would restart these environments again on the next step.
        self.terminated.fill(false);
        self.truncated.fill(false);
        &self.observations
    }
}

impl Batch for BatchEnv {
    fn env_count(&self) -> usize {
        self.envs.len()
    }

    fn observation_len(&self) -> usize {
        self.obs_len
    }

    fn observation_bounds(&self) -> Space {
        self.envs[0].observation_bounds()
    }

    fn action_space(&self) -> Space {
        self.envs[0].action_space()
    }

    fn reset(&mut self, seed: Option<u64>) -> Result<&[f32], BatchError> {
        Ok(self.reset_all(seed))
    }

    fn step(&mut self, actions: &[usize]) -> Result<BatchStep<'_>, BatchError> {
        validate_actions(actions, self.envs.len(), self.num_actions)?;

        self.final_indices.clear();
        self.final_observations.clear();

        for (i, (env, &action)) in self.envs.iter_mut().zip(actions.iter()).enumerate() {
            let start = i * self.obs_len;
            let obs_row = &mut self.observations[start..start + self.obs_len];

            if self.autoreset == Autoreset::NextStep && (self.terminated[i] || self.truncated[i]) {
                env.reset_into(None, obs_row);
                self.rewards[i] = 0.0;
                self.terminated[i] = false;
                self.truncated[i] = false;
                continue;
            }

            let outcome = env.step_into(action, obs_row).unwrap_or_else(|err| {
                panic!(
                    "environment {i} ({}) refused action {action} allowed by its action_space: {err}",
                    env.name()
                )
            });

            self.rewards[i] = outcome.reward;
            self.terminated[i] = outcome.terminated;
            self.truncated[i] = outcome.truncated;

            if outcome.terminated || outcome.truncated {
                self.final_indices.push(i);
                self.final_observations.extend_from_slice(obs_row);
                if self.autoreset == Autoreset::SameStep {
                    env.reset_into(None, obs_row);
                }
            }
        }

        Ok(BatchStep {
            observations: &self.observations,
            rewards: &self.rewards,
            terminated: &self.terminated,
            truncated: &self.truncated,
            final_indices: &self.final_indices,
            final_observations: &self.final_observations,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::environment::{StepError, StepOutcome};
    use crate::envs::{
        cartpole::CartPole,
        gridworld::{GridWorld, GridWorldConfig},
        pong::Pong,
    };

    struct StubEnv {
        action_space: Space,
        obs_bounds: Space,
        obs_len: usize,
        reset_value: f32,
        step_value: f32,
        outcome: Result<StepOutcome, StepError>,
        done: bool,
    }

    impl StubEnv {
        fn simple(low: f32, high: f32) -> Self {
            StubEnv {
                action_space: Space::Discrete(2),
                obs_bounds: Space::Box {
                    low: vec![low, low],
                    high: vec![high, high],
                    labels: vec!["a".to_string(), "b".to_string()],
                },
                obs_len: 2,
                reset_value: 0.0,
                step_value: 1.0,
                outcome: Ok(StepOutcome {
                    reward: 1.0,
                    terminated: false,
                    truncated: false,
                }),
                done: false,
            }
        }
    }

    impl Environment for StubEnv {
        fn observation_len(&self) -> usize {
            self.obs_len
        }

        fn reset_into(&mut self, _seed: Option<u64>, observation: &mut [f32]) {
            assert_eq!(observation.len(), self.obs_len);
            self.done = false;
            observation.fill(self.reset_value);
        }

        fn step_into(
            &mut self,
            _action: usize,
            observation: &mut [f32],
        ) -> Result<StepOutcome, StepError> {
            assert_eq!(observation.len(), self.obs_len);
            let outcome = self.outcome?;
            self.done = outcome.terminated || outcome.truncated;
            observation.fill(self.step_value);
            Ok(outcome)
        }

        fn is_terminal(&self) -> bool {
            self.done
        }

        fn observation_bounds(&self) -> Space {
            self.obs_bounds.clone()
        }

        fn action_space(&self) -> Space {
            self.action_space.clone()
        }

        fn name(&self) -> &str {
            "StubEnv"
        }
    }

    fn check_matches_single<F>(autoreset: Autoreset, make_env: F)
    where
        F: Fn() -> Box<dyn Environment>,
    {
        const COUNT: usize = 5;
        const SEED: u64 = 42;
        const STEPS: usize = 2000;

        let mut batch = BatchEnv::new((0..COUNT).map(|_| make_env()).collect(), autoreset).unwrap();
        let mut singles: Vec<Box<dyn Environment>> = (0..COUNT).map(|_| make_env()).collect();
        let Space::Discrete(num_actions) = batch.action_space() else {
            panic!("expected discrete action space");
        };
        let obs_len = batch.observation_len();

        let mut seed_rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
        let expected_init: Vec<f32> = singles
            .iter_mut()
            .flat_map(|env| env.reset(Some(seed_rng.random())))
            .collect();
        assert_eq!(batch.reset(Some(SEED)).unwrap(), expected_init.as_slice());

        let mut restarting = [false; COUNT];
        let mut saw_partial_finish = false;
        let mut saw_no_finish = false;

        for step_idx in 0..STEPS {
            let actions: Vec<usize> = (0..COUNT)
                .map(|env_idx| ((step_idx % 2) * 3 + env_idx) % num_actions)
                .collect();

            let mut expected_obs = Vec::with_capacity(COUNT * obs_len);
            let mut expected_rewards = Vec::with_capacity(COUNT);
            let mut expected_terminated = Vec::with_capacity(COUNT);
            let mut expected_truncated = Vec::with_capacity(COUNT);
            let mut expected_final_indices = Vec::new();
            let mut expected_final_obs = Vec::new();

            for (env_idx, (env, &action)) in singles.iter_mut().zip(actions.iter()).enumerate() {
                if std::mem::take(&mut restarting[env_idx]) {
                    expected_obs.extend_from_slice(&env.reset(None));
                    expected_rewards.push(0.0);
                    expected_terminated.push(false);
                    expected_truncated.push(false);
                    continue;
                }

                let res = env.step(action).unwrap();
                expected_rewards.push(res.reward);
                expected_terminated.push(res.terminated);
                expected_truncated.push(res.truncated);

                if res.terminated || res.truncated {
                    expected_final_indices.push(env_idx);
                    expected_final_obs.extend_from_slice(&res.observation);
                    if autoreset == Autoreset::SameStep {
                        expected_obs.extend_from_slice(&env.reset(None));
                        continue;
                    }
                    restarting[env_idx] = true;
                }
                expected_obs.extend_from_slice(&res.observation);
            }

            let step = batch.step(&actions).unwrap();
            assert_eq!(step.observations, expected_obs.as_slice());
            assert_eq!(step.rewards, expected_rewards.as_slice());
            assert_eq!(step.terminated, expected_terminated.as_slice());
            assert_eq!(step.truncated, expected_truncated.as_slice());
            assert_eq!(step.final_indices, expected_final_indices.as_slice());
            assert_eq!(step.final_observations, expected_final_obs.as_slice());

            if step.final_indices.is_empty() {
                saw_no_finish = true;
            } else if step.final_indices.len() < COUNT {
                saw_partial_finish = true;
            }
        }

        let expected_restart: Vec<f32> =
            singles.iter_mut().flat_map(|env| env.reset(None)).collect();
        assert_eq!(batch.reset(None).unwrap(), expected_restart.as_slice());

        assert!(saw_partial_finish, "expected at least one partial finish");
        assert!(saw_no_finish, "expected at least one step with no finish");
    }

    #[test]
    fn test_matches_single_environments() {
        for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
            check_matches_single(autoreset, || {
                Box::new(
                    GridWorld::new(GridWorldConfig {
                        grid_size: (3, 3),
                        start_pos: (0, 0),
                        goal_pos: Some((2, 2)),
                        max_steps: 12,
                        ..Default::default()
                    })
                    .unwrap(),
                )
            });
            check_matches_single(autoreset, || Box::new(CartPole::default()));
            check_matches_single(autoreset, || Box::new(Pong::default()));
        }
    }

    #[test]
    fn test_same_seed_repeats_batch() {
        const COUNT: usize = 4;
        let mut used = BatchEnv::new(
            (0..COUNT)
                .map(|_| Box::new(Pong::default()) as Box<dyn Environment>)
                .collect(),
            Autoreset::SameStep,
        )
        .unwrap();
        used.reset(Some(99)).unwrap();
        for step_idx in 0..25 {
            let actions: Vec<usize> = (0..COUNT).map(|i| (step_idx + i) % 3).collect();
            used.step(&actions).unwrap();
        }

        let mut fresh = BatchEnv::new(
            (0..COUNT)
                .map(|_| Box::new(Pong::default()) as Box<dyn Environment>)
                .collect(),
            Autoreset::SameStep,
        )
        .unwrap();

        assert_eq!(used.reset(Some(7)).unwrap(), fresh.reset(Some(7)).unwrap());

        for step_idx in 0..500 {
            let actions: Vec<usize> = (0..COUNT).map(|i| (step_idx * 2 + i) % 3).collect();
            assert_eq!(used.step(&actions).unwrap(), fresh.step(&actions).unwrap());
        }

        assert_eq!(used.reset(None).unwrap(), fresh.reset(None).unwrap());
    }

    #[test]
    fn test_seeds_give_separate_episodes() {
        const COUNT: usize = 8;
        let mut batch = BatchEnv::new(
            (0..COUNT)
                .map(|_| Box::new(CartPole::default()) as Box<dyn Environment>)
                .collect(),
            Autoreset::SameStep,
        )
        .unwrap();
        let obs_len = batch.observation_len();

        let rows_zero: Vec<Vec<f32>> = batch
            .reset(Some(0))
            .unwrap()
            .chunks_exact(obs_len)
            .map(|row| row.to_vec())
            .collect();
        let rows_one: Vec<Vec<f32>> = batch
            .reset(Some(1))
            .unwrap()
            .chunks_exact(obs_len)
            .map(|row| row.to_vec())
            .collect();

        for i in 0..COUNT {
            for j in (i + 1)..COUNT {
                assert_ne!(rows_zero[i], rows_zero[j]);
                assert_ne!(rows_one[i], rows_one[j]);
            }
        }

        for row_zero in &rows_zero {
            for row_one in &rows_one {
                assert_ne!(row_zero, row_one);
            }
        }
    }

    #[test]
    fn test_failed_step_changes_nothing() {
        const COUNT: usize = 4;
        let mut batch_a = BatchEnv::new(
            (0..COUNT)
                .map(|_| Box::new(Pong::default()) as Box<dyn Environment>)
                .collect(),
            Autoreset::SameStep,
        )
        .unwrap();
        let mut batch_b = BatchEnv::new(
            (0..COUNT)
                .map(|_| Box::new(Pong::default()) as Box<dyn Environment>)
                .collect(),
            Autoreset::SameStep,
        )
        .unwrap();

        assert_eq!(
            batch_a.reset(Some(123)).unwrap(),
            batch_b.reset(Some(123)).unwrap()
        );

        assert_eq!(
            batch_a.step(&[0, 1, 2]),
            Err(BatchError::WrongActionCount {
                expected: COUNT,
                got: 3,
            })
        );
        assert_eq!(
            batch_a.step(&[0, 1, 2, 0, 1]),
            Err(BatchError::WrongActionCount {
                expected: COUNT,
                got: 5,
            })
        );
        assert_eq!(
            batch_a.step(&[0, 1, 2, 3]),
            Err(BatchError::InvalidAction {
                index: 3,
                action: 3,
            })
        );

        for step_idx in 0..300 {
            let actions: Vec<usize> = (0..COUNT).map(|i| (step_idx + i * 2) % 3).collect();
            assert_eq!(
                batch_a.step(&actions).unwrap(),
                batch_b.step(&actions).unwrap()
            );
        }

        assert_eq!(batch_a.reset(None).unwrap(), batch_b.reset(None).unwrap());
    }

    #[test]
    fn test_both_flags_are_kept() {
        let mut stub = StubEnv::simple(0.0, 10.0);
        stub.reset_value = 2.0;
        stub.step_value = 7.0;
        stub.outcome = Ok(StepOutcome {
            reward: 3.5,
            terminated: true,
            truncated: true,
        });

        let mut batch = BatchEnv::new(vec![Box::new(stub)], Autoreset::SameStep).unwrap();
        let step = batch.step(&[0]).unwrap();

        assert_eq!(step.rewards, &[3.5]);
        assert_eq!(step.terminated, &[true]);
        assert_eq!(step.truncated, &[true]);
        assert_eq!(step.final_indices, &[0]);
        assert_eq!(step.final_observations, &[7.0, 7.0]);
        assert_eq!(step.observations, &[2.0, 2.0]);
        assert_ne!(step.final_observations, step.observations);
    }

    #[test]
    fn test_next_step_restarts_one_step_later() {
        let mut stub = StubEnv::simple(0.0, 10.0);
        stub.reset_value = 2.0;
        stub.step_value = 7.0;
        stub.outcome = Ok(StepOutcome {
            reward: 3.5,
            terminated: false,
            truncated: true,
        });
        let mut batch = BatchEnv::new(vec![Box::new(stub)], Autoreset::NextStep).unwrap();
        let finished = BatchStep {
            observations: &[7.0, 7.0],
            rewards: &[3.5],
            terminated: &[false],
            truncated: &[true],
            final_indices: &[0],
            final_observations: &[7.0, 7.0],
        };
        let restarted = BatchStep {
            observations: &[2.0, 2.0],
            rewards: &[0.0],
            terminated: &[false],
            truncated: &[false],
            final_indices: &[],
            final_observations: &[],
        };

        assert_eq!(batch.step(&[0]).unwrap(), finished);
        // The restart ignores its action, but an invalid one still fails and leaves the restart due.
        assert_eq!(
            batch.step(&[2]),
            Err(BatchError::InvalidAction {
                index: 0,
                action: 2,
            })
        );
        assert_eq!(batch.step(&[0]).unwrap(), restarted);

        // A reset in between takes the place of the restart, so the next step is an ordinary one.
        assert_eq!(batch.step(&[0]).unwrap(), finished);
        assert_eq!(batch.reset(None).unwrap(), &[2.0, 2.0]);
        assert_eq!(batch.step(&[0]).unwrap(), finished);
    }

    #[test]
    fn test_new_rejects_bad_batches() {
        assert_eq!(
            BatchEnv::new(vec![], Autoreset::SameStep).err(),
            Some(BatchCreateError::Empty)
        );

        let mut box_action_stub = StubEnv::simple(0.0, 1.0);
        box_action_stub.action_space = Space::Box {
            low: vec![-1.0],
            high: vec![1.0],
            labels: vec!["a".to_string()],
        };
        assert_eq!(
            BatchEnv::new(vec![Box::new(box_action_stub)], Autoreset::SameStep).err(),
            Some(BatchCreateError::UnsupportedActionSpace)
        );

        assert_eq!(
            BatchEnv::new(
                vec![
                    Box::new(GridWorld::default()),
                    Box::new(GridWorld::default()),
                    Box::new(CartPole::default()),
                ],
                Autoreset::SameStep
            )
            .err(),
            Some(BatchCreateError::MismatchedSpaces { index: 2 })
        );

        let other_bounds = StubEnv::simple(0.0, 2.0);
        let mut other_actions = StubEnv::simple(0.0, 1.0);
        other_actions.action_space = Space::Discrete(3);
        let mut other_len = StubEnv::simple(0.0, 1.0);
        other_len.obs_len = 3;
        for other in [other_bounds, other_actions, other_len] {
            assert_eq!(
                BatchEnv::new(
                    vec![Box::new(StubEnv::simple(0.0, 1.0)), Box::new(other)],
                    Autoreset::SameStep
                )
                .err(),
                Some(BatchCreateError::MismatchedSpaces { index: 1 })
            );
        }
    }

    #[test]
    #[should_panic(expected = "refused action 0 allowed by its action_space")]
    fn test_refused_action_panics() {
        let mut stub = StubEnv::simple(0.0, 1.0);
        stub.outcome = Err(StepError::InvalidAction(0));
        let mut batch = BatchEnv::new(vec![Box::new(stub)], Autoreset::SameStep).unwrap();
        let _ = batch.step(&[0]);
    }

    #[test]
    fn test_batch_works_through_the_trait() {
        const COUNT: usize = 3;
        const SEED: u64 = 17;

        let make_batch = || {
            BatchEnv::new(
                (0..COUNT)
                    .map(|_| Box::new(CartPole::default()) as Box<dyn Environment>)
                    .collect(),
                Autoreset::SameStep,
            )
            .unwrap()
        };

        let mut via_trait: Box<dyn Batch> = Box::new(make_batch());
        let mut direct = make_batch();

        assert_eq!(via_trait.env_count(), direct.env_count());
        assert_eq!(via_trait.observation_len(), direct.observation_len());
        assert_eq!(via_trait.observation_bounds(), direct.observation_bounds());
        assert_eq!(via_trait.action_space(), direct.action_space());

        assert_eq!(
            via_trait.reset(Some(SEED)).unwrap(),
            direct.reset(Some(SEED)).unwrap()
        );

        assert_eq!(
            via_trait.step(&[0, 1]),
            Err(BatchError::WrongActionCount {
                expected: COUNT,
                got: 2,
            })
        );
        assert_eq!(via_trait.step(&[0, 1]), direct.step(&[0, 1]));
        assert_eq!(
            via_trait.step(&[0, 1, 2]),
            Err(BatchError::InvalidAction {
                index: 2,
                action: 2,
            })
        );
        assert_eq!(via_trait.step(&[0, 1, 2]), direct.step(&[0, 1, 2]));

        for step_idx in 0..300 {
            let actions = [step_idx % 2, (step_idx + 1) % 2, (step_idx / 2) % 2];
            assert_eq!(
                via_trait.step(&actions).unwrap(),
                direct.step(&actions).unwrap()
            );
        }

        assert_eq!(via_trait.reset(None).unwrap(), direct.reset(None).unwrap());
    }

    #[test]
    fn test_batch_connection_error_displays_inner_error() {
        use std::error::Error;

        let cases = [
            ConnectionError::Lost(io::ErrorKind::ConnectionReset),
            ConnectionError::TimedOut,
            ConnectionError::Refused {
                code: RefusalCode::ServerFull,
                message: "limit reached; try again later".to_string(),
            },
            ConnectionError::Refused {
                code: RefusalCode::InvalidRequest,
                message: String::new(),
            },
            ConnectionError::InvalidReply,
        ];

        for inner in cases {
            if let ConnectionError::Refused { ref message, .. } = inner
                && !message.is_empty()
            {
                assert!(inner.to_string().contains(message));
            }
            let wrapped = BatchError::Connection(inner.clone());
            assert_eq!(wrapped.to_string(), inner.to_string());
            assert!(wrapped.source().is_none());
        }
    }
}
