use std::{fmt, io};

use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus};

use crate::core::{
    environment::Environment,
    layout::{ActionKind, Actions, Layout, Observations},
    spaces::{ActionSpace, ObservationSpace, Space, SpaceError},
};
use crate::envs::setting::Value;

/// Name, version and resolved settings of the environment running in a [`Batch`].
#[derive(Debug, Clone, PartialEq)]
pub struct EnvDescription {
    pub name: String,
    pub version: u32,
    pub settings: Vec<(String, Value)>,
}

/// Interface for stepping a batch of environments together.
pub trait Batch: Send {
    /// Returns the number of environments in the batch.
    fn env_count(&self) -> usize;

    /// Returns the observation space shared by every environment in the batch.
    fn observation_space(&self) -> &ObservationSpace;

    /// Returns the action space shared by every environment in the batch.
    fn action_space(&self) -> &ActionSpace;

    /// Returns the name, version and settings of the environment running in this batch, if it was
    /// opened from a configuration, a registry or a server.
    fn env(&self) -> Option<&EnvDescription> {
        None
    }

    /// Resets every environment in the batch and returns their first observations.
    /// `Some(seed)` reseeds the batch so that episodes can be repeated. `None` resets each
    /// environment without reseeding it.
    /// Fails with [`BatchError::Connection`] if the connection fails, or
    /// [`BatchError::EnvironmentFailed`] if an environment's own code fails. Either error ends the
    /// batch, and every later call to `reset` or `step` returns the same error.
    fn reset(&mut self, seed: Option<u64>) -> Result<Observations<'_>, BatchError>;

    /// Steps every environment in order with the matching action in `actions`.
    /// Fails if `actions` has the wrong kind, the wrong number of values, a discrete action outside
    /// `action_space()`, or a continuous value that is not finite, leaving every environment
    /// unchanged. Finite continuous values outside their bounds are clamped before reaching any
    /// environment.
    /// Fails with [`BatchError::Connection`] if the connection fails, or
    /// [`BatchError::EnvironmentFailed`] if an environment's own code fails. Either error ends the
    /// batch, and every later call to `reset` or `step` returns the same error, before checking
    /// `actions`.
    /// Finished environments are recorded in `final_indices`, `final_observations`, `final_returns`
    /// and `final_lengths`. They are reset without a seed, in this step or the next one as the
    /// batch's [`Autoreset`] says.
    fn step(&mut self, actions: Actions<'_>) -> Result<BatchStep<'_>, BatchError>;
}

/// When a [`Batch`] restarts an environment whose episode has ended.
///
/// `final_indices`, `final_observations`, `final_returns` and `final_lengths` describe the finished
/// episodes in both modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Autoreset {
    /// Restarts within the step that ends the episode, so `observations` already holds the start of
    /// the next one. Every row is then a real step.
    SameStep,
    /// Leaves the last observation in `observations` and restarts on the next step. That step
    /// ignores the environment's action, gives a reward of 0 and no flags, and counts towards
    /// neither episode returns nor episode lengths. Its row is not a transition, so training code
    /// must skip the rows named by the previous step's `final_indices`. After a call to
    /// [`Batch::reset`] there is nothing to skip.
    NextStep,
}

/// Steps a group of environments in-process, reusing buffers and restarting finished episodes.
///
/// Calling [`Batch::reset`] with `Some(seed)` draws one seed per environment from a single
/// generator, so batches with neighbouring seeds share no episodes, and never fails.
/// Calling [`Batch::step`] panics if an environment refuses an action that its own
/// `action_space` allows.
pub struct BatchEnv<E: Environment> {
    envs: Vec<E>,
    autoreset: Autoreset,
    observation_space: ObservationSpace,
    action_space: ActionSpace,
    env: Option<EnvDescription>,
    obs_lens: Vec<usize>,
    action_buffer: <E::Action as ActionKind>::Buffer,
    observations: <E::Observation as Layout>::Store,
    rewards: Vec<f32>,
    terminated: Vec<bool>,
    truncated: Vec<bool>,
    episode_returns: Vec<f64>,
    episode_lengths: Vec<u32>,
    final_indices: Vec<usize>,
    final_observations: <E::Observation as Layout>::Store,
    final_returns: Vec<f32>,
    final_lengths: Vec<u32>,
}

/// Results from one call to [`Batch::step`].
///
/// With [`Autoreset::SameStep`], `observations` holds the first observation of the next episode for
/// each finished environment. Estimate the value of a truncated episode from
/// `final_observations`, which holds its last observation in both modes. `final_returns` and
/// `final_lengths` hold the total reward and step count of each finished episode, in the order of
/// `final_indices`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BatchStep<'a> {
    pub observations: Observations<'a>,
    pub rewards: &'a [f32],
    pub terminated: &'a [bool],
    pub truncated: &'a [bool],
    pub final_indices: &'a [usize],
    pub final_observations: Observations<'a>,
    pub final_returns: &'a [f32],
    pub final_lengths: &'a [u32],
}

/// Errors returned when creating a batch.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum BatchCreateError {
    Empty,
    /// Returned from a `BatchSpec` whose count does not fit in a `u32`; `BatchEnv::new` never
    /// returns this.
    TooManyEnvironments {
        count: usize,
    },
    InvalidSpace(SpaceError),
    ActionSpaceMismatch,
    ObservationSpaceMismatch,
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
            BatchCreateError::InvalidSpace(err) => err.fmt(f),
            BatchCreateError::ActionSpaceMismatch => {
                write!(
                    f,
                    "action space does not match the environment's Action type; return a matching ActionSpace"
                )
            }
            BatchCreateError::ObservationSpaceMismatch => {
                write!(
                    f,
                    "observation space does not match the environment's Observation type; return matching parts"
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
#[non_exhaustive]
pub enum ConnectionError {
    Lost(io::ErrorKind),
    TimedOut,
    Refused { code: RefusalCode, message: String },
    InvalidReply,
    Insecure { message: String },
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
                    write!(f, "request refused; check the request and open a new batch")
                } else {
                    write!(f, "request refused: {message}")
                }
            }
            ConnectionError::InvalidReply => {
                write!(
                    f,
                    "server sent an invalid reply; check that client and server match and open a new batch"
                )
            }
            ConnectionError::Insecure { message } => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for ConnectionError {}

/// Errors returned when resetting or stepping a [`Batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum BatchError {
    WrongActionKind,
    WrongActionCount {
        expected: usize,
        got: usize,
    },
    InvalidAction {
        index: usize,
        action: u32,
    },
    NonFiniteAction {
        index: usize,
    },
    Connection(ConnectionError),
    /// The environment's own code failed. Ends the batch, and every later call returns the same
    /// error.
    EnvironmentFailed {
        message: String,
    },
}

impl fmt::Display for BatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BatchError::WrongActionKind => {
                write!(
                    f,
                    "wrong action kind; pass Actions::Discrete or Actions::Continuous to match `action_space`"
                )
            }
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
            BatchError::NonFiniteAction { index } => {
                write!(
                    f,
                    "non-finite action for environment at index {index}; pass finite numbers"
                )
            }
            BatchError::Connection(err) => err.fmt(f),
            BatchError::EnvironmentFailed { message } => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for BatchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            BatchError::Connection(err) => err.source(),
            BatchError::WrongActionKind
            | BatchError::WrongActionCount { .. }
            | BatchError::InvalidAction { .. }
            | BatchError::NonFiniteAction { .. }
            | BatchError::EnvironmentFailed { .. } => None,
        }
    }
}

/// Why a server refused a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RefusalCode {
    WrongVersion,
    UnknownEnvironment,
    InvalidSettings,
    BatchTooLarge,
    ServerFull,
    InvalidRequest,
    UnknownSetting,
    WrongSettingType,
    WrongEnvironmentVersion,
    Idle,
    LoginRequired,
    LoginRefused,
    UserLimit,
    Unknown(u32),
}

/// Validates environment 0's spaces and checks that they match `E::Action` and `E::Observation`.
pub(crate) fn validate_env_spaces<E: Environment>(
    env: &E,
) -> Result<(ObservationSpace, ActionSpace), BatchCreateError> {
    let action_space = env.action_space();
    action_space
        .validate()
        .map_err(BatchCreateError::InvalidSpace)?;
    if !E::Action::matches(&action_space) {
        return Err(BatchCreateError::ActionSpaceMismatch);
    }

    let observation_space = env.observation_space();
    observation_space
        .validate()
        .map_err(BatchCreateError::InvalidSpace)?;
    let part_spaces: Vec<Space> = observation_space
        .parts
        .iter()
        .map(|part| part.space.clone())
        .collect();
    if !E::Observation::matches(&part_spaces) {
        return Err(BatchCreateError::ObservationSpaceMismatch);
    }

    Ok((observation_space, action_space))
}

/// Checks that `actions` matches `action_space` and `env_count`, with every discrete action below
/// its limit and every continuous value finite.
pub(crate) fn validate_actions(
    actions: Actions<'_>,
    env_count: usize,
    action_space: &ActionSpace,
) -> Result<(), BatchError> {
    match (action_space, actions) {
        (ActionSpace::Discrete(limit), Actions::Discrete(values)) => {
            if values.len() != env_count {
                return Err(BatchError::WrongActionCount {
                    expected: env_count,
                    got: values.len(),
                });
            }
            for (index, &action) in values.iter().enumerate() {
                if action >= *limit {
                    return Err(BatchError::InvalidAction { index, action });
                }
            }
            Ok(())
        }
        (ActionSpace::Continuous { low, .. }, Actions::Continuous(values)) => {
            let dim = low.len();
            let expected = env_count * dim;
            if values.len() != expected {
                return Err(BatchError::WrongActionCount {
                    expected,
                    got: values.len(),
                });
            }
            if let Some(pos) = values.iter().position(|value| !value.is_finite()) {
                return Err(BatchError::NonFiniteAction { index: pos / dim });
            }
            Ok(())
        }
        _ => Err(BatchError::WrongActionKind),
    }
}

/// Returns the bytes that a [`BatchEnv`] of `count` environments like `first` holds.
pub(crate) fn batch_memory<E: Environment>(
    first: &E,
    count: usize,
    observation_space: &ObservationSpace,
    action_space: &ActionSpace,
) -> u64 {
    let env_bytes = (std::mem::size_of::<E>() as u64).saturating_add(first.heap_size() as u64);
    let obs_row_bytes: u64 = observation_space.parts.iter().fold(0u64, |acc, part| {
        let elem_size = match part.space {
            Space::Real { .. } => std::mem::size_of::<f32>(),
            Space::Byte { .. } => std::mem::size_of::<u8>(),
            Space::Discrete(_) => std::mem::size_of::<u32>(),
        };
        let part_bytes = (part.space.len() as u64).saturating_mul(elem_size as u64);
        acc.saturating_add(part_bytes)
    });
    let action_row_bytes = match action_space {
        ActionSpace::Discrete(_) => 0,
        ActionSpace::Continuous { .. } => {
            (action_space.len() as u64).saturating_mul(std::mem::size_of::<f32>() as u64)
        }
    };
    let per_env_vecs = (std::mem::size_of::<f32>()
        + std::mem::size_of::<bool>()
        + std::mem::size_of::<bool>()
        + std::mem::size_of::<f64>()
        + std::mem::size_of::<u32>()
        + std::mem::size_of::<usize>()
        + std::mem::size_of::<f32>()
        + std::mem::size_of::<u32>()) as u64;
    let per_env = env_bytes
        .saturating_add(obs_row_bytes.saturating_mul(2))
        .saturating_add(action_row_bytes)
        .saturating_add(per_env_vecs);
    (count as u64).saturating_mul(per_env)
}

impl<E: Environment> BatchEnv<E> {
    /// Creates a new batch from `envs` and resets every environment without a seed.
    /// `autoreset` chooses when a finished environment restarts.
    /// Fails if `envs` is empty, if environment 0's spaces are invalid or do not match `E::Action`
    /// and `E::Observation`, or if any later environment has different spaces from environment 0.
    pub fn new(envs: Vec<E>, autoreset: Autoreset) -> Result<Self, BatchCreateError> {
        if envs.is_empty() {
            return Err(BatchCreateError::Empty);
        }

        let (observation_space, action_space) = validate_env_spaces(&envs[0])?;

        for (index, env) in envs.iter().enumerate().skip(1) {
            if env.action_space() != action_space || env.observation_space() != observation_space {
                return Err(BatchCreateError::MismatchedSpaces { index });
            }
        }

        let count = envs.len();
        let obs_lens: Vec<usize> = observation_space
            .parts
            .iter()
            .map(|part| part.space.len())
            .collect();
        let observations = E::Observation::store(count, &observation_space.parts);
        let mut final_observations = E::Observation::store(count, &observation_space.parts);
        E::Observation::clear(&mut final_observations);
        let action_buffer = E::Action::buffer(count, &action_space);

        let mut batch = BatchEnv {
            envs,
            autoreset,
            observation_space,
            action_space,
            env: None,
            obs_lens,
            action_buffer,
            observations,
            rewards: vec![0.0; count],
            terminated: vec![false; count],
            truncated: vec![false; count],
            episode_returns: vec![0.0; count],
            episode_lengths: vec![0; count],
            final_indices: Vec::with_capacity(count),
            final_observations,
            final_returns: Vec::with_capacity(count),
            final_lengths: Vec::with_capacity(count),
        };
        batch.reset_all(None);
        Ok(batch)
    }

    pub(crate) fn with_env(mut self, env: EnvDescription) -> Self {
        self.env = Some(env);
        self
    }

    fn reset_all(&mut self, seed: Option<u64>) -> Observations<'_> {
        // Draw seeds from one generator instead of using `seed + index`,
        // because batches with neighbouring seeds would share most of their episodes.
        let mut seeds = seed.map(Xoshiro256PlusPlus::seed_from_u64);
        for (i, env) in self.envs.iter_mut().enumerate() {
            let obs_row = E::Observation::row(&mut self.observations, &self.obs_lens, i);
            env.reset_into(seeds.as_mut().map(|rng| rng.random()), obs_row);
        }
        // Otherwise `NextStep` would restart these environments again on the next step.
        self.terminated.fill(false);
        self.truncated.fill(false);
        self.episode_returns.fill(0.0);
        self.episode_lengths.fill(0);
        Observations::new(&self.observation_space, &self.observations)
    }
}

impl<E: Environment> Batch for BatchEnv<E> {
    fn env_count(&self) -> usize {
        self.envs.len()
    }

    fn observation_space(&self) -> &ObservationSpace {
        &self.observation_space
    }

    fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }

    fn env(&self) -> Option<&EnvDescription> {
        self.env.as_ref()
    }

    fn reset(&mut self, seed: Option<u64>) -> Result<Observations<'_>, BatchError> {
        Ok(self.reset_all(seed))
    }

    fn step(&mut self, actions: Actions<'_>) -> Result<BatchStep<'_>, BatchError> {
        validate_actions(actions, self.envs.len(), &self.action_space)?;

        let prepared = E::Action::prepare(actions, &self.action_space, &mut self.action_buffer);
        let action_len = self.action_space.len();

        self.final_indices.clear();
        E::Observation::clear(&mut self.final_observations);
        self.final_returns.clear();
        self.final_lengths.clear();

        for (i, env) in self.envs.iter_mut().enumerate() {
            let obs_row = E::Observation::row(&mut self.observations, &self.obs_lens, i);

            if self.autoreset == Autoreset::NextStep && (self.terminated[i] || self.truncated[i]) {
                env.reset_into(None, obs_row);
                self.rewards[i] = 0.0;
                self.terminated[i] = false;
                self.truncated[i] = false;
                continue;
            }

            let action = E::Action::get(prepared, action_len, i);
            let outcome = env.step_into(action, obs_row).unwrap_or_else(|err| {
                panic!(
                    "environment {i} ({}) refused an action allowed by its action_space: {err}",
                    std::any::type_name::<E>()
                )
            });

            self.rewards[i] = outcome.reward;
            self.terminated[i] = outcome.terminated;
            self.truncated[i] = outcome.truncated;
            self.episode_returns[i] += f64::from(outcome.reward);
            self.episode_lengths[i] = self.episode_lengths[i].saturating_add(1);

            if outcome.terminated || outcome.truncated {
                self.final_indices.push(i);
                E::Observation::push(
                    &mut self.final_observations,
                    &self.observations,
                    &self.obs_lens,
                    i,
                );
                self.final_returns.push(self.episode_returns[i] as f32);
                self.final_lengths.push(self.episode_lengths[i]);
                self.episode_returns[i] = 0.0;
                self.episode_lengths[i] = 0;
                if self.autoreset == Autoreset::SameStep {
                    let obs_row = E::Observation::row(&mut self.observations, &self.obs_lens, i);
                    env.reset_into(None, obs_row);
                }
            }
        }

        Ok(BatchStep {
            observations: Observations::new(&self.observation_space, &self.observations),
            rewards: &self.rewards,
            terminated: &self.terminated,
            truncated: &self.truncated,
            final_indices: &self.final_indices,
            final_observations: Observations::new(
                &self.observation_space,
                &self.final_observations,
            ),
            final_returns: &self.final_returns,
            final_lengths: &self.final_lengths,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        environment::{StepError, StepOutcome},
        layout::{Array, Continuous, Discrete, Dynamic, DynamicAction, DynamicRow, PartMut},
    };
    use crate::envs::{
        cartpole::CartPole,
        gridworld::{GridWorld, GridWorldConfig},
        pong::Pong,
    };

    struct StubEnv {
        action_space: ActionSpace,
        obs_space: ObservationSpace,
        reset_value: f32,
        step_value: f32,
        outcome: Result<StepOutcome, StepError>,
    }

    impl StubEnv {
        fn simple(low: f32, high: f32) -> Self {
            StubEnv {
                action_space: ActionSpace::Discrete(2),
                obs_space: ObservationSpace::single(
                    "state",
                    Space::Real {
                        shape: vec![2],
                        low: vec![low, low],
                        high: vec![high, high],
                        labels: vec!["a".to_string(), "b".to_string()],
                    },
                ),
                reset_value: 0.0,
                step_value: 1.0,
                outcome: Ok(StepOutcome {
                    reward: 1.0,
                    terminated: false,
                    truncated: false,
                }),
            }
        }
    }

    impl Environment for StubEnv {
        type Action = Discrete;
        type Observation = Array<f32>;

        fn action_space(&self) -> ActionSpace {
            self.action_space.clone()
        }

        fn observation_space(&self) -> ObservationSpace {
            self.obs_space.clone()
        }

        fn reset_into(&mut self, _seed: Option<u64>, observation: &mut [f32]) {
            observation.fill(self.reset_value);
        }

        fn step_into(
            &mut self,
            _action: u32,
            observation: &mut [f32],
        ) -> Result<StepOutcome, StepError> {
            let outcome = self.outcome?;
            observation.fill(self.step_value);
            Ok(outcome)
        }
    }

    struct MixedStubEnv {
        limit: u32,
        step: u32,
        seed_tag: u8,
        done: bool,
    }

    impl MixedStubEnv {
        fn new(limit: u32) -> Self {
            MixedStubEnv {
                limit,
                step: 0,
                seed_tag: 0,
                done: false,
            }
        }

        fn write(&self, (image, dir, state): (&mut [u8], &mut u32, &mut [f32])) {
            image[0] = self.seed_tag;
            image[1] = self.step as u8;
            image[2] = self.seed_tag.wrapping_add(self.step as u8);
            *dir = self.step % 4;
            state[0] = self.step as f32 * 0.5;
            state[1] = -(self.step as f32);
        }
    }

    impl Environment for MixedStubEnv {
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
                        shape: vec![1, 3],
                        low: vec![0],
                        high: vec![255],
                    },
                ),
                ("dir", Space::Discrete(4)),
                (
                    "state",
                    Space::Real {
                        shape: vec![2],
                        low: vec![0.0, -100.0],
                        high: vec![100.0, 0.0],
                        labels: vec!["pos".to_string(), "neg".to_string()],
                    },
                ),
            ])
        }

        fn reset_into(&mut self, seed: Option<u64>, obs: (&mut [u8], &mut u32, &mut [f32])) {
            if let Some(seed) = seed {
                self.seed_tag = (seed % 200) as u8;
            }
            self.step = 0;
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
            let terminated = self.step >= self.limit;
            self.done = terminated;
            self.write(obs);
            Ok(StepOutcome {
                reward: (action as f32) + 0.25,
                terminated,
                truncated: false,
            })
        }
    }

    struct ContinuousStubEnv {
        limit: u32,
        step: u32,
        x: f32,
        y: f32,
        done: bool,
    }

    impl ContinuousStubEnv {
        fn new(limit: u32) -> Self {
            ContinuousStubEnv {
                limit,
                step: 0,
                x: 0.0,
                y: 0.0,
                done: false,
            }
        }
    }

    impl Environment for ContinuousStubEnv {
        type Action = Continuous;
        type Observation = Array<f32>;

        fn action_space(&self) -> ActionSpace {
            ActionSpace::Continuous {
                low: vec![-1.0, -2.0],
                high: vec![1.0, 3.0],
                labels: vec!["dx".to_string(), "dy".to_string()],
            }
        }

        fn observation_space(&self) -> ObservationSpace {
            ObservationSpace::single(
                "state",
                Space::Real {
                    shape: vec![2],
                    low: vec![-100.0, -100.0],
                    high: vec![100.0, 100.0],
                    labels: vec!["x".to_string(), "y".to_string()],
                },
            )
        }

        fn reset_into(&mut self, seed: Option<u64>, observation: &mut [f32]) {
            self.x = seed.map_or(0.0, |s| (s % 7) as f32);
            self.y = 0.0;
            self.step = 0;
            self.done = false;
            observation.copy_from_slice(&[self.x, self.y]);
        }

        fn step_into(
            &mut self,
            action: &[f32],
            observation: &mut [f32],
        ) -> Result<StepOutcome, StepError> {
            if self.done {
                return Err(StepError::EpisodeEnded);
            }
            if action.len() != 2 || action.iter().any(|v| !v.is_finite()) {
                return Err(StepError::InvalidAction);
            }
            self.step += 1;
            self.x += action[0];
            self.y += action[1];
            let truncated = self.step >= self.limit;
            self.done = truncated;
            observation.copy_from_slice(&[self.x, self.y]);
            Ok(StepOutcome {
                reward: action[0] + action[1],
                terminated: false,
                truncated,
            })
        }
    }

    fn check_matches_single<E, F>(autoreset: Autoreset, make_env: F)
    where
        E: Environment<Action = Discrete, Observation = Array<f32>>,
        F: Fn() -> E,
    {
        const COUNT: usize = 5;
        const SEED: u64 = 42;
        const STEPS: usize = 2000;

        let mut batch = BatchEnv::new((0..COUNT).map(|_| make_env()).collect(), autoreset).unwrap();
        let mut singles: Vec<E> = (0..COUNT).map(|_| make_env()).collect();
        let &ActionSpace::Discrete(num_actions) = batch.action_space() else {
            panic!("expected discrete action space");
        };
        let obs_len = batch.observation_space().parts[0].space.len();

        let mut seed_rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
        let expected_init: Vec<f32> = singles
            .iter_mut()
            .flat_map(|env| env.reset(Some(seed_rng.random())))
            .collect();
        assert_eq!(
            batch.reset(Some(SEED)).unwrap().f32("state"),
            expected_init.as_slice()
        );

        let mut restarting = [false; COUNT];
        let mut running_returns = [0.0f64; COUNT];
        let mut running_lengths = [0u32; COUNT];
        let mut saw_partial_finish = false;
        let mut saw_no_finish = false;

        for step_idx in 0..STEPS {
            let actions: Vec<u32> = (0..COUNT)
                .map(|env_idx| (((step_idx % 2) * 3 + env_idx) as u32) % num_actions)
                .collect();

            let mut expected_obs = Vec::with_capacity(COUNT * obs_len);
            let mut expected_rewards = Vec::with_capacity(COUNT);
            let mut expected_terminated = Vec::with_capacity(COUNT);
            let mut expected_truncated = Vec::with_capacity(COUNT);
            let mut expected_final_indices = Vec::new();
            let mut expected_final_obs = Vec::new();
            let mut expected_final_returns = Vec::new();
            let mut expected_final_lengths = Vec::new();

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
                running_returns[env_idx] += f64::from(res.reward);
                running_lengths[env_idx] += 1;

                if res.terminated || res.truncated {
                    expected_final_indices.push(env_idx);
                    expected_final_obs.extend_from_slice(&res.observation);
                    expected_final_returns.push(running_returns[env_idx] as f32);
                    expected_final_lengths.push(running_lengths[env_idx]);
                    running_returns[env_idx] = 0.0;
                    running_lengths[env_idx] = 0;
                    if autoreset == Autoreset::SameStep {
                        expected_obs.extend_from_slice(&env.reset(None));
                        continue;
                    }
                    restarting[env_idx] = true;
                }
                expected_obs.extend_from_slice(&res.observation);
            }

            let step = batch.step(Actions::Discrete(&actions)).unwrap();
            assert_eq!(step.observations.f32("state"), expected_obs.as_slice());
            assert_eq!(step.rewards, expected_rewards.as_slice());
            assert_eq!(step.terminated, expected_terminated.as_slice());
            assert_eq!(step.truncated, expected_truncated.as_slice());
            assert_eq!(step.final_indices, expected_final_indices.as_slice());
            assert_eq!(
                step.final_observations.f32("state"),
                expected_final_obs.as_slice()
            );
            assert_eq!(step.final_returns, expected_final_returns.as_slice());
            assert_eq!(step.final_lengths, expected_final_lengths.as_slice());

            if step.final_indices.is_empty() {
                saw_no_finish = true;
            } else if step.final_indices.len() < COUNT {
                saw_partial_finish = true;
            }
        }

        let expected_restart: Vec<f32> =
            singles.iter_mut().flat_map(|env| env.reset(None)).collect();
        assert_eq!(
            batch.reset(None).unwrap().f32("state"),
            expected_restart.as_slice()
        );

        assert!(saw_partial_finish, "expected at least one partial finish");
        assert!(saw_no_finish, "expected at least one step with no finish");
    }

    #[test]
    fn test_matches_single_environments() {
        for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
            check_matches_single(autoreset, || {
                GridWorld::new(GridWorldConfig {
                    grid_size: (3, 3),
                    start_pos: (0, 0),
                    goal_pos: Some((2, 2)),
                    max_steps: 12,
                    ..Default::default()
                })
                .unwrap()
            });
            check_matches_single(autoreset, CartPole::default);
            check_matches_single(autoreset, Pong::default);
        }
    }

    #[test]
    fn test_mixed_parts_batch_in_both_modes() {
        for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
            let mut batch =
                BatchEnv::new(vec![MixedStubEnv::new(2), MixedStubEnv::new(3)], autoreset).unwrap();
            let mut singles = vec![MixedStubEnv::new(2), MixedStubEnv::new(3)];

            let mut seed_rng = Xoshiro256PlusPlus::seed_from_u64(19);
            let mut expected_img = Vec::new();
            let mut expected_dir = Vec::new();
            let mut expected_state = Vec::new();
            for env in &mut singles {
                let (img, dir, state) = env.reset(Some(seed_rng.random()));
                expected_img.extend_from_slice(&img);
                expected_dir.extend_from_slice(&dir);
                expected_state.extend_from_slice(&state);
            }
            let init = batch.reset(Some(19)).unwrap();
            assert_eq!(init.u8("image"), expected_img.as_slice());
            assert_eq!(init.discrete("dir"), expected_dir.as_slice());
            assert_eq!(init.f32("state"), expected_state.as_slice());

            let mut restarting = [false; 2];
            let mut totals = [0.0f64; 2];
            let mut lengths = [0u32; 2];
            let mut finished_episodes = 0usize;

            for step_idx in 0..12 {
                let actions = [(step_idx % 3) as u32, ((step_idx + 1) % 3) as u32];
                let mut exp_img = Vec::new();
                let mut exp_dir = Vec::new();
                let mut exp_state = Vec::new();
                let mut exp_final_indices = Vec::new();
                let mut exp_final_img = Vec::new();
                let mut exp_final_dir = Vec::new();
                let mut exp_final_state = Vec::new();
                let mut exp_final_returns = Vec::new();
                let mut exp_final_lengths = Vec::new();

                for (i, (env, &action)) in singles.iter_mut().zip(&actions).enumerate() {
                    if std::mem::take(&mut restarting[i]) {
                        let (img, dir, state) = env.reset(None);
                        exp_img.extend_from_slice(&img);
                        exp_dir.extend_from_slice(&dir);
                        exp_state.extend_from_slice(&state);
                        continue;
                    }
                    let res = env.step(action).unwrap();
                    totals[i] += f64::from(res.reward);
                    lengths[i] += 1;
                    if res.terminated || res.truncated {
                        finished_episodes += 1;
                        exp_final_indices.push(i);
                        exp_final_img.extend_from_slice(&res.observation.0);
                        exp_final_dir.extend_from_slice(&res.observation.1);
                        exp_final_state.extend_from_slice(&res.observation.2);
                        exp_final_returns.push(totals[i] as f32);
                        exp_final_lengths.push(lengths[i]);
                        totals[i] = 0.0;
                        lengths[i] = 0;
                        if autoreset == Autoreset::SameStep {
                            let (img, dir, state) = env.reset(None);
                            exp_img.extend_from_slice(&img);
                            exp_dir.extend_from_slice(&dir);
                            exp_state.extend_from_slice(&state);
                            continue;
                        }
                        restarting[i] = true;
                    }
                    exp_img.extend_from_slice(&res.observation.0);
                    exp_dir.extend_from_slice(&res.observation.1);
                    exp_state.extend_from_slice(&res.observation.2);
                }

                let step = batch.step(Actions::Discrete(&actions)).unwrap();
                assert_eq!(step.observations.u8("image"), exp_img.as_slice());
                assert_eq!(step.observations.discrete("dir"), exp_dir.as_slice());
                assert_eq!(step.observations.f32("state"), exp_state.as_slice());
                assert_eq!(step.final_indices, exp_final_indices.as_slice());
                assert_eq!(
                    step.final_observations.u8("image"),
                    exp_final_img.as_slice()
                );
                assert_eq!(
                    step.final_observations.discrete("dir"),
                    exp_final_dir.as_slice()
                );
                assert_eq!(
                    step.final_observations.f32("state"),
                    exp_final_state.as_slice()
                );
                assert_eq!(step.final_returns, exp_final_returns.as_slice());
                assert_eq!(step.final_lengths, exp_final_lengths.as_slice());
            }

            assert!(finished_episodes >= 6);
        }
    }

    #[test]
    fn test_continuous_actions_clamping_and_errors() {
        for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
            let mut batch = BatchEnv::new(
                vec![ContinuousStubEnv::new(2), ContinuousStubEnv::new(3)],
                autoreset,
            )
            .unwrap();
            batch.reset(Some(5)).unwrap();
            let init = batch.reset(Some(5)).unwrap().f32("state").to_vec();

            // Wrong kind and wrong value count fail without moving the batch.
            assert_eq!(
                batch.step(Actions::Discrete(&[0, 1])),
                Err(BatchError::WrongActionKind)
            );
            assert_eq!(
                batch.step(Actions::Continuous(&[0.0, 0.0, 0.0])),
                Err(BatchError::WrongActionCount {
                    expected: 4,
                    got: 3,
                })
            );
            // Non-finite action in environment 1 fails and changes nothing.
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert_eq!(
                    batch.step(Actions::Continuous(&[0.5, 0.5, 0.0, bad])),
                    Err(BatchError::NonFiniteAction { index: 1 })
                );
            }

            // Finite out-of-bounds actions are clamped to [-1, 1] x [-2, 3].
            let step1 = batch
                .step(Actions::Continuous(&[5.0, -9.0, -4.0, 10.0]))
                .unwrap();
            assert_eq!(
                step1.observations.f32("state"),
                &[init[0] + 1.0, init[1] - 2.0, init[2] - 1.0, init[3] + 3.0]
            );
            assert_eq!(step1.rewards, &[-1.0, 2.0]);
            assert_eq!(step1.final_indices, &[]);

            // Step 2 finishes env 0 (length 2, return -1.0 + 0.5 = -0.5).
            let step2 = batch
                .step(Actions::Continuous(&[0.5, 0.0, 0.25, 0.25]))
                .unwrap();
            assert_eq!(step2.final_indices, &[0]);
            assert_eq!(step2.final_returns, &[-0.5]);
            assert_eq!(step2.final_lengths, &[2]);
            assert_eq!(
                step2.final_observations.f32("state"),
                &[init[0] + 1.5, init[1] - 2.0]
            );
            if autoreset == Autoreset::SameStep {
                assert_eq!(&step2.observations.f32("state")[0..2], &[0.0, 0.0]);
            } else {
                assert_eq!(
                    &step2.observations.f32("state")[0..2],
                    &[init[0] + 1.5, init[1] - 2.0]
                );
            }

            // Step 3 finishes env 1 (length 3, return 2.0 + 0.5 + 1.0 = 3.5).
            // In NextStep mode, env 0 restarts here and counts towards neither return nor length.
            let step3 = batch
                .step(Actions::Continuous(&[0.5, 0.5, 0.5, 0.5]))
                .unwrap();
            assert_eq!(step3.final_indices, &[1]);
            assert_eq!(step3.final_returns, &[3.5]);
            assert_eq!(step3.final_lengths, &[3]);
            if autoreset == Autoreset::NextStep {
                assert_eq!(step3.rewards[0], 0.0);
                // Env 0 now needs 2 more steps to finish, not 1.
                let step4 = batch
                    .step(Actions::Continuous(&[0.25, 0.25, 0.0, 0.0]))
                    .unwrap();
                assert_eq!(step4.final_indices, &[]);
                let step5 = batch
                    .step(Actions::Continuous(&[0.5, 0.25, 0.0, 0.0]))
                    .unwrap();
                assert_eq!(step5.final_indices, &[0]);
                assert_eq!(step5.final_returns, &[1.25]);
                assert_eq!(step5.final_lengths, &[2]);
            }
        }
    }

    #[test]
    fn test_reset_clears_running_episode_totals() {
        let mut batch = BatchEnv::new(vec![MixedStubEnv::new(3)], Autoreset::SameStep).unwrap();
        batch.reset(Some(1)).unwrap();
        // Take 2 steps (rewards 1.25 and 2.25), then reset before finishing.
        batch.step(Actions::Discrete(&[1])).unwrap();
        batch.step(Actions::Discrete(&[2])).unwrap();
        batch.reset(Some(2)).unwrap();

        // A fresh 3-step episode must not include the rewards or steps from before reset.
        batch.step(Actions::Discrete(&[0])).unwrap();
        batch.step(Actions::Discrete(&[0])).unwrap();
        let last = batch.step(Actions::Discrete(&[0])).unwrap();
        assert_eq!(last.final_indices, &[0]);
        assert_eq!(last.final_returns, &[0.75]);
        assert_eq!(last.final_lengths, &[3]);
    }

    #[test]
    fn test_same_seed_repeats_batch() {
        const COUNT: usize = 4;
        let mut used = BatchEnv::new(
            (0..COUNT).map(|_| Pong::default()).collect(),
            Autoreset::SameStep,
        )
        .unwrap();
        used.reset(Some(99)).unwrap();
        for step_idx in 0..25 {
            let actions: Vec<u32> = (0..COUNT).map(|i| ((step_idx + i) % 3) as u32).collect();
            used.step(Actions::Discrete(&actions)).unwrap();
        }

        let mut fresh = BatchEnv::new(
            (0..COUNT).map(|_| Pong::default()).collect(),
            Autoreset::SameStep,
        )
        .unwrap();

        assert_eq!(used.reset(Some(7)).unwrap(), fresh.reset(Some(7)).unwrap());

        for step_idx in 0..500 {
            let actions: Vec<u32> = (0..COUNT)
                .map(|i| ((step_idx * 2 + i) % 3) as u32)
                .collect();
            assert_eq!(
                used.step(Actions::Discrete(&actions)).unwrap(),
                fresh.step(Actions::Discrete(&actions)).unwrap()
            );
        }

        assert_eq!(used.reset(None).unwrap(), fresh.reset(None).unwrap());
    }

    #[test]
    fn test_seeds_give_separate_episodes() {
        const COUNT: usize = 8;
        let mut batch = BatchEnv::new(
            (0..COUNT).map(|_| CartPole::default()).collect(),
            Autoreset::SameStep,
        )
        .unwrap();
        let obs_len = batch.observation_space().parts[0].space.len();

        let rows_zero: Vec<Vec<f32>> = batch
            .reset(Some(0))
            .unwrap()
            .f32("state")
            .chunks_exact(obs_len)
            .map(|row| row.to_vec())
            .collect();
        let rows_one: Vec<Vec<f32>> = batch
            .reset(Some(1))
            .unwrap()
            .f32("state")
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
            (0..COUNT).map(|_| Pong::default()).collect(),
            Autoreset::SameStep,
        )
        .unwrap();
        let mut batch_b = BatchEnv::new(
            (0..COUNT).map(|_| Pong::default()).collect(),
            Autoreset::SameStep,
        )
        .unwrap();

        assert_eq!(
            batch_a.reset(Some(123)).unwrap(),
            batch_b.reset(Some(123)).unwrap()
        );

        assert_eq!(
            batch_a.step(Actions::Continuous(&[0.0; COUNT])),
            Err(BatchError::WrongActionKind)
        );
        assert_eq!(
            batch_a.step(Actions::Discrete(&[0, 1, 2])),
            Err(BatchError::WrongActionCount {
                expected: COUNT,
                got: 3,
            })
        );
        assert_eq!(
            batch_a.step(Actions::Discrete(&[0, 1, 2, 0, 1])),
            Err(BatchError::WrongActionCount {
                expected: COUNT,
                got: 5,
            })
        );
        assert_eq!(
            batch_a.step(Actions::Discrete(&[0, 1, 2, 3])),
            Err(BatchError::InvalidAction {
                index: 3,
                action: 3,
            })
        );

        for step_idx in 0..300 {
            let actions: Vec<u32> = (0..COUNT)
                .map(|i| ((step_idx + i * 2) % 3) as u32)
                .collect();
            assert_eq!(
                batch_a.step(Actions::Discrete(&actions)).unwrap(),
                batch_b.step(Actions::Discrete(&actions)).unwrap()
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

        let mut batch = BatchEnv::new(vec![stub], Autoreset::SameStep).unwrap();
        let step = batch.step(Actions::Discrete(&[0])).unwrap();

        assert_eq!(step.rewards, &[3.5]);
        assert_eq!(step.terminated, &[true]);
        assert_eq!(step.truncated, &[true]);
        assert_eq!(step.final_indices, &[0]);
        assert_eq!(step.final_observations.f32("state"), &[7.0, 7.0]);
        assert_eq!(step.observations.f32("state"), &[2.0, 2.0]);
        assert_ne!(step.final_observations, step.observations);
        assert_eq!(step.final_returns, &[3.5]);
        assert_eq!(step.final_lengths, &[1]);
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
        let space = stub.observation_space();
        let mut batch = BatchEnv::new(vec![stub], Autoreset::NextStep).unwrap();

        let obs_finished = vec![7.0f32, 7.0];
        let obs_restarted = vec![2.0f32, 2.0];
        let empty_finals: Vec<f32> = vec![];

        let finished = BatchStep {
            observations: Observations::new(&space, &obs_finished),
            rewards: &[3.5],
            terminated: &[false],
            truncated: &[true],
            final_indices: &[0],
            final_observations: Observations::new(&space, &obs_finished),
            final_returns: &[3.5],
            final_lengths: &[1],
        };
        let restarted = BatchStep {
            observations: Observations::new(&space, &obs_restarted),
            rewards: &[0.0],
            terminated: &[false],
            truncated: &[false],
            final_indices: &[],
            final_observations: Observations::new(&space, &empty_finals),
            final_returns: &[],
            final_lengths: &[],
        };

        assert_eq!(batch.step(Actions::Discrete(&[0])).unwrap(), finished);
        // The restart ignores its action, but an invalid one still fails and leaves the restart due.
        assert_eq!(
            batch.step(Actions::Discrete(&[2])),
            Err(BatchError::InvalidAction {
                index: 0,
                action: 2,
            })
        );
        assert_eq!(batch.step(Actions::Discrete(&[0])).unwrap(), restarted);

        // A reset in between takes the place of the restart, so the next step is an ordinary one.
        assert_eq!(batch.step(Actions::Discrete(&[0])).unwrap(), finished);
        assert_eq!(batch.reset(None).unwrap().f32("state"), &[2.0, 2.0]);
        assert_eq!(batch.step(Actions::Discrete(&[0])).unwrap(), finished);
    }

    #[test]
    fn test_new_rejects_bad_batches() {
        assert_eq!(
            BatchEnv::<StubEnv>::new(vec![], Autoreset::SameStep).err(),
            Some(BatchCreateError::Empty)
        );

        // Invalid action space.
        let mut bad_action = StubEnv::simple(0.0, 1.0);
        bad_action.action_space = ActionSpace::Discrete(0);
        assert!(matches!(
            BatchEnv::new(vec![bad_action], Autoreset::SameStep).err(),
            Some(BatchCreateError::InvalidSpace(_))
        ));

        // Invalid observation space.
        let mut bad_obs = StubEnv::simple(0.0, 1.0);
        bad_obs.obs_space = ObservationSpace { parts: vec![] };
        assert!(matches!(
            BatchEnv::new(vec![bad_obs], Autoreset::SameStep).err(),
            Some(BatchCreateError::InvalidSpace(_))
        ));

        // Action space does not match E::Action = Discrete.
        let mut wrong_action_type = StubEnv::simple(0.0, 1.0);
        wrong_action_type.action_space = ActionSpace::Continuous {
            low: vec![-1.0],
            high: vec![1.0],
            labels: vec!["a".to_string()],
        };
        assert_eq!(
            BatchEnv::new(vec![wrong_action_type], Autoreset::SameStep).err(),
            Some(BatchCreateError::ActionSpaceMismatch)
        );

        // Observation space does not match E::Observation = Array<f32>.
        let mut wrong_obs_kind = StubEnv::simple(0.0, 1.0);
        wrong_obs_kind.obs_space = ObservationSpace::single(
            "state",
            Space::Byte {
                shape: vec![2],
                low: vec![0],
                high: vec![255],
            },
        );
        assert_eq!(
            BatchEnv::new(vec![wrong_obs_kind], Autoreset::SameStep).err(),
            Some(BatchCreateError::ObservationSpaceMismatch)
        );

        let mut wrong_obs_count = StubEnv::simple(0.0, 1.0);
        wrong_obs_count.obs_space = ObservationSpace::new([
            (
                "a",
                Space::Real {
                    shape: vec![1],
                    low: vec![0.0],
                    high: vec![1.0],
                    labels: vec![],
                },
            ),
            (
                "b",
                Space::Real {
                    shape: vec![1],
                    low: vec![0.0],
                    high: vec![1.0],
                    labels: vec![],
                },
            ),
        ]);
        assert_eq!(
            BatchEnv::new(vec![wrong_obs_count], Autoreset::SameStep).err(),
            Some(BatchCreateError::ObservationSpaceMismatch)
        );

        // Mismatched spaces between environments in the same batch.
        let other_bounds = StubEnv::simple(0.0, 2.0);
        let mut other_actions = StubEnv::simple(0.0, 1.0);
        other_actions.action_space = ActionSpace::Discrete(3);
        let mut other_shape = StubEnv::simple(0.0, 1.0);
        other_shape.obs_space = ObservationSpace::single(
            "state",
            Space::Real {
                shape: vec![3],
                low: vec![0.0],
                high: vec![1.0],
                labels: vec![],
            },
        );
        for other in [other_bounds, other_actions, other_shape] {
            assert_eq!(
                BatchEnv::new(vec![StubEnv::simple(0.0, 1.0), other], Autoreset::SameStep).err(),
                Some(BatchCreateError::MismatchedSpaces { index: 1 })
            );
        }
    }

    #[test]
    #[should_panic(expected = "refused an action allowed by its action_space")]
    fn test_refused_action_panics() {
        let mut stub = StubEnv::simple(0.0, 1.0);
        stub.outcome = Err(StepError::InvalidAction);
        let mut batch = BatchEnv::new(vec![stub], Autoreset::SameStep).unwrap();
        let _ = batch.step(Actions::Discrete(&[0]));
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

        let failed = BatchError::EnvironmentFailed {
            message: "environment failed during step".to_string(),
        };
        assert_eq!(failed.to_string(), "environment failed during step");
        assert!(failed.source().is_none());
    }

    struct RandomTwoPartCore {
        rng: Xoshiro256PlusPlus,
        cells: [u8; 3],
        phase: u32,
        steps: u32,
        limit: u32,
        done: bool,
    }

    impl RandomTwoPartCore {
        fn new() -> Self {
            let mut core = RandomTwoPartCore {
                rng: Xoshiro256PlusPlus::seed_from_u64(0),
                cells: [0; 3],
                phase: 0,
                steps: 0,
                limit: 3,
                done: false,
            };
            core.reset(Some(0));
            core
        }

        fn action_space() -> ActionSpace {
            ActionSpace::Discrete(3)
        }

        fn observation_space() -> ObservationSpace {
            ObservationSpace::new([
                (
                    "cells",
                    Space::Byte {
                        shape: vec![1, 3],
                        low: vec![0],
                        high: vec![200],
                    },
                ),
                ("phase", Space::Discrete(4)),
            ])
        }

        fn reset(&mut self, seed: Option<u64>) {
            if let Some(seed) = seed {
                self.rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            }
            self.steps = 0;
            self.done = false;
            self.limit = self.rng.random_range(2..=5);
            for cell in &mut self.cells {
                *cell = self.rng.random_range(0..=200);
            }
            self.phase = self.rng.random_range(0..4);
        }

        fn step(&mut self, action: u32) -> Result<StepOutcome, StepError> {
            if self.done {
                return Err(StepError::EpisodeEnded);
            }
            if action >= 3 {
                return Err(StepError::InvalidAction);
            }
            self.steps += 1;
            let noise: u8 = self.rng.random_range(0..=30);
            self.cells[0] = (self.cells[0].wrapping_add(noise).wrapping_add(action as u8)) % 201;
            self.cells[1] = self.rng.random_range(0..=200);
            self.cells[2] = (self.steps as u8) % 201;
            self.phase = (self.phase + action + self.rng.random_range(0..4)) % 4;
            let terminated = self.steps >= self.limit;
            self.done = terminated;
            let reward = action as f32 + self.rng.random_range(0..10) as f32 * 0.25;
            Ok(StepOutcome {
                reward,
                terminated,
                truncated: false,
            })
        }
    }

    struct StaticTwoPart(RandomTwoPartCore);
    struct DynamicTwoPart(RandomTwoPartCore);

    impl Environment for StaticTwoPart {
        type Action = Discrete;
        type Observation = (Array<u8>, Discrete);

        fn action_space(&self) -> ActionSpace {
            RandomTwoPartCore::action_space()
        }

        fn observation_space(&self) -> ObservationSpace {
            RandomTwoPartCore::observation_space()
        }

        fn reset_into(&mut self, seed: Option<u64>, (cells, phase): (&mut [u8], &mut u32)) {
            self.0.reset(seed);
            cells.copy_from_slice(&self.0.cells);
            *phase = self.0.phase;
        }

        fn step_into(
            &mut self,
            action: u32,
            (cells, phase): (&mut [u8], &mut u32),
        ) -> Result<StepOutcome, StepError> {
            let outcome = self.0.step(action)?;
            cells.copy_from_slice(&self.0.cells);
            *phase = self.0.phase;
            Ok(outcome)
        }
    }

    impl DynamicTwoPart {
        fn write(&self, mut obs: DynamicRow<'_>) {
            let PartMut::Byte(cells) = obs.part(0) else {
                panic!("expected byte part");
            };
            cells.copy_from_slice(&self.0.cells);
            let PartMut::Discrete(phase) = obs.part(1) else {
                panic!("expected discrete part");
            };
            *phase = self.0.phase;
        }
    }

    impl Environment for DynamicTwoPart {
        type Action = Dynamic;
        type Observation = Dynamic;

        fn action_space(&self) -> ActionSpace {
            RandomTwoPartCore::action_space()
        }

        fn observation_space(&self) -> ObservationSpace {
            RandomTwoPartCore::observation_space()
        }

        fn reset_into(&mut self, seed: Option<u64>, obs: DynamicRow<'_>) {
            self.0.reset(seed);
            self.write(obs);
        }

        fn step_into(
            &mut self,
            action: DynamicAction<'_>,
            obs: DynamicRow<'_>,
        ) -> Result<StepOutcome, StepError> {
            let DynamicAction::Discrete(action) = action else {
                return Err(StepError::InvalidAction);
            };
            let outcome = self.0.step(action)?;
            self.write(obs);
            Ok(outcome)
        }
    }

    #[test]
    fn test_dynamic_discrete_batch_matches_static() {
        const COUNT: usize = 4;
        for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
            let mut static_batch = BatchEnv::new(
                (0..COUNT)
                    .map(|_| StaticTwoPart(RandomTwoPartCore::new()))
                    .collect(),
                autoreset,
            )
            .unwrap();
            let mut dynamic_batch = BatchEnv::new(
                (0..COUNT)
                    .map(|_| DynamicTwoPart(RandomTwoPartCore::new()))
                    .collect(),
                autoreset,
            )
            .unwrap();

            assert_eq!(
                static_batch.reset(Some(42)).unwrap(),
                dynamic_batch.reset(Some(42)).unwrap()
            );

            let mut total_finished = 0usize;
            let mut saw_partial_finish = false;

            for step_idx in 0..80 {
                let actions: Vec<u32> = (0..COUNT)
                    .map(|i| ((step_idx * 2 + i) % 3) as u32)
                    .collect();
                let static_step = static_batch.step(Actions::Discrete(&actions)).unwrap();
                let dynamic_step = dynamic_batch.step(Actions::Discrete(&actions)).unwrap();
                assert_eq!(static_step, dynamic_step);

                total_finished += static_step.final_indices.len();
                if !static_step.final_indices.is_empty() && static_step.final_indices.len() < COUNT
                {
                    saw_partial_finish = true;
                }
            }

            assert!(saw_partial_finish);
            assert!(total_finished >= 20);
            assert_eq!(
                static_batch.reset(None).unwrap(),
                dynamic_batch.reset(None).unwrap()
            );
        }
    }

    struct RandomContinuousCore {
        rng: Xoshiro256PlusPlus,
        pos: [f32; 2],
        mode: u32,
        last_action: [f32; 2],
        steps: u32,
        limit: u32,
        done: bool,
    }

    impl RandomContinuousCore {
        fn new() -> Self {
            let mut core = RandomContinuousCore {
                rng: Xoshiro256PlusPlus::seed_from_u64(0),
                pos: [0.0; 2],
                mode: 0,
                last_action: [0.0; 2],
                steps: 0,
                limit: 3,
                done: false,
            };
            core.reset(Some(0));
            core
        }

        fn action_space() -> ActionSpace {
            ActionSpace::Continuous {
                low: vec![-1.0, -2.0],
                high: vec![1.0, 3.0],
                labels: vec!["dx".to_string(), "dy".to_string()],
            }
        }

        fn observation_space() -> ObservationSpace {
            ObservationSpace::new([
                (
                    "pos",
                    Space::Real {
                        shape: vec![2],
                        low: vec![-100.0, -100.0],
                        high: vec![100.0, 100.0],
                        labels: vec!["x".to_string(), "y".to_string()],
                    },
                ),
                ("mode", Space::Discrete(4)),
            ])
        }

        fn reset(&mut self, seed: Option<u64>) {
            if let Some(seed) = seed {
                self.rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            }
            self.steps = 0;
            self.done = false;
            self.limit = self.rng.random_range(2..=5);
            self.pos = [
                self.rng.random_range(-5.0..=5.0),
                self.rng.random_range(-5.0..=5.0),
            ];
            self.mode = self.rng.random_range(0..4);
            self.last_action = [0.0; 2];
        }

        fn step(&mut self, action: &[f32]) -> Result<StepOutcome, StepError> {
            if self.done {
                return Err(StepError::EpisodeEnded);
            }
            if action.len() != 2 || action.iter().any(|v| !v.is_finite()) {
                return Err(StepError::InvalidAction);
            }
            self.last_action = [action[0], action[1]];
            self.steps += 1;
            let jitter_x: f32 = self.rng.random_range(-0.5..=0.5);
            let jitter_y: f32 = self.rng.random_range(-0.5..=0.5);
            self.pos[0] = (self.pos[0] + action[0] + jitter_x).clamp(-100.0, 100.0);
            self.pos[1] = (self.pos[1] + action[1] + jitter_y).clamp(-100.0, 100.0);
            self.mode = (self.mode + self.rng.random_range(0..4)) % 4;
            let truncated = self.steps >= self.limit;
            self.done = truncated;
            Ok(StepOutcome {
                reward: action[0] * 2.0 + action[1],
                terminated: false,
                truncated,
            })
        }
    }

    struct StaticContinuous(RandomContinuousCore);
    struct DynamicContinuous(RandomContinuousCore);

    impl Environment for StaticContinuous {
        type Action = Continuous;
        type Observation = (Array<f32>, Discrete);

        fn action_space(&self) -> ActionSpace {
            RandomContinuousCore::action_space()
        }

        fn observation_space(&self) -> ObservationSpace {
            RandomContinuousCore::observation_space()
        }

        fn reset_into(&mut self, seed: Option<u64>, (pos, mode): (&mut [f32], &mut u32)) {
            self.0.reset(seed);
            pos.copy_from_slice(&self.0.pos);
            *mode = self.0.mode;
        }

        fn step_into(
            &mut self,
            action: &[f32],
            (pos, mode): (&mut [f32], &mut u32),
        ) -> Result<StepOutcome, StepError> {
            let outcome = self.0.step(action)?;
            pos.copy_from_slice(&self.0.pos);
            *mode = self.0.mode;
            Ok(outcome)
        }
    }

    impl DynamicContinuous {
        fn write(&self, mut obs: DynamicRow<'_>) {
            let PartMut::Real(pos) = obs.part(0) else {
                panic!("expected real part");
            };
            pos.copy_from_slice(&self.0.pos);
            let PartMut::Discrete(mode) = obs.part(1) else {
                panic!("expected discrete part");
            };
            *mode = self.0.mode;
        }
    }

    impl Environment for DynamicContinuous {
        type Action = Dynamic;
        type Observation = Dynamic;

        fn action_space(&self) -> ActionSpace {
            RandomContinuousCore::action_space()
        }

        fn observation_space(&self) -> ObservationSpace {
            RandomContinuousCore::observation_space()
        }

        fn reset_into(&mut self, seed: Option<u64>, obs: DynamicRow<'_>) {
            self.0.reset(seed);
            self.write(obs);
        }

        fn step_into(
            &mut self,
            action: DynamicAction<'_>,
            obs: DynamicRow<'_>,
        ) -> Result<StepOutcome, StepError> {
            let DynamicAction::Continuous(action) = action else {
                return Err(StepError::InvalidAction);
            };
            let outcome = self.0.step(action)?;
            self.write(obs);
            Ok(outcome)
        }
    }

    #[test]
    fn test_dynamic_continuous_batch_matches_static_and_clamps() {
        const COUNT: usize = 4;
        for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
            let mut static_batch = BatchEnv::new(
                (0..COUNT)
                    .map(|_| StaticContinuous(RandomContinuousCore::new()))
                    .collect(),
                autoreset,
            )
            .unwrap();
            let mut dynamic_batch = BatchEnv::new(
                (0..COUNT)
                    .map(|_| DynamicContinuous(RandomContinuousCore::new()))
                    .collect(),
                autoreset,
            )
            .unwrap();

            assert_eq!(
                static_batch.reset(Some(99)).unwrap(),
                dynamic_batch.reset(Some(99)).unwrap()
            );

            // First step sends values past every bound, checking both batches receive clamped values.
            let past_bounds = [5.0, -9.0, -4.0, 10.0, 2.5, -3.5, -0.5, 4.0];
            let expected_clamped = [[1.0, -2.0], [-1.0, 3.0], [1.0, -2.0], [-0.5, 3.0]];
            assert_eq!(
                static_batch
                    .step(Actions::Continuous(&past_bounds))
                    .unwrap(),
                dynamic_batch
                    .step(Actions::Continuous(&past_bounds))
                    .unwrap()
            );
            for (i, expected) in expected_clamped.iter().enumerate() {
                assert_eq!(static_batch.envs[i].0.last_action, *expected);
                assert_eq!(dynamic_batch.envs[i].0.last_action, *expected);
            }

            let mut total_finished = 0usize;
            let mut saw_partial_finish = false;

            for step_idx in 0..80 {
                let actions: Vec<f32> = (0..COUNT)
                    .flat_map(|i| {
                        let sign = if (step_idx + i) % 2 == 0 { 1.0 } else { -1.0 };
                        [sign * (step_idx % 5) as f32, -sign * ((i + 1) as f32 * 2.0)]
                    })
                    .collect();
                let static_step = static_batch.step(Actions::Continuous(&actions)).unwrap();
                let dynamic_step = dynamic_batch.step(Actions::Continuous(&actions)).unwrap();
                assert_eq!(static_step, dynamic_step);

                total_finished += static_step.final_indices.len();
                if !static_step.final_indices.is_empty() && static_step.final_indices.len() < COUNT
                {
                    saw_partial_finish = true;
                }
            }

            assert!(saw_partial_finish);
            assert!(total_finished >= 20);
            assert_eq!(
                static_batch.reset(None).unwrap(),
                dynamic_batch.reset(None).unwrap()
            );
        }
    }

    #[test]
    fn test_batch_memory_matches_batch_env_capacities() {
        use std::mem::size_of;

        use crate::envs::{
            pendulum::{Pendulum, PendulumConfig},
            pong::PongConfig,
        };

        fn shared_vec_bytes<E: Environment>(batch: &BatchEnv<E>) -> usize {
            batch.envs.capacity() * size_of::<E>()
                + batch.envs.iter().map(Environment::heap_size).sum::<usize>()
                + batch.rewards.capacity() * size_of::<f32>()
                + batch.terminated.capacity() * size_of::<bool>()
                + batch.truncated.capacity() * size_of::<bool>()
                + batch.episode_returns.capacity() * size_of::<f64>()
                + batch.episode_lengths.capacity() * size_of::<u32>()
                + batch.final_indices.capacity() * size_of::<usize>()
                + batch.final_returns.capacity() * size_of::<f32>()
                + batch.final_lengths.capacity() * size_of::<u32>()
        }

        const COUNT: usize = 7;

        // Discrete actions with heap-allocated opponent.
        let pong_batch = BatchEnv::new(
            (0..COUNT)
                .map(|_| Pong::new(PongConfig::default()).unwrap())
                .collect(),
            Autoreset::SameStep,
        )
        .unwrap();
        let pong_actual = shared_vec_bytes(&pong_batch)
            + pong_batch.observations.capacity() * size_of::<f32>()
            + pong_batch.final_observations.capacity() * size_of::<f32>();
        assert_eq!(
            batch_memory(
                &pong_batch.envs[0],
                COUNT,
                pong_batch.observation_space(),
                pong_batch.action_space(),
            ),
            pong_actual as u64
        );

        // Continuous actions (non-empty action buffer).
        let pendulum_batch = BatchEnv::new(
            (0..COUNT)
                .map(|_| Pendulum::new(PendulumConfig::default()).unwrap())
                .collect(),
            Autoreset::SameStep,
        )
        .unwrap();
        let pendulum_actual = shared_vec_bytes(&pendulum_batch)
            + pendulum_batch.action_buffer.capacity() * size_of::<f32>()
            + pendulum_batch.observations.capacity() * size_of::<f32>()
            + pendulum_batch.final_observations.capacity() * size_of::<f32>();
        assert_eq!(
            batch_memory(
                &pendulum_batch.envs[0],
                COUNT,
                pendulum_batch.observation_space(),
                pendulum_batch.action_space(),
            ),
            pendulum_actual as u64
        );

        // Two observation parts (Byte + Discrete) and heap-allocated grid.
        #[cfg(feature = "minigrid")]
        {
            use crate::envs::minigrid::empty::{MiniGridEmpty, MiniGridEmptyConfig};

            let minigrid_batch = BatchEnv::new(
                (0..COUNT)
                    .map(|_| MiniGridEmpty::new(MiniGridEmptyConfig::default()).unwrap())
                    .collect(),
                Autoreset::SameStep,
            )
            .unwrap();
            let minigrid_actual = shared_vec_bytes(&minigrid_batch)
                + minigrid_batch.observations.0.capacity() * size_of::<u8>()
                + minigrid_batch.observations.1.capacity() * size_of::<u32>()
                + minigrid_batch.final_observations.0.capacity() * size_of::<u8>()
                + minigrid_batch.final_observations.1.capacity() * size_of::<u32>();
            assert_eq!(
                batch_memory(
                    &minigrid_batch.envs[0],
                    COUNT,
                    minigrid_batch.observation_space(),
                    minigrid_batch.action_space(),
                ),
                minigrid_actual as u64
            );
        }

        // Huge count saturates instead of wrapping.
        assert_eq!(
            batch_memory(
                &pendulum_batch.envs[0],
                usize::MAX,
                pendulum_batch.observation_space(),
                pendulum_batch.action_space(),
            ),
            u64::MAX
        );
    }
}
