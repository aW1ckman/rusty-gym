use std::fmt;

use crate::core::{
    layout::{ActionKind, Layout},
    spaces::{ActionSpace, ObservationSpace},
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepOutcome {
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StepResult<O> {
    pub observation: O,
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StepError {
    EpisodeEnded,
    InvalidAction,
}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StepError::EpisodeEnded => {
                write!(f, "episode has ended; call `reset` first")
            }
            StepError::InvalidAction => {
                write!(f, "invalid action; choose one that `action_space` allows")
            }
        }
    }
}

impl std::error::Error for StepError {}

pub trait Environment: Send {
    type Action: ActionKind;
    type Observation: Layout;

    /// Returns the actions this environment accepts.
    fn action_space(&self) -> ActionSpace;

    /// Returns the named parts of this environment's observation.
    fn observation_space(&self) -> ObservationSpace;

    /// Returns the most bytes that this environment will ever keep on the heap, such as in a `Vec`
    /// or a `Box`. A server uses it to limit the memory of its batches, so an environment that
    /// leaves it out while storing data there is counted as smaller than it is.
    fn heap_size(&self) -> usize {
        0
    }

    /// Starts a new episode and writes the first observation into `observation`.
    /// `Some(seed)` restarts the random generator so that the episode can be repeated.
    /// `None` carries on with the current generator. Environments without randomness ignore the seed.
    /// Panics if any slice in `observation` has the wrong length.
    fn reset_into(
        &mut self,
        seed: Option<u64>,
        observation: <Self::Observation as Layout>::Row<'_>,
    );

    /// Advances the environment by one step and writes the new observation into `observation`.
    /// Fails if the episode has ended or the action is not in `action_space`.
    /// A failed call changes nothing, including `observation`.
    /// Panics if any slice in `observation` has the wrong length.
    fn step_into(
        &mut self,
        action: <Self::Action as ActionKind>::Value<'_>,
        observation: <Self::Observation as Layout>::Row<'_>,
    ) -> Result<StepOutcome, StepError>;

    /// Starts a new episode and returns the first observation.
    /// `Some(seed)` restarts the random generator so that the episode can be repeated.
    /// `None` carries on with the current generator. Environments without randomness ignore the seed.
    fn reset(&mut self, seed: Option<u64>) -> <Self::Observation as Layout>::Store {
        let space = self.observation_space();
        let lens: Vec<usize> = space.parts.iter().map(|part| part.space.len()).collect();
        let mut observation = Self::Observation::store(1, &space.parts);
        self.reset_into(seed, Self::Observation::row(&mut observation, &lens, 0));
        observation
    }

    /// Advances the environment by one step.
    /// Fails if the episode has ended or the action is not in `action_space`.
    /// A failed call changes nothing.
    fn step(
        &mut self,
        action: <Self::Action as ActionKind>::Value<'_>,
    ) -> Result<StepResult<<Self::Observation as Layout>::Store>, StepError> {
        let space = self.observation_space();
        let lens: Vec<usize> = space.parts.iter().map(|part| part.space.len()).collect();
        let mut observation = Self::Observation::store(1, &space.parts);
        let outcome = self.step_into(action, Self::Observation::row(&mut observation, &lens, 0))?;
        Ok(StepResult {
            observation,
            reward: outcome.reward,
            terminated: outcome.terminated,
            truncated: outcome.truncated,
        })
    }
}
