use std::fmt;

use crate::core::spaces::Space;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepOutcome {
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StepResult {
    pub observation: Vec<f32>,
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepError {
    EpisodeEnded,
    InvalidAction(usize),
}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StepError::EpisodeEnded => {
                write!(f, "episode has ended; call `reset` first")
            }
            StepError::InvalidAction(action) => {
                write!(
                    f,
                    "invalid action {action}; choose one that `action_space` allows"
                )
            }
        }
    }
}

impl std::error::Error for StepError {}

pub trait Environment: Send {
    /// Returns the number of values in an observation.
    fn observation_len(&self) -> usize;

    /// Starts a new episode and writes the first observation into `observation`.
    /// `Some(seed)` restarts the random generator so that the episode can be repeated.
    /// `None` carries on with the current generator. Environments without randomness ignore the seed.
    /// Panics if `observation.len()` differs from `observation_len()`.
    fn reset_into(&mut self, seed: Option<u64>, observation: &mut [f32]);

    /// Advances the environment by one step and writes the new observation into `observation`.
    /// Fails if the episode has ended or the action is not in `action_space`.
    /// A failed call changes nothing, including `observation`.
    /// Panics if `observation.len()` differs from `observation_len()`.
    fn step_into(
        &mut self,
        action: usize,
        observation: &mut [f32],
    ) -> Result<StepOutcome, StepError>;

    /// Starts a new episode and returns the first observation.
    /// `Some(seed)` restarts the random generator so that the episode can be repeated.
    /// `None` carries on with the current generator. Environments without randomness ignore the seed.
    fn reset(&mut self, seed: Option<u64>) -> Vec<f32> {
        let mut observation = vec![0.0; self.observation_len()];
        self.reset_into(seed, &mut observation);
        observation
    }

    /// Advances the environment by one step.
    /// Fails if the episode has ended or the action is not in `action_space`.
    /// A failed call changes nothing.
    fn step(&mut self, action: usize) -> Result<StepResult, StepError> {
        let mut observation = vec![0.0; self.observation_len()];
        let outcome = self.step_into(action, &mut observation)?;
        Ok(StepResult {
            observation,
            reward: outcome.reward,
            terminated: outcome.terminated,
            truncated: outcome.truncated,
        })
    }

    fn is_terminal(&self) -> bool;
    fn observation_bounds(&self) -> Space;
    fn action_space(&self) -> Space;
    fn name(&self) -> &str;
}
