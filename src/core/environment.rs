use std::fmt;

use crate::core::spaces::Space;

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
    /// Starts a new episode and returns the first observation.
    /// `Some(seed)` restarts the random generator so that the episode can be repeated.
    /// `None` carries on with the current generator. Environments without randomness ignore the seed.
    fn reset(&mut self, seed: Option<u64>) -> Vec<f32>;
    /// Advances the environment by one step.
    /// Fails if the episode has ended or the action is not in `action_space`.
    /// A failed call changes nothing.
    fn step(&mut self, action: usize) -> Result<StepResult, StepError>;
    fn is_terminal(&self) -> bool;
    fn observation_bounds(&self) -> Space;
    fn action_space(&self) -> Space;
    fn name(&self) -> &str;
}
