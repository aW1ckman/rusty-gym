use crate::core::spaces::Space;

pub struct StepResult {
    pub observation: Vec<f32>,
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
}

pub trait Environment: Send {
    /// Starts a new episode and returns the first observation.
    /// `Some(seed)` restarts the random generator so that the episode can be repeated.
    /// `None` carries on with the current generator. Environments without randomness ignore the seed.
    fn reset(&mut self, seed: Option<u64>) -> Vec<f32>;
    fn step(&mut self, action: usize) -> StepResult;
    fn is_terminal(&self) -> bool;
    fn observation_bounds(&self) -> Space;
    fn action_space(&self) -> Space;
    fn name(&self) -> &str;
}
