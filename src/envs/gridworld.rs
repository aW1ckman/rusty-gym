use crate::core::{
    environment::{Environment, StepError, StepOutcome},
    spaces::Space,
};
use std::convert::TryFrom;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridWorldError {
    GridTooSmall,
    StartOutsideGrid,
    GoalOutsideGrid,
    StartIsGoal,
}

impl fmt::Display for GridWorldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GridWorldError::GridTooSmall => {
                write!(
                    f,
                    "grid side is shorter than 2; use a width and height of at least 2"
                )
            }
            GridWorldError::StartOutsideGrid => {
                write!(
                    f,
                    "start position is outside the grid; choose coordinates within grid_size"
                )
            }
            GridWorldError::GoalOutsideGrid => {
                write!(
                    f,
                    "goal position is outside the grid; choose coordinates within grid_size"
                )
            }
            GridWorldError::StartIsGoal => {
                write!(
                    f,
                    "start and goal positions are the same; choose different cells"
                )
            }
        }
    }
}

impl std::error::Error for GridWorldError {}

pub struct GridWorld {
    grid_size: (usize, usize),
    start_pos: (usize, usize),
    agent_pos: (usize, usize),
    goal_pos: (usize, usize),
    steps: usize,
    max_steps: usize,
    terminated: bool,
    truncated: bool,
    obs_labels: Vec<String>,
}

impl Default for GridWorld {
    fn default() -> Self {
        GridWorld {
            grid_size: (5, 5),
            start_pos: (0, 0),
            agent_pos: (0, 0),
            goal_pos: (4, 4),
            steps: 0,
            max_steps: 100,
            terminated: false,
            truncated: false,
            obs_labels: vec!["x".to_string(), "y".to_string()],
        }
    }
}

impl GridWorld {
    /// Creates a new `GridWorld` with the given size, start, goal and step limit.
    /// Fails if either side is shorter than 2, if start or goal lies outside the grid,
    /// or if start and goal are the same cell.
    pub fn new(
        grid_size: (usize, usize),
        start_pos: (usize, usize),
        goal_pos: (usize, usize),
        max_steps: usize,
    ) -> Result<Self, GridWorldError> {
        if grid_size.0 < 2 || grid_size.1 < 2 {
            return Err(GridWorldError::GridTooSmall);
        }
        if start_pos.0 >= grid_size.0 || start_pos.1 >= grid_size.1 {
            return Err(GridWorldError::StartOutsideGrid);
        }
        if goal_pos.0 >= grid_size.0 || goal_pos.1 >= grid_size.1 {
            return Err(GridWorldError::GoalOutsideGrid);
        }
        if start_pos == goal_pos {
            return Err(GridWorldError::StartIsGoal);
        }
        Ok(GridWorld {
            grid_size,
            start_pos,
            agent_pos: start_pos,
            goal_pos,
            steps: 0,
            max_steps,
            terminated: false,
            truncated: false,
            obs_labels: vec!["x".to_string(), "y".to_string()],
        })
    }

    fn write_observation(&self, observation: &mut [f32]) {
        observation.copy_from_slice(&[
            self.agent_pos.0 as f32 / (self.grid_size.0 - 1) as f32,
            self.agent_pos.1 as f32 / (self.grid_size.1 - 1) as f32,
        ]);
    }
}

impl Environment for GridWorld {
    fn observation_len(&self) -> usize {
        2
    }

    fn reset_into(&mut self, _seed: Option<u64>, observation: &mut [f32]) {
        assert_eq!(
            observation.len(),
            self.observation_len(),
            "observation slice has the wrong length"
        );
        self.agent_pos = self.start_pos;
        self.steps = 0;
        self.terminated = false;
        self.truncated = false;

        self.write_observation(observation);
    }

    fn is_terminal(&self) -> bool {
        self.terminated || self.truncated
    }
    fn action_space(&self) -> Space {
        Space::Discrete(4)
    }
    fn name(&self) -> &str {
        "GridWorld"
    }
    fn observation_bounds(&self) -> Space {
        Space::Box {
            low: vec![0.0, 0.0],
            high: vec![1.0, 1.0],
            labels: self.obs_labels.clone(),
        }
    }
    fn step_into(
        &mut self,
        action: usize,
        observation: &mut [f32],
    ) -> Result<StepOutcome, StepError> {
        assert_eq!(
            observation.len(),
            self.observation_len(),
            "observation slice has the wrong length"
        );
        if self.is_terminal() {
            return Err(StepError::EpisodeEnded);
        }
        let reward;
        let grid_action =
            GridWorldAction::try_from(action).map_err(|_| StepError::InvalidAction(action))?;

        self.steps += 1;
        match grid_action {
            GridWorldAction::Left => self.agent_pos.0 = self.agent_pos.0.saturating_sub(1),
            GridWorldAction::Right => {
                self.agent_pos.0 = (self.agent_pos.0 + 1).min(self.grid_size.0 - 1)
            }
            GridWorldAction::Up => {
                self.agent_pos.1 = (self.agent_pos.1 + 1).min(self.grid_size.1 - 1)
            }
            GridWorldAction::Down => self.agent_pos.1 = self.agent_pos.1.saturating_sub(1),
        }

        if self.agent_pos == self.goal_pos {
            reward = 1.0;
            self.terminated = true;
        } else if self.steps >= self.max_steps {
            reward = -1.0;
            self.truncated = true;
        } else {
            reward = -0.01;
        }

        self.write_observation(observation);

        Ok(StepOutcome {
            reward,
            terminated: self.terminated,
            truncated: self.truncated,
        })
    }
}

pub enum GridWorldAction {
    Up = 0,
    Down = 1,
    Left = 2,
    Right = 3,
}

impl TryFrom<usize> for GridWorldAction {
    type Error = ();

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(GridWorldAction::Up),
            1 => Ok(GridWorldAction::Down),
            2 => Ok(GridWorldAction::Left),
            3 => Ok(GridWorldAction::Right),
            _ => Err(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reset() {
        let mut env = GridWorld::default();
        env.reset(None);
        assert_eq!(env.steps, 0);
        assert!(!env.terminated);
        assert!(!env.truncated);
    }

    #[test]
    fn test_seed_is_ignored() {
        let mut env = GridWorld::default();
        let mut start = vec![0.0; env.observation_len()];
        env.write_observation(&mut start);

        for seed in [Some(1), Some(2), None] {
            let res = env.step(3).unwrap();
            assert_ne!(res.observation, start);
            assert_eq!(env.reset(seed), start);
        }
    }

    #[test]
    fn test_step_valid() {
        let mut env = GridWorld::default();
        let result = env.step(3).unwrap();
        assert_eq!(result.observation, vec![0.25, 0.0]);
        assert_eq!(result.reward, -0.01);
        assert!(!result.terminated);
        assert!(!result.truncated);
    }

    #[test]
    fn test_step_boundary_left() {
        let mut env = GridWorld::default();
        let result = env.step(2).unwrap();
        assert_eq!(result.observation, vec![0.0, 0.0]);
        assert_eq!(result.reward, -0.01);
        assert!(!result.terminated);
        assert!(!result.truncated);
    }

    #[test]
    fn test_step_boundary_right() {
        let mut env = GridWorld::default();
        env.step(3).unwrap();
        env.step(3).unwrap();
        env.step(3).unwrap();
        env.step(3).unwrap();
        let result = env.step(3).unwrap();
        assert_eq!(result.observation, vec![1.0, 0.0]);
        assert_eq!(result.reward, -0.01);
        assert!(!result.terminated);
        assert!(!result.truncated);
    }

    #[test]
    fn test_step_boundary_down() {
        let mut env = GridWorld::default();
        let result = env.step(1).unwrap();
        assert_eq!(result.observation, vec![0.0, 0.0]);
        assert_eq!(result.reward, -0.01);
        assert!(!result.terminated);
        assert!(!result.truncated);
    }

    #[test]
    fn test_step_boundary_up() {
        let mut env = GridWorld::default();
        env.step(0).unwrap();
        env.step(0).unwrap();
        env.step(0).unwrap();
        env.step(0).unwrap();
        let result = env.step(0).unwrap();
        assert_eq!(result.observation, vec![0.0, 1.0]);
        assert_eq!(result.reward, -0.01);
        assert!(!result.terminated);
        assert!(!result.truncated);
    }

    #[test]
    fn test_goal_reached() {
        let mut env = GridWorld::new((2, 2), (0, 0), (1, 1), 100).unwrap();
        env.step(0).unwrap();
        let result = env.step(3).unwrap();
        assert!(result.terminated);
        assert_eq!(result.reward, 1.0);
        assert_eq!(env.step(0), Err(StepError::EpisodeEnded));
    }

    #[test]
    fn test_step_count_threshold() {
        let mut env = GridWorld::new((5, 5), (0, 0), (4, 4), 4).unwrap();
        env.step(0).unwrap();
        env.step(1).unwrap();
        env.step(2).unwrap();
        let result = env.step(3).unwrap();
        assert!(result.truncated);
        assert_eq!(result.reward, -1.0);
        assert_eq!(env.step(0), Err(StepError::EpisodeEnded));
    }

    #[test]
    fn test_new_rejects_bad_grids() {
        for size in [(0, 5), (1, 5), (5, 1), (1, 1)] {
            assert_eq!(
                GridWorld::new(size, (0, 0), (0, 0), 10).err(),
                Some(GridWorldError::GridTooSmall)
            );
        }

        for start in [(5, 0), (0, 5), (6, 2), (2, 6)] {
            assert_eq!(
                GridWorld::new((5, 5), start, (4, 4), 10).err(),
                Some(GridWorldError::StartOutsideGrid)
            );
        }

        for goal in [(5, 0), (0, 5), (6, 2), (2, 6)] {
            assert_eq!(
                GridWorld::new((5, 5), (0, 0), goal, 10).err(),
                Some(GridWorldError::GoalOutsideGrid)
            );
        }

        assert_eq!(
            GridWorld::new((5, 5), (2, 2), (2, 2), 10).err(),
            Some(GridWorldError::StartIsGoal)
        );
    }

    #[test]
    fn test_new_accepts_valid_grid() {
        let mut env = GridWorld::new((2, 3), (1, 0), (0, 2), 10).unwrap();
        assert_eq!(env.reset(None), vec![1.0, 0.0]);
        env.step(2).unwrap();
        env.step(0).unwrap();
        let result = env.step(0).unwrap();
        assert!(result.terminated);
        assert_eq!(result.reward, 1.0);
    }
}
