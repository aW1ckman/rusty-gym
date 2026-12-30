// SPDX-License-Identifier: Apache-2.0
//
// Adapted from MiniGrid, and changed by rewriting it in Rust for rusty-gym.
// https://github.com/Farama-Foundation/Minigrid
// Copyright 2019 Maxime Chevalier-Boisvert and the MiniGrid contributors.
//
// Unlike the rest of rusty-gym, this file is only under the Apache License 2.0. See LICENSE-APACHE.

use rand::{RngExt, rngs::Xoshiro256PlusPlus};

use crate::core::{
    environment::{StepError, StepOutcome},
    spaces::{ActionSpace, ObservationSpace, Space},
};
use crate::envs::setting::{SettingError, check, check_max_steps};

// A server lets its clients choose the size, so this also limits the memory of a batch.
pub(super) const MAX_SIZE: usize = 32;
pub(super) const MIN_VIEW_SIZE: usize = 3;
pub(super) const MAX_VIEW_SIZE: usize = 15;
const MAX_VIEW_CELLS: usize = MAX_VIEW_SIZE * MAX_VIEW_SIZE;

// MiniGrid object, colour and door state indices.
const OBJ_UNSEEN: u8 = 0;
const OBJ_EMPTY: u8 = 1;
const OBJ_WALL: u8 = 2;
const OBJ_DOOR: u8 = 4;
const OBJ_KEY: u8 = 5;
const OBJ_GOAL: u8 = 8;

const COLOR_GREEN: u8 = 1;
const COLOR_GREY: u8 = 5;

/// Colours used by MiniGrid keys and doors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Color {
    Yellow = 4,
}

impl Color {
    #[cfg(test)]
    fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            4 => Some(Color::Yellow),
            _ => None,
        }
    }
}

/// States of a MiniGrid door.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum DoorState {
    Open = 0,
    Closed = 1,
    Locked = 2,
}

impl DoorState {
    #[cfg(test)]
    fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(DoorState::Open),
            1 => Some(DoorState::Closed),
            2 => Some(DoorState::Locked),
            _ => None,
        }
    }
}

/// Contents of one cell in a MiniGrid world.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Cell {
    Empty,
    Wall,
    Goal,
    Key(Color),
    Door { color: Color, state: DoorState },
}

impl Cell {
    fn encode(self) -> [u8; 3] {
        match self {
            Cell::Empty => [OBJ_EMPTY, 0, 0],
            Cell::Wall => [OBJ_WALL, COLOR_GREY, 0],
            Cell::Goal => [OBJ_GOAL, COLOR_GREEN, 0],
            Cell::Key(color) => [OBJ_KEY, color as u8, 0],
            Cell::Door { color, state } => [OBJ_DOOR, color as u8, state as u8],
        }
    }

    fn can_overlap(self) -> bool {
        matches!(
            self,
            Cell::Empty
                | Cell::Goal
                | Cell::Door {
                    state: DoorState::Open,
                    ..
                }
        )
    }

    fn can_pickup(self) -> bool {
        matches!(self, Cell::Key(_))
    }

    fn see_behind(self) -> bool {
        !matches!(
            self,
            Cell::Wall
                | Cell::Door {
                    state: DoorState::Closed | DoorState::Locked,
                    ..
                }
        )
    }

    #[cfg(test)]
    pub(super) fn from_triple(triple: [u8; 3]) -> Option<Self> {
        match triple {
            [OBJ_EMPTY, 0, 0] => Some(Cell::Empty),
            [OBJ_WALL, COLOR_GREY, 0] => Some(Cell::Wall),
            [OBJ_GOAL, COLOR_GREEN, 0] => Some(Cell::Goal),
            [OBJ_KEY, color, 0] => Some(Cell::Key(Color::from_u8(color)?)),
            [OBJ_DOOR, color, state] => Some(Cell::Door {
                color: Color::from_u8(color)?,
                state: DoorState::from_u8(state)?,
            }),
            _ => None,
        }
    }
}

/// Actions shared by MiniGrid environments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MiniGridAction {
    Left = 0,
    Right = 1,
    Forward = 2,
    Pickup = 3,
    Drop = 4,
    Toggle = 5,
    Done = 6,
}

impl TryFrom<u32> for MiniGridAction {
    type Error = ();

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(MiniGridAction::Left),
            1 => Ok(MiniGridAction::Right),
            2 => Ok(MiniGridAction::Forward),
            3 => Ok(MiniGridAction::Pickup),
            4 => Ok(MiniGridAction::Drop),
            5 => Ok(MiniGridAction::Toggle),
            6 => Ok(MiniGridAction::Done),
            _ => Err(()),
        }
    }
}

/// Validates the settings shared by MiniGrid environments.
pub(super) fn validate_common(
    size: usize,
    min_size: usize,
    size_rule: &str,
    max_steps: Option<usize>,
    view_size: usize,
    goal_reward: f32,
    step_penalty: f32,
) -> Result<(), SettingError> {
    check((min_size..=MAX_SIZE).contains(&size), "size", size_rule)?;
    max_steps.map_or(Ok(()), check_max_steps)?;
    check(
        (MIN_VIEW_SIZE..=MAX_VIEW_SIZE).contains(&view_size) && view_size % 2 == 1,
        "view_size",
        "an odd number between 3 and 15",
    )?;
    check(goal_reward.is_finite(), "goal_reward", "finite")?;
    check(
        step_penalty.is_finite() && step_penalty >= 0.0,
        "step_penalty",
        "finite and at least 0",
    )?;
    check(
        (goal_reward - step_penalty).is_finite(),
        "step_penalty",
        "small enough that goal_reward - step_penalty is finite",
    )?;
    Ok(())
}

/// Square MiniGrid world, agent state, movement rules and partially observable view.
pub(super) struct GridWorldState {
    size: usize,
    view_size: usize,
    see_through_walls: bool,
    max_steps: usize,
    goal_reward: f32,
    step_penalty: f32,
    // Stored column by column (`x * size + y`) to match MiniGrid's layout order.
    cells: Vec<Cell>,
    agent_pos: (usize, usize),
    agent_dir: u32,
    carrying: Option<Cell>,
    steps: usize,
    terminated: bool,
    truncated: bool,
}

impl GridWorldState {
    pub(super) fn new(
        size: usize,
        view_size: usize,
        see_through_walls: bool,
        max_steps: usize,
        goal_reward: f32,
        step_penalty: f32,
    ) -> Self {
        GridWorldState {
            size,
            view_size,
            see_through_walls,
            max_steps,
            goal_reward,
            step_penalty,
            cells: vec![Cell::Empty; size * size],
            agent_pos: (1, 1),
            agent_dir: 0,
            carrying: None,
            steps: 0,
            terminated: false,
            truncated: false,
        }
    }

    pub(super) fn action_space() -> ActionSpace {
        ActionSpace::Discrete(7)
    }

    pub(super) fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::new([
            (
                "image",
                Space::Byte {
                    shape: vec![self.view_size, self.view_size, 3],
                    low: vec![0],
                    high: vec![255],
                },
            ),
            ("direction", Space::Discrete(4)),
        ])
    }

    pub(super) fn is_terminal(&self) -> bool {
        self.terminated || self.truncated
    }

    pub(super) fn heap_size(&self) -> usize {
        self.cells.capacity() * std::mem::size_of::<Cell>()
    }

    pub(super) fn get(&self, x: usize, y: usize) -> Cell {
        self.cells[x * self.size + y]
    }

    pub(super) fn set(&mut self, x: usize, y: usize, cell: Cell) {
        self.cells[x * self.size + y] = cell;
    }

    /// Clears the grid in place with an outer border of walls and resets episode counters.
    pub(super) fn reset_with_walls(&mut self) {
        let size = self.size;
        self.cells.fill(Cell::Empty);
        for i in 0..size {
            self.set(i, 0, Cell::Wall);
            self.set(i, size - 1, Cell::Wall);
            self.set(0, i, Cell::Wall);
            self.set(size - 1, i, Cell::Wall);
        }
        self.carrying = None;
        self.steps = 0;
        self.terminated = false;
        self.truncated = false;
    }

    /// Fills column `x` with walls from top to bottom.
    pub(super) fn vert_wall(&mut self, x: usize) {
        for y in 0..self.size {
            self.set(x, y, Cell::Wall);
        }
    }

    /// Sets the agent's position and direction directly.
    pub(super) fn set_agent(&mut self, pos: (usize, usize), dir: u32) {
        self.agent_pos = pos;
        self.agent_dir = dir;
    }

    /// Places `cell` on a uniformly chosen empty cell within `top` and `region`, avoiding the
    /// agent's current position.
    pub(super) fn place_obj(
        &mut self,
        cell: Option<Cell>,
        top: (usize, usize),
        region: (usize, usize),
        rng: &mut Xoshiro256PlusPlus,
    ) -> (usize, usize) {
        let x_end = (top.0 + region.0).min(self.size);
        let y_end = (top.1 + region.1).min(self.size);
        loop {
            let x = rng.random_range(top.0..x_end);
            let y = rng.random_range(top.1..y_end);
            if self.get(x, y) != Cell::Empty || (x, y) == self.agent_pos {
                continue;
            }
            if let Some(obj) = cell {
                self.set(x, y, obj);
            }
            return (x, y);
        }
    }

    /// Places the agent on a uniformly chosen empty cell within `top` and `region` with a random
    /// direction.
    pub(super) fn place_agent(
        &mut self,
        top: (usize, usize),
        region: (usize, usize),
        rng: &mut Xoshiro256PlusPlus,
    ) -> (usize, usize) {
        // Clear the old position so the previous episode does not block a cell from being chosen.
        self.agent_pos = (usize::MAX, usize::MAX);
        let pos = self.place_obj(None, top, region, rng);
        self.agent_pos = pos;
        self.agent_dir = rng.random_range(0..4);
        pos
    }

    fn front_pos(&self) -> Option<(usize, usize)> {
        let (x, y) = self.agent_pos;
        match self.agent_dir {
            0 => (x + 1 < self.size).then_some((x + 1, y)),
            1 => (y + 1 < self.size).then_some((x, y + 1)),
            2 => x.checked_sub(1).map(|nx| (nx, y)),
            3 => y.checked_sub(1).map(|ny| (x, ny)),
            _ => unreachable!("agent_dir is always below 4"),
        }
    }

    fn goal_reward(&self) -> f32 {
        self.goal_reward - self.step_penalty * (self.steps as f32 / self.max_steps as f32)
    }

    pub(super) fn step_into(
        &mut self,
        action: u32,
        observation: (&mut [u8], &mut u32),
    ) -> Result<StepOutcome, StepError> {
        self.assert_obs_len(observation.0);
        if self.is_terminal() {
            return Err(StepError::EpisodeEnded);
        }
        let action = MiniGridAction::try_from(action).map_err(|_| StepError::InvalidAction)?;
        self.steps += 1;

        let mut reward = 0.0;
        let fwd_pos = self.front_pos();
        let fwd_cell = fwd_pos.map_or(Cell::Wall, |(x, y)| self.get(x, y));

        match action {
            MiniGridAction::Left => {
                self.agent_dir = (self.agent_dir + 3) % 4;
            }
            MiniGridAction::Right => {
                self.agent_dir = (self.agent_dir + 1) % 4;
            }
            MiniGridAction::Forward => {
                if let Some(pos) = fwd_pos
                    && fwd_cell.can_overlap()
                {
                    self.agent_pos = pos;
                }
                if fwd_cell == Cell::Goal {
                    self.terminated = true;
                    reward = self.goal_reward();
                }
            }
            MiniGridAction::Pickup => {
                if let Some((fx, fy)) = fwd_pos
                    && fwd_cell.can_pickup()
                    && self.carrying.is_none()
                {
                    self.carrying = Some(fwd_cell);
                    self.set(fx, fy, Cell::Empty);
                }
            }
            MiniGridAction::Drop => {
                if let Some((fx, fy)) = fwd_pos
                    && fwd_cell == Cell::Empty
                    && let Some(carried) = self.carrying.take()
                {
                    self.set(fx, fy, carried);
                }
            }
            MiniGridAction::Toggle => {
                if let Some((fx, fy)) = fwd_pos
                    && let Cell::Door { color, state } = fwd_cell
                {
                    let next_state = match state {
                        DoorState::Locked => {
                            if self.carrying == Some(Cell::Key(color)) {
                                DoorState::Open
                            } else {
                                DoorState::Locked
                            }
                        }
                        DoorState::Closed => DoorState::Open,
                        DoorState::Open => DoorState::Closed,
                    };
                    self.set(
                        fx,
                        fy,
                        Cell::Door {
                            color,
                            state: next_state,
                        },
                    );
                }
            }
            MiniGridAction::Done => {}
        }

        if self.steps >= self.max_steps {
            self.truncated = true;
        }

        self.write_observation(observation);

        Ok(StepOutcome {
            reward,
            terminated: self.terminated,
            truncated: self.truncated,
        })
    }

    pub(super) fn assert_obs_len(&self, image: &[u8]) {
        assert_eq!(
            image.len(),
            self.view_size * self.view_size * 3,
            "image observation slice has the wrong length"
        );
    }

    /// Writes the rotated agent view and direction into `observation` without allocating.
    pub(super) fn write_observation(&self, (image, direction): (&mut [u8], &mut u32)) {
        self.assert_obs_len(image);
        let v = self.view_size;
        let half = v / 2;
        let ax = self.agent_pos.0 as isize;
        let ay = self.agent_pos.1 as isize;
        let size = self.size as isize;

        // Build the rotated view directly on the stack, indexed row-major (`vy * v + vx`) to match
        // MiniGrid's visibility sweep.
        let mut view = [Cell::Wall; MAX_VIEW_CELLS];
        for vy in 0..v {
            let fwd = (v - 1 - vy) as isize;
            let row = vy * v;
            for vx in 0..v {
                let dx = vx as isize - half as isize;
                let (wx, wy) = match self.agent_dir {
                    0 => (ax + fwd, ay + dx),
                    1 => (ax - dx, ay + fwd),
                    2 => (ax - fwd, ay - dx),
                    3 => (ax + dx, ay - fwd),
                    _ => unreachable!("agent_dir is always below 4"),
                };
                view[row + vx] = if wx >= 0 && wx < size && wy >= 0 && wy < size {
                    self.get(wx as usize, wy as usize)
                } else {
                    Cell::Wall
                };
            }
        }

        let mut visible = [self.see_through_walls; MAX_VIEW_CELLS];
        if !self.see_through_walls {
            let agent_idx = (v - 1) * v + half;
            visible[agent_idx] = true;
            for vy in (0..v).rev() {
                let start = vy * v;
                let end = start + v - 1;
                let mut propagated = false;
                for i in start..end {
                    if !visible[i] || !view[i].see_behind() {
                        continue;
                    }
                    visible[i + 1] = true;
                    if vy > 0 {
                        visible[i - v] = true;
                        visible[i + 1 - v] = true;
                        propagated = true;
                    }
                }
                for i in (start + 1..=end).rev() {
                    if !visible[i] || !view[i].see_behind() {
                        continue;
                    }
                    visible[i - 1] = true;
                    if vy > 0 {
                        visible[i - v] = true;
                        visible[i - 1 - v] = true;
                        propagated = true;
                    }
                }
                if !propagated {
                    break;
                }
            }
        }

        // The agent's own cell in the view shows only what it is carrying, hiding the cell beneath.
        view[(v - 1) * v + half] = self.carrying.unwrap_or(Cell::Empty);

        // Output is indexed column first, then row (`[vx, vy, channel]`).
        for vx in 0..v {
            for vy in 0..v {
                let view_idx = vy * v + vx;
                let out_idx = (vx * v + vy) * 3;
                let encoded = if visible[view_idx] {
                    view[view_idx].encode()
                } else {
                    [OBJ_UNSEEN, 0, 0]
                };
                image[out_idx..out_idx + 3].copy_from_slice(&encoded);
            }
        }
        *direction = self.agent_dir;
    }

    #[cfg(test)]
    pub(super) fn load_recorded(
        &mut self,
        cells: &[Cell],
        agent_pos: (usize, usize),
        agent_dir: u32,
    ) {
        assert_eq!(cells.len(), self.size * self.size);
        self.cells.copy_from_slice(cells);
        self.agent_pos = agent_pos;
        self.agent_dir = agent_dir;
        self.carrying = None;
        self.steps = 0;
        self.terminated = false;
        self.truncated = false;
    }

    #[cfg(test)]
    pub(super) fn size(&self) -> usize {
        self.size
    }

    #[cfg(test)]
    pub(super) fn agent_pos(&self) -> (usize, usize) {
        self.agent_pos
    }

    #[cfg(test)]
    pub(super) fn agent_dir(&self) -> u32 {
        self.agent_dir
    }

    #[cfg(test)]
    pub(super) fn steps(&self) -> usize {
        self.steps
    }
}

#[cfg(test)]
pub(super) mod test_support {
    use std::collections::HashMap;
    use std::path::Path;

    use super::*;
    use crate::core::{
        environment::Environment,
        layout::{Array, Discrete},
    };

    /// Replays every episode in `tests/data/{file_name}` against environments created by `make_env`
    /// and loaded with `load_state`.
    pub(in crate::envs::minigrid) fn replay_recorded_file<E>(
        file_name: &str,
        make_env: impl Fn(usize, usize) -> E,
        load_state: impl Fn(&mut E, &[Cell], (usize, usize), u32),
        current_obs: impl Fn(&E) -> (Vec<u8>, u32),
    ) where
        E: Environment<Action = Discrete, Observation = (Array<u8>, Discrete)>,
    {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data")
            .join(file_name);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));

        let mut palette: HashMap<char, [u8; 3]> = HashMap::new();
        let mut env: Option<E> = None;
        let mut saw_start = false;
        let mut episode_steps = 0usize;
        let mut episodes = 0usize;
        let mut total_steps = 0usize;

        let decode_image = |s: &str, palette: &HashMap<char, [u8; 3]>, line_no: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(s.len() * 3);
            for ch in s.chars() {
                let triple = palette
                    .get(&ch)
                    .unwrap_or_else(|| panic!("{file_name}:{line_no}: unknown cell symbol {ch:?}"));
                out.extend_from_slice(triple);
            }
            out
        };

        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            match parts[0] {
                "cell" => {
                    assert_eq!(parts.len(), 5, "{file_name}:{line_no}: bad cell line");
                    let mut chars = parts[1].chars();
                    let sym = chars.next().unwrap();
                    assert!(chars.next().is_none());
                    let triple = [
                        parts[2].parse::<u8>().unwrap(),
                        parts[3].parse::<u8>().unwrap(),
                        parts[4].parse::<u8>().unwrap(),
                    ];
                    palette.insert(sym, triple);
                }
                "episode" => {
                    if env.is_some() {
                        assert!(
                            saw_start && episode_steps > 0,
                            "{file_name}:{line_no}: previous episode was incomplete"
                        );
                    }
                    assert_eq!(parts.len(), 7, "{file_name}:{line_no}: bad episode line");
                    let size: usize = parts[1].parse().unwrap();
                    let max_steps: usize = parts[2].parse().unwrap();
                    let x: usize = parts[3].parse().unwrap();
                    let y: usize = parts[4].parse().unwrap();
                    let dir: u32 = parts[5].parse().unwrap();
                    let layout: Vec<Cell> = parts[6]
                        .chars()
                        .map(|ch| {
                            let triple = palette[&ch];
                            Cell::from_triple(triple).unwrap_or_else(|| {
                                panic!("{file_name}:{line_no}: unsupported layout cell {triple:?}")
                            })
                        })
                        .collect();
                    assert_eq!(layout.len(), size * size);

                    let mut next_env = make_env(size, max_steps);
                    load_state(&mut next_env, &layout, (x, y), dir);
                    env = Some(next_env);
                    saw_start = false;
                    episode_steps = 0;
                    episodes += 1;
                }
                "start" => {
                    assert_eq!(parts.len(), 3, "{file_name}:{line_no}: bad start line");
                    let active = env
                        .as_ref()
                        .unwrap_or_else(|| panic!("{file_name}:{line_no}: start before episode"));
                    let expected_dir: u32 = parts[1].parse().unwrap();
                    let expected_image = decode_image(parts[2], &palette, line_no);
                    let (got_image, got_dir) = current_obs(active);
                    assert_eq!(
                        got_dir, expected_dir,
                        "{file_name}:{line_no}: start direction mismatch"
                    );
                    assert_eq!(
                        got_image, expected_image,
                        "{file_name}:{line_no}: start image mismatch"
                    );
                    saw_start = true;
                }
                "step" => {
                    assert_eq!(parts.len(), 7, "{file_name}:{line_no}: bad step line");
                    assert!(
                        saw_start,
                        "{file_name}:{line_no}: step before start in episode"
                    );
                    let active = env
                        .as_mut()
                        .unwrap_or_else(|| panic!("{file_name}:{line_no}: step before episode"));
                    let action: u32 = parts[1].parse().unwrap();
                    let expected_reward: f64 = parts[2].parse().unwrap();
                    let expected_terminated = parts[3].parse::<u8>().unwrap() != 0;
                    let expected_truncated = parts[4].parse::<u8>().unwrap() != 0;
                    let expected_dir: u32 = parts[5].parse().unwrap();
                    let expected_image = decode_image(parts[6], &palette, line_no);

                    let res = active.step(action).unwrap_or_else(|err| {
                        panic!("{file_name}:{line_no}: step({action}) failed: {err}")
                    });
                    assert_eq!(
                        res.terminated, expected_terminated,
                        "{file_name}:{line_no}: terminated mismatch"
                    );
                    assert_eq!(
                        res.truncated, expected_truncated,
                        "{file_name}:{line_no}: truncated mismatch"
                    );
                    assert!(
                        (res.reward - expected_reward as f32).abs() <= 1e-6,
                        "{file_name}:{line_no}: reward {} != {}",
                        res.reward,
                        expected_reward
                    );
                    assert_eq!(
                        res.observation.1,
                        vec![expected_dir],
                        "{file_name}:{line_no}: direction mismatch"
                    );
                    assert_eq!(
                        res.observation.0, expected_image,
                        "{file_name}:{line_no}: image mismatch"
                    );

                    episode_steps += 1;
                    total_steps += 1;

                    if res.terminated || res.truncated {
                        assert_eq!(
                            active.step(0),
                            Err(StepError::EpisodeEnded),
                            "{file_name}:{line_no}: expected episode to be ended"
                        );
                    }
                }
                other => panic!("{file_name}:{line_no}: unexpected record kind {other:?}"),
            }
        }

        assert!(episodes > 0, "{file_name} contained no episodes");
        assert!(
            saw_start && episode_steps > 0,
            "{file_name}: final episode was incomplete"
        );
        assert!(total_steps > 0, "{file_name} contained no steps");
    }
}
