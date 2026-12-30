// SPDX-License-Identifier: Apache-2.0
//
// Adapted from MiniGrid, and changed by rewriting it in Rust for rusty-gym.
// https://github.com/Farama-Foundation/Minigrid
// Copyright 2019 Maxime Chevalier-Boisvert and the MiniGrid contributors.
//
// Unlike the rest of rusty-gym, this file is only under the Apache License 2.0. See LICENSE-APACHE.

use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus};

use crate::core::{
    environment::{Environment, StepError, StepOutcome},
    layout::{Array, Discrete},
    spaces::{ActionSpace, ObservationSpace},
};
use crate::envs::minigrid::grid::{Cell, Color, DoorState, GridWorldState, validate_common};
use crate::envs::setting::SettingError;
use crate::envs::spec::EnvConfig;
use crate::settings;

const MIN_SIZE: usize = 5;

settings! {
    /// Settings for a [`MiniGridDoorKey`] environment.
    #[derive(Copy)]
    pub struct MiniGridDoorKeyConfig {
        /// Width and height of the square grid in cells, including walls. Must be between 5 and 32.
        pub size: usize = 8,
        /// Maximum steps per episode before truncation, or `None` for `10 * size * size`.
        /// Must be between 1 and 4294967295 when given.
        pub max_steps: Option<usize> = None,
        /// Side length of the agent's square view in cells. Must be an odd number between 3 and 15.
        pub view_size: usize = 7,
        /// Base reward for reaching the goal. Must be finite.
        pub goal_reward: f32 = 1.0,
        /// Share of the step fraction subtracted from `goal_reward` at the goal.
        /// Must be finite and at least 0.
        pub step_penalty: f32 = 0.9,
    }
}

impl MiniGridDoorKeyConfig {
    /// Returns the step limit, resolving `None` to `10 * size * size`.
    pub fn resolved_max_steps(&self) -> usize {
        self.max_steps
            .unwrap_or_else(|| 10usize.saturating_mul(self.size).saturating_mul(self.size))
    }

    /// Checks that every setting is within its allowed range.
    /// Fails with a [`SettingError`] naming the first invalid setting.
    pub fn validate(&self) -> Result<(), SettingError> {
        validate_common(
            self.size,
            MIN_SIZE,
            "between 5 and 32",
            self.max_steps,
            self.view_size,
            self.goal_reward,
            self.step_penalty,
        )
    }
}

impl EnvConfig for MiniGridDoorKeyConfig {
    const NAME: &'static str = "MiniGridDoorKey";
    const VERSION: u32 = 1;
    type Env = MiniGridDoorKey;

    fn build(&self) -> Result<Self::Env, SettingError> {
        MiniGridDoorKey::new(*self)
    }

    fn resolved(&self) -> Self {
        MiniGridDoorKeyConfig {
            max_steps: Some(self.resolved_max_steps()),
            ..*self
        }
    }
}

/// Two-room grid separated by a locked door with a key on the agent's side and a goal on the
/// other, following MiniGrid's `DoorKeyEnv`.
pub struct MiniGridDoorKey {
    config: MiniGridDoorKeyConfig,
    world: GridWorldState,
    rng: Xoshiro256PlusPlus,
}

impl MiniGridDoorKey {
    /// Creates a new `MiniGridDoorKey` from `config`, already reset and ready to step.
    /// Fails with a [`SettingError`] if `config` is invalid.
    pub fn new(config: MiniGridDoorKeyConfig) -> Result<Self, SettingError> {
        config.validate()?;
        let world = GridWorldState::new(
            config.size,
            config.view_size,
            false,
            config.resolved_max_steps(),
            config.goal_reward,
            config.step_penalty,
        );
        let mut env = MiniGridDoorKey {
            config,
            world,
            rng: rand::make_rng(),
        };
        env.reset(None);
        Ok(env)
    }

    fn generate_layout(&mut self) {
        let size = self.config.size;
        self.world.reset_with_walls();
        self.world.set(size - 2, size - 2, Cell::Goal);

        // Follow the order and ranges of MiniGrid's `DoorKeyEnv._gen_grid`.
        let split_idx = self.rng.random_range(2..size - 2);
        self.world.vert_wall(split_idx);

        self.world
            .place_agent((0, 0), (split_idx, size), &mut self.rng);

        let door_idx = self.rng.random_range(1..size - 2);
        self.world.set(
            split_idx,
            door_idx,
            Cell::Door {
                color: Color::Yellow,
                state: DoorState::Locked,
            },
        );

        self.world.place_obj(
            Some(Cell::Key(Color::Yellow)),
            (0, 0),
            (split_idx, size),
            &mut self.rng,
        );
    }
}

impl Default for MiniGridDoorKey {
    fn default() -> Self {
        Self::new(MiniGridDoorKeyConfig::default()).expect("default MiniGridDoorKeyConfig is valid")
    }
}

impl Environment for MiniGridDoorKey {
    type Action = Discrete;
    type Observation = (Array<u8>, Discrete);

    fn action_space(&self) -> ActionSpace {
        GridWorldState::action_space()
    }

    fn observation_space(&self) -> ObservationSpace {
        self.world.observation_space()
    }

    fn heap_size(&self) -> usize {
        self.world.heap_size()
    }

    fn reset_into(&mut self, seed: Option<u64>, observation: (&mut [u8], &mut u32)) {
        self.world.assert_obs_len(observation.0);
        if let Some(seed) = seed {
            self.rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        }
        self.generate_layout();
        self.world.write_observation(observation);
    }

    fn step_into(
        &mut self,
        action: u32,
        observation: (&mut [u8], &mut u32),
    ) -> Result<StepOutcome, StepError> {
        self.world.step_into(action, observation)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet, VecDeque};

    use super::*;
    use crate::envs::minigrid::grid::{MiniGridAction, test_support::replay_recorded_file};
    use crate::envs::setting::MAX_STEPS_RULE;

    fn inspect_layout(env: &MiniGridDoorKey) -> (usize, usize, (usize, usize), (usize, usize)) {
        let size = env.world.size();
        let mut door_pos = None;
        let mut key_pos = None;
        let mut goal_pos = None;
        for x in 1..size - 1 {
            for y in 1..size - 1 {
                match env.world.get(x, y) {
                    Cell::Door {
                        color: Color::Yellow,
                        state: DoorState::Locked,
                    } => {
                        assert!(door_pos.is_none(), "expected a single door");
                        door_pos = Some((x, y));
                    }
                    Cell::Key(Color::Yellow) => {
                        assert!(key_pos.is_none(), "expected a single key");
                        key_pos = Some((x, y));
                    }
                    Cell::Goal => {
                        assert!(goal_pos.is_none(), "expected a single goal");
                        goal_pos = Some((x, y));
                    }
                    Cell::Empty | Cell::Wall => {}
                    other => panic!("unexpected cell in DoorKey layout: {other:?}"),
                }
            }
        }
        let (split_idx, door_idx) = door_pos.expect("DoorKey layout must have a locked door");
        let key = key_pos.expect("DoorKey layout must have a key");
        let goal = goal_pos.expect("DoorKey layout must have a goal");
        assert_eq!(goal, (size - 2, size - 2));
        for y in 0..size {
            if y != door_idx {
                assert_eq!(env.world.get(split_idx, y), Cell::Wall);
            }
        }
        (split_idx, door_idx, key, env.world.agent_pos())
    }

    // Plans a shortest path of grid cells avoiding walls, closed/locked doors and optionally a key,
    // returning the list of `(x, y)` cells to visit after `start`.
    fn bfs_cells(
        world: &GridWorldState,
        start: (usize, usize),
        goal: (usize, usize),
        avoid: Option<(usize, usize)>,
    ) -> Option<Vec<(usize, usize)>> {
        let size = world.size();
        let mut prev: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
        let mut queue = VecDeque::new();
        queue.push_back(start);
        prev.insert(start, start);

        while let Some((x, y)) = queue.pop_front() {
            if (x, y) == goal {
                let mut path = Vec::new();
                let mut cur = goal;
                while cur != start {
                    path.push(cur);
                    cur = prev[&cur];
                }
                path.reverse();
                return Some(path);
            }
            let neighbours = [
                (x + 1, y),
                (x, y + 1),
                (x.wrapping_sub(1), y),
                (x, y.wrapping_sub(1)),
            ];
            for (nx, ny) in neighbours {
                if nx >= size || ny >= size || prev.contains_key(&(nx, ny)) {
                    continue;
                }
                if avoid == Some((nx, ny)) {
                    continue;
                }
                let passable = matches!(
                    world.get(nx, ny),
                    Cell::Empty
                        | Cell::Goal
                        | Cell::Door {
                            state: DoorState::Open,
                            ..
                        }
                );
                if passable {
                    prev.insert((nx, ny), (x, y));
                    queue.push_back((nx, ny));
                }
            }
        }
        None
    }

    fn turn_to(env: &mut MiniGridDoorKey, target_dir: u32) {
        while env.world.agent_dir() != target_dir {
            let diff = (target_dir + 4 - env.world.agent_dir()) % 4;
            let action = if diff == 3 {
                MiniGridAction::Left
            } else {
                MiniGridAction::Right
            };
            let res = env.step(action as u32).unwrap();
            assert!(!res.terminated && !res.truncated);
        }
    }

    fn dir_between(from: (usize, usize), to: (usize, usize)) -> u32 {
        if to.0 > from.0 {
            0
        } else if to.1 > from.1 {
            1
        } else if to.0 < from.0 {
            2
        } else {
            3
        }
    }

    fn walk_path(env: &mut MiniGridDoorKey, path: &[(usize, usize)]) -> StepOutcome {
        let mut last = StepOutcome {
            reward: 0.0,
            terminated: false,
            truncated: false,
        };
        for &next in path {
            let dir = dir_between(env.world.agent_pos(), next);
            turn_to(env, dir);
            let res = env.step(MiniGridAction::Forward as u32).unwrap();
            last = StepOutcome {
                reward: res.reward,
                terminated: res.terminated,
                truncated: res.truncated,
            };
        }
        last
    }

    fn solve_layout(env: &mut MiniGridDoorKey) {
        let (split_idx, door_idx, key_pos, start_pos) = inspect_layout(env);
        let size = env.world.size();

        // Find a reachable cell adjacent to the key and walk there.
        let key_neighbours = [
            (key_pos.0 + 1, key_pos.1),
            (key_pos.0, key_pos.1 + 1),
            (key_pos.0 - 1, key_pos.1),
            (key_pos.0, key_pos.1 - 1),
        ];
        let to_key = key_neighbours
            .into_iter()
            .filter(|&(nx, ny)| env.world.get(nx, ny) == Cell::Empty)
            .find_map(|adj| bfs_cells(&env.world, start_pos, adj, Some(key_pos)))
            .expect("agent must be able to reach a cell next to the key");
        walk_path(env, &to_key);

        // Pick up the key.
        turn_to(env, dir_between(env.world.agent_pos(), key_pos));
        let pickup = env.step(MiniGridAction::Pickup as u32).unwrap();
        assert!(!pickup.terminated && !pickup.truncated);

        // Walk to the cell left of the door and unlock it.
        let before_door = (split_idx - 1, door_idx);
        let to_door = bfs_cells(&env.world, env.world.agent_pos(), before_door, None)
            .expect("agent must be able to reach the door");
        walk_path(env, &to_door);
        turn_to(env, 0);
        let toggle = env.step(MiniGridAction::Toggle as u32).unwrap();
        assert!(!toggle.terminated && !toggle.truncated);

        // Walk through the open door to the goal.
        let to_goal = bfs_cells(
            &env.world,
            env.world.agent_pos(),
            (size - 2, size - 2),
            None,
        )
        .expect("agent must be able to reach the goal through the open door");
        let outcome = walk_path(env, &to_goal);
        assert!(outcome.terminated);
        assert!(outcome.reward > 0.0);
    }

    #[test]
    fn test_recorded_episodes_match_minigrid() {
        replay_recorded_file(
            "minigrid_doorkey.txt",
            |size, max_steps| {
                MiniGridDoorKey::new(MiniGridDoorKeyConfig {
                    size,
                    max_steps: Some(max_steps),
                    ..Default::default()
                })
                .unwrap()
            },
            |env, cells, pos, dir| env.world.load_recorded(cells, pos, dir),
            |env| {
                let mut image = vec![0u8; env.config.view_size * env.config.view_size * 3];
                let mut dir = 0u32;
                env.world.write_observation((&mut image, &mut dir));
                (image, dir)
            },
        );
    }

    #[test]
    fn test_layouts_are_valid_solvable_and_cover_wall_and_door_positions() {
        for size in [5, 6, 8] {
            let mut env = MiniGridDoorKey::new(MiniGridDoorKeyConfig {
                size,
                ..Default::default()
            })
            .unwrap();
            let mut walls = HashSet::new();
            let mut doors = HashSet::new();

            for seed in 0..300 {
                env.reset(Some(seed));
                let (split_idx, door_idx, key_pos, agent_pos) = inspect_layout(&env);
                assert!((2..size - 2).contains(&split_idx));
                assert!((1..size - 2).contains(&door_idx));
                // Agent and key must both start in the left room, away from the goal.
                assert!(agent_pos.0 >= 1 && agent_pos.0 < split_idx);
                assert!(agent_pos.1 >= 1 && agent_pos.1 < size - 1);
                assert!(key_pos.0 >= 1 && key_pos.0 < split_idx);
                assert!(key_pos.1 >= 1 && key_pos.1 < size - 1);
                assert_ne!(agent_pos, key_pos);

                walls.insert(split_idx);
                doors.insert(door_idx);

                solve_layout(&mut env);
            }

            let expected_walls: HashSet<usize> = (2..size - 2).collect();
            let expected_doors: HashSet<usize> = (1..size - 2).collect();
            assert_eq!(walls, expected_walls, "size {size} missed wall positions");
            assert_eq!(doors, expected_doors, "size {size} missed door positions");
        }
    }

    #[test]
    fn test_goal_on_last_step_sets_both_flags() {
        let mut env = MiniGridDoorKey::new(MiniGridDoorKeyConfig {
            size: 5,
            max_steps: Some(1),
            ..Default::default()
        })
        .unwrap();
        let mut cells = vec![Cell::Empty; 25];
        for i in 0..5 {
            cells[i] = Cell::Wall;
            cells[4 * 5 + i] = Cell::Wall;
            cells[i * 5] = Cell::Wall;
            cells[i * 5 + 4] = Cell::Wall;
        }
        cells[3 * 5 + 3] = Cell::Goal;
        env.world.load_recorded(&cells, (3, 2), 1);

        let res = env.step(MiniGridAction::Forward as u32).unwrap();
        assert!(res.terminated);
        assert!(res.truncated);
        assert!((res.reward - 0.1).abs() < 1e-6);
        assert_eq!(env.world.steps(), 1);
        assert_eq!(env.step(0), Err(StepError::EpisodeEnded));
    }

    #[test]
    fn test_new_environments_vary() {
        let env_a = MiniGridDoorKey::default();
        let env_b = MiniGridDoorKey::default();
        assert_ne!(env_a.rng, env_b.rng);
    }

    #[test]
    fn test_bad_settings_are_rejected() {
        let assert_bad = |config: MiniGridDoorKeyConfig, setting: &str, rule: &str| {
            let expected = SettingError::Invalid {
                setting: setting.to_string(),
                rule: rule.to_string(),
            };
            assert_eq!(config.validate(), Err(expected.clone()), "{config:?}");
            assert_eq!(
                MiniGridDoorKey::new(config).err(),
                Some(expected),
                "{config:?}"
            );
        };

        for bad_size in [0, 1, 2, 3, 4, 33] {
            assert_bad(
                MiniGridDoorKeyConfig {
                    size: bad_size,
                    ..Default::default()
                },
                "size",
                "between 5 and 32",
            );
        }
        assert_bad(
            MiniGridDoorKeyConfig {
                max_steps: Some(0),
                ..Default::default()
            },
            "max_steps",
            MAX_STEPS_RULE,
        );
        for bad_view in [0, 1, 2, 4, 6, 14, 16, 17] {
            assert_bad(
                MiniGridDoorKeyConfig {
                    view_size: bad_view,
                    ..Default::default()
                },
                "view_size",
                "an odd number between 3 and 15",
            );
        }
        for bad_reward in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_bad(
                MiniGridDoorKeyConfig {
                    goal_reward: bad_reward,
                    ..Default::default()
                },
                "goal_reward",
                "finite",
            );
        }
        for bad_penalty in [-0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_bad(
                MiniGridDoorKeyConfig {
                    step_penalty: bad_penalty,
                    ..Default::default()
                },
                "step_penalty",
                "finite and at least 0",
            );
        }

        for good_size in [5, 8, 32] {
            assert!(
                MiniGridDoorKey::new(MiniGridDoorKeyConfig {
                    size: good_size,
                    ..Default::default()
                })
                .is_ok()
            );
        }
        for good_view in [3, 5, 7, 9, 11, 13, 15] {
            assert!(
                MiniGridDoorKey::new(MiniGridDoorKeyConfig {
                    view_size: good_view,
                    ..Default::default()
                })
                .is_ok()
            );
        }
    }

    #[test]
    fn test_each_setting_has_an_effect() {
        let trace = |config: MiniGridDoorKeyConfig| {
            let mut env = MiniGridDoorKey::new(config).unwrap();
            let space = env.observation_space();
            let start = env.reset(Some(7));
            let (split_idx, door_idx, key_pos, start_pos) = inspect_layout(&env);
            let size = env.world.size();

            // Solve with real actions unless max_steps cuts the episode short.
            let mut steps = Vec::new();
            let key_neighbours = [
                (key_pos.0 + 1, key_pos.1),
                (key_pos.0, key_pos.1 + 1),
                (key_pos.0 - 1, key_pos.1),
                (key_pos.0, key_pos.1 - 1),
            ];
            let to_key = key_neighbours
                .into_iter()
                .filter(|&(nx, ny)| env.world.get(nx, ny) == Cell::Empty)
                .find_map(|adj| bfs_cells(&env.world, start_pos, adj, Some(key_pos)))
                .unwrap();

            let mut do_step = |env: &mut MiniGridDoorKey, action: MiniGridAction| -> bool {
                if env.world.is_terminal() {
                    return false;
                }
                steps.push(env.step(action as u32).unwrap());
                !env.world.is_terminal()
            };
            let walk = |env: &mut MiniGridDoorKey,
                        path: &[(usize, usize)],
                        do_step: &mut dyn FnMut(&mut MiniGridDoorKey, MiniGridAction) -> bool|
             -> bool {
                for &next in path {
                    let target = dir_between(env.world.agent_pos(), next);
                    while env.world.agent_dir() != target {
                        if !do_step(env, MiniGridAction::Right) {
                            return false;
                        }
                    }
                    if !do_step(env, MiniGridAction::Forward) {
                        return false;
                    }
                }
                true
            };

            if walk(&mut env, &to_key, &mut do_step) {
                let target = dir_between(env.world.agent_pos(), key_pos);
                while env.world.agent_dir() != target && do_step(&mut env, MiniGridAction::Right) {}
                if do_step(&mut env, MiniGridAction::Pickup) {
                    let to_door = bfs_cells(
                        &env.world,
                        env.world.agent_pos(),
                        (split_idx - 1, door_idx),
                        None,
                    )
                    .unwrap();
                    if walk(&mut env, &to_door, &mut do_step) {
                        while env.world.agent_dir() != 0 && do_step(&mut env, MiniGridAction::Right)
                        {
                        }
                        if do_step(&mut env, MiniGridAction::Toggle) {
                            let to_goal = bfs_cells(
                                &env.world,
                                env.world.agent_pos(),
                                (size - 2, size - 2),
                                None,
                            )
                            .unwrap();
                            walk(&mut env, &to_goal, &mut do_step);
                        }
                    }
                }
            }
            (space, start, steps)
        };

        let baseline = trace(MiniGridDoorKeyConfig::default());
        assert!(baseline.2.last().unwrap().terminated);

        type Edit = fn(&mut MiniGridDoorKeyConfig);
        let variants: [(Edit, &str); 5] = [
            (|c| c.size = 6, "size"),
            (|c| c.max_steps = Some(3), "max_steps"),
            (|c| c.view_size = 5, "view_size"),
            (|c| c.goal_reward = 2.0, "goal_reward"),
            (|c| c.step_penalty = 0.0, "step_penalty"),
        ];

        for (set, name) in variants {
            let mut config = MiniGridDoorKeyConfig::default();
            set(&mut config);
            assert_ne!(
                trace(config),
                baseline,
                "changing {name} had no effect on episode or space"
            );
        }
    }
}
