use std::{thread, time::Duration};

use rusty_gym::core::{
    batch::{Autoreset, Batch, BatchEnv},
    environment::{Environment, StepError, StepOutcome},
    layout::{Actions, Array, Discrete},
    spaces::{ActionSpace, ObservationSpace, Space},
};
use rusty_gym::envs::{
    registry::{EnvInfo, Registry, SettingInfo},
    setting::{SettingError, Value, check},
    spec::{BatchSpec, EnvConfig},
};
use rusty_gym::open::{Location, environments, open};
use rusty_gym::remote::{
    client::RemoteConfig,
    server::{Server, ServerConfig},
};

// Keep the macro invocation free of setting-trait imports to prove `$crate` paths work.
rusty_gym::settings! {
    /// Settings for a small custom maze.
    pub struct MiniMazeConfig {
        /// Cells along each side of the square grid.
        /// Must be between 2 and 16.
        pub size: usize = 4,
        /// Step limit before truncation.
        pub max_steps: u32 = 12,
        /// Reward on each non-terminal step.
        pub step_reward: f32 = -0.1,
        /// Whether walking off an edge wraps to the opposite side.
        pub wrap: bool = false,
        /// Label recorded in the first cell for testing text settings.
        pub tag: String = String::from("maze"),
        /// Starting `(x, y)` cell.
        pub start: (usize, usize) = (0, 0),
        /// Goal `(x, y)` cell, or `None` for the far corner.
        pub goal: Option<(usize, usize)> = None,
    }
}

impl MiniMazeConfig {
    fn resolved_goal(&self) -> (usize, usize) {
        self.goal
            .unwrap_or((self.size.saturating_sub(1), self.size.saturating_sub(1)))
    }
}

impl EnvConfig for MiniMazeConfig {
    const NAME: &'static str = "MiniMaze";
    const VERSION: u32 = 2;
    type Env = MiniMaze;

    fn build(&self) -> Result<Self::Env, SettingError> {
        check((2..=16).contains(&self.size), "size", "between 2 and 16")?;
        check(self.max_steps >= 1, "max_steps", "at least 1")?;
        check(self.step_reward.is_finite(), "step_reward", "finite")?;
        check(
            self.start.0 < self.size && self.start.1 < self.size,
            "start",
            "inside the grid",
        )?;
        let goal = self.resolved_goal();
        check(
            goal.0 < self.size && goal.1 < self.size,
            "goal",
            "inside the grid",
        )?;
        check(goal != self.start, "goal", "different from start")?;
        Ok(MiniMaze::new(self.clone()))
    }

    fn resolved(&self) -> Self {
        MiniMazeConfig {
            goal: Some(self.resolved_goal()),
            ..self.clone()
        }
    }
}

pub struct MiniMaze {
    config: MiniMazeConfig,
    pos: (usize, usize),
    direction: u32,
    steps: u32,
    done: bool,
    rng_state: u64,
}

impl MiniMaze {
    fn new(config: MiniMazeConfig) -> Self {
        MiniMaze {
            pos: config.start,
            config,
            direction: 0,
            steps: 0,
            done: false,
            rng_state: 1,
        }
    }

    fn next_u64(&mut self) -> u64 {
        // SplitMix64 gives repeatable sequences with no external dependency.
        self.rng_state = self.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn write_obs(&self, (grid, direction): (&mut [u8], &mut u32)) {
        let size = self.config.size;
        let goal = self.config.resolved_goal();
        grid.fill(0);
        grid[0] = self.config.tag.bytes().next().unwrap_or(0);
        grid[goal.1 * size + goal.0] = 2;
        grid[self.pos.1 * size + self.pos.0] = 1;
        *direction = self.direction;
    }
}

impl Environment for MiniMaze {
    type Action = Discrete;
    type Observation = (Array<u8>, Discrete);

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(4)
    }

    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::new([
            (
                "grid",
                Space::Byte {
                    shape: vec![self.config.size, self.config.size],
                    low: vec![0],
                    high: vec![255],
                },
            ),
            ("direction", Space::Discrete(4)),
        ])
    }

    fn reset_into(&mut self, seed: Option<u64>, obs: (&mut [u8], &mut u32)) {
        if let Some(seed) = seed {
            self.rng_state = seed;
        }
        self.pos = self.config.start;
        self.direction = (self.next_u64() % 4) as u32;
        self.steps = 0;
        self.done = false;
        self.write_obs(obs);
    }

    fn step_into(
        &mut self,
        action: u32,
        obs: (&mut [u8], &mut u32),
    ) -> Result<StepOutcome, StepError> {
        if self.done {
            return Err(StepError::EpisodeEnded);
        }
        if action >= 4 {
            return Err(StepError::InvalidAction);
        }
        self.direction = action;
        self.steps += 1;
        let last = self.config.size - 1;
        match action {
            0 => {
                if self.pos.1 < last {
                    self.pos.1 += 1;
                } else if self.config.wrap {
                    self.pos.1 = 0;
                }
            }
            1 => {
                if self.pos.1 > 0 {
                    self.pos.1 -= 1;
                } else if self.config.wrap {
                    self.pos.1 = last;
                }
            }
            2 => {
                if self.pos.0 > 0 {
                    self.pos.0 -= 1;
                } else if self.config.wrap {
                    self.pos.0 = last;
                }
            }
            3 => {
                if self.pos.0 < last {
                    self.pos.0 += 1;
                } else if self.config.wrap {
                    self.pos.0 = 0;
                }
            }
            _ => unreachable!(),
        }

        let terminated = self.pos == self.config.resolved_goal();
        let truncated = !terminated && self.steps >= self.config.max_steps;
        self.done = terminated || truncated;
        let reward = if terminated {
            1.0
        } else {
            self.config.step_reward
        };
        self.write_obs(obs);
        Ok(StepOutcome {
            reward,
            terminated,
            truncated,
        })
    }
}

#[test]
fn test_custom_environment_matches_across_all_four_paths_and_lists_info() {
    const COUNT: usize = 4;
    const SEED: u64 = 123;

    let mut server_registry = Registry::with_builtins();
    server_registry.add::<MiniMazeConfig>().unwrap();

    let server = Server::bind(
        ServerConfig {
            address: "127.0.0.1:0".to_string(),
            timeout: Duration::from_secs(5),
            ..ServerConfig::default()
        },
        server_registry,
    )
    .unwrap();
    let addr = server.local_addr().unwrap();
    thread::spawn(move || server.run());

    let remote_loc = Location::Remote(RemoteConfig {
        timeout: Duration::from_secs(5),
        ..RemoteConfig::new(addr.to_string())
    });

    // Listing from the server includes built-ins and MiniMaze with resolved defaults and docs.
    let remote_envs = environments(&remote_loc).unwrap();
    let names: Vec<&str> = remote_envs.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "CartPole",
            "GridWorld",
            "MiniGridDoorKey",
            "MiniGridEmpty",
            "MiniMaze",
            "Pendulum",
            "Pong",
        ]
    );

    let mini_info = remote_envs
        .iter()
        .find(|e| e.name == "MiniMaze")
        .expect("MiniMaze must be listed");
    assert_eq!(
        mini_info,
        &EnvInfo {
            name: "MiniMaze".to_string(),
            version: 2,
            settings: vec![
                SettingInfo {
                    name: "size".to_string(),
                    default: Value::Whole(4),
                    description:
                        "Cells along each side of the square grid. Must be between 2 and 16."
                            .to_string(),
                },
                SettingInfo {
                    name: "max_steps".to_string(),
                    default: Value::Whole(12),
                    description: "Step limit before truncation.".to_string(),
                },
                SettingInfo {
                    name: "step_reward".to_string(),
                    default: Value::Real(-0.1),
                    description: "Reward on each non-terminal step.".to_string(),
                },
                SettingInfo {
                    name: "wrap".to_string(),
                    default: Value::Flag(false),
                    description: "Whether walking off an edge wraps to the opposite side."
                        .to_string(),
                },
                SettingInfo {
                    name: "tag".to_string(),
                    default: Value::Text("maze".to_string()),
                    description: "Label recorded in the first cell for testing text settings."
                        .to_string(),
                },
                SettingInfo {
                    name: "start".to_string(),
                    default: Value::from((0i32, 0i32)),
                    description: "Starting `(x, y)` cell.".to_string(),
                },
                SettingInfo {
                    name: "goal".to_string(),
                    default: Value::from((3i32, 3i32)),
                    description: "Goal `(x, y)` cell, or `None` for the far corner.".to_string(),
                },
            ],
        }
    );

    // In-process environments() lists only the built-ins.
    let builtin_names: Vec<String> = environments(&Location::InProcess)
        .unwrap()
        .into_iter()
        .map(|e| e.name)
        .collect();
    assert_eq!(
        builtin_names,
        vec![
            "CartPole",
            "GridWorld",
            "MiniGridDoorKey",
            "MiniGridEmpty",
            "Pendulum",
            "Pong",
        ]
    );

    // Local registry for opening by name in-process.
    let mut local_registry = Registry::new();
    local_registry.add::<MiniMazeConfig>().unwrap();

    let cfg = MiniMazeConfig {
        size: 5,
        max_steps: 9,
        step_reward: -0.25,
        wrap: true,
        tag: String::from("Z"),
        start: (1, 1),
        goal: None,
    };

    // A batch built by hand has no EnvDescription.
    let hand_batch = BatchEnv::new(vec![cfg.build().unwrap()], Autoreset::SameStep).unwrap();
    assert!(hand_batch.env().is_none());

    for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
        let mut typed_spec = BatchSpec::new(cfg.clone(), COUNT);
        typed_spec.autoreset = autoreset;

        let mut named_spec = BatchSpec::named("MiniMaze", COUNT)
            .set("size", 5)
            .set("max_steps", 9u32)
            .set("step_reward", -0.25f32)
            .set("wrap", true)
            .set("tag", "Z")
            .set("start", (1, 1));
        named_spec.autoreset = autoreset;

        let mut batches: [Box<dyn Batch>; 4] = [
            open(&typed_spec, &Location::InProcess).unwrap(),
            local_registry.open(&named_spec).unwrap(),
            open(&typed_spec, &remote_loc).unwrap(),
            open(&named_spec, &remote_loc).unwrap(),
        ];

        let expected_space = batches[0].observation_space().clone();
        let expected_action_space = batches[0].action_space().clone();
        let expected_desc = batches[0]
            .env()
            .expect("opened batch has description")
            .clone();
        assert_eq!(expected_desc.name, "MiniMaze");
        assert_eq!(expected_desc.version, 2);
        assert!(
            expected_desc
                .settings
                .contains(&("goal".to_string(), Value::from((4i32, 4i32))))
        );

        for batch in &batches[1..] {
            assert_eq!(batch.env_count(), COUNT);
            assert_eq!(batch.observation_space(), &expected_space);
            assert_eq!(batch.action_space(), &expected_action_space);
            assert_eq!(batch.env(), Some(&expected_desc));
        }

        let first_obs: Vec<_> = batches
            .iter_mut()
            .map(|b| {
                let obs = b.reset(Some(SEED)).unwrap();
                (obs.u8("grid").to_vec(), obs.discrete("direction").to_vec())
            })
            .collect();
        for obs in &first_obs[1..] {
            assert_eq!(obs, &first_obs[0]);
        }

        let mut finished = 0usize;
        for step_idx in 0..80 {
            let actions = [
                (step_idx % 4) as u32,
                ((step_idx + 1) % 4) as u32,
                ((step_idx * 3) % 4) as u32,
                ((step_idx / 2) % 4) as u32,
            ];
            let results: Vec<_> = batches
                .iter_mut()
                .map(|b| {
                    let s = b.step(Actions::Discrete(&actions)).unwrap();
                    (
                        s.observations.u8("grid").to_vec(),
                        s.observations.discrete("direction").to_vec(),
                        s.rewards.to_vec(),
                        s.terminated.to_vec(),
                        s.truncated.to_vec(),
                        s.final_indices.to_vec(),
                        s.final_observations.u8("grid").to_vec(),
                        s.final_observations.discrete("direction").to_vec(),
                        s.final_returns.to_vec(),
                        s.final_lengths.to_vec(),
                    )
                })
                .collect();
            finished += results[0].5.len();
            for res in &results[1..] {
                assert_eq!(res, &results[0]);
            }
        }
        assert!(finished >= 10, "expected episodes to finish");

        let next_obs: Vec<_> = batches
            .iter_mut()
            .map(|b| {
                let obs = b.reset(None).unwrap();
                (obs.u8("grid").to_vec(), obs.discrete("direction").to_vec())
            })
            .collect();
        for obs in &next_obs[1..] {
            assert_eq!(obs, &next_obs[0]);
        }
    }
}
