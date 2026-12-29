pub mod cartpole;
pub mod gridworld;
pub mod minigrid;
pub mod pendulum;
pub mod pong;
pub mod registry;
pub mod setting;
pub mod spec;

#[cfg(test)]
mod tests {
    use std::fmt::Debug;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::{
        cartpole::{CartPole, CartPoleConfig},
        gridworld::{GridWorld, GridWorldConfig},
        minigrid::{
            door_key::{MiniGridDoorKey, MiniGridDoorKeyConfig},
            empty::{MiniGridEmpty, MiniGridEmptyConfig},
        },
        pendulum::{Pendulum, PendulumConfig},
        pong::{Pong, PongConfig},
    };
    use crate::core::{
        environment::{Environment, StepError},
        layout::{ActionKind, Array, Continuous, Discrete, Layout, Observations, PartData},
        spaces::{ActionSpace, Space},
    };

    trait TestAction: ActionKind {
        type Owned;

        fn borrow(action: &Self::Owned) -> Self::Value<'_>;
        fn valid(space: &ActionSpace, step: u32) -> Self::Owned;
        fn invalid(space: &ActionSpace) -> Vec<Self::Owned>;
    }

    impl TestAction for Discrete {
        type Owned = u32;

        fn borrow(action: &u32) -> u32 {
            *action
        }

        fn valid(space: &ActionSpace, step: u32) -> u32 {
            let &ActionSpace::Discrete(n) = space else {
                panic!("expected discrete action space");
            };
            step % n
        }

        fn invalid(space: &ActionSpace) -> Vec<u32> {
            let &ActionSpace::Discrete(n) = space else {
                panic!("expected discrete action space");
            };
            vec![n, u32::MAX]
        }
    }

    impl TestAction for Continuous {
        type Owned = Vec<f32>;

        fn borrow(action: &Vec<f32>) -> &[f32] {
            action.as_slice()
        }

        fn valid(space: &ActionSpace, step: u32) -> Vec<f32> {
            let ActionSpace::Continuous { low, high, .. } = space else {
                panic!("expected continuous action space");
            };
            let t = (step % 5) as f32 / 4.0;
            low.iter()
                .zip(high)
                .map(|(&lo, &hi)| {
                    if lo.is_finite() && hi.is_finite() {
                        lo + (hi - lo) * t
                    } else {
                        0.0
                    }
                })
                .collect()
        }

        fn invalid(space: &ActionSpace) -> Vec<Vec<f32>> {
            let ActionSpace::Continuous { low, .. } = space else {
                panic!("expected continuous action space");
            };
            let dim = low.len();
            vec![
                vec![],
                vec![0.0; dim + 1],
                vec![f32::NAN; dim],
                vec![f32::INFINITY; dim],
                vec![f32::NEG_INFINITY; dim],
            ]
        }
    }

    trait TestLayout: Layout {
        fn marked_store(lens: &[usize]) -> Self::Store;
        fn assert_wrong_lengths_panic<E>(make: &impl Fn() -> E)
        where
            E: Environment<Observation = Self>,
            E::Action: TestAction;
    }

    impl TestLayout for Array<f32> {
        fn marked_store(lens: &[usize]) -> Vec<f32> {
            vec![-999.25; lens[0]]
        }

        fn assert_wrong_lengths_panic<E>(make: &impl Fn() -> E)
        where
            E: Environment<Observation = Self>,
            E::Action: TestAction,
        {
            for extra in [-1, 1] {
                for step in [true, false] {
                    let mut env = make();
                    let action = E::Action::valid(&env.action_space(), 0);
                    env.reset(Some(1));
                    let len = env.observation_space().parts[0]
                        .space
                        .len()
                        .checked_add_signed(extra)
                        .unwrap();
                    let mut buf = vec![0.0; len];
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        if step {
                            let _ = env.step_into(E::Action::borrow(&action), &mut buf);
                        } else {
                            env.reset_into(None, &mut buf);
                        }
                    }));
                    assert!(result.is_err());
                }
            }
        }
    }

    impl TestLayout for Array<u8> {
        fn marked_store(lens: &[usize]) -> Vec<u8> {
            vec![0xA5; lens[0]]
        }

        fn assert_wrong_lengths_panic<E>(make: &impl Fn() -> E)
        where
            E: Environment<Observation = Self>,
            E::Action: TestAction,
        {
            for extra in [-1, 1] {
                for step in [true, false] {
                    let mut env = make();
                    let action = E::Action::valid(&env.action_space(), 0);
                    env.reset(Some(1));
                    let len = env.observation_space().parts[0]
                        .space
                        .len()
                        .checked_add_signed(extra)
                        .unwrap();
                    let mut buf = vec![0u8; len];
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        if step {
                            let _ = env.step_into(E::Action::borrow(&action), &mut buf);
                        } else {
                            env.reset_into(None, &mut buf);
                        }
                    }));
                    assert!(result.is_err());
                }
            }
        }
    }

    impl TestLayout for Discrete {
        fn marked_store(_lens: &[usize]) -> Vec<u32> {
            vec![0xDEAD_BEEF]
        }

        fn assert_wrong_lengths_panic<E>(_make: &impl Fn() -> E)
        where
            E: Environment<Observation = Self>,
            E::Action: TestAction,
        {
        }
    }

    impl TestLayout for (Array<u8>, Discrete) {
        fn marked_store(lens: &[usize]) -> (Vec<u8>, Vec<u32>) {
            (
                <Array<u8> as TestLayout>::marked_store(&lens[0..1]),
                <Discrete as TestLayout>::marked_store(&lens[1..2]),
            )
        }

        fn assert_wrong_lengths_panic<E>(make: &impl Fn() -> E)
        where
            E: Environment<Observation = Self>,
            E::Action: TestAction,
        {
            for extra in [-1, 1] {
                for step in [true, false] {
                    let mut env = make();
                    let action = E::Action::valid(&env.action_space(), 0);
                    env.reset(Some(1));
                    let len = env.observation_space().parts[0]
                        .space
                        .len()
                        .checked_add_signed(extra)
                        .unwrap();
                    let mut image = vec![0u8; len];
                    let mut dir = 0u32;
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        if step {
                            let _ =
                                env.step_into(E::Action::borrow(&action), (&mut image, &mut dir));
                        } else {
                            env.reset_into(None, (&mut image, &mut dir));
                        }
                    }));
                    assert!(result.is_err());
                }
            }
        }
    }

    fn gridworld_unusual() -> Vec<GridWorldConfig> {
        let setters: [fn(&mut GridWorldConfig); 10] = [
            |c| c.grid_size = (2, 2),
            |c| c.grid_size = (50, 2),
            |c| c.grid_size = (2, 50),
            |c| c.start_pos = (4, 0),
            |c| {
                c.start_pos = (4, 4);
                c.goal_pos = Some((0, 0));
            },
            |c| c.goal_pos = Some((0, 1)),
            |c| c.max_steps = 1,
            |c| c.goal_reward = -100.0,
            |c| c.timeout_reward = 100.0,
            |c| c.step_reward = 0.0,
        ];
        setters
            .into_iter()
            .map(|set| {
                let mut config = GridWorldConfig::default();
                set(&mut config);
                config
            })
            .collect()
    }

    fn cartpole_unusual() -> Vec<CartPoleConfig> {
        let setters: [fn(&mut CartPoleConfig); 27] = [
            |c| c.max_steps = 1,
            |c| c.gravity = 0.0,
            |c| c.gravity = 100.0,
            |c| c.cart_mass = 0.001,
            |c| c.cart_mass = 1000.0,
            |c| c.pole_mass = 0.001,
            |c| c.pole_mass = 1000.0,
            |c| c.pole_half_length = 0.01,
            |c| c.pole_half_length = 100.0,
            |c| c.force_magnitude = 1e-4,
            |c| c.force_magnitude = 1000.0,
            |c| c.timestep = 0.0001,
            |c| c.timestep = 1.0,
            |c| c.position_limit = 0.1,
            |c| c.position_limit = 1000.0,
            |c| {
                c.angle_limit_degrees = 0.1;
                c.start_range = 0.0;
            },
            |c| c.angle_limit_degrees = 180.0,
            |c| c.start_range = 0.0,
            |c| c.start_range = 10.0,
            |c| c.angle_limit_degrees = 0.1,
            |c| c.start_range = c.angle_limit_degrees.to_radians(),
            |c| c.step_reward = -10.0,
            |c| c.fall_reward = 10.0,
            // Combined corners for CartPole physics.
            |c| {
                *c = CartPoleConfig {
                    gravity: 100.0,
                    cart_mass: 0.001,
                    pole_mass: 0.001,
                    pole_half_length: 0.01,
                    force_magnitude: 1000.0,
                    timestep: 1.0,
                    position_limit: 1000.0,
                    angle_limit_degrees: 180.0,
                    start_range: 180.0_f32.to_radians(),
                    ..*c
                };
            },
            |c| {
                *c = CartPoleConfig {
                    gravity: 100.0,
                    cart_mass: 0.001,
                    pole_mass: 1000.0,
                    pole_half_length: 0.01,
                    force_magnitude: 1000.0,
                    timestep: 1.0,
                    ..*c
                };
            },
            |c| {
                *c = CartPoleConfig {
                    gravity: 0.0,
                    cart_mass: 1000.0,
                    pole_mass: 0.001,
                    pole_half_length: 100.0,
                    force_magnitude: 1e-4,
                    timestep: 0.0001,
                    ..*c
                };
            },
            |c| {
                *c = CartPoleConfig {
                    gravity: 100.0,
                    cart_mass: 0.001,
                    pole_mass: 0.001,
                    pole_half_length: 0.01,
                    force_magnitude: 1000.0,
                    timestep: 0.0001,
                    position_limit: 0.1,
                    angle_limit_degrees: 0.1,
                    start_range: 0.1_f32.to_radians(),
                    ..*c
                };
            },
        ];
        setters
            .into_iter()
            .map(|set| {
                let mut config = CartPoleConfig::default();
                set(&mut config);
                config
            })
            .collect()
    }

    fn pong_unusual() -> Vec<PongConfig> {
        let setters: [fn(&mut PongConfig); 28] = [
            |c| c.max_steps = 1,
            |c| c.hit_reward = -5.0,
            |c| c.score_reward = 0.0,
            |c| c.concede_reward = 5.0,
            |c| c.ball_speed = 1e-4,
            |c| c.ball_speed = 1.0,
            |c| c.max_vertical_ratio = 0.0,
            |c| c.max_vertical_ratio = 10.0,
            |c| c.serve_vertical_ratio = 0.0,
            |c| c.serve_vertical_ratio = 10.0,
            |c| c.hit_angle_factor = 0.0,
            |c| c.hit_angle_factor = 100.0,
            |c| c.ball_size = 1e-4,
            |c| c.ball_size = 0.43,
            |c| c.paddle_height = 1e-4,
            |c| c.paddle_height = 1.0,
            |c| c.paddle_width = 1e-4,
            |c| c.paddle_width = 0.44,
            |c| c.paddle_margin = 0.0,
            |c| c.paddle_margin = 0.46,
            |c| c.agent_paddle_speed = 0.0,
            |c| c.agent_paddle_speed = 1.0,
            |c| c.opponent_paddle_speed = 0.0,
            |c| c.opponent_paddle_speed = 1.0,
            |c| c.opponent_reaction = 0.0,
            |c| c.opponent_reaction = 1.0,
            |c| c.opponent_error = 0.0,
            |c| c.opponent_error = 10.0,
        ];
        setters
            .into_iter()
            .map(|set| {
                let mut config = PongConfig::default();
                set(&mut config);
                config
            })
            .collect()
    }

    fn pendulum_unusual() -> Vec<PendulumConfig> {
        let setters: [fn(&mut PendulumConfig); 25] = [
            |c| c.max_steps = 1,
            |c| c.gravity = 0.0,
            |c| c.gravity = 100.0,
            |c| c.mass = 0.001,
            |c| c.mass = 1000.0,
            |c| c.length = 0.01,
            |c| c.length = 100.0,
            |c| c.timestep = 0.0001,
            |c| c.timestep = 1.0,
            |c| c.max_torque = 1e-4,
            |c| c.max_torque = 1000.0,
            |c| c.max_speed = 0.1,
            |c| c.max_speed = 1000.0,
            |c| c.start_angle = 0.0,
            |c| c.start_speed = 0.0,
            |c| c.start_speed = 1000.0,
            |c| c.angle_cost = 0.0,
            |c| c.angle_cost = 1000.0,
            |c| c.speed_cost = 0.0,
            |c| c.speed_cost = 1000.0,
            |c| c.torque_cost = 0.0,
            |c| c.torque_cost = 1000.0,
            // Combined extreme physics corners.
            |c| {
                *c = PendulumConfig {
                    max_steps: 20,
                    gravity: 100.0,
                    mass: 0.001,
                    length: 0.01,
                    timestep: 1.0,
                    max_torque: 1000.0,
                    max_speed: 1000.0,
                    start_angle: std::f32::consts::PI,
                    start_speed: 1000.0,
                    angle_cost: 1000.0,
                    speed_cost: 1000.0,
                    torque_cost: 1000.0,
                };
            },
            |c| {
                *c = PendulumConfig {
                    max_steps: 20,
                    gravity: 0.0,
                    mass: 1000.0,
                    length: 100.0,
                    timestep: 0.0001,
                    max_torque: 1e-4,
                    max_speed: 0.1,
                    start_angle: 0.0,
                    start_speed: 10.0,
                    angle_cost: 0.0,
                    speed_cost: 0.0,
                    torque_cost: 0.0,
                };
            },
            |c| {
                *c = PendulumConfig {
                    max_steps: 20,
                    gravity: 100.0,
                    mass: 0.001,
                    length: 0.01,
                    timestep: 0.0001,
                    max_torque: 1000.0,
                    max_speed: 0.1,
                    ..*c
                };
            },
        ];
        setters
            .into_iter()
            .map(|set| {
                let mut config = PendulumConfig::default();
                set(&mut config);
                config
            })
            .collect()
    }

    fn minigrid_empty_unusual() -> Vec<MiniGridEmptyConfig> {
        let setters: [fn(&mut MiniGridEmptyConfig); 10] = [
            |c| c.size = 4,
            |c| {
                c.size = 16;
                c.max_steps = Some(40);
            },
            |c| {
                c.size = 32;
                c.max_steps = Some(10);
            },
            |c| c.max_steps = Some(1),
            |c| c.view_size = 3,
            |c| c.view_size = 15,
            |c| c.random_start = true,
            |c| {
                c.size = 4;
                c.view_size = 3;
                c.random_start = true;
            },
            |c| c.goal_reward = -5.0,
            |c| {
                c.step_penalty = 0.0;
                c.max_steps = Some(20);
            },
        ];
        setters
            .into_iter()
            .map(|set| {
                let mut config = MiniGridEmptyConfig::default();
                set(&mut config);
                config
            })
            .collect()
    }

    fn minigrid_doorkey_unusual() -> Vec<MiniGridDoorKeyConfig> {
        let setters: [fn(&mut MiniGridDoorKeyConfig); 9] = [
            |c| c.size = 5,
            |c| c.size = 6,
            |c| {
                c.size = 12;
                c.max_steps = Some(50);
            },
            |c| {
                c.size = 32;
                c.max_steps = Some(10);
            },
            |c| c.max_steps = Some(1),
            |c| c.view_size = 3,
            |c| c.view_size = 15,
            |c| c.goal_reward = -5.0,
            |c| {
                c.step_penalty = 0.0;
                c.max_steps = Some(30);
            },
        ];
        setters
            .into_iter()
            .map(|set| {
                let mut config = MiniGridDoorKeyConfig::default();
                set(&mut config);
                config
            })
            .collect()
    }

    fn gridworld_all() -> Vec<GridWorldConfig> {
        let mut all = vec![GridWorldConfig::default()];
        all.extend(gridworld_unusual());
        all
    }

    fn cartpole_all() -> Vec<CartPoleConfig> {
        let mut all = vec![CartPoleConfig::default()];
        all.extend(cartpole_unusual());
        all
    }

    fn pong_all() -> Vec<PongConfig> {
        let mut all = vec![PongConfig::default()];
        all.extend(pong_unusual());
        all
    }

    fn pendulum_all() -> Vec<PendulumConfig> {
        let mut all = vec![PendulumConfig::default()];
        all.extend(pendulum_unusual());
        all
    }

    fn minigrid_empty_all() -> Vec<MiniGridEmptyConfig> {
        let mut all = vec![MiniGridEmptyConfig::default()];
        all.extend(minigrid_empty_unusual());
        all
    }

    fn minigrid_doorkey_all() -> Vec<MiniGridDoorKeyConfig> {
        let mut all = vec![MiniGridDoorKeyConfig::default()];
        all.extend(minigrid_doorkey_unusual());
        all
    }

    fn assert_within_bounds<E: Environment>(env: &E, store: &<E::Observation as Layout>::Store) {
        let space = env.observation_space();
        let obs = Observations::new(&space, store);
        for (part, data) in obs.parts() {
            match (&part.space, data) {
                (Space::Real { low, high, .. }, PartData::Real(values)) => {
                    assert_eq!(values.len(), part.space.len());
                    for (i, &val) in values.iter().enumerate() {
                        let lo = if low.len() == 1 { low[0] } else { low[i] };
                        let hi = if high.len() == 1 { high[0] } else { high[i] };
                        assert!(val.is_finite(), "{}[{i}] = {val} is not finite", part.name);
                        assert!(
                            val >= lo && val <= hi,
                            "{}[{i}] = {val} outside [{lo}, {hi}]",
                            part.name
                        );
                    }
                }
                (Space::Byte { low, high, .. }, PartData::Byte(values)) => {
                    assert_eq!(values.len(), part.space.len());
                    for (i, &val) in values.iter().enumerate() {
                        let lo = if low.len() == 1 { low[0] } else { low[i] };
                        let hi = if high.len() == 1 { high[0] } else { high[i] };
                        assert!(
                            val >= lo && val <= hi,
                            "{}[{i}] = {val} outside [{lo}, {hi}]",
                            part.name
                        );
                    }
                }
                (&Space::Discrete(limit), PartData::Discrete(values)) => {
                    assert_eq!(values.len(), 1);
                    assert!(
                        values[0] < limit,
                        "{} = {} >= {limit}",
                        part.name,
                        values[0]
                    );
                }
                _ => panic!("observation data does not match space for {}", part.name),
            }
        }
    }

    fn check_same_seed_repeats_episode<E>(make: impl Fn() -> E)
    where
        E: Environment,
        E::Action: TestAction,
        <E::Observation as Layout>::Store: PartialEq + Debug,
    {
        let mut used = make();
        let mut fresh = make();
        let action_space = used.action_space();
        let zero = E::Action::valid(&action_space, 0);
        for seed in 0..5 {
            // Part of another episode must leave nothing behind.
            used.reset(Some(seed + 100));
            let mut done = false;
            for step in 0..5u32 {
                if !done {
                    let action = E::Action::valid(&action_space, step);
                    let res = used.step(E::Action::borrow(&action)).unwrap();
                    done = res.terminated || res.truncated;
                }
            }

            assert_eq!(used.reset(Some(seed)), fresh.reset(Some(seed)));
            let mut step = 0u32;
            loop {
                let action = E::Action::valid(&action_space, step);
                let used_res = used.step(E::Action::borrow(&action)).unwrap();
                let fresh_res = fresh.step(E::Action::borrow(&action)).unwrap();
                assert_eq!(used_res, fresh_res);
                if used_res.terminated || used_res.truncated {
                    break;
                }
                step += 1;
            }
            assert_eq!(
                used.step(E::Action::borrow(&zero)),
                Err(StepError::EpisodeEnded)
            );
            assert_eq!(
                fresh.step(E::Action::borrow(&zero)),
                Err(StepError::EpisodeEnded)
            );
        }
    }

    fn check_different_seeds_differ<E>(make: impl Fn() -> E)
    where
        E: Environment,
        <E::Observation as Layout>::Store: PartialEq + Debug,
    {
        let mut env = make();
        assert_ne!(env.reset(Some(1)), env.reset(Some(2)));
    }

    fn check_reset_without_seed_continues<E>(make: impl Fn() -> E)
    where
        E: Environment,
        <E::Observation as Layout>::Store: PartialEq + Debug,
    {
        let mut env_a = make();
        let mut env_b = make();
        let first = env_a.reset(Some(1));
        let second = env_a.reset(None);
        assert_ne!(first, second);
        assert_eq!(env_b.reset(Some(1)), first);
        assert_eq!(env_b.reset(None), second);
    }

    fn check_invalid_action_changes_nothing<E>(make: impl Fn() -> E)
    where
        E: Environment,
        E::Action: TestAction,
        <E::Observation as Layout>::Store: PartialEq + Debug,
    {
        let mut env_a = make();
        let mut env_b = make();
        let action_space = env_a.action_space();
        let invalids = E::Action::invalid(&action_space);
        env_a.reset(Some(1));
        env_b.reset(Some(1));

        for invalid in &invalids {
            for _ in 0..20 {
                assert_eq!(
                    env_a.step(E::Action::borrow(invalid)),
                    Err(StepError::InvalidAction)
                );
            }
        }

        let mut step = 0u32;
        loop {
            let action = E::Action::valid(&action_space, step);
            let res_a = env_a.step(E::Action::borrow(&action)).unwrap();
            let res_b = env_b.step(E::Action::borrow(&action)).unwrap();
            assert_eq!(res_a, res_b);
            if res_a.terminated || res_a.truncated {
                break;
            }
            step += 1;
        }
        assert_eq!(env_a.reset(None), env_b.reset(None));
    }

    fn check_step_after_end_changes_nothing<E>(make: impl Fn() -> E)
    where
        E: Environment,
        E::Action: TestAction,
        <E::Observation as Layout>::Store: PartialEq + Debug,
    {
        let mut env_a = make();
        let mut env_b = make();
        let action_space = env_a.action_space();
        let zero = E::Action::valid(&action_space, 0);
        let invalids = E::Action::invalid(&action_space);
        env_a.reset(Some(1));
        env_b.reset(Some(1));

        let mut step = 0u32;
        loop {
            let action = E::Action::valid(&action_space, step);
            let res_a = env_a.step(E::Action::borrow(&action)).unwrap();
            let res_b = env_b.step(E::Action::borrow(&action)).unwrap();
            assert_eq!(
                res_a.terminated || res_a.truncated,
                res_b.terminated || res_b.truncated
            );
            if res_a.terminated || res_a.truncated {
                break;
            }
            step += 1;
        }

        for _ in 0..10 {
            assert_eq!(
                env_a.step(E::Action::borrow(&zero)),
                Err(StepError::EpisodeEnded)
            );
        }
        for invalid in &invalids {
            assert_eq!(
                env_a.step(E::Action::borrow(invalid)),
                Err(StepError::EpisodeEnded)
            );
        }

        assert_eq!(env_a.reset(None), env_b.reset(None));
        assert!(env_a.step(E::Action::borrow(&zero)).is_ok());
    }

    fn check_observations_stay_within_bounds<E>(make: impl Fn() -> E, seeds: u64)
    where
        E: Environment,
        E::Action: TestAction,
    {
        let mut env = make();
        let action_space = env.action_space();
        for seed in 0..seeds {
            let obs = env.reset(Some(seed));
            assert_within_bounds(&env, &obs);

            let mut step = 0u32;
            loop {
                let action = E::Action::valid(&action_space, step);
                let res = env.step(E::Action::borrow(&action)).unwrap();
                assert!(
                    res.reward.is_finite(),
                    "reward {} is not finite",
                    res.reward
                );
                assert_within_bounds(&env, &res.observation);
                if res.terminated || res.truncated {
                    break;
                }
                step += 1;
            }
        }
    }

    fn check_spaces_match_types<E: Environment>(env: &E) {
        let obs_space = env.observation_space();
        let action_space = env.action_space();
        assert_eq!(obs_space.validate(), Ok(()));
        assert_eq!(action_space.validate(), Ok(()));
        let part_spaces: Vec<Space> = obs_space.parts.iter().map(|p| p.space.clone()).collect();
        assert!(E::Observation::matches(&part_spaces));
        assert!(E::Action::matches(&action_space));
    }

    fn check_failed_step_leaves_buffer_alone<E>(make: impl Fn() -> E)
    where
        E: Environment,
        E::Action: TestAction,
        E::Observation: TestLayout,
        <E::Observation as Layout>::Store: PartialEq + Debug,
    {
        let mut env = make();
        let action_space = env.action_space();
        let lens: Vec<usize> = env
            .observation_space()
            .parts
            .iter()
            .map(|p| p.space.len())
            .collect();
        let expected = E::Observation::marked_store(&lens);
        let zero = E::Action::valid(&action_space, 0);
        let invalids = E::Action::invalid(&action_space);

        env.reset(Some(1));
        for invalid in &invalids {
            let mut buf = E::Observation::marked_store(&lens);
            assert_eq!(
                env.step_into(
                    E::Action::borrow(invalid),
                    E::Observation::row(&mut buf, &lens, 0)
                ),
                Err(StepError::InvalidAction)
            );
            assert_eq!(buf, expected);
        }

        let mut step = 0u32;
        loop {
            let action = E::Action::valid(&action_space, step);
            let res = env.step(E::Action::borrow(&action)).unwrap();
            if res.terminated || res.truncated {
                break;
            }
            step += 1;
        }

        let mut buf = E::Observation::marked_store(&lens);
        assert_eq!(
            env.step_into(
                E::Action::borrow(&zero),
                E::Observation::row(&mut buf, &lens, 0)
            ),
            Err(StepError::EpisodeEnded)
        );
        assert_eq!(buf, expected);
    }

    fn check_wrong_buffer_length_panics<E>(make: impl Fn() -> E)
    where
        E: Environment,
        E::Action: TestAction,
        E::Observation: TestLayout,
    {
        E::Observation::assert_wrong_lengths_panic(&make);
    }

    #[test]
    fn test_same_seed_repeats_episode() {
        for cfg in gridworld_all() {
            check_same_seed_repeats_episode(|| GridWorld::new(cfg).unwrap());
        }
        for cfg in cartpole_all() {
            check_same_seed_repeats_episode(|| CartPole::new(cfg).unwrap());
        }
        for cfg in pong_all() {
            check_same_seed_repeats_episode(|| Pong::new(cfg).unwrap());
        }
        for cfg in pendulum_all() {
            check_same_seed_repeats_episode(|| Pendulum::new(cfg).unwrap());
        }
        for cfg in minigrid_empty_all() {
            check_same_seed_repeats_episode(|| MiniGridEmpty::new(cfg).unwrap());
        }
        for cfg in minigrid_doorkey_all() {
            check_same_seed_repeats_episode(|| MiniGridDoorKey::new(cfg).unwrap());
        }
    }

    #[test]
    fn test_different_seeds_differ() {
        check_different_seeds_differ(CartPole::default);
        check_different_seeds_differ(Pong::default);
        check_different_seeds_differ(Pendulum::default);
        check_different_seeds_differ(|| {
            MiniGridEmpty::new(MiniGridEmptyConfig {
                random_start: true,
                ..Default::default()
            })
            .unwrap()
        });
        check_different_seeds_differ(MiniGridDoorKey::default);
    }

    #[test]
    fn test_reset_without_seed_continues() {
        check_reset_without_seed_continues(CartPole::default);
        check_reset_without_seed_continues(Pong::default);
        check_reset_without_seed_continues(Pendulum::default);
        check_reset_without_seed_continues(|| {
            MiniGridEmpty::new(MiniGridEmptyConfig {
                random_start: true,
                ..Default::default()
            })
            .unwrap()
        });
        check_reset_without_seed_continues(MiniGridDoorKey::default);
    }

    #[test]
    fn test_invalid_action_changes_nothing() {
        for cfg in gridworld_all() {
            check_invalid_action_changes_nothing(|| GridWorld::new(cfg).unwrap());
        }
        for cfg in cartpole_all() {
            check_invalid_action_changes_nothing(|| CartPole::new(cfg).unwrap());
        }
        for cfg in pong_all() {
            check_invalid_action_changes_nothing(|| Pong::new(cfg).unwrap());
        }
        for cfg in pendulum_all() {
            check_invalid_action_changes_nothing(|| Pendulum::new(cfg).unwrap());
        }
        for cfg in minigrid_empty_all() {
            check_invalid_action_changes_nothing(|| MiniGridEmpty::new(cfg).unwrap());
        }
        for cfg in minigrid_doorkey_all() {
            check_invalid_action_changes_nothing(|| MiniGridDoorKey::new(cfg).unwrap());
        }
    }

    #[test]
    fn test_step_after_end_changes_nothing() {
        for cfg in gridworld_all() {
            check_step_after_end_changes_nothing(|| GridWorld::new(cfg).unwrap());
        }
        for cfg in cartpole_all() {
            check_step_after_end_changes_nothing(|| CartPole::new(cfg).unwrap());
        }
        for cfg in pong_all() {
            check_step_after_end_changes_nothing(|| Pong::new(cfg).unwrap());
        }
        for cfg in pendulum_all() {
            check_step_after_end_changes_nothing(|| Pendulum::new(cfg).unwrap());
        }
        for cfg in minigrid_empty_all() {
            check_step_after_end_changes_nothing(|| MiniGridEmpty::new(cfg).unwrap());
        }
        for cfg in minigrid_doorkey_all() {
            check_step_after_end_changes_nothing(|| MiniGridDoorKey::new(cfg).unwrap());
        }
    }

    #[test]
    fn test_observations_stay_within_bounds() {
        check_observations_stay_within_bounds(GridWorld::default, 50);
        check_observations_stay_within_bounds(CartPole::default, 50);
        check_observations_stay_within_bounds(Pong::default, 50);
        check_observations_stay_within_bounds(Pendulum::default, 50);
        check_observations_stay_within_bounds(MiniGridEmpty::default, 20);
        check_observations_stay_within_bounds(MiniGridDoorKey::default, 20);

        for cfg in gridworld_unusual() {
            check_observations_stay_within_bounds(|| GridWorld::new(cfg).unwrap(), 5);
        }
        for cfg in cartpole_unusual() {
            check_observations_stay_within_bounds(|| CartPole::new(cfg).unwrap(), 5);
        }
        for cfg in pong_unusual() {
            check_observations_stay_within_bounds(|| Pong::new(cfg).unwrap(), 5);
        }
        for cfg in pendulum_unusual() {
            check_observations_stay_within_bounds(|| Pendulum::new(cfg).unwrap(), 5);
        }
        for cfg in minigrid_empty_unusual() {
            check_observations_stay_within_bounds(|| MiniGridEmpty::new(cfg).unwrap(), 5);
        }
        for cfg in minigrid_doorkey_unusual() {
            check_observations_stay_within_bounds(|| MiniGridDoorKey::new(cfg).unwrap(), 5);
        }
    }

    #[test]
    fn test_spaces_are_valid_and_match_types() {
        for cfg in gridworld_all() {
            check_spaces_match_types(&GridWorld::new(cfg).unwrap());
        }
        for cfg in cartpole_all() {
            check_spaces_match_types(&CartPole::new(cfg).unwrap());
        }
        for cfg in pong_all() {
            check_spaces_match_types(&Pong::new(cfg).unwrap());
        }
        for cfg in pendulum_all() {
            check_spaces_match_types(&Pendulum::new(cfg).unwrap());
        }
        for cfg in minigrid_empty_all() {
            check_spaces_match_types(&MiniGridEmpty::new(cfg).unwrap());
        }
        for cfg in minigrid_doorkey_all() {
            check_spaces_match_types(&MiniGridDoorKey::new(cfg).unwrap());
        }
    }

    #[test]
    fn test_failed_step_leaves_buffer_alone() {
        for cfg in gridworld_all() {
            check_failed_step_leaves_buffer_alone(|| GridWorld::new(cfg).unwrap());
        }
        for cfg in cartpole_all() {
            check_failed_step_leaves_buffer_alone(|| CartPole::new(cfg).unwrap());
        }
        for cfg in pong_all() {
            check_failed_step_leaves_buffer_alone(|| Pong::new(cfg).unwrap());
        }
        for cfg in pendulum_all() {
            check_failed_step_leaves_buffer_alone(|| Pendulum::new(cfg).unwrap());
        }
        for cfg in minigrid_empty_all() {
            check_failed_step_leaves_buffer_alone(|| MiniGridEmpty::new(cfg).unwrap());
        }
        for cfg in minigrid_doorkey_all() {
            check_failed_step_leaves_buffer_alone(|| MiniGridDoorKey::new(cfg).unwrap());
        }
    }

    #[test]
    fn test_wrong_buffer_length_panics() {
        check_wrong_buffer_length_panics(GridWorld::default);
        check_wrong_buffer_length_panics(CartPole::default);
        check_wrong_buffer_length_panics(Pong::default);
        check_wrong_buffer_length_panics(Pendulum::default);
        check_wrong_buffer_length_panics(MiniGridEmpty::default);
        check_wrong_buffer_length_panics(MiniGridDoorKey::default);
    }
}
