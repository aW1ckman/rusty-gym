pub mod cartpole;
pub mod check;
pub mod gridworld;
#[cfg(feature = "minigrid")]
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

    #[cfg(feature = "minigrid")]
    use super::minigrid::{
        door_key::{MiniGridDoorKey, MiniGridDoorKeyConfig},
        empty::{MiniGridEmpty, MiniGridEmptyConfig},
    };
    use super::{
        cartpole::{CartPole, CartPoleConfig},
        check::{check_environment, check_finite_episodes},
        gridworld::{GridWorld, GridWorldConfig},
        pendulum::{Pendulum, PendulumConfig},
        pong::{Pong, PongConfig},
        registry::Registry,
        spec::BatchSpec,
        spec::EnvConfig,
    };
    use crate::core::{
        environment::{Environment, StepError},
        layout::{ActionKind, Array, Continuous, Discrete, Layout},
        layout::{Actions, PartData},
        spaces::ActionSpace,
    };
    use crate::open::{Location, open};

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

    #[cfg(feature = "minigrid")]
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

    #[cfg(feature = "minigrid")]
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

    #[cfg(feature = "minigrid")]
    fn minigrid_empty_all() -> Vec<MiniGridEmptyConfig> {
        let mut all = vec![MiniGridEmptyConfig::default()];
        all.extend(minigrid_empty_unusual());
        all
    }

    #[cfg(feature = "minigrid")]
    fn minigrid_doorkey_all() -> Vec<MiniGridDoorKeyConfig> {
        let mut all = vec![MiniGridDoorKeyConfig::default()];
        all.extend(minigrid_doorkey_unusual());
        all
    }

    fn check_different_seeds_differ<E>(make: impl Fn() -> E)
    where
        E: Environment,
        <E::Observation as Layout>::Store: PartialEq + Debug,
    {
        let mut env = make();
        assert_ne!(env.reset(Some(1)), env.reset(Some(2)));
    }

    fn check_reset_without_seed_carries_on<E>(make: impl Fn() -> E)
    where
        E: Environment,
        <E::Observation as Layout>::Store: PartialEq + Debug,
    {
        let mut env = make();
        let first = env.reset(Some(1));
        assert_ne!(env.reset(None), first);
    }

    /// The shared rules give actions of the right length, so wrong lengths are tried here.
    fn check_wrong_action_length_changes_nothing<E>(make: impl Fn() -> E)
    where
        E: Environment<Action = Continuous>,
        <E::Observation as Layout>::Store: PartialEq + Debug,
    {
        let mut tried = make();
        let mut twin = make();
        let space = tried.action_space();
        let wrong = [vec![], vec![0.0; space.len() + 1]];
        tried.reset(Some(1));
        twin.reset(Some(1));
        for action in &wrong {
            for _ in 0..20 {
                assert_eq!(tried.step(action), Err(StepError::InvalidAction));
            }
        }

        let mut step = 0u32;
        loop {
            let action = Continuous::valid(&space, step);
            let result = tried.step(&action).unwrap();
            assert_eq!(result, twin.step(&action).unwrap());
            if result.terminated || result.truncated {
                break;
            }
            step += 1;
        }
        for action in &wrong {
            assert_eq!(tried.step(action), Err(StepError::EpisodeEnded));
        }
        assert_eq!(tried.reset(None), twin.reset(None));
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

    #[track_caller]
    fn check_shared_rules<C: EnvConfig + Debug>(configs: Vec<C>) {
        for config in configs {
            if let Err(err) = check_environment(&config) {
                panic!("{config:?}: {err}");
            }
        }
    }

    #[test]
    fn test_gridworld_keeps_the_shared_rules() {
        check_shared_rules(gridworld_all());
    }

    #[test]
    fn test_cartpole_keeps_the_shared_rules() {
        check_shared_rules(cartpole_all());
    }

    #[test]
    fn test_pong_keeps_the_shared_rules() {
        check_shared_rules(pong_all());
    }

    #[test]
    fn test_pendulum_keeps_the_shared_rules() {
        check_shared_rules(pendulum_all());
    }

    #[cfg(feature = "minigrid")]
    #[test]
    fn test_minigrid_keeps_the_shared_rules() {
        check_shared_rules(minigrid_empty_all());
        check_shared_rules(minigrid_doorkey_all());
    }

    #[track_caller]
    fn check_finite<C: EnvConfig + Debug>(configs: Vec<C>, seeds: u64) {
        for config in configs {
            if let Err(err) = check_finite_episodes(&config, seeds) {
                panic!("{config:?}: {err}");
            }
        }
    }

    #[test]
    fn test_observations_stay_finite_over_many_seeds() {
        check_finite(vec![GridWorldConfig::default()], 50);
        check_finite(vec![CartPoleConfig::default()], 50);
        check_finite(vec![PongConfig::default()], 50);
        check_finite(vec![PendulumConfig::default()], 50);
        #[cfg(feature = "minigrid")]
        check_finite(vec![MiniGridEmptyConfig::default()], 20);
        #[cfg(feature = "minigrid")]
        check_finite(vec![MiniGridDoorKeyConfig::default()], 20);

        check_finite(gridworld_unusual(), 5);
        check_finite(cartpole_unusual(), 5);
        check_finite(pong_unusual(), 5);
        check_finite(pendulum_unusual(), 5);
        #[cfg(feature = "minigrid")]
        check_finite(minigrid_empty_unusual(), 5);
        #[cfg(feature = "minigrid")]
        check_finite(minigrid_doorkey_unusual(), 5);
    }

    #[test]
    fn test_different_seeds_differ() {
        check_different_seeds_differ(CartPole::default);
        check_different_seeds_differ(Pong::default);
        check_different_seeds_differ(Pendulum::default);
        #[cfg(feature = "minigrid")]
        check_different_seeds_differ(|| {
            MiniGridEmpty::new(MiniGridEmptyConfig {
                random_start: true,
                ..Default::default()
            })
            .unwrap()
        });
        #[cfg(feature = "minigrid")]
        check_different_seeds_differ(MiniGridDoorKey::default);
    }

    #[test]
    fn test_reset_without_seed_carries_on() {
        check_reset_without_seed_carries_on(CartPole::default);
        check_reset_without_seed_carries_on(Pong::default);
        check_reset_without_seed_carries_on(Pendulum::default);
        #[cfg(feature = "minigrid")]
        check_reset_without_seed_carries_on(|| {
            MiniGridEmpty::new(MiniGridEmptyConfig {
                random_start: true,
                ..Default::default()
            })
            .unwrap()
        });
        #[cfg(feature = "minigrid")]
        check_reset_without_seed_carries_on(MiniGridDoorKey::default);
    }

    #[test]
    fn test_wrong_action_length_changes_nothing() {
        for cfg in pendulum_all() {
            check_wrong_action_length_changes_nothing(|| Pendulum::new(cfg).unwrap());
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
        #[cfg(feature = "minigrid")]
        for cfg in minigrid_empty_all() {
            check_failed_step_leaves_buffer_alone(|| MiniGridEmpty::new(cfg).unwrap());
        }
        #[cfg(feature = "minigrid")]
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
        #[cfg(feature = "minigrid")]
        check_wrong_buffer_length_panics(MiniGridEmpty::default);
        #[cfg(feature = "minigrid")]
        check_wrong_buffer_length_panics(MiniGridDoorKey::default);
    }

    // A client that names no version trusts the server's episodes, so a change to them has to show
    // in the version. The sums are compared loosely, because `sin` and `cos` differ slightly
    // between platforms.
    #[test]
    fn test_changed_episodes_need_a_new_version() {
        let expected = [
            ("CartPole", 1, 5017.017),
            ("GridWorld", 1, 2802.988),
            #[cfg(feature = "minigrid")]
            ("MiniGridDoorKey", 1, 503905.750),
            #[cfg(feature = "minigrid")]
            ("MiniGridEmpty", 1, 1612903.750),
            ("Pendulum", 1, -43677.379),
            ("Pong", 1, 12875.829),
        ];
        let environments = Registry::with_builtins().environments();
        assert_eq!(environments.len(), expected.len());
        let mut changed = Vec::new();
        for (env, (name, version, sum)) in environments.iter().zip(expected) {
            assert_eq!((env.name.as_str(), env.version), (name, version));
            let mut batch = open(&BatchSpec::named(name, 8), &Location::InProcess).unwrap();
            batch.reset(Some(7)).unwrap();
            let action_space = batch.action_space().clone();
            let mut actual = 0.0;
            for t in 0..60 {
                let choices: Vec<u32> = (0..8).map(|i| (t * 5 + t / 3 + i * 3) % 7).collect();
                let discrete: Vec<u32>;
                let continuous: Vec<f32>;
                let actions = match action_space {
                    ActionSpace::Discrete(limit) => {
                        discrete = choices.iter().map(|c| c % limit).collect();
                        Actions::Discrete(&discrete)
                    }
                    ActionSpace::Continuous { .. } => {
                        continuous = choices.iter().map(|&c| c as f32 * 0.5 - 1.5).collect();
                        Actions::Continuous(&continuous)
                    }
                };
                let step = batch.step(actions).unwrap();
                let mut add = |value: f64, place: usize| {
                    actual += value * ((place % 13) as f64 + f64::from(t) * 0.25);
                };
                for (_, data) in step.observations.parts() {
                    match data {
                        PartData::Real(v) => (0..).zip(v).for_each(|(i, &x)| add(x.into(), i)),
                        PartData::Byte(v) => (0..).zip(v).for_each(|(i, &x)| add(x.into(), i)),
                        PartData::Discrete(v) => (0..).zip(v).for_each(|(i, &x)| add(x.into(), i)),
                    }
                }
                (0..).zip(step.rewards).for_each(|(i, &x)| add(x.into(), i));
            }
            if (actual - sum).abs() > 1e-3 * sum.abs().max(1.0) {
                changed.push(format!("{name} gives {actual:.3} instead of {sum}"));
            }
        }
        assert!(
            changed.is_empty(),
            "episodes changed: {changed:?}; if you meant this, raise the VERSION of each \
             environment and update this test"
        );
    }
}
