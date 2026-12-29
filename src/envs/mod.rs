pub mod cartpole;
pub mod gridworld;
pub mod pong;
pub mod setting;
pub mod spec;

#[cfg(test)]
mod tests {
    use super::{
        cartpole::{CartPole, CartPoleConfig},
        gridworld::{GridWorld, GridWorldConfig},
        pong::{Pong, PongConfig},
    };
    use crate::core::{
        environment::{Environment, StepError},
        spaces::Space,
    };
    use std::panic::{AssertUnwindSafe, catch_unwind};

    fn default_envs() -> Vec<Box<dyn Environment>> {
        vec![
            Box::new(GridWorld::default()),
            Box::new(CartPole::default()),
            Box::new(Pong::default()),
        ]
    }

    fn unusual_envs() -> Vec<Box<dyn Environment>> {
        let mut envs: Vec<Box<dyn Environment>> = Vec::new();

        let gw_setters: [fn(&mut GridWorldConfig); 10] = [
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
        for set in gw_setters {
            let mut config = GridWorldConfig::default();
            set(&mut config);
            envs.push(Box::new(GridWorld::new(config).unwrap()));
        }

        let cp_setters: [fn(&mut CartPoleConfig); 27] = [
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
        for set in cp_setters {
            let mut config = CartPoleConfig::default();
            set(&mut config);
            envs.push(Box::new(CartPole::new(config).unwrap()));
        }

        let pong_setters: [fn(&mut PongConfig); 28] = [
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
        for set in pong_setters {
            let mut config = PongConfig::default();
            set(&mut config);
            envs.push(Box::new(Pong::new(config).unwrap()));
        }

        envs
    }

    fn all_envs() -> Vec<Box<dyn Environment>> {
        let mut envs = default_envs();
        envs.extend(unusual_envs());
        envs
    }

    // Every environment except those that ignore the seed.
    fn random_envs() -> Vec<Box<dyn Environment>> {
        let mut envs = default_envs();
        envs.retain(|env| env.name() != "GridWorld");
        envs
    }

    fn num_actions(env: &dyn Environment) -> usize {
        match env.action_space() {
            Space::Discrete(n) => n,
            _ => panic!("expected discrete action space for {}", env.name()),
        }
    }

    fn assert_within_bounds(env: &dyn Environment, obs: &[f32]) {
        let Space::Box { low, high, .. } = env.observation_bounds() else {
            panic!("expected box observation bounds for {}", env.name());
        };
        assert_eq!(obs.len(), low.len(), "{} observation length", env.name());
        for (i, &val) in obs.iter().enumerate() {
            assert!(
                val.is_finite(),
                "{} observation[{i}] = {val} is not finite",
                env.name()
            );
            assert!(
                val >= low[i] && val <= high[i],
                "{} observation[{i}] = {val} outside [{}, {}]",
                env.name(),
                low[i],
                high[i]
            );
        }
    }

    #[test]
    fn test_same_seed_repeats_episode() {
        for (mut used, mut fresh) in all_envs().into_iter().zip(all_envs()) {
            let n = num_actions(used.as_ref());
            for seed in 0..5 {
                // Part of another episode must leave nothing behind.
                used.reset(Some(seed + 100));
                for step in 0..5 {
                    if !used.is_terminal() {
                        used.step(step % n).unwrap();
                    }
                }

                assert_eq!(used.reset(Some(seed)), fresh.reset(Some(seed)));
                let mut step = 0;
                while !used.is_terminal() {
                    assert_eq!(used.step(step % n), fresh.step(step % n));
                    step += 1;
                }
                assert!(fresh.is_terminal());
            }
        }
    }

    #[test]
    fn test_different_seeds_differ() {
        for mut env in random_envs() {
            assert_ne!(env.reset(Some(1)), env.reset(Some(2)), "{}", env.name());
        }
    }

    #[test]
    fn test_reset_without_seed_continues() {
        for (mut env_a, mut env_b) in random_envs().into_iter().zip(random_envs()) {
            let first = env_a.reset(Some(1));
            let second = env_a.reset(None);
            assert_ne!(first, second, "{}", env_a.name());
            assert_eq!(env_b.reset(Some(1)), first);
            assert_eq!(env_b.reset(None), second);
        }
    }

    #[test]
    fn test_invalid_action_changes_nothing() {
        for (mut env_a, mut env_b) in all_envs().into_iter().zip(all_envs()) {
            let n = num_actions(env_a.as_ref());
            env_a.reset(Some(1));
            env_b.reset(Some(1));

            for _ in 0..100 {
                assert_eq!(env_a.step(n), Err(StepError::InvalidAction(n)));
            }
            for _ in 0..100 {
                assert_eq!(
                    env_a.step(usize::MAX),
                    Err(StepError::InvalidAction(usize::MAX))
                );
            }

            let mut step = 0;
            while !env_a.is_terminal() {
                let action = step % n;
                assert_eq!(env_a.step(action), env_b.step(action));
                step += 1;
            }
            assert!(env_b.is_terminal());
            assert_eq!(env_a.reset(None), env_b.reset(None));
        }
    }

    #[test]
    fn test_step_after_end_changes_nothing() {
        for (mut env_a, mut env_b) in all_envs().into_iter().zip(all_envs()) {
            let n = num_actions(env_a.as_ref());
            env_a.reset(Some(1));
            env_b.reset(Some(1));

            let mut step = 0;
            while !env_a.is_terminal() {
                let action = step % n;
                env_a.step(action).unwrap();
                env_b.step(action).unwrap();
                step += 1;
            }
            assert!(env_b.is_terminal());

            for _ in 0..10 {
                assert_eq!(env_a.step(0), Err(StepError::EpisodeEnded));
            }
            assert_eq!(env_a.step(n), Err(StepError::EpisodeEnded));

            assert!(env_a.is_terminal());
            assert_eq!(env_a.reset(None), env_b.reset(None));
            assert!(env_a.step(0).is_ok());
        }
    }

    #[test]
    fn test_observations_stay_within_bounds() {
        for (envs, seeds) in [(default_envs(), 50u64), (unusual_envs(), 5u64)] {
            for mut env in envs {
                let n = num_actions(env.as_ref());
                for seed in 0..seeds {
                    let obs = env.reset(Some(seed));
                    assert_within_bounds(env.as_ref(), &obs);

                    let mut step = 0;
                    while !env.is_terminal() {
                        let res = env.step(step % n).unwrap();
                        assert_within_bounds(env.as_ref(), &res.observation);
                        step += 1;
                    }
                }
            }
        }
    }

    #[test]
    fn test_observation_len_matches_bounds() {
        for env in all_envs() {
            let Space::Box { low, high, labels } = env.observation_bounds() else {
                panic!("expected box observation bounds for {}", env.name());
            };
            assert_eq!(env.observation_len(), labels.len(), "{} labels", env.name());
            assert_eq!(env.observation_len(), low.len(), "{} low len", env.name());
            assert_eq!(env.observation_len(), high.len(), "{} high len", env.name());
        }
    }

    #[test]
    fn test_failed_step_leaves_buffer_alone() {
        const MARKER: f32 = -999.25;
        for mut env in all_envs() {
            let n = num_actions(env.as_ref());
            let len = env.observation_len();
            let expected = vec![MARKER; len];

            env.reset(Some(1));
            let mut buf = expected.clone();
            assert_eq!(env.step_into(n, &mut buf), Err(StepError::InvalidAction(n)));
            assert_eq!(buf, expected);

            let mut step = 0;
            while !env.is_terminal() {
                env.step(step % n).unwrap();
                step += 1;
            }

            let mut buf = expected.clone();
            assert_eq!(env.step_into(0, &mut buf), Err(StepError::EpisodeEnded));
            assert_eq!(buf, expected);
        }
    }

    #[test]
    fn test_wrong_buffer_length_panics() {
        for make in 0..default_envs().len() {
            for extra in [-1, 1] {
                let call = |step: bool| {
                    let mut env = default_envs().swap_remove(make);
                    env.reset(Some(1));
                    let len = env.observation_len().checked_add_signed(extra).unwrap();
                    let mut buf = vec![0.0; len];
                    catch_unwind(AssertUnwindSafe(|| {
                        if step {
                            let _ = env.step_into(0, &mut buf);
                        } else {
                            env.reset_into(None, &mut buf);
                        }
                    }))
                };
                assert!(call(true).is_err());
                assert!(call(false).is_err());
            }
        }
    }
}
