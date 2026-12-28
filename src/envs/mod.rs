pub mod cartpole;
pub mod gridworld;
pub mod pong;
pub mod spec;

#[cfg(test)]
mod tests {
    use super::{cartpole::CartPole, gridworld::GridWorld, pong::Pong};
    use crate::core::{
        environment::{Environment, StepError},
        spaces::Space,
    };
    use std::panic::{AssertUnwindSafe, catch_unwind};

    fn all_envs() -> Vec<Box<dyn Environment>> {
        vec![
            Box::new(GridWorld::default()),
            Box::new(CartPole::default()),
            Box::new(Pong::default()),
        ]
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
                val >= low[i] && val <= high[i],
                "{} observation[{i}] = {val} outside [{}, {}]",
                env.name(),
                low[i],
                high[i]
            );
        }
    }

    #[test]
    fn test_invalid_action_changes_nothing() {
        for (mut env_a, mut env_b) in all_envs().into_iter().zip(all_envs()) {
            let n = num_actions(env_a.as_ref());
            env_a.reset(Some(1));
            env_b.reset(Some(1));

            for _ in 0..1000 {
                assert_eq!(env_a.step(n), Err(StepError::InvalidAction(n)));
            }
            for _ in 0..1000 {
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
        for mut env in all_envs() {
            let n = num_actions(env.as_ref());
            for seed in 0..50 {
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

    #[test]
    fn test_observation_len_matches_bounds() {
        for env in all_envs() {
            let Space::Box { low, high, .. } = env.observation_bounds() else {
                panic!("expected box observation bounds for {}", env.name());
            };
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
        for make in 0..all_envs().len() {
            for extra in [-1, 1] {
                let call = |step: bool| {
                    let mut env = all_envs().swap_remove(make);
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
