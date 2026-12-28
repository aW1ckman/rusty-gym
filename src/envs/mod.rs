pub mod cartpole;
pub mod gridworld;
pub mod pong;

#[cfg(test)]
mod tests {
    use super::{cartpole::CartPole, gridworld::GridWorld, pong::Pong};
    use crate::core::{
        environment::{Environment, StepError},
        spaces::Space,
    };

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
}
