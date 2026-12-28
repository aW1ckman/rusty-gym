use crate::core::{
    environment::{Environment, StepError, StepOutcome},
    spaces::Space,
};
use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus};

const GRAVITY: f32 = 9.8;
const CART_MASS: f32 = 1.0;
const POLE_MASS: f32 = 0.1;
const POLE_HALF_LENGTH: f32 = 0.5;
const FORCE_MAGNITUDE: f32 = 10.0;
const TIMESTEP: f32 = 0.02;

const MAXSTEPS: usize = 500;
pub struct CartPole {
    cart_pos: f32,
    cart_vel: f32,
    pole_angle: f32,
    pole_vel: f32,
    steps: usize,
    terminated: bool,
    truncated: bool,
    obs_labels: Vec<String>,
    rng: Xoshiro256PlusPlus,
}

impl CartPole {
    pub fn new() -> Self {
        let mut cart_pole = Self::default();
        cart_pole.reset(None);
        cart_pole
    }

    fn write_observation(&self, observation: &mut [f32]) {
        observation.copy_from_slice(&[
            self.cart_pos,
            self.cart_vel,
            self.pole_angle,
            self.pole_vel,
        ]);
    }
}

impl Default for CartPole {
    fn default() -> Self {
        CartPole {
            cart_pos: 0.0,
            cart_vel: 0.0,
            pole_angle: 0.0,
            pole_vel: 0.0,
            steps: 0,
            terminated: false,
            truncated: false,
            obs_labels: vec![
                "cart_pos".to_string(),
                "cart_vel".to_string(),
                "pole_angle".to_string(),
                "pole_vel".to_string(),
            ],
            rng: rand::make_rng(),
        }
    }
}

impl Environment for CartPole {
    fn observation_len(&self) -> usize {
        4
    }

    fn reset_into(&mut self, seed: Option<u64>, observation: &mut [f32]) {
        assert_eq!(
            observation.len(),
            self.observation_len(),
            "observation slice has the wrong length"
        );
        if let Some(seed) = seed {
            self.rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        }
        self.cart_pos = self.rng.random_range(-0.05..0.05);
        self.cart_vel = self.rng.random_range(-0.05..0.05);
        self.pole_angle = self.rng.random_range(-0.05..0.05);
        self.pole_vel = self.rng.random_range(-0.05..0.05);
        self.steps = 0;
        self.terminated = false;
        self.truncated = false;
        self.write_observation(observation);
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
        let reward: f32;
        let cartpole_action =
            CartPoleAction::try_from(action).map_err(|_| StepError::InvalidAction(action))?;
        self.steps += 1;

        let force = match cartpole_action {
            CartPoleAction::Left => -FORCE_MAGNITUDE,
            CartPoleAction::Right => FORCE_MAGNITUDE,
        };
        let total_mass = CART_MASS + POLE_MASS;
        // Intermediary accelertation calculation
        let temp: f32 = (force
            + POLE_MASS * POLE_HALF_LENGTH * self.pole_vel.powi(2) * self.pole_angle.sin())
            / total_mass;

        // Angular acceleration
        let theta_ddot = (GRAVITY * self.pole_angle.sin() - self.pole_angle.cos() * temp)
            / (POLE_HALF_LENGTH
                * (4.0 / 3.0 - POLE_MASS * self.pole_angle.cos().powi(2) / total_mass));

        // Cart acceleration
        let x_ddot =
            temp - POLE_MASS * POLE_HALF_LENGTH * theta_ddot * self.pole_angle.cos() / total_mass;

        // Euler integration
        self.cart_pos += TIMESTEP * self.cart_vel;
        self.cart_vel += TIMESTEP * x_ddot;
        self.pole_angle += TIMESTEP * self.pole_vel;
        self.pole_vel += TIMESTEP * theta_ddot;

        if self.steps >= MAXSTEPS {
            self.truncated = true;
        }

        if (self.pole_angle.abs() > 12.0_f32.to_radians()) || (self.cart_pos.abs() > 2.4) {
            self.terminated = true;
            reward = 0.0;
        } else {
            reward = 1.0;
        }

        self.write_observation(observation);

        Ok(StepOutcome {
            reward,
            terminated: self.terminated,
            truncated: self.truncated,
        })
    }

    fn is_terminal(&self) -> bool {
        self.terminated || self.truncated
    }

    fn observation_bounds(&self) -> Space {
        Space::Box {
            low: vec![-4.8, -f32::INFINITY, -0.418, -f32::INFINITY],
            high: vec![4.8, f32::INFINITY, 0.418, f32::INFINITY],
            labels: self.obs_labels.clone(),
        }
    }

    fn action_space(&self) -> Space {
        Space::Discrete(2)
    }

    fn name(&self) -> &str {
        "CartPole"
    }
}

pub enum CartPoleAction {
    Left = 0,
    Right = 1,
}

impl TryFrom<usize> for CartPoleAction {
    type Error = ();

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(CartPoleAction::Left),
            1 => Ok(CartPoleAction::Right),
            _ => Err(()),
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    impl CartPole {
        fn fixed_vals() -> Self {
            // Used for confirming calculations
            CartPole {
                cart_pos: 1.0,
                cart_vel: 0.5,
                pole_angle: 0.0,
                pole_vel: 0.5,
                steps: 0,
                terminated: false,
                truncated: false,
                obs_labels: vec![
                    "cart_pos".to_string(),
                    "cart_vel".to_string(),
                    "pole_angle".to_string(),
                    "pole_vel".to_string(),
                ],
                rng: Xoshiro256PlusPlus::seed_from_u64(0),
            }
        }
    }

    #[test]
    fn test_reset() {
        let mut env = CartPole::default();
        env.reset(None);
        assert_eq!(env.steps, 0);
        assert!(!env.terminated);
        assert!(!env.truncated);
        assert!(env.cart_pos < 0.05);
        assert!(env.cart_pos > -0.05);
        assert!(env.cart_vel < 0.05);
        assert!(env.cart_vel > -0.05);
        assert!(env.pole_angle < 0.05);
        assert!(env.pole_angle > -0.05);
        assert!(env.pole_vel < 0.05);
        assert!(env.pole_vel > -0.05);
    }

    #[test]
    fn test_step_result() {
        let mut env = CartPole::fixed_vals();
        // Left
        let step_res = env.step(0).unwrap();
        assert!(step_res.observation[0] == 1.01);
        assert!(step_res.observation[2] == 0.01);
        assert!((step_res.observation[1] - 0.3049).abs() < 1e-4);
        assert!((step_res.observation[3] - 0.7927).abs() < 1e-4);
        assert!(!step_res.truncated);
        assert!(!step_res.terminated);
        assert_eq!(step_res.reward, 1.0);
    }

    #[test]
    fn test_invalid_action() {
        let mut env = CartPole::fixed_vals();

        assert_eq!(env.step(10), Err(StepError::InvalidAction(10)));

        /*
        cart_pos: 1.0,
        cart_vel: 0.5,
        pole_angle: 0.0,
        pole_vel: 0.5,
        */
        assert_eq!(env.cart_pos, 1.0);
        assert_eq!(env.cart_vel, 0.5);
        assert_eq!(env.pole_angle, 0.0);
        assert_eq!(env.pole_vel, 0.5);
        assert_eq!(env.steps, 0);
    }

    #[test]
    fn test_angle_threshold() {
        let mut env = CartPole::fixed_vals();
        env.pole_angle = 11.9_f32.to_radians();
        let step_res = env.step(1).unwrap();

        assert!(step_res.terminated);
        assert_eq!(step_res.reward, 0.0);
    }

    #[test]
    fn test_cart_pos_threshold() {
        let mut env = CartPole::fixed_vals();
        env.cart_pos = 2.399;
        let step_res = env.step(1).unwrap();

        assert!(step_res.terminated);
        assert_eq!(step_res.reward, 0.0);
    }

    #[test]
    fn test_step_count_threshold() {
        let mut env = CartPole::fixed_vals();
        env.steps = 499;
        let step_res = env.step(0).unwrap();

        assert!(step_res.truncated);
        assert_eq!(step_res.reward, 1.0);
        assert_eq!(env.step(0), Err(StepError::EpisodeEnded));
    }

    #[test]
    fn test_same_seed_repeats_episode() {
        let actions = [0, 1];
        for seed in 0..20 {
            let mut used = CartPole::default();
            used.reset(Some(seed + 100));
            for action in [0, 1, 0, 1, 0] {
                used.step(action).unwrap();
            }

            let mut fresh = CartPole::default();

            let obs_used = used.reset(Some(seed));
            let obs_fresh = fresh.reset(Some(seed));
            assert_eq!(obs_used, obs_fresh);

            let mut step = 0;
            while !used.is_terminal() {
                let action = actions[step % actions.len()];
                let res_used = used.step(action).unwrap();
                let res_fresh = fresh.step(action).unwrap();
                assert_eq!(res_used.observation, res_fresh.observation);
                assert_eq!(res_used.reward, res_fresh.reward);
                assert_eq!(res_used.terminated, res_fresh.terminated);
                assert_eq!(res_used.truncated, res_fresh.truncated);
                step += 1;
            }
            assert!(fresh.is_terminal());
        }
    }

    #[test]
    fn test_different_seeds_differ() {
        let mut env = CartPole::default();
        let obs_one = env.reset(Some(1));
        let obs_two = env.reset(Some(2));
        assert_ne!(obs_one, obs_two);
    }

    #[test]
    fn test_reset_without_seed_continues() {
        let mut env_a = CartPole::default();
        let first_a = env_a.reset(Some(1));
        let second_a = env_a.reset(None);
        assert_ne!(first_a, second_a);

        let mut env_b = CartPole::default();
        let first_b = env_b.reset(Some(1));
        let second_b = env_b.reset(None);
        assert_eq!(first_a, first_b);
        assert_eq!(second_a, second_b);
    }

    #[test]
    fn test_new_environments_vary() {
        let env_a = CartPole::default();
        let env_b = CartPole::default();
        assert_ne!(env_a.rng, env_b.rng);
    }
}
