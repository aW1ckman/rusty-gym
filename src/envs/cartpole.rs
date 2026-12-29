use crate::core::{
    environment::{Environment, StepError, StepOutcome},
    spaces::Space,
};
use crate::envs::setting::{SettingError, check};
use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus};

/// Settings for a [`CartPole`] environment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CartPoleConfig {
    /// Maximum steps per episode before truncation. Must be at least 1.
    pub max_steps: usize,
    /// Downward gravitational acceleration in m/s^2. Must be between 0 and 100.
    pub gravity: f32,
    /// Mass of the cart in kg. Must be between 0.001 and 1000.
    pub cart_mass: f32,
    /// Mass of the pole in kg. Must be between 0.001 and 1000.
    pub pole_mass: f32,
    /// Half the length of the pole in metres. Must be between 0.01 and 100.
    pub pole_half_length: f32,
    /// Magnitude of the horizontal force applied on each step in newtons. Must be above 0 and at
    /// most 1000.
    pub force_magnitude: f32,
    /// Duration of one Euler integration step in seconds. Must be between 0.0001 and 1.
    pub timestep: f32,
    /// Distance of the cart from the centre that ends the episode, in metres. Must be between 0.1
    /// and 1000.
    pub position_limit: f32,
    /// Pole angle from upright that ends the episode, in degrees. Must be between 0.1 and 180.
    pub angle_limit_degrees: f32,
    /// Half-width of the uniform starting range for position (metres), cart velocity (m/s),
    /// pole angle (radians) and pole angular velocity (rad/s). Must be between 0 and 10. The
    /// position and angle never start beyond their own limits, so a low limit narrows their range.
    pub start_range: f32,
    /// Reward given on a step that does not terminate. Must be finite.
    pub step_reward: f32,
    /// Reward given on the step that terminates the episode. Must be finite.
    pub fall_reward: f32,
}

impl Default for CartPoleConfig {
    fn default() -> Self {
        CartPoleConfig {
            max_steps: 500,
            gravity: 9.8,
            cart_mass: 1.0,
            pole_mass: 0.1,
            pole_half_length: 0.5,
            force_magnitude: 10.0,
            timestep: 0.02,
            position_limit: 2.4,
            angle_limit_degrees: 12.0,
            start_range: 0.05,
            step_reward: 1.0,
            fall_reward: 0.0,
        }
    }
}

impl CartPoleConfig {
    /// Checks that every setting is within its allowed range.
    /// Fails with a [`SettingError`] naming the first invalid setting.
    pub fn validate(&self) -> Result<(), SettingError> {
        check(self.max_steps >= 1, "max_steps", "at least 1")?;
        check(
            (0.0..=100.0).contains(&self.gravity),
            "gravity",
            "between 0 and 100",
        )?;
        check(
            (0.001..=1000.0).contains(&self.cart_mass),
            "cart_mass",
            "between 0.001 and 1000",
        )?;
        check(
            (0.001..=1000.0).contains(&self.pole_mass),
            "pole_mass",
            "between 0.001 and 1000",
        )?;
        check(
            (0.01..=100.0).contains(&self.pole_half_length),
            "pole_half_length",
            "between 0.01 and 100",
        )?;
        check(
            self.force_magnitude > 0.0 && self.force_magnitude <= 1000.0,
            "force_magnitude",
            "above 0 and at most 1000",
        )?;
        check(
            (0.0001..=1.0).contains(&self.timestep),
            "timestep",
            "between 0.0001 and 1",
        )?;
        check(
            (0.1..=1000.0).contains(&self.position_limit),
            "position_limit",
            "between 0.1 and 1000",
        )?;
        check(
            (0.1..=180.0).contains(&self.angle_limit_degrees),
            "angle_limit_degrees",
            "between 0.1 and 180",
        )?;
        check(
            (0.0..=10.0).contains(&self.start_range),
            "start_range",
            "between 0 and 10",
        )?;
        check(self.step_reward.is_finite(), "step_reward", "finite")?;
        check(self.fall_reward.is_finite(), "fall_reward", "finite")?;
        Ok(())
    }
}

pub struct CartPole {
    config: CartPoleConfig,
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
    /// Creates a new `CartPole` from `config`, already reset and ready to step.
    /// Fails with a [`SettingError`] if `config` is invalid.
    pub fn new(config: CartPoleConfig) -> Result<Self, SettingError> {
        config.validate()?;
        let mut cart_pole = CartPole {
            config,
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
        };
        cart_pole.reset(None);
        Ok(cart_pole)
    }

    fn position_bound(&self) -> f32 {
        self.config.position_limit * 2.0
    }

    fn angle_bound(&self) -> f32 {
        self.config.angle_limit_degrees.to_radians() * 2.0
    }

    fn draw_start(&mut self, half_width: f32) -> f32 {
        if half_width == 0.0 {
            return 0.0;
        }
        self.rng.random_range(-half_width..half_width)
    }

    fn write_observation(&self, observation: &mut [f32]) {
        let pos_bound = self.position_bound();
        let angle_bound = self.angle_bound();
        observation.copy_from_slice(&[
            self.cart_pos.clamp(-pos_bound, pos_bound),
            self.cart_vel,
            self.pole_angle.clamp(-angle_bound, angle_bound),
            self.pole_vel,
        ]);
    }
}

impl Default for CartPole {
    fn default() -> Self {
        Self::new(CartPoleConfig::default()).expect("default CartPoleConfig is valid")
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
        let range = self.config.start_range;
        let angle_limit = self.config.angle_limit_degrees.to_radians();
        self.cart_pos = self.draw_start(range.min(self.config.position_limit));
        self.cart_vel = self.draw_start(range);
        self.pole_angle = self.draw_start(range.min(angle_limit));
        self.pole_vel = self.draw_start(range);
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
        let cartpole_action =
            CartPoleAction::try_from(action).map_err(|_| StepError::InvalidAction(action))?;
        self.steps += 1;

        let force = match cartpole_action {
            CartPoleAction::Left => -self.config.force_magnitude,
            CartPoleAction::Right => self.config.force_magnitude,
        };
        let total_mass = self.config.cart_mass + self.config.pole_mass;
        // Intermediary acceleration calculation
        let temp: f32 = (force
            + self.config.pole_mass
                * self.config.pole_half_length
                * self.pole_vel.powi(2)
                * self.pole_angle.sin())
            / total_mass;

        // Angular acceleration
        let theta_ddot = (self.config.gravity * self.pole_angle.sin()
            - self.pole_angle.cos() * temp)
            / (self.config.pole_half_length
                * (4.0 / 3.0 - self.config.pole_mass * self.pole_angle.cos().powi(2) / total_mass));

        // Cart acceleration
        let x_ddot = temp
            - self.config.pole_mass
                * self.config.pole_half_length
                * theta_ddot
                * self.pole_angle.cos()
                / total_mass;

        // Euler integration
        self.cart_pos += self.config.timestep * self.cart_vel;
        self.cart_vel += self.config.timestep * x_ddot;
        self.pole_angle += self.config.timestep * self.pole_vel;
        self.pole_vel += self.config.timestep * theta_ddot;

        if self.steps >= self.config.max_steps {
            self.truncated = true;
        }

        let reward = if (self.pole_angle.abs() > self.config.angle_limit_degrees.to_radians())
            || (self.cart_pos.abs() > self.config.position_limit)
        {
            self.terminated = true;
            self.config.fall_reward
        } else {
            self.config.step_reward
        };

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
        let pos_bound = self.position_bound();
        let angle_bound = self.angle_bound();
        Space::Box {
            low: vec![-pos_bound, -f32::INFINITY, -angle_bound, -f32::INFINITY],
            high: vec![pos_bound, f32::INFINITY, angle_bound, f32::INFINITY],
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
                config: CartPoleConfig::default(),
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
    fn test_zero_start_range_starts_at_zero() {
        let mut env = CartPole::new(CartPoleConfig {
            start_range: 0.0,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(env.reset(Some(1)), vec![0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_observation_bounds_are_twice_limits() {
        let env = CartPole::default();
        let Space::Box { low, high, .. } = env.observation_bounds() else {
            panic!("expected box observation bounds");
        };
        assert_eq!(low[0], -4.8);
        assert_eq!(high[0], 4.8);
        assert_eq!(low[2], -0.41887903);
        assert_eq!(high[2], 0.41887903);
    }

    #[test]
    fn test_extreme_step_clamps_observation_only() {
        let mut env = CartPole::fixed_vals();
        env.config.timestep = 1.0;
        env.cart_vel = 10.0;
        env.pole_vel = 5.0;
        let res = env.step(1).unwrap();
        assert!(res.terminated);
        assert!(env.cart_pos > env.position_bound());
        assert!(env.pole_angle > env.angle_bound());
        assert_eq!(res.observation[0], env.position_bound());
        assert_eq!(res.observation[2], env.angle_bound());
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

    #[test]
    fn test_bad_settings_are_rejected() {
        let assert_bad = |config: CartPoleConfig, setting, rule| {
            let expected = SettingError { setting, rule };
            assert_eq!(config.validate(), Err(expected), "{config:?}");
            assert_eq!(CartPole::new(config).err(), Some(expected), "{config:?}");
        };

        type Setter = fn(&mut CartPoleConfig, f32);
        type Case<'a> = (Setter, &'static str, &'static str, &'a [f32], &'a [f32]);
        let cases: [Case<'_>; 11] = [
            (
                |c, v| c.gravity = v,
                "gravity",
                "between 0 and 100",
                &[-0.01, 100.01],
                &[0.0, 100.0],
            ),
            (
                |c, v| c.cart_mass = v,
                "cart_mass",
                "between 0.001 and 1000",
                &[0.0009, 1000.1],
                &[0.001, 1000.0],
            ),
            (
                |c, v| c.pole_mass = v,
                "pole_mass",
                "between 0.001 and 1000",
                &[0.0009, 1000.1],
                &[0.001, 1000.0],
            ),
            (
                |c, v| c.pole_half_length = v,
                "pole_half_length",
                "between 0.01 and 100",
                &[0.009, 100.1],
                &[0.01, 100.0],
            ),
            (
                |c, v| c.force_magnitude = v,
                "force_magnitude",
                "above 0 and at most 1000",
                &[0.0, -1.0, 1000.1],
                &[1e-4, 1000.0],
            ),
            (
                |c, v| c.timestep = v,
                "timestep",
                "between 0.0001 and 1",
                &[0.00009, 1.001],
                &[0.0001, 1.0],
            ),
            (
                |c, v| c.position_limit = v,
                "position_limit",
                "between 0.1 and 1000",
                &[0.09, 1000.1],
                &[0.1, 1000.0],
            ),
            (
                |c, v| c.angle_limit_degrees = v,
                "angle_limit_degrees",
                "between 0.1 and 180",
                &[0.09, 180.1],
                &[3.0, 180.0],
            ),
            (
                |c, v| c.start_range = v,
                "start_range",
                "between 0 and 10",
                &[-0.001, 10.01],
                &[0.0, 10.0],
            ),
            (
                |c, v| c.step_reward = v,
                "step_reward",
                "finite",
                &[],
                &[-10.0, 0.0, 10.0],
            ),
            (
                |c, v| c.fall_reward = v,
                "fall_reward",
                "finite",
                &[],
                &[-10.0, 0.0, 10.0],
            ),
        ];

        for (set, name, rule, bad, good) in cases {
            for &v in bad
                .iter()
                .chain(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY])
            {
                let mut config = CartPoleConfig::default();
                set(&mut config, v);
                assert_bad(config, name, rule);
            }
            for &v in good {
                let mut config = CartPoleConfig::default();
                set(&mut config, v);
                assert_eq!(config.validate(), Ok(()), "{config:?}");
                assert!(CartPole::new(config).is_ok(), "{config:?}");
            }
        }

        let default = CartPoleConfig::default();
        assert_bad(
            CartPoleConfig {
                max_steps: 0,
                ..default
            },
            "max_steps",
            "at least 1",
        );
    }

    #[test]
    fn test_low_limits_narrow_the_start() {
        let config = CartPoleConfig {
            position_limit: 0.1,
            angle_limit_degrees: 1.0,
            start_range: 2.0,
            ..Default::default()
        };
        let angle_limit = 1.0_f32.to_radians();
        let mut env = CartPole::new(config).unwrap();
        let starts: Vec<Vec<f32>> = (0..200).map(|seed| env.reset(Some(seed))).collect();
        for (part, limit) in [(0, 0.1), (1, 2.0), (2, angle_limit), (3, 2.0)] {
            assert!(starts.iter().all(|start| start[part].abs() <= limit));
            assert!(starts.iter().any(|start| start[part].abs() > 0.9 * limit));
        }
    }

    #[test]
    fn test_each_setting_has_an_effect() {
        let trace = |config: CartPoleConfig| {
            let mut env = CartPole::new(config).unwrap();
            let bounds = env.observation_bounds();
            let start = env.reset(Some(7));
            let mut steps = Vec::new();
            for _ in 0..50 {
                if env.is_terminal() {
                    break;
                }
                steps.push(env.step(1).unwrap());
            }
            (bounds, start, steps)
        };

        let baseline = trace(CartPoleConfig::default());
        assert!(baseline.2.last().unwrap().terminated);
        type Edit = fn(&mut CartPoleConfig);
        let variants: [(Edit, &str); 12] = [
            (|c| c.max_steps = 3, "max_steps"),
            (|c| c.gravity = 5.0, "gravity"),
            (|c| c.cart_mass = 2.0, "cart_mass"),
            (|c| c.pole_mass = 0.2, "pole_mass"),
            (|c| c.pole_half_length = 0.8, "pole_half_length"),
            (|c| c.force_magnitude = 20.0, "force_magnitude"),
            (|c| c.timestep = 0.04, "timestep"),
            (|c| c.position_limit = 5.0, "position_limit"),
            (|c| c.angle_limit_degrees = 6.0, "angle_limit_degrees"),
            (|c| c.start_range = 0.1, "start_range"),
            (|c| c.step_reward = 2.0, "step_reward"),
            (|c| c.fall_reward = -1.0, "fall_reward"),
        ];

        for (set, name) in variants {
            let mut config = CartPoleConfig::default();
            set(&mut config);
            assert_ne!(
                trace(config),
                baseline,
                "changing {name} had no effect on episode or space"
            );
        }
    }
}
