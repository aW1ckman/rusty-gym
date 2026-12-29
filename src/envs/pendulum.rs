use std::f32::consts::{PI, TAU};

use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus};

use crate::core::{
    environment::{Environment, StepError, StepOutcome},
    layout::{Array, Continuous},
    spaces::{ActionSpace, ObservationSpace, Space},
};
use crate::envs::setting::{SettingError, check, check_max_steps};
use crate::envs::spec::EnvConfig;
use crate::settings;

const OBS_LABELS: [&str; 3] = ["cos_angle", "sin_angle", "angular_speed"];

settings! {
    /// Settings for a [`Pendulum`] environment.
    #[derive(Copy)]
    pub struct PendulumConfig {
        /// Maximum steps per episode before truncation. Must be between 1 and 4294967295.
        pub max_steps: usize = 200,
        /// Downward gravitational acceleration in m/s^2. Must be between 0 and 100.
        pub gravity: f32 = 10.0,
        /// Mass of the pendulum bob in kg. Must be between 0.001 and 1000.
        pub mass: f32 = 1.0,
        /// Length of the pendulum in metres. Must be between 0.01 and 100.
        pub length: f32 = 1.0,
        /// Duration of one integration step in seconds. Must be between 0.0001 and 1.
        pub timestep: f32 = 0.05,
        /// Largest torque magnitude applied by an action. Must be above 0 and at most 1000.
        pub max_torque: f32 = 2.0,
        /// Largest angular speed magnitude in rad/s. Must be above 0 and at most 1000.
        pub max_speed: f32 = 8.0,
        /// Half-width of the uniform starting angle range around upright, in radians.
        /// Must be between 0 and pi.
        pub start_angle: f32 = PI,
        /// Half-width of the uniform starting angular speed range in rad/s. Must be between 0
        /// and 1000. Narrowed to `max_speed` when `max_speed` is smaller.
        pub start_speed: f32 = 1.0,
        /// Weight on squared normalised angle in the step cost. Must be between 0 and 1000.
        pub angle_cost: f32 = 1.0,
        /// Weight on squared angular speed in the step cost. Must be between 0 and 1000.
        pub speed_cost: f32 = 0.1,
        /// Weight on squared torque in the step cost. Must be between 0 and 1000.
        pub torque_cost: f32 = 0.001,
    }
}

impl PendulumConfig {
    /// Checks that every setting is within its allowed range.
    /// Fails with a [`SettingError`] naming the first invalid setting.
    pub fn validate(&self) -> Result<(), SettingError> {
        check_max_steps(self.max_steps)?;
        check(
            (0.0..=100.0).contains(&self.gravity),
            "gravity",
            "between 0 and 100",
        )?;
        check(
            (0.001..=1000.0).contains(&self.mass),
            "mass",
            "between 0.001 and 1000",
        )?;
        check(
            (0.01..=100.0).contains(&self.length),
            "length",
            "between 0.01 and 100",
        )?;
        check(
            (0.0001..=1.0).contains(&self.timestep),
            "timestep",
            "between 0.0001 and 1",
        )?;
        check(
            self.max_torque > 0.0 && self.max_torque <= 1000.0,
            "max_torque",
            "above 0 and at most 1000",
        )?;
        check(
            self.max_speed > 0.0 && self.max_speed <= 1000.0,
            "max_speed",
            "above 0 and at most 1000",
        )?;
        check(
            (0.0..=PI).contains(&self.start_angle),
            "start_angle",
            "between 0 and pi",
        )?;
        check(
            (0.0..=1000.0).contains(&self.start_speed),
            "start_speed",
            "between 0 and 1000",
        )?;
        check(
            (0.0..=1000.0).contains(&self.angle_cost),
            "angle_cost",
            "between 0 and 1000",
        )?;
        check(
            (0.0..=1000.0).contains(&self.speed_cost),
            "speed_cost",
            "between 0 and 1000",
        )?;
        check(
            (0.0..=1000.0).contains(&self.torque_cost),
            "torque_cost",
            "between 0 and 1000",
        )?;
        Ok(())
    }
}

impl EnvConfig for PendulumConfig {
    const NAME: &'static str = "Pendulum";
    const VERSION: u32 = 1;
    type Env = Pendulum;

    fn build(&self) -> Result<Self::Env, SettingError> {
        Pendulum::new(*self)
    }
}

/// Inverted pendulum controlled by continuous torque, following Gymnasium's `Pendulum-v1`.
pub struct Pendulum {
    config: PendulumConfig,
    angle: f32,
    speed: f32,
    steps: usize,
    truncated: bool,
    rng: Xoshiro256PlusPlus,
}

impl Pendulum {
    /// Creates a new `Pendulum` from `config`, already reset and ready to step.
    /// Fails with a [`SettingError`] if `config` is invalid.
    pub fn new(config: PendulumConfig) -> Result<Self, SettingError> {
        config.validate()?;
        let mut pendulum = Pendulum {
            config,
            angle: 0.0,
            speed: 0.0,
            steps: 0,
            truncated: false,
            rng: rand::make_rng(),
        };
        pendulum.reset(None);
        Ok(pendulum)
    }

    fn draw_start(&mut self, half_width: f32) -> f32 {
        if half_width == 0.0 {
            return 0.0;
        }
        self.rng.random_range(-half_width..half_width)
    }

    fn write_observation(&self, observation: &mut [f32]) {
        observation.copy_from_slice(&[self.angle.cos(), self.angle.sin(), self.speed]);
    }
}

fn normalise_angle(angle: f32) -> f32 {
    (angle + PI).rem_euclid(TAU) - PI
}

impl Default for Pendulum {
    fn default() -> Self {
        Self::new(PendulumConfig::default()).expect("default PendulumConfig is valid")
    }
}

impl Environment for Pendulum {
    type Action = Continuous;
    type Observation = Array<f32>;

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Continuous {
            low: vec![-self.config.max_torque],
            high: vec![self.config.max_torque],
            labels: vec!["torque".to_string()],
        }
    }

    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::single(
            "state",
            Space::Real {
                shape: vec![OBS_LABELS.len()],
                low: vec![-1.0, -1.0, -self.config.max_speed],
                high: vec![1.0, 1.0, self.config.max_speed],
                labels: OBS_LABELS.map(String::from).into(),
            },
        )
    }

    fn reset_into(&mut self, seed: Option<u64>, observation: &mut [f32]) {
        assert_eq!(
            observation.len(),
            OBS_LABELS.len(),
            "observation slice has the wrong length"
        );
        if let Some(seed) = seed {
            self.rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        }
        self.angle = self.draw_start(self.config.start_angle);
        self.speed = self.draw_start(self.config.start_speed.min(self.config.max_speed));
        self.steps = 0;
        self.truncated = false;
        self.write_observation(observation);
    }

    fn step_into(
        &mut self,
        action: &[f32],
        observation: &mut [f32],
    ) -> Result<StepOutcome, StepError> {
        assert_eq!(
            observation.len(),
            OBS_LABELS.len(),
            "observation slice has the wrong length"
        );
        if self.truncated {
            return Err(StepError::EpisodeEnded);
        }
        let &[raw_torque] = action else {
            return Err(StepError::InvalidAction);
        };
        if !raw_torque.is_finite() {
            return Err(StepError::InvalidAction);
        }

        let torque = raw_torque.clamp(-self.config.max_torque, self.config.max_torque);
        let norm_angle = normalise_angle(self.angle);
        let cost = self.config.angle_cost * norm_angle * norm_angle
            + self.config.speed_cost * self.speed * self.speed
            + self.config.torque_cost * torque * torque;

        let g = self.config.gravity;
        let m = self.config.mass;
        let l = self.config.length;
        let dt = self.config.timestep;

        let accel = 3.0 * g / (2.0 * l) * self.angle.sin() + 3.0 / (m * l * l) * torque;
        self.speed = (self.speed + accel * dt).clamp(-self.config.max_speed, self.config.max_speed);
        self.angle += self.speed * dt;
        self.steps += 1;

        if self.steps >= self.config.max_steps {
            self.truncated = true;
        }

        self.write_observation(observation);

        Ok(StepOutcome {
            reward: -cost,
            terminated: false,
            truncated: self.truncated,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::core::{
        batch::{Autoreset, Batch, BatchEnv, BatchError},
        layout::Actions,
    };
    use crate::envs::setting::MAX_STEPS_RULE;

    #[test]
    fn test_recorded_steps_match_gymnasium() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/pendulum.txt");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));

        let mut env = Pendulum::default();
        let mut count = 0usize;
        let mut clamped = 0usize;
        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let values: Vec<f64> = line
                .split_whitespace()
                .map(|tok| {
                    tok.parse::<f64>().unwrap_or_else(|err| {
                        panic!("line {} has bad number {tok:?}: {err}", line_no + 1)
                    })
                })
                .collect();
            assert_eq!(
                values.len(),
                9,
                "line {} should hold 9 numbers",
                line_no + 1
            );

            env.angle = values[0] as f32;
            env.speed = values[1] as f32;
            env.steps = 0;
            env.truncated = false;

            let torque = values[2] as f32;
            if torque.abs() > env.config.max_torque {
                clamped += 1;
            }
            let res = env.step(&[torque]).unwrap();

            assert!(!res.terminated);
            assert!(!res.truncated);
            assert!(
                (env.angle - values[3] as f32).abs() < 1e-4,
                "line {}: angle {} != {}",
                line_no + 1,
                env.angle,
                values[3]
            );
            assert!(
                (env.speed - values[4] as f32).abs() < 1e-4,
                "line {}: speed {} != {}",
                line_no + 1,
                env.speed,
                values[4]
            );
            for (idx, &expected) in values[5..8].iter().enumerate() {
                assert!(
                    (res.observation[idx] - expected as f32).abs() < 1e-4,
                    "line {}: obs[{idx}] {} != {expected}",
                    line_no + 1,
                    res.observation[idx]
                );
            }
            assert!(
                (res.reward - values[8] as f32).abs() < 1e-4,
                "line {}: reward {} != {}",
                line_no + 1,
                res.reward,
                values[8]
            );
            count += 1;
        }
        assert!(count > 0, "pendulum recording was empty");
        assert!(
            clamped > 0,
            "pendulum recording had no out-of-range torques"
        );
    }

    #[test]
    fn test_batch_env_clamps_torque_and_rejects_non_finite() {
        let cfg = PendulumConfig {
            max_torque: 1.5,
            ..Default::default()
        };
        let mut clamped = BatchEnv::new(
            vec![Pendulum::new(cfg).unwrap(), Pendulum::new(cfg).unwrap()],
            Autoreset::SameStep,
        )
        .unwrap();
        let mut exact = BatchEnv::new(
            vec![Pendulum::new(cfg).unwrap(), Pendulum::new(cfg).unwrap()],
            Autoreset::SameStep,
        )
        .unwrap();

        assert_eq!(
            clamped.reset(Some(42)).unwrap(),
            exact.reset(Some(42)).unwrap()
        );

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                clamped.step(Actions::Continuous(&[0.5, bad])),
                Err(BatchError::NonFiniteAction { index: 1 })
            );
        }

        let pairs: [([f32; 2], [f32; 2]); 4] = [
            ([-5.0, 4.25], [-1.5, 1.5]),
            ([100.0, -100.0], [1.5, -1.5]),
            ([0.75, -0.25], [0.75, -0.25]),
            ([-1.5001, 1.5001], [-1.5, 1.5]),
        ];
        for (raw, expected) in pairs {
            assert_eq!(
                clamped.step(Actions::Continuous(&raw)).unwrap(),
                exact.step(Actions::Continuous(&expected)).unwrap()
            );
        }
    }

    #[test]
    fn test_reset_restores_episode_state() {
        let mut env = Pendulum {
            angle: 2.0,
            speed: 5.0,
            steps: 199,
            truncated: true,
            ..Default::default()
        };

        let obs = env.reset(Some(7));
        assert_eq!(env.steps, 0);
        assert!(!env.truncated);
        assert!(env.angle >= -PI && env.angle < PI);
        assert!(env.speed >= -1.0 && env.speed < 1.0);
        assert_eq!(obs, vec![env.angle.cos(), env.angle.sin(), env.speed]);
    }

    #[test]
    fn test_zero_starts_at_upright_and_still() {
        let mut env = Pendulum::new(PendulumConfig {
            start_angle: 0.0,
            start_speed: 0.0,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(env.reset(Some(1)), vec![1.0, 0.0, 0.0]);
        let res = env.step(&[0.0]).unwrap();
        assert_eq!(res.observation, vec![1.0, 0.0, 0.0]);
        assert_eq!(res.reward, 0.0);
    }

    #[test]
    fn test_episode_ends_only_by_truncation() {
        let mut env = Pendulum::new(PendulumConfig {
            max_steps: 5,
            ..Default::default()
        })
        .unwrap();
        env.reset(Some(1));
        for _ in 0..4 {
            let res = env.step(&[2.0]).unwrap();
            assert!(!res.terminated);
            assert!(!res.truncated);
        }
        let last = env.step(&[2.0]).unwrap();
        assert!(!last.terminated);
        assert!(last.truncated);
        assert_eq!(env.step(&[0.0]), Err(StepError::EpisodeEnded));
    }

    #[test]
    fn test_low_max_speed_narrows_start_speed() {
        let cfg = PendulumConfig {
            max_speed: 0.25,
            start_speed: 5.0,
            ..Default::default()
        };
        let mut env = Pendulum::new(cfg).unwrap();
        let starts: Vec<f32> = (0..200).map(|seed| env.reset(Some(seed))[2]).collect();
        assert!(starts.iter().all(|s| s.abs() <= 0.25));
        assert!(starts.iter().any(|s| s.abs() > 0.2));
    }

    #[test]
    fn test_new_environments_vary() {
        let env_a = Pendulum::default();
        let env_b = Pendulum::default();
        assert_ne!(env_a.rng, env_b.rng);
    }

    #[test]
    fn test_bad_settings_are_rejected() {
        let assert_bad = |config: PendulumConfig, setting: &str, rule: &str| {
            let expected = SettingError::Invalid {
                setting: setting.to_string(),
                rule: rule.to_string(),
            };
            assert_eq!(config.validate(), Err(expected.clone()), "{config:?}");
            assert_eq!(Pendulum::new(config).err(), Some(expected), "{config:?}");
        };

        type Setter = fn(&mut PendulumConfig, f32);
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
                |c, v| c.mass = v,
                "mass",
                "between 0.001 and 1000",
                &[0.0009, 1000.1],
                &[0.001, 1000.0],
            ),
            (
                |c, v| c.length = v,
                "length",
                "between 0.01 and 100",
                &[0.009, 100.1],
                &[0.01, 100.0],
            ),
            (
                |c, v| c.timestep = v,
                "timestep",
                "between 0.0001 and 1",
                &[0.00009, 1.001],
                &[0.0001, 1.0],
            ),
            (
                |c, v| c.max_torque = v,
                "max_torque",
                "above 0 and at most 1000",
                &[0.0, -1.0, 1000.1],
                &[1e-4, 1000.0],
            ),
            (
                |c, v| c.max_speed = v,
                "max_speed",
                "above 0 and at most 1000",
                &[0.0, -1.0, 1000.1],
                &[1e-4, 1000.0],
            ),
            (
                |c, v| c.start_angle = v,
                "start_angle",
                "between 0 and pi",
                &[-0.001, PI + 0.001],
                &[0.0, PI],
            ),
            (
                |c, v| c.start_speed = v,
                "start_speed",
                "between 0 and 1000",
                &[-0.001, 1000.1],
                &[0.0, 1000.0],
            ),
            (
                |c, v| c.angle_cost = v,
                "angle_cost",
                "between 0 and 1000",
                &[-0.001, 1000.1],
                &[0.0, 1000.0],
            ),
            (
                |c, v| c.speed_cost = v,
                "speed_cost",
                "between 0 and 1000",
                &[-0.001, 1000.1],
                &[0.0, 1000.0],
            ),
            (
                |c, v| c.torque_cost = v,
                "torque_cost",
                "between 0 and 1000",
                &[-0.001, 1000.1],
                &[0.0, 1000.0],
            ),
        ];

        for (set, name, rule, bad, good) in cases {
            for &v in bad
                .iter()
                .chain(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY])
            {
                let mut config = PendulumConfig::default();
                set(&mut config, v);
                assert_bad(config, name, rule);
            }
            for &v in good {
                let mut config = PendulumConfig::default();
                set(&mut config, v);
                assert_eq!(config.validate(), Ok(()), "{config:?}");
                assert!(Pendulum::new(config).is_ok(), "{config:?}");
            }
        }

        assert_bad(
            PendulumConfig {
                max_steps: 0,
                ..Default::default()
            },
            "max_steps",
            MAX_STEPS_RULE,
        );
    }

    #[test]
    fn test_each_setting_has_an_effect() {
        let trace = |config: PendulumConfig| {
            let mut env = Pendulum::new(config).unwrap();
            let obs_space = env.observation_space();
            let act_space = env.action_space();
            let start = env.reset(Some(7));
            let mut steps = Vec::new();
            for _ in 0..10 {
                if env.truncated {
                    break;
                }
                steps.push(env.step(&[1.5]).unwrap());
            }
            (obs_space, act_space, start, steps)
        };

        let baseline = trace(PendulumConfig::default());
        type Edit = fn(&mut PendulumConfig);
        let variants: [(Edit, &str); 12] = [
            (|c| c.max_steps = 3, "max_steps"),
            (|c| c.gravity = 5.0, "gravity"),
            (|c| c.mass = 2.0, "mass"),
            (|c| c.length = 2.0, "length"),
            (|c| c.timestep = 0.1, "timestep"),
            (|c| c.max_torque = 1.0, "max_torque"),
            (|c| c.max_speed = 4.0, "max_speed"),
            (|c| c.start_angle = 1.0, "start_angle"),
            (|c| c.start_speed = 0.25, "start_speed"),
            (|c| c.angle_cost = 2.0, "angle_cost"),
            (|c| c.speed_cost = 0.5, "speed_cost"),
            (|c| c.torque_cost = 0.1, "torque_cost"),
        ];

        for (set, name) in variants {
            let mut config = PendulumConfig::default();
            set(&mut config);
            assert_ne!(
                trace(config),
                baseline,
                "changing {name} had no effect on episode or spaces"
            );
        }
    }
}
