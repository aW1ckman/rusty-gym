use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus, seq::IndexedRandom};

use crate::core::{
    environment::{Environment, StepError, StepOutcome},
    spaces::Space,
};
use crate::envs::setting::{SettingError, check};

/// Settings for a [`Pong`] environment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PongConfig {
    /// Maximum steps per episode before truncation. Must be at least 1.
    pub max_steps: usize,
    /// Reward given when the agent hits the ball. Must be finite.
    pub hit_reward: f32,
    /// Reward given when the agent scores. Must be finite.
    pub score_reward: f32,
    /// Reward given when the opponent scores. Must be finite.
    pub concede_reward: f32,
    /// Horizontal distance the ball moves in each step, in court widths. Must be above 0 and at
    /// most 1.
    pub ball_speed: f32,
    /// Largest vertical ball speed, as a multiple of `ball_speed`. Must be between 0 and 10.
    pub max_vertical_ratio: f32,
    /// Largest vertical speed of a serve, as a multiple of `ball_speed`. Must be between 0 and 10.
    /// Has no effect above `max_vertical_ratio`.
    pub serve_vertical_ratio: f32,
    /// Factor multiplying the vertical hit offset (in court heights) to produce vertical ball
    /// speed (in court heights per step). Must be finite and at least 0.
    pub hit_angle_factor: f32,
    /// Width and height of the square ball, in court units. Must be above 0, and
    /// `paddle_margin + paddle_width + ball_size` must be below 0.5.
    pub ball_size: f32,
    /// Height of both paddles, in court heights. Must be above 0 and at most 1.
    pub paddle_height: f32,
    /// Width of both paddles, in court widths. Must be above 0, and
    /// `paddle_margin + paddle_width + ball_size` must be below 0.5.
    pub paddle_width: f32,
    /// Distance from each end wall to the back of its paddle, in court widths. Must be at least 0,
    /// and `paddle_margin + paddle_width + ball_size` must be below 0.5.
    pub paddle_margin: f32,
    /// Vertical distance the agent paddle moves in each step, in court heights. Must be between 0
    /// and 1.
    pub agent_paddle_speed: f32,
    /// Vertical distance the opponent paddle moves in each step, in court heights. Must be between
    /// 0 and 1.
    pub opponent_paddle_speed: f32,
    /// Probability that the scripted opponent reacts on each step, unitless. Must be between 0 and
    /// 1.
    pub opponent_reaction: f32,
    /// Opponent tracking dead zone as a share of the paddle's reach `(paddle_height + ball_size) / 2`.
    /// Must be finite and at least 0. From 1 upwards, the opponent stands still while reachable
    /// balls pass, which is allowed and makes it weaker.
    pub opponent_error: f32,
}

impl Default for PongConfig {
    fn default() -> Self {
        PongConfig {
            max_steps: 1000,
            hit_reward: 0.1,
            score_reward: 1.0,
            concede_reward: -1.0,
            ball_speed: 0.025,
            max_vertical_ratio: 0.8,
            serve_vertical_ratio: 0.5,
            hit_angle_factor: 0.1,
            ball_size: 0.0125,
            // Simulating: 20px paddle height (240px screen)
            paddle_height: 20.0 / 240.0,
            paddle_width: 0.025,
            paddle_margin: 0.04,
            agent_paddle_speed: 0.02,
            opponent_paddle_speed: 0.02,
            opponent_reaction: 0.4,
            opponent_error: 0.83478254,
        }
    }
}

impl PongConfig {
    /// Checks that every setting is within its allowed range.
    /// Fails with a [`SettingError`] naming the first invalid setting.
    pub fn validate(&self) -> Result<(), SettingError> {
        check(self.max_steps >= 1, "max_steps", "at least 1")?;
        check(self.hit_reward.is_finite(), "hit_reward", "finite")?;
        check(self.score_reward.is_finite(), "score_reward", "finite")?;
        check(self.concede_reward.is_finite(), "concede_reward", "finite")?;
        check(
            self.ball_speed > 0.0 && self.ball_speed <= 1.0,
            "ball_speed",
            "above 0 and at most 1",
        )?;
        check(
            (0.0..=10.0).contains(&self.max_vertical_ratio),
            "max_vertical_ratio",
            "between 0 and 10",
        )?;
        check(
            (0.0..=10.0).contains(&self.serve_vertical_ratio),
            "serve_vertical_ratio",
            "between 0 and 10",
        )?;
        check(
            self.hit_angle_factor.is_finite() && self.hit_angle_factor >= 0.0,
            "hit_angle_factor",
            "finite and at least 0",
        )?;
        check(
            self.ball_size > 0.0 && self.ball_size < 0.5,
            "ball_size",
            "above 0 and below 0.5",
        )?;
        check(
            self.paddle_height > 0.0 && self.paddle_height <= 1.0,
            "paddle_height",
            "above 0 and at most 1",
        )?;
        check(
            self.paddle_width > 0.0 && self.paddle_width < 0.5,
            "paddle_width",
            "above 0 and below 0.5",
        )?;
        check(
            self.paddle_margin >= 0.0 && self.paddle_margin < 0.5,
            "paddle_margin",
            "at least 0 and below 0.5",
        )?;
        // Compares positions as the game computes them, because a rounded sum could let the
        // ball start inside the opponent's paddle.
        check(
            0.5 + self.ball_size < 1.0 - self.paddle_margin - self.paddle_width,
            "paddle_margin + paddle_width + ball_size",
            "below 0.5",
        )?;
        check(
            (0.0..=1.0).contains(&self.agent_paddle_speed),
            "agent_paddle_speed",
            "between 0 and 1",
        )?;
        check(
            (0.0..=1.0).contains(&self.opponent_paddle_speed),
            "opponent_paddle_speed",
            "between 0 and 1",
        )?;
        check(
            (0.0..=1.0).contains(&self.opponent_reaction),
            "opponent_reaction",
            "between 0 and 1",
        )?;
        check(
            self.opponent_error.is_finite() && self.opponent_error >= 0.0,
            "opponent_error",
            "finite and at least 0",
        )?;
        Ok(())
    }
}

pub struct Pong {
    config: PongConfig,
    ball_x: f32,
    ball_y: f32,
    ball_vx: f32,
    ball_vy: f32,
    agent_paddle: Paddle,
    opp_paddle: Paddle,
    opp_actor: Box<dyn OpponentPolicy + Send>,
    steps: usize,
    terminated: bool,
    truncated: bool,
    obs_labels: Vec<String>,
    rng: Xoshiro256PlusPlus,
}

impl Pong {
    /// Creates a new `Pong` from `config`, already reset and ready to step.
    /// Fails with a [`SettingError`] if `config` is invalid.
    pub fn new(config: PongConfig) -> Result<Self, SettingError> {
        config.validate()?;
        let mut pong_game = Pong {
            config,
            ball_x: 0.5,
            ball_y: 0.5,
            ball_vx: config.ball_speed,
            ball_vy: 0.0,
            agent_paddle: Paddle::new(true, &config),
            opp_paddle: Paddle::new(false, &config),
            opp_actor: Box::new(TrackingOpponent::from_config(&config)),
            steps: 0,
            terminated: false,
            truncated: false,
            obs_labels: vec![
                "ball_x".to_string(),
                "ball_y".to_string(),
                "ball_vx".to_string(),
                "ball_vy".to_string(),
                "paddle_y".to_string(),
                "opp_paddle_y".to_string(),
            ],
            rng: rand::make_rng(),
        };
        pong_game.reset(None);
        Ok(pong_game)
    }

    fn max_vy(&self) -> f32 {
        self.config.ball_speed * self.config.max_vertical_ratio
    }

    fn serve_vy(&self) -> f32 {
        let ratio = self
            .config
            .serve_vertical_ratio
            .min(self.config.max_vertical_ratio);
        self.config.ball_speed * ratio
    }

    fn write_observation(&self, observation: &mut [f32]) {
        observation.copy_from_slice(&[
            self.ball_x,
            self.ball_y,
            self.ball_vx,
            self.ball_vy,
            self.agent_paddle.paddle_y,
            self.opp_paddle.paddle_y,
        ]);
    }
}

impl Default for Pong {
    fn default() -> Self {
        Self::new(PongConfig::default()).expect("default PongConfig is valid")
    }
}

pub struct Paddle {
    paddle_y: f32,
    paddle_x: f32,
    height: f32,
    speed: f32,
}

impl Paddle {
    /// Creates a paddle on the agent's side (`agent = true`) or the opponent's side
    /// (`agent = false`) using dimensions and speed from `config`.
    pub fn new(agent: bool, config: &PongConfig) -> Self {
        let paddle_x = if agent {
            config.paddle_margin
        } else {
            1.0 - config.paddle_margin - config.paddle_width
        };
        let speed = if agent {
            config.agent_paddle_speed
        } else {
            config.opponent_paddle_speed
        };
        // A paddle's position is its top edge, so this puts its middle halfway down the court.
        Paddle {
            paddle_y: 0.5 - config.paddle_height / 2.0,
            paddle_x,
            height: config.paddle_height,
            speed,
        }
    }

    fn reset(&mut self) {
        self.paddle_y = 0.5 - self.height / 2.0;
    }

    fn move_paddle(&mut self, action: PongAction) {
        // Top-left origin
        match action {
            PongAction::Stay => {}
            PongAction::Up => self.paddle_y -= self.speed,
            PongAction::Down => self.paddle_y += self.speed,
        }

        if self.paddle_y < 0.0 {
            self.paddle_y = 0.0;
        } else if self.paddle_y > 1.0 - self.height {
            self.paddle_y = 1.0 - self.height;
        }
    }

    fn get_paddle_centre(&self) -> f32 {
        self.paddle_y + self.height / 2.0
    }

    fn covers(&self, ball_y: f32, ball_size: f32) -> bool {
        ball_y >= self.paddle_y - ball_size && ball_y <= self.paddle_y + self.height
    }
}

pub trait OpponentPolicy {
    /// Chooses an action for the opponent.
    /// Draw every random number from `rng`, so that a seeded episode can be repeated.
    fn take_action(
        &mut self,
        ball_centre: f32,
        paddle_centre: f32,
        rng: &mut dyn rand::Rng,
    ) -> PongAction;
}

pub struct TrackingOpponent {
    reaction: f32,
    dead_zone: f32,
}

impl TrackingOpponent {
    /// Creates a tracking opponent with the given reaction probability and dead zone.
    pub fn new(reaction: f32, dead_zone: f32) -> Self {
        TrackingOpponent {
            reaction,
            dead_zone,
        }
    }

    /// Creates a tracking opponent from `config`, scaling its dead zone by the paddle's reach.
    pub fn from_config(config: &PongConfig) -> Self {
        let dead_zone = config.opponent_error * ((config.paddle_height + config.ball_size) / 2.0);
        Self::new(config.opponent_reaction, dead_zone)
    }
}

impl OpponentPolicy for TrackingOpponent {
    fn take_action(
        &mut self,
        ball_centre: f32,
        paddle_centre: f32,
        rng: &mut dyn rand::Rng,
    ) -> PongAction {
        if rng.random_range(0.0..=1.0) > self.reaction {
            return PongAction::Stay;
        }
        let diff = ball_centre - paddle_centre;
        if diff < -self.dead_zone {
            PongAction::Up
        } else if diff > self.dead_zone {
            PongAction::Down
        } else {
            PongAction::Stay
        }
    }
}

/// Where the ball was, and how it was moving vertically, before a step.
#[derive(Clone, Copy)]
struct BallStart {
    x: f32,
    y: f32,
    vy: f32,
}

impl Pong {
    fn update_ball(&mut self) {
        self.ball_x += self.ball_vx;
        self.ball_y += self.ball_vy;

        // Top bottom wall collision
        if self.ball_y <= 0.0 {
            self.ball_y = 0.0;
            self.ball_vy = -self.ball_vy;
        } else if self.ball_y >= 1.0 - self.config.ball_size {
            self.ball_y = 1.0 - self.config.ball_size;
            self.ball_vy = -self.ball_vy;
        }
    }

    fn clamp_ball_vy(&mut self) {
        let max_vy = self.max_vy();
        self.ball_vy = self.ball_vy.clamp(-max_vy, max_vy);
    }

    fn ball_centre(&self) -> f32 {
        self.ball_y + self.config.ball_size / 2.0
    }

    fn apply_paddle_hit(&mut self, paddle_centre: f32, ball_x: f32) {
        self.ball_x = ball_x;
        self.ball_vx = -self.ball_vx;

        // Vary angle based on hit position
        let hitpos = self.ball_centre() - paddle_centre;
        self.ball_vy = hitpos * self.config.hit_angle_factor;
        self.clamp_ball_vy();
    }

    fn swept_hit_y(
        &self,
        prev_lead: f32,
        cur_lead: f32,
        front: f32,
        prev: BallStart,
        paddle: &Paddle,
    ) -> Option<f32> {
        let t = (front - prev_lead) / (cur_lead - prev_lead);
        // `ball_y` may already have been stopped by a wall that lies beyond the paddle.
        let y_at_face = (prev.y + t * prev.vy).clamp(0.0, 1.0 - self.config.ball_size);
        paddle
            .covers(y_at_face, self.config.ball_size)
            .then_some(y_at_face)
    }

    fn paddle_collisions(&mut self, prev: BallStart) -> PongEvent {
        let paddle_width = self.config.paddle_width;
        let ball_size = self.config.ball_size;

        // Ball moving left (to agent)
        if self.ball_vx < 0.0 {
            let front = self.agent_paddle.paddle_x + paddle_width;
            let back = self.agent_paddle.paddle_x;
            let paddle_centre = self.agent_paddle.get_paddle_centre();

            if self.ball_x <= front
                && self.ball_x >= back
                && self.agent_paddle.covers(self.ball_y, ball_size)
            {
                self.apply_paddle_hit(paddle_centre, front);
                return PongEvent::AgentHit;
            }
            if prev.x >= front
                && self.ball_x < back
                && let Some(hit_y) =
                    self.swept_hit_y(prev.x, self.ball_x, front, prev, &self.agent_paddle)
            {
                self.ball_y = hit_y;
                self.apply_paddle_hit(paddle_centre, front);
                return PongEvent::AgentHit;
            }
        }
        // Ball moving right (to opponent)
        if self.ball_vx > 0.0 {
            let front = self.opp_paddle.paddle_x;
            let back = self.opp_paddle.paddle_x + paddle_width;
            let paddle_centre = self.opp_paddle.get_paddle_centre();
            let hit_ball_x = front - ball_size;

            if self.ball_x + ball_size >= front
                && self.ball_x + ball_size <= back
                && self.opp_paddle.covers(self.ball_y, ball_size)
            {
                self.apply_paddle_hit(paddle_centre, hit_ball_x);
                return PongEvent::OppHit;
            }
            let prev_lead = prev.x + ball_size;
            let cur_lead = self.ball_x + ball_size;
            if prev_lead <= front
                && cur_lead > back
                && let Some(hit_y) =
                    self.swept_hit_y(prev_lead, cur_lead, front, prev, &self.opp_paddle)
            {
                self.ball_y = hit_y;
                self.apply_paddle_hit(paddle_centre, hit_ball_x);
                return PongEvent::OppHit;
            }
        }
        PongEvent::None
    }

    fn scoring(&mut self) -> PongEvent {
        if self.ball_x < 0.0 {
            self.ball_x = 0.0;
            self.terminated = true;
            return PongEvent::OppScore;
        } else if self.ball_x > 1.0 - self.config.ball_size {
            self.ball_x = 1.0 - self.config.ball_size;
            self.terminated = true;
            return PongEvent::AgentScore;
        }
        PongEvent::None
    }

    fn event_step(&mut self, prev: BallStart) -> PongEvent {
        let hit = self.paddle_collisions(prev);

        if hit == PongEvent::None {
            return self.scoring();
        }

        hit
    }
}

impl Environment for Pong {
    fn observation_len(&self) -> usize {
        6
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
        self.ball_x = 0.5;
        self.ball_y = 0.5;
        // Random directions
        self.ball_vx = self.config.ball_speed * ([-1.0, 1.0].choose(&mut self.rng).unwrap());
        let serve_vy = self.serve_vy();
        self.ball_vy = if serve_vy > 0.0 {
            self.rng.random_range(-serve_vy..serve_vy)
        } else {
            0.0
        };

        self.agent_paddle.reset();
        self.opp_paddle.reset();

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
        let pong_action =
            PongAction::try_from(action).map_err(|_| StepError::InvalidAction(action))?;
        self.steps += 1;
        // Move paddles first
        self.agent_paddle.move_paddle(pong_action);
        let opp_action = self.opp_actor.take_action(
            self.ball_centre(),
            self.opp_paddle.get_paddle_centre(),
            &mut self.rng,
        );
        self.opp_paddle.move_paddle(opp_action);

        let prev = BallStart {
            x: self.ball_x,
            y: self.ball_y,
            vy: self.ball_vy,
        };
        self.update_ball();

        let event = self.event_step(prev);

        let reward: f32 = match event {
            PongEvent::AgentHit => self.config.hit_reward,
            PongEvent::OppHit => 0.0,
            PongEvent::AgentScore => self.config.score_reward,
            PongEvent::OppScore => self.config.concede_reward,
            PongEvent::None => 0.0,
        };

        if self.steps >= self.config.max_steps {
            self.truncated = true;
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
        let max_vy = self.max_vy();
        Space::Box {
            low: vec![0.0, 0.0, -self.config.ball_speed, -max_vy, 0.0, 0.0],
            high: vec![1.0, 1.0, self.config.ball_speed, max_vy, 1.0, 1.0],
            labels: self.obs_labels.clone(),
        }
    }

    fn action_space(&self) -> Space {
        Space::Discrete(3)
    }

    fn name(&self) -> &str {
        "Pong"
    }
}

pub enum PongAction {
    Stay = 0,
    Up = 1,
    Down = 2,
}

impl TryFrom<usize> for PongAction {
    type Error = ();

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(PongAction::Stay),
            1 => Ok(PongAction::Up),
            2 => Ok(PongAction::Down),
            _ => Err(()),
        }
    }
}

#[derive(PartialEq)]
pub enum PongEvent {
    AgentHit,
    OppHit,
    AgentScore,
    OppScore,
    None,
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StayOpponent;

    impl OpponentPolicy for StayOpponent {
        fn take_action(
            &mut self,
            _ball_centre: f32,
            _paddle_centre: f32,
            _rng: &mut dyn rand::Rng,
        ) -> PongAction {
            PongAction::Stay
        }
    }

    impl Pong {
        fn fixed_vals() -> Self {
            Self::fixed_with_config(PongConfig::default())
        }

        fn fixed_with_config(config: PongConfig) -> Self {
            Pong {
                config,
                ball_x: 0.5,
                ball_y: 0.5,
                ball_vx: config.ball_speed,
                ball_vy: 0.0,
                agent_paddle: Paddle::new(true, &config),
                opp_paddle: Paddle::new(false, &config),
                opp_actor: Box::new(StayOpponent),
                steps: 0,
                terminated: false,
                truncated: false,
                obs_labels: vec![
                    "ball_x".to_string(),
                    "ball_y".to_string(),
                    "ball_vx".to_string(),
                    "ball_vy".to_string(),
                    "paddle_y".to_string(),
                    "opp_paddle_y".to_string(),
                ],
                rng: Xoshiro256PlusPlus::seed_from_u64(0),
            }
        }
    }

    #[test]
    fn test_reset() {
        let mut env = Pong::fixed_vals();
        let cfg = env.config;
        env.ball_x = 0.2;
        env.ball_y = 0.8;
        env.ball_vx = 0.0;
        env.ball_vy = cfg.ball_speed;
        env.agent_paddle.paddle_y = 0.1;
        env.opp_paddle.paddle_y = 0.9;
        env.steps = 10;
        env.terminated = true;
        env.truncated = true;
        env.reset(None);
        assert_eq!(env.steps, 0);
        assert!(!env.terminated);
        assert!(!env.truncated);
        assert_eq!(env.ball_x, 0.5);
        assert_eq!(env.ball_y, 0.5);
        assert!(env.ball_vx == cfg.ball_speed || env.ball_vx == -cfg.ball_speed);
        assert!(
            env.ball_vy >= -cfg.ball_speed * cfg.serve_vertical_ratio
                && env.ball_vy < cfg.ball_speed * cfg.serve_vertical_ratio
        );
        assert!((env.agent_paddle.get_paddle_centre() - 0.5).abs() < 1e-6);
        assert!((env.opp_paddle.get_paddle_centre() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_default_dead_zone_matches_previous_constant() {
        let opponent = TrackingOpponent::from_config(&PongConfig::default());
        assert_eq!(opponent.dead_zone, 0.04);
    }

    #[test]
    fn test_new_paddles_are_centred() {
        let config = PongConfig::default();
        for agent in [true, false] {
            let paddle = Paddle::new(agent, &config);
            assert!((paddle.get_paddle_centre() - 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn test_agent_score() {
        let mut env = Pong::fixed_vals();
        let cfg = env.config;
        env.ball_x = 1.0 - cfg.ball_size;
        env.ball_y = 0.5;
        env.ball_vx = cfg.ball_speed;
        env.ball_vy = 0.0;
        let step_res = env.step(0).unwrap();

        assert!(step_res.terminated);
        assert!(!step_res.truncated);
        assert_eq!(step_res.reward, cfg.score_reward);
        assert_eq!(step_res.observation[0], 1.0 - cfg.ball_size);
    }

    #[test]
    fn test_agent_concede() {
        let mut env = Pong::fixed_vals();
        let cfg = env.config;
        env.ball_x = 0.0;
        env.ball_y = 0.5;
        env.ball_vx = -cfg.ball_speed;
        env.ball_vy = 0.0;
        let step_res = env.step(0).unwrap();

        assert!(step_res.terminated);
        assert!(!step_res.truncated);
        assert_eq!(step_res.reward, cfg.concede_reward);
        assert_eq!(step_res.observation[0], 0.0);
    }

    #[test]
    fn test_agent_hit() {
        let mut env = Pong::fixed_vals();
        let cfg = env.config;
        env.ball_x = cfg.paddle_margin + cfg.paddle_width + cfg.ball_speed * 0.5;
        env.ball_y = 0.5;
        env.ball_vx = -cfg.ball_speed;
        env.ball_vy = 0.0;
        let expected_vy = ((env.ball_y + cfg.ball_size / 2.0)
            - (env.agent_paddle.paddle_y + cfg.paddle_height / 2.0))
            * cfg.hit_angle_factor;
        let step_res = env.step(0).unwrap();

        assert!(!step_res.terminated);
        assert!(!step_res.truncated);
        assert_eq!(step_res.reward, cfg.hit_reward);
        assert_eq!(
            step_res.observation[0],
            cfg.paddle_margin + cfg.paddle_width
        );
        assert_eq!(step_res.observation[2], cfg.ball_speed);
        assert!((step_res.observation[3] - expected_vy).abs() < 1e-6);
    }

    #[test]
    fn test_fast_ball_returned_or_passed_on_both_sides() {
        let cfg = PongConfig {
            ball_speed: 0.5,
            ..Default::default()
        };

        // Agent side: ball crosses from in front of agent paddle to past x = 0 in one step.
        let agent_front = cfg.paddle_margin + cfg.paddle_width;
        let start_x = agent_front + 0.2;
        let start_y = 0.3;
        let vy = 0.1;
        let t = (agent_front - start_x) / (-cfg.ball_speed);
        let expected_y = start_y + t * vy;

        let mut agent_hit = Pong::fixed_with_config(cfg);
        agent_hit.ball_x = start_x;
        agent_hit.ball_y = start_y;
        agent_hit.ball_vx = -cfg.ball_speed;
        agent_hit.ball_vy = vy;
        agent_hit.agent_paddle.paddle_y = expected_y - cfg.paddle_height / 2.0;
        let res = agent_hit.step(0).unwrap();
        assert!(!res.terminated);
        assert_eq!(res.reward, cfg.hit_reward);
        assert_eq!(res.observation[0], agent_front);
        assert!((res.observation[1] - expected_y).abs() < 1e-6);
        assert_eq!(res.observation[2], cfg.ball_speed);

        let mut agent_miss = Pong::fixed_with_config(cfg);
        agent_miss.ball_x = start_x;
        agent_miss.ball_y = start_y;
        agent_miss.ball_vx = -cfg.ball_speed;
        agent_miss.ball_vy = vy;
        agent_miss.agent_paddle.paddle_y = 0.8;
        let res = agent_miss.step(0).unwrap();
        assert!(res.terminated);
        assert_eq!(res.reward, cfg.concede_reward);
        assert_eq!(res.observation[0], 0.0);

        // Opponent side: ball crosses from in front of opponent paddle to past x = 1 in one step.
        let opp_front = 1.0 - cfg.paddle_margin - cfg.paddle_width;
        let opp_start_x = opp_front - cfg.ball_size - 0.2;
        let opp_start_y = 0.6;
        let opp_vy = -0.1;
        let opp_t = (opp_front - (opp_start_x + cfg.ball_size)) / cfg.ball_speed;
        let opp_expected_y = opp_start_y + opp_t * opp_vy;

        let mut opp_hit = Pong::fixed_with_config(cfg);
        opp_hit.ball_x = opp_start_x;
        opp_hit.ball_y = opp_start_y;
        opp_hit.ball_vx = cfg.ball_speed;
        opp_hit.ball_vy = opp_vy;
        opp_hit.opp_paddle.paddle_y = opp_expected_y - cfg.paddle_height / 2.0;
        let res = opp_hit.step(0).unwrap();
        assert!(!res.terminated);
        assert_eq!(res.reward, 0.0);
        assert_eq!(res.observation[0], opp_front - cfg.ball_size);
        assert!((res.observation[1] - opp_expected_y).abs() < 1e-6);
        assert_eq!(res.observation[2], -cfg.ball_speed);

        let mut opp_miss = Pong::fixed_with_config(cfg);
        opp_miss.ball_x = opp_start_x;
        opp_miss.ball_y = opp_start_y;
        opp_miss.ball_vx = cfg.ball_speed;
        opp_miss.ball_vy = opp_vy;
        opp_miss.opp_paddle.paddle_y = 0.0;
        let res = opp_miss.step(0).unwrap();
        assert!(res.terminated);
        assert_eq!(res.reward, cfg.score_reward);
        assert_eq!(res.observation[0], 1.0 - cfg.ball_size);
    }

    #[test]
    fn test_fast_ball_reaches_paddle_before_wall() {
        let cfg = PongConfig {
            ball_speed: 0.8,
            max_vertical_ratio: 1.0,
            paddle_height: 0.1,
            ..Default::default()
        };
        let front = cfg.paddle_margin + cfg.paddle_width;
        let vy = -0.785;
        // The ball crosses the paddle's face just below the wall, which it would reach later.
        let y_at_face = 0.5 + (0.5 - front) / cfg.ball_speed * vy;
        assert!(y_at_face > 0.0 && 0.5 + vy < 0.0);

        for (paddle_y, returned) in [(0.0, true), (0.2, false)] {
            let mut env = Pong::fixed_with_config(cfg);
            env.ball_vx = -cfg.ball_speed;
            env.ball_vy = vy;
            env.agent_paddle.paddle_y = paddle_y;
            let res = env.step(0).unwrap();
            assert_eq!(res.terminated, !returned);
            if returned {
                assert!((res.observation[1] - y_at_face).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_steep_serves_spread_below_the_speed_limit() {
        let cfg = PongConfig {
            serve_vertical_ratio: 10.0,
            ..Default::default()
        };
        let mut env = Pong::new(cfg).unwrap();
        let limit = env.max_vy();
        let speeds: Vec<f32> = (0..200)
            .map(|seed| env.reset(Some(seed))[3].abs())
            .collect();
        assert!(speeds.iter().all(|&vy| vy < limit));
        assert!(speeds.iter().any(|&vy| vy > 0.9 * limit));
    }

    #[test]
    fn test_opponent_returns_edge_ball_for_tall_short_and_default_paddles() {
        let default = PongConfig::default();
        for paddle_height in [0.03, default.paddle_height, 0.3] {
            let cfg = PongConfig {
                paddle_height,
                ball_speed: 0.01,
                opponent_reaction: 1.0,
                ..default
            };
            let reach = (cfg.paddle_height + cfg.ball_size) / 2.0;
            // Aim just beyond the stationary paddle's reach so the opponent must move to return it.
            let target_centre = 0.5 + reach + 0.005;
            let ball_y = target_centre - cfg.ball_size / 2.0;

            let mut stay_env = Pong::fixed_with_config(cfg);
            stay_env.ball_x = 0.5;
            stay_env.ball_y = ball_y;
            stay_env.ball_vx = cfg.ball_speed;
            stay_env.ball_vy = 0.0;
            while !stay_env.is_terminal() {
                stay_env.step(0).unwrap();
            }
            assert!(
                stay_env.terminated,
                "stationary paddle should miss for paddle_height = {paddle_height}"
            );

            let mut tracking_env = Pong::new(cfg).unwrap();
            tracking_env.reset(Some(1));
            tracking_env.ball_x = 0.5;
            tracking_env.ball_y = ball_y;
            tracking_env.ball_vx = cfg.ball_speed;
            tracking_env.ball_vy = 0.0;
            let mut returned = false;
            for _ in 0..100 {
                let res = tracking_env.step(0).unwrap();
                assert!(
                    !res.terminated,
                    "opponent missed slow edge ball for paddle_height = {paddle_height}"
                );
                if res.observation[2] < 0.0 {
                    returned = true;
                    break;
                }
            }
            assert!(
                returned,
                "opponent did not return ball for paddle_height = {paddle_height}"
            );
        }
    }

    #[test]
    fn test_step_count_threshold() {
        let mut env = Pong::fixed_vals();
        env.steps = env.config.max_steps - 2;

        let before_limit = env.step(0).unwrap();
        assert!(!before_limit.truncated);
        assert!(!before_limit.terminated);

        let step_res = env.step(0).unwrap();
        assert!(step_res.truncated);
        assert!(!step_res.terminated);
        assert_eq!(step_res.reward, 0.0);
        assert_eq!(env.step(0), Err(StepError::EpisodeEnded));
    }

    #[test]
    fn test_opponent_follows_ball_out_of_reach() {
        let cfg = PongConfig::default();
        let mut opponent = TrackingOpponent::from_config(&cfg);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0);
        let paddle_centre = 0.5;
        let just_out_of_reach = (cfg.paddle_height + cfg.ball_size) / 2.0 + 0.001;

        let mut chose_down = false;
        for _ in 0..100 {
            let action =
                opponent.take_action(paddle_centre + just_out_of_reach, paddle_centre, &mut rng);
            assert!(!matches!(action, PongAction::Up));
            if matches!(action, PongAction::Down) {
                chose_down = true;
            }
        }
        assert!(chose_down);

        let mut chose_up = false;
        for _ in 0..100 {
            let action =
                opponent.take_action(paddle_centre - just_out_of_reach, paddle_centre, &mut rng);
            assert!(!matches!(action, PongAction::Down));
            if matches!(action, PongAction::Up) {
                chose_up = true;
            }
        }
        assert!(chose_up);

        for _ in 0..100 {
            let action = opponent.take_action(paddle_centre, paddle_centre, &mut rng);
            assert!(matches!(action, PongAction::Stay));
        }
    }

    #[test]
    fn test_same_seed_repeats_episode() {
        let actions = [0, 1, 2];
        let mut opp_moved = false;

        for seed in 0..20 {
            let mut used = Pong::default();
            used.reset(Some(seed + 100));
            for action in [0, 1, 2, 1, 0] {
                used.step(action).unwrap();
            }

            let mut fresh = Pong::default();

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
                if res_used.observation[5] != obs_used[5] {
                    opp_moved = true;
                }
                step += 1;
            }
            assert!(fresh.is_terminal());
        }

        assert!(opp_moved);
    }

    #[test]
    fn test_different_seeds_differ() {
        let mut env = Pong::default();
        let obs_one = env.reset(Some(1));
        let obs_two = env.reset(Some(2));
        assert_ne!(obs_one, obs_two);
    }

    #[test]
    fn test_reset_without_seed_continues() {
        let mut env_a = Pong::default();
        let first_a = env_a.reset(Some(1));
        let second_a = env_a.reset(None);
        assert_ne!(first_a, second_a);

        let mut env_b = Pong::default();
        let first_b = env_b.reset(Some(1));
        let second_b = env_b.reset(None);
        assert_eq!(first_a, first_b);
        assert_eq!(second_a, second_b);
    }

    #[test]
    fn test_new_environments_vary() {
        let env_a = Pong::default();
        let env_b = Pong::default();
        assert_ne!(env_a.rng, env_b.rng);
    }

    #[test]
    fn test_bad_settings_are_rejected() {
        let assert_bad = |config: PongConfig, setting, rule| {
            let expected = SettingError { setting, rule };
            assert_eq!(config.validate(), Err(expected), "{config:?}");
            assert_eq!(Pong::new(config).err(), Some(expected), "{config:?}");
        };

        type Setter = fn(&mut PongConfig, f32);
        type Case = (
            Setter,
            &'static str,
            &'static str,
            &'static [f32],
            &'static [f32],
        );
        let cases: [Case; 15] = [
            (
                |c, v| c.hit_reward = v,
                "hit_reward",
                "finite",
                &[],
                &[-5.0, 0.0, 5.0],
            ),
            (
                |c, v| c.score_reward = v,
                "score_reward",
                "finite",
                &[],
                &[-5.0, 0.0, 5.0],
            ),
            (
                |c, v| c.concede_reward = v,
                "concede_reward",
                "finite",
                &[],
                &[-5.0, 0.0, 5.0],
            ),
            (
                |c, v| c.ball_speed = v,
                "ball_speed",
                "above 0 and at most 1",
                &[0.0, -0.01, 1.01],
                &[1e-4, 1.0],
            ),
            (
                |c, v| c.max_vertical_ratio = v,
                "max_vertical_ratio",
                "between 0 and 10",
                &[-0.01, 10.01],
                &[0.0, 10.0],
            ),
            (
                |c, v| c.serve_vertical_ratio = v,
                "serve_vertical_ratio",
                "between 0 and 10",
                &[-0.01, 10.01],
                &[0.0, 10.0],
            ),
            (
                |c, v| c.hit_angle_factor = v,
                "hit_angle_factor",
                "finite and at least 0",
                &[-0.01],
                &[0.0, 100.0],
            ),
            (
                |c, v| c.ball_size = v,
                "ball_size",
                "above 0 and below 0.5",
                &[0.0, 0.5],
                &[1e-4, 0.43],
            ),
            (
                |c, v| c.paddle_height = v,
                "paddle_height",
                "above 0 and at most 1",
                &[0.0, 1.01],
                &[1e-4, 1.0],
            ),
            (
                |c, v| c.paddle_width = v,
                "paddle_width",
                "above 0 and below 0.5",
                &[0.0, 0.5],
                &[1e-4, 0.44],
            ),
            (
                |c, v| c.paddle_margin = v,
                "paddle_margin",
                "at least 0 and below 0.5",
                &[-0.01, 0.5],
                &[0.0, 0.46],
            ),
            (
                |c, v| c.agent_paddle_speed = v,
                "agent_paddle_speed",
                "between 0 and 1",
                &[-0.01, 1.01],
                &[0.0, 1.0],
            ),
            (
                |c, v| c.opponent_paddle_speed = v,
                "opponent_paddle_speed",
                "between 0 and 1",
                &[-0.01, 1.01],
                &[0.0, 1.0],
            ),
            (
                |c, v| c.opponent_reaction = v,
                "opponent_reaction",
                "between 0 and 1",
                &[-0.01, 1.01],
                &[0.0, 1.0],
            ),
            (
                |c, v| c.opponent_error = v,
                "opponent_error",
                "finite and at least 0",
                &[-0.01],
                &[0.0, 10.0],
            ),
        ];

        for (set, name, rule, bad, good) in cases {
            for &v in bad
                .iter()
                .chain(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY])
            {
                let mut config = PongConfig::default();
                set(&mut config, v);
                assert_bad(config, name, rule);
            }
            for &v in good {
                let mut config = PongConfig::default();
                set(&mut config, v);
                assert_eq!(config.validate(), Ok(()), "{config:?}");
                assert!(Pong::new(config).is_ok(), "{config:?}");
            }
        }

        let default = PongConfig::default();
        assert_bad(
            PongConfig {
                max_steps: 0,
                ..default
            },
            "max_steps",
            "at least 1",
        );
        // The second case adds up to 0.5, where rounding puts the serve inside a paddle.
        for (paddle_margin, paddle_width, ball_size) in [(0.4, 0.09, 0.02), (0.1, 0.1, 0.3)] {
            assert_bad(
                PongConfig {
                    paddle_margin,
                    paddle_width,
                    ball_size,
                    ..default
                },
                "paddle_margin + paddle_width + ball_size",
                "below 0.5",
            );
        }
    }

    #[test]
    fn test_each_setting_has_an_effect() {
        let trace = |config: PongConfig| {
            let mut env = Pong::new(config).unwrap();
            let bounds = env.observation_bounds();
            let mut episodes = Vec::new();
            // Run several fixed seeds with fixed actions so hits, scores and concedes all occur.
            for seed in 0..40 {
                let start = env.reset(Some(seed));
                let mut steps = Vec::new();
                for step_idx in 0..300 {
                    if env.is_terminal() {
                        break;
                    }
                    let action = if seed < 20 { 0 } else { (step_idx / 4) % 3 };
                    steps.push(env.step(action).unwrap());
                }
                episodes.push((start, steps));
            }
            (bounds, episodes)
        };

        let default = PongConfig::default();
        let baseline = trace(default);
        let all_rewards: Vec<f32> = baseline
            .1
            .iter()
            .flat_map(|(_, steps)| steps.iter().map(|s| s.reward))
            .collect();
        assert!(all_rewards.contains(&default.hit_reward));
        assert!(all_rewards.contains(&default.score_reward));
        assert!(all_rewards.contains(&default.concede_reward));
        type Edit = fn(&mut PongConfig);
        let variants: [(Edit, &str); 16] = [
            (|c| c.max_steps = 5, "max_steps"),
            (|c| c.hit_reward = 0.5, "hit_reward"),
            (|c| c.score_reward = 2.0, "score_reward"),
            (|c| c.concede_reward = -2.0, "concede_reward"),
            (|c| c.ball_speed = 0.05, "ball_speed"),
            (|c| c.max_vertical_ratio = 0.2, "max_vertical_ratio"),
            (|c| c.serve_vertical_ratio = 0.1, "serve_vertical_ratio"),
            (|c| c.hit_angle_factor = 0.5, "hit_angle_factor"),
            (|c| c.ball_size = 0.05, "ball_size"),
            (|c| c.paddle_height = 0.2, "paddle_height"),
            (|c| c.paddle_width = 0.05, "paddle_width"),
            (|c| c.paddle_margin = 0.1, "paddle_margin"),
            (|c| c.agent_paddle_speed = 0.05, "agent_paddle_speed"),
            (|c| c.opponent_paddle_speed = 0.05, "opponent_paddle_speed"),
            (|c| c.opponent_reaction = 0.9, "opponent_reaction"),
            (|c| c.opponent_error = 0.1, "opponent_error"),
        ];

        for (set, name) in variants {
            let mut config = default;
            set(&mut config);
            assert_ne!(
                trace(config),
                baseline,
                "changing {name} had no effect on episode or space"
            );
        }
    }
}
