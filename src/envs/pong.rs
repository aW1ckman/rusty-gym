use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus, seq::IndexedRandom};

use crate::core::{
    environment::{Environment, StepError, StepOutcome},
    spaces::Space,
};

const BALLSPEED: f32 = 0.025;
const MAX_VY: f32 = BALLSPEED * 0.8;
const BALLSIZE: f32 = 0.0125;

const PADDLESPEED: f32 = 0.02;
// Simulating: 20px paddle height (240px screen)
const PADDLEHEIGHT: f32 = 20.0 / 240.0;
const PADDLEWIDTH: f32 = 0.025;
const PADDLEMARGIN: f32 = 0.04;
// A paddle's position is its top edge, so this puts its middle halfway down the court.
const PADDLESTART: f32 = 0.5 - PADDLEHEIGHT / 2.0;

const MAXSTEPS: usize = 1000;
const HITREWARD: f32 = 0.1;
const SCOREREWARD: f32 = 1.0;
const CONCEDEREWARD: f32 = -1.0;

const OPPONENTREACTION: f32 = 0.4;
// Must stay below (PADDLEHEIGHT + BALLSIZE) / 2, where the paddle still touches the ball,
// or the opponent stands still while the ball passes.
const OPPONENTERROR: f32 = 0.04;

pub struct Pong {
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
    pub fn new() -> Self {
        let mut pong_game = Self::default();
        pong_game.reset(None);
        pong_game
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
        Pong {
            ball_x: 0.5,
            ball_y: 0.5,
            ball_vx: BALLSPEED,
            ball_vy: 0.0,
            agent_paddle: Paddle::new(true),
            opp_paddle: Paddle::new(false),
            opp_actor: Box::new(TrackingOpponent),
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
        }
    }
}

pub struct Paddle {
    paddle_y: f32,
    paddle_x: f32,
}

impl Paddle {
    pub fn new(agent: bool) -> Self {
        let mut paddle = Self::default();
        if agent {
            paddle.paddle_x = PADDLEMARGIN;
        } else {
            paddle.paddle_x = 1.0 - PADDLEMARGIN - PADDLEWIDTH;
        }
        paddle
    }

    fn reset(&mut self) {
        self.paddle_y = PADDLESTART;
    }

    fn move_paddle(&mut self, action: PongAction) {
        // Top-left origin
        match action {
            PongAction::Stay => {}
            PongAction::Up => self.paddle_y -= PADDLESPEED,
            PongAction::Down => self.paddle_y += PADDLESPEED,
        }

        if self.paddle_y < 0.0 {
            self.paddle_y = 0.0;
        } else if self.paddle_y > 1.0 - PADDLEHEIGHT {
            self.paddle_y = 1.0 - PADDLEHEIGHT
        }
    }

    fn get_paddle_centre(&self) -> f32 {
        self.paddle_y + PADDLEHEIGHT / 2.0
    }
}

impl Default for Paddle {
    fn default() -> Self {
        Paddle {
            paddle_y: PADDLESTART,
            paddle_x: 0.0,
        }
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

pub struct TrackingOpponent;

impl OpponentPolicy for TrackingOpponent {
    fn take_action(
        &mut self,
        ball_centre: f32,
        paddle_centre: f32,
        rng: &mut dyn rand::Rng,
    ) -> PongAction {
        if rng.random_range(0.0..=1.0) > OPPONENTREACTION {
            return PongAction::Stay;
        }
        let diff = ball_centre - paddle_centre;
        if diff < -OPPONENTERROR {
            PongAction::Up
        } else if diff > OPPONENTERROR {
            PongAction::Down
        } else {
            PongAction::Stay
        }
    }
}

impl Pong {
    fn update_ball(&mut self) {
        self.ball_x += self.ball_vx;
        self.ball_y += self.ball_vy;

        // Top bottom wall collision
        if self.ball_y <= 0.0 {
            self.ball_y = 0.0;
            self.ball_vy = -self.ball_vy;
        } else if self.ball_y >= 1.0 - BALLSIZE {
            self.ball_y = 1.0 - BALLSIZE;
            self.ball_vy = -self.ball_vy
        }
    }

    fn clamp_ball_vy(&mut self) {
        // Clamp VY to always be at most MAX_VY
        self.ball_vy = self.ball_vy.clamp(-MAX_VY, MAX_VY);
    }

    fn ball_centre(&self) -> f32 {
        self.ball_y + BALLSIZE / 2.0
    }

    fn paddle_collisions(&mut self) -> PongEvent {
        // Ball moving left (to agent)
        if self.ball_vx < 0.0
            // Check: if ball touching paddle
            && self.ball_x <= self.agent_paddle.paddle_x + PADDLEWIDTH &&
            self.ball_x >= self.agent_paddle.paddle_x &&
            self.ball_y >= self.agent_paddle.paddle_y - BALLSIZE &&
            self.ball_y <= self.agent_paddle.paddle_y + PADDLEHEIGHT
        {
            self.ball_x = self.agent_paddle.paddle_x + PADDLEWIDTH;
            self.ball_vx = -self.ball_vx;

            // Vary angle based on hit position
            let hitpos = self.ball_centre() - self.agent_paddle.get_paddle_centre();
            self.ball_vy = hitpos * 0.1; // Offset -> velocity
            self.clamp_ball_vy();

            // Agent hit ball
            return PongEvent::AgentHit;
        }
        // Ball moving right (to opponent)
        if self.ball_vx > 0.0
            && self.ball_x + BALLSIZE >= self.opp_paddle.paddle_x
            && self.ball_x + BALLSIZE <= self.opp_paddle.paddle_x + PADDLEWIDTH
            && self.ball_y >= self.opp_paddle.paddle_y - BALLSIZE
            && self.ball_y <= self.opp_paddle.paddle_y + PADDLEHEIGHT
        {
            self.ball_x = self.opp_paddle.paddle_x - BALLSIZE;
            self.ball_vx = -self.ball_vx;

            let hitpos = (self.ball_y + BALLSIZE / 2.0) - self.opp_paddle.get_paddle_centre();
            self.ball_vy = hitpos * 0.1;
            self.clamp_ball_vy();

            return PongEvent::OppHit;
        }
        PongEvent::None
    }

    fn scoring(&mut self) -> PongEvent {
        if self.ball_x < 0.0 {
            self.ball_x = 0.0;
            self.terminated = true;
            return PongEvent::OppScore;
        } else if self.ball_x > 1.0 - BALLSIZE {
            self.ball_x = 1.0 - BALLSIZE;
            self.terminated = true;
            return PongEvent::AgentScore;
        }
        PongEvent::None
    }

    fn event_step(&mut self) -> PongEvent {
        let agent_hit = self.paddle_collisions();

        if agent_hit == PongEvent::None {
            return self.scoring();
        }

        agent_hit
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
        self.ball_vx = BALLSPEED * ([-1.0, 1.0].choose(&mut self.rng).unwrap());
        self.ball_vy = self.rng.random_range((-BALLSPEED * 0.5)..(BALLSPEED * 0.5));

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
        // Move padels first
        self.agent_paddle.move_paddle(pong_action);
        let opp_action = self.opp_actor.take_action(
            self.ball_centre(),
            self.opp_paddle.get_paddle_centre(),
            &mut self.rng,
        );
        self.opp_paddle.move_paddle(opp_action);

        self.update_ball();

        let event = self.event_step();

        let reward: f32 = match event {
            PongEvent::AgentHit => HITREWARD,
            PongEvent::OppHit => 0.0,
            PongEvent::AgentScore => SCOREREWARD,
            PongEvent::OppScore => CONCEDEREWARD,
            PongEvent::None => 0.0,
        };

        if self.steps >= MAXSTEPS {
            self.truncated = true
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
            low: vec![0.0, 0.0, -BALLSPEED, -MAX_VY, 0.0, 0.0],
            high: vec![1.0, 1.0, BALLSPEED, MAX_VY, 1.0, 1.0],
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
            Pong {
                ball_x: 0.5,
                ball_y: 0.5,
                ball_vx: BALLSPEED,
                ball_vy: 0.0,
                agent_paddle: Paddle::new(true),
                opp_paddle: Paddle::new(false),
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
        env.ball_x = 0.2;
        env.ball_y = 0.8;
        env.ball_vx = 0.0;
        env.ball_vy = BALLSPEED;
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
        assert!(env.ball_vx == BALLSPEED || env.ball_vx == -BALLSPEED);
        assert!(env.ball_vy >= -BALLSPEED * 0.5 && env.ball_vy < BALLSPEED * 0.5);
        assert!((env.agent_paddle.get_paddle_centre() - 0.5).abs() < 1e-6);
        assert!((env.opp_paddle.get_paddle_centre() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_new_paddles_are_centred() {
        for agent in [true, false] {
            let paddle = Paddle::new(agent);
            assert!((paddle.get_paddle_centre() - 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn test_agent_score() {
        let mut env = Pong::fixed_vals();
        env.ball_x = 1.0 - BALLSIZE;
        env.ball_y = 0.5;
        env.ball_vx = BALLSPEED;
        env.ball_vy = 0.0;
        let step_res = env.step(0).unwrap();

        assert!(step_res.terminated);
        assert!(!step_res.truncated);
        assert_eq!(step_res.reward, SCOREREWARD);
        assert_eq!(step_res.observation[0], 1.0 - BALLSIZE);
    }

    #[test]
    fn test_agent_concede() {
        let mut env = Pong::fixed_vals();
        env.ball_x = 0.0;
        env.ball_y = 0.5;
        env.ball_vx = -BALLSPEED;
        env.ball_vy = 0.0;
        let step_res = env.step(0).unwrap();

        assert!(step_res.terminated);
        assert!(!step_res.truncated);
        assert_eq!(step_res.reward, CONCEDEREWARD);
        assert_eq!(step_res.observation[0], 0.0);
    }

    #[test]
    fn test_agent_hit() {
        let mut env = Pong::fixed_vals();
        env.ball_x = PADDLEMARGIN + PADDLEWIDTH + BALLSPEED * 0.5;
        env.ball_y = 0.5;
        env.ball_vx = -BALLSPEED;
        env.ball_vy = 0.0;
        let expected_vy = ((env.ball_y + BALLSIZE / 2.0)
            - (env.agent_paddle.paddle_y + PADDLEHEIGHT / 2.0))
            * 0.1;
        let step_res = env.step(0).unwrap();

        assert!(!step_res.terminated);
        assert!(!step_res.truncated);
        assert_eq!(step_res.reward, HITREWARD);
        assert_eq!(step_res.observation[0], PADDLEMARGIN + PADDLEWIDTH);
        assert_eq!(step_res.observation[2], BALLSPEED);
        assert!((step_res.observation[3] - expected_vy).abs() < 1e-6);
    }

    #[test]
    fn test_step_count_threshold() {
        let mut env = Pong::fixed_vals();
        env.steps = MAXSTEPS - 2;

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
        let mut opponent = TrackingOpponent;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0);
        let paddle_centre = 0.5;
        let just_out_of_reach = (PADDLEHEIGHT + BALLSIZE) / 2.0 + 0.001;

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
}
