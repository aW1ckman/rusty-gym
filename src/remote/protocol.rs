//! Binary wire format for client and server messages.
//!
//! # Framing
//!
//! Every message is a 5-byte header followed by a body. All numbers are little-endian.
//!
//! - Bytes `0..4`: body length in bytes as `u32`.
//! - Byte `4`: message kind as `u8`.
//! - Bytes `5..5 + len`: message body.
//!
//! # Message kinds
//!
//! | Kind | Byte | Body |
//! |---|---|---|
//! | `Open` | 1 | marker `b"RGYM"` (4 bytes), version `u32`, name length `u32`, name in UTF-8, settings, count `u32`, restart mode `u8` |
//! | `Reset` | 2 | one byte `0` for no seed, or one byte `1` followed by the seed as `u64` |
//! | `Step` | 3 | one `u32` per environment for discrete actions, or `action_len` `f32` values per environment for continuous actions |
//! | `Opened` | 129 | total observation values `u32`, action limit or continuous dimension `u32` |
//! | `Observations` | 130 | each observation part in order: `Real` as `f32`, `Byte` as `u8`, `Discrete` as `u32` |
//! | `Stepped` | 131 | observations by part, rewards `f32`, terminated flags, truncated flags, number of finished environments `u32`, their indices `u32`, their final observations by part, their returns `f32`, their lengths `u32` |
//! | `Failed` | 255 | refusal code `u32`, then a UTF-8 message filling the rest of the body |
//!
//! # Field details
//!
//! - For `GridWorld`, settings are: grid width (`u64`), grid height (`u64`), start x (`u64`),
//!   start y (`u64`), goal flag (`u8`: `0` for none or `1` followed by goal x and goal y as
//!   `u64`), step limit (`u64`), goal reward (`f32`), timeout reward (`f32`), step reward (`f32`).
//! - For `CartPole`, settings are: step limit (`u64`), followed by eleven `f32` values in the
//!   order of [`CartPoleConfig`].
//! - For `Pong`, settings are: step limit (`u64`), followed by fifteen `f32` values in the order
//!   of [`PongConfig`].
//! - The restart mode is `0` for `Autoreset::SameStep` or `1` for `Autoreset::NextStep`.
//! - Each flag in `Stepped` is one byte: `0` for false or `1` for true.
//! - Each discrete observation value must be below its space limit.
//! - In `Stepped`, the finished indices are the exact environments with `terminated` or
//!   `truncated` set, in ascending order.
//! - `Open` and `Failed` bodies are at most 64 KiB (`65536` bytes).
//!
//! # Refusal codes
//!
//! | Number | Code |
//! |---|---|
//! | 1 | `WrongVersion` |
//! | 2 | `UnknownEnvironment` |
//! | 3 | `InvalidSettings` |
//! | 4 | `BatchTooLarge` |
//! | 5 | `ServerFull` |
//! | 6 | `InvalidRequest` |
//!
//! # Stability
//!
//! The marker `b"RGYM"`, the position of the version in `Open`, the layout of `Failed`
//! and the number of each refusal code never change. Any other change to the layout raises
//! [`VERSION`], and so does a change to the spaces or behaviour of an environment.

use std::fmt;

use crate::core::{
    batch::{Autoreset, BatchStep, RefusalCode},
    layout::{Actions, Observations, PartData, PartStore, sealed::PartStoreSealed},
    spaces::{ActionSpace, ObservationSpace, Space},
};
use crate::envs::{
    cartpole::CartPoleConfig,
    gridworld::GridWorldConfig,
    pong::PongConfig,
    spec::{BatchSpec, EnvSpec},
};

pub(super) const VERSION: u32 = 5;
pub(super) const HEADER_LEN: usize = 5;
pub(super) const MAX_TEXT_MESSAGE: usize = 64 * 1024;

// Room for any `Open` body. The buffer grows if a new setting makes one longer.
const OPEN_LEN_HINT: usize = 128;
const MARKER: &[u8; 4] = b"RGYM";

/// Tag identifying the kind of a wire message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum MessageKind {
    Open = 1,
    Reset = 2,
    Step = 3,
    Opened = 129,
    Observations = 130,
    Stepped = 131,
    Failed = 255,
}

#[cfg(test)]
pub(super) const ANY_KIND: &[MessageKind] = &[
    MessageKind::Open,
    MessageKind::Reset,
    MessageKind::Step,
    MessageKind::Opened,
    MessageKind::Observations,
    MessageKind::Stepped,
    MessageKind::Failed,
];

impl MessageKind {
    fn from_byte(byte: u8) -> Result<Self, MessageError> {
        match byte {
            1 => Ok(MessageKind::Open),
            2 => Ok(MessageKind::Reset),
            3 => Ok(MessageKind::Step),
            129 => Ok(MessageKind::Opened),
            130 => Ok(MessageKind::Observations),
            131 => Ok(MessageKind::Stepped),
            255 => Ok(MessageKind::Failed),
            _ => Err(MessageError::Malformed(
                "unknown message kind; send a valid protocol message",
            )),
        }
    }
}

/// Decoded five-byte message header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Header {
    pub kind: MessageKind,
    pub len: usize,
}

/// Wire layout of one observation part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PartShape {
    Real { len: usize },
    Byte { len: usize },
    Discrete { limit: u32 },
}

/// Wire layout of a batch's actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ActionShape {
    Discrete { limit: u32 },
    Continuous { len: usize },
}

/// Validated dimensions of an open batch.
///
/// [`BatchShape::from_parts`] and [`BatchShape::for_spaces`] guarantee that every dimension is
/// non-zero, fits in a `u32`, and that both the `Step` request and the largest `Stepped` reply fit
/// in a `u32` (and `usize`). All later size arithmetic on a `BatchShape` relies on these bounds
/// and cannot overflow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BatchShape {
    env_count: usize,
    parts: Vec<PartShape>,
    action: ActionShape,
    obs_row_bytes: usize,
    total_obs_values: usize,
}

/// Code and human-readable explanation carried by a `Failed` message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Refusal {
    pub code: RefusalCode,
    pub message: String,
}

/// Errors produced when decoding a message header or body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum MessageError {
    WrongVersion { got: u32 },
    UnknownEnvironment { name: String },
    InvalidSettings(&'static str),
    Malformed(&'static str),
}

impl fmt::Display for MessageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MessageError::WrongVersion { got } => write!(
                f,
                "protocol version mismatch: got version {got}, expected version {VERSION}; use a matching client and server"
            ),
            MessageError::UnknownEnvironment { name } => write!(
                f,
                "unknown environment {name:?}; choose a built-in environment"
            ),
            MessageError::InvalidSettings(msg) => write!(f, "{msg}"),
            MessageError::Malformed(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for MessageError {}

impl From<MessageError> for Refusal {
    fn from(err: MessageError) -> Self {
        let code = match err {
            MessageError::WrongVersion { .. } => RefusalCode::WrongVersion,
            MessageError::UnknownEnvironment { .. } => RefusalCode::UnknownEnvironment,
            MessageError::InvalidSettings(_) => RefusalCode::InvalidSettings,
            MessageError::Malformed(_) => RefusalCode::InvalidRequest,
        };
        Refusal {
            code,
            message: err.to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum PartBuffer {
    Real(Vec<f32>),
    Byte(Vec<u8>),
    Discrete(Vec<u32>),
}

/// Reusable typed storage for every observation part of a remote batch.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PartBuffers {
    parts: Vec<PartBuffer>,
}

impl PartStoreSealed for PartBuffers {}

impl PartStore for PartBuffers {
    fn part(&self, index: usize) -> PartData<'_> {
        match &self.parts[index] {
            PartBuffer::Real(values) => PartData::Real(values),
            PartBuffer::Byte(values) => PartData::Byte(values),
            PartBuffer::Discrete(values) => PartData::Discrete(values),
        }
    }
}

impl PartBuffers {
    /// Allocates reusable buffers sized for `shape`.
    pub(super) fn new(shape: &BatchShape) -> Self {
        let parts = shape
            .parts
            .iter()
            .map(|&part| match part {
                PartShape::Real { len } => {
                    PartBuffer::Real(Vec::with_capacity(shape.env_count * len))
                }
                PartShape::Byte { len } => {
                    PartBuffer::Byte(Vec::with_capacity(shape.env_count * len))
                }
                PartShape::Discrete { .. } => {
                    PartBuffer::Discrete(Vec::with_capacity(shape.env_count))
                }
            })
            .collect();
        PartBuffers { parts }
    }
}

/// Reusable buffer that owns the decoded actions of a `Step` request on the server.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum ActionBuffer {
    Discrete(Vec<u32>),
    Continuous(Vec<f32>),
}

impl ActionBuffer {
    /// Allocates an action buffer matching `shape`.
    pub(super) fn new(shape: &BatchShape) -> Self {
        match shape.action {
            ActionShape::Discrete { .. } => {
                ActionBuffer::Discrete(Vec::with_capacity(shape.env_count))
            }
            ActionShape::Continuous { len } => {
                ActionBuffer::Continuous(Vec::with_capacity(shape.env_count * len))
            }
        }
    }

    /// Borrows the decoded actions as [`Actions`].
    pub(super) fn as_actions(&self) -> Actions<'_> {
        match self {
            ActionBuffer::Discrete(values) => Actions::Discrete(values),
            ActionBuffer::Continuous(values) => Actions::Continuous(values),
        }
    }
}

/// Reusable buffers that own the decoded fields of a `Stepped` message.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct StepBuffers {
    observations: PartBuffers,
    rewards: Vec<f32>,
    terminated: Vec<bool>,
    truncated: Vec<bool>,
    final_indices: Vec<usize>,
    final_observations: PartBuffers,
    final_returns: Vec<f32>,
    final_lengths: Vec<u32>,
}

impl BatchShape {
    /// Creates a validated batch shape from explicit part and action shapes.
    /// Returns `None` if `env_count` or any part or action dimension is zero, if any size exceeds
    /// `u32::MAX`, or if the `Step` request or largest `Stepped` reply would not fit in `u32` and
    /// `usize`.
    pub(super) fn from_parts(
        env_count: usize,
        parts: Vec<PartShape>,
        action: ActionShape,
    ) -> Option<Self> {
        if env_count == 0 || parts.is_empty() {
            return None;
        }
        let env_u64 = u64::from(u32::try_from(env_count).ok()?);

        let mut obs_row_bytes_u64: u64 = 0;
        let mut total_obs_values_u64: u64 = 0;
        for &part in &parts {
            let (part_bytes, part_values) = match part {
                PartShape::Real { len } => {
                    if len == 0 {
                        return None;
                    }
                    let len_u64 = u64::from(u32::try_from(len).ok()?);
                    (len_u64.checked_mul(4)?, len_u64)
                }
                PartShape::Byte { len } => {
                    if len == 0 {
                        return None;
                    }
                    let len_u64 = u64::from(u32::try_from(len).ok()?);
                    (len_u64, len_u64)
                }
                PartShape::Discrete { limit } => {
                    if limit == 0 {
                        return None;
                    }
                    (4u64, 1u64)
                }
            };
            obs_row_bytes_u64 = obs_row_bytes_u64.checked_add(part_bytes)?;
            total_obs_values_u64 = total_obs_values_u64.checked_add(part_values)?;
        }

        u32::try_from(total_obs_values_u64).ok()?;
        let total_obs_values = usize::try_from(total_obs_values_u64).ok()?;
        let obs_row_bytes = usize::try_from(obs_row_bytes_u64).ok()?;

        let action_row_bytes_u64 = match action {
            ActionShape::Discrete { limit } => {
                if limit == 0 {
                    return None;
                }
                4u64
            }
            ActionShape::Continuous { len } => {
                if len == 0 {
                    return None;
                }
                u64::from(u32::try_from(len).ok()?).checked_mul(4)?
            }
        };
        let step_body_u64 = env_u64.checked_mul(action_row_bytes_u64)?;
        u32::try_from(step_body_u64).ok()?;
        usize::try_from(step_body_u64).ok()?;

        // When every environment finishes, each contributes:
        // obs_row_bytes (obs) + 4 (reward) + 2 (flags) + 4 (index) + obs_row_bytes (final obs)
        // + 4 (final return) + 4 (final length), plus 4 bytes for the finished count.
        let per_env = obs_row_bytes_u64.checked_mul(2)?.checked_add(18)?;
        let largest = env_u64.checked_mul(per_env)?.checked_add(4)?;
        u32::try_from(largest).ok()?;
        usize::try_from(largest).ok()?;

        Some(BatchShape {
            env_count,
            parts,
            action,
            obs_row_bytes,
            total_obs_values,
        })
    }

    /// Works out the shape of a batch of `env_count` environments from their spaces.
    /// Returns `None` if either space is invalid or the resulting dimensions do not fit.
    pub(super) fn for_spaces(
        env_count: usize,
        obs_space: &ObservationSpace,
        action_space: &ActionSpace,
    ) -> Option<Self> {
        obs_space.validate().ok()?;
        action_space.validate().ok()?;
        let parts: Vec<PartShape> = obs_space
            .parts
            .iter()
            .map(|part| match part.space {
                Space::Real { .. } => PartShape::Real {
                    len: part.space.len(),
                },
                Space::Byte { .. } => PartShape::Byte {
                    len: part.space.len(),
                },
                Space::Discrete(limit) => PartShape::Discrete { limit },
            })
            .collect();
        let action = match action_space {
            ActionSpace::Discrete(limit) => ActionShape::Discrete { limit: *limit },
            ActionSpace::Continuous { low, .. } => ActionShape::Continuous { len: low.len() },
        };
        BatchShape::from_parts(env_count, parts, action)
    }

    /// Returns the number of environments in the batch.
    pub(super) fn env_count(&self) -> usize {
        self.env_count
    }

    /// Returns the total number of observation values across all parts for one environment.
    pub(super) fn total_obs_values(&self) -> usize {
        self.total_obs_values
    }

    /// Returns the second number sent in `Opened`: the action limit for discrete actions, or the
    /// number of values per action for continuous actions.
    pub(super) fn opened_action_size(&self) -> usize {
        match self.action {
            ActionShape::Discrete { limit } => limit as usize,
            ActionShape::Continuous { len } => len,
        }
    }

    /// Returns the body size in bytes of a `Stepped` message when every environment finished.
    pub(super) fn largest_reply(&self) -> usize {
        self.env_count * (self.obs_row_bytes * 2 + 18) + 4
    }

    fn min_stepped_len(&self) -> usize {
        self.env_count * (self.obs_row_bytes + 6) + 4
    }

    fn step_body_len(&self) -> usize {
        match self.action {
            ActionShape::Discrete { .. } => self.env_count * 4,
            ActionShape::Continuous { len } => self.env_count * len * 4,
        }
    }

    fn observations_body_len(&self) -> usize {
        self.env_count * self.obs_row_bytes
    }
}

impl Header {
    /// Decodes a five-byte message header.
    /// Fails if the message kind byte is unknown or the body length exceeds `usize::MAX`.
    pub(super) fn decode(bytes: &[u8; HEADER_LEN]) -> Result<Self, MessageError> {
        let raw_len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let len = u32_to_usize(raw_len)?;
        let kind = MessageKind::from_byte(bytes[4])?;
        Ok(Header { kind, len })
    }

    /// Checks whether the body length is possible for this message kind and optional batch shape.
    /// Fails with `Malformed` if the length is out of range or if a batch-scoped message arrives
    /// without a shape.
    pub(super) fn check_length(&self, shape: Option<&BatchShape>) -> Result<(), MessageError> {
        match self.kind {
            MessageKind::Open => {
                if self.len > MAX_TEXT_MESSAGE {
                    return Err(MessageError::Malformed(
                        "Open body exceeds maximum size; send a shorter request",
                    ));
                }
                Ok(())
            }
            MessageKind::Failed => {
                if self.len > MAX_TEXT_MESSAGE {
                    return Err(MessageError::Malformed(
                        "Failed body exceeds maximum size; send a shorter refusal",
                    ));
                }
                Ok(())
            }
            MessageKind::Opened => {
                if self.len != 8 {
                    return Err(MessageError::Malformed(
                        "Opened body must be 8 bytes; send observation length and action count",
                    ));
                }
                Ok(())
            }
            MessageKind::Reset => {
                if shape.is_none() {
                    return Err(MessageError::Malformed(
                        "Reset received before a batch is open; send Open first",
                    ));
                }
                if self.len != 1 && self.len != 9 {
                    return Err(MessageError::Malformed(
                        "Reset body must be 1 or 9 bytes; send a seed flag and an optional seed",
                    ));
                }
                Ok(())
            }
            MessageKind::Step => {
                let Some(shape) = shape else {
                    return Err(MessageError::Malformed(
                        "Step received before a batch is open; send Open first",
                    ));
                };
                if self.len != shape.step_body_len() {
                    return Err(MessageError::Malformed(
                        "Step body length does not match the batch; send one action per environment",
                    ));
                }
                Ok(())
            }
            MessageKind::Observations => {
                let Some(shape) = shape else {
                    return Err(MessageError::Malformed(
                        "Observations received before a batch is open; send Open first",
                    ));
                };
                if self.len != shape.observations_body_len() {
                    return Err(MessageError::Malformed(
                        "Observations body length does not match the batch; send one observation per environment",
                    ));
                }
                Ok(())
            }
            MessageKind::Stepped => {
                let Some(shape) = shape else {
                    return Err(MessageError::Malformed(
                        "Stepped received before a batch is open; send Open first",
                    ));
                };
                if self.len < shape.min_stepped_len() || self.len > shape.largest_reply() {
                    return Err(MessageError::Malformed(
                        "Stepped body length is outside the valid range for this batch; send a valid step reply",
                    ));
                }
                Ok(())
            }
        }
    }
}

impl StepBuffers {
    /// Allocates buffers sized for `shape`.
    pub(super) fn new(shape: &BatchShape) -> Self {
        let env_count = shape.env_count;
        StepBuffers {
            observations: PartBuffers::new(shape),
            rewards: Vec::with_capacity(env_count),
            terminated: Vec::with_capacity(env_count),
            truncated: Vec::with_capacity(env_count),
            final_indices: Vec::with_capacity(env_count),
            final_observations: PartBuffers::new(shape),
            final_returns: Vec::with_capacity(env_count),
            final_lengths: Vec::with_capacity(env_count),
        }
    }

    /// Borrows the decoded step fields as a [`BatchStep`].
    pub(super) fn as_step<'a>(&'a self, observation_space: &'a ObservationSpace) -> BatchStep<'a> {
        BatchStep {
            observations: Observations::new(observation_space, &self.observations),
            rewards: &self.rewards,
            terminated: &self.terminated,
            truncated: &self.truncated,
            final_indices: &self.final_indices,
            final_observations: Observations::new(observation_space, &self.final_observations),
            final_returns: &self.final_returns,
            final_lengths: &self.final_lengths,
        }
    }
}

fn usize_to_u32(value: usize, what: &str) -> u32 {
    u32::try_from(value).unwrap_or_else(|_| panic!("{what} ({value}) does not fit in a u32"))
}

fn u32_to_usize(value: u32) -> Result<usize, MessageError> {
    usize::try_from(value)
        .map_err(|_| MessageError::Malformed("number does not fit in usize; use a smaller value"))
}

fn usize_to_u64(value: usize, what: &str) -> u64 {
    u64::try_from(value).unwrap_or_else(|_| panic!("{what} ({value}) does not fit in a u64"))
}

// These numbers are part of the fixed wire format and must never change.
fn refusal_code_to_u32(code: RefusalCode) -> u32 {
    match code {
        RefusalCode::WrongVersion => 1,
        RefusalCode::UnknownEnvironment => 2,
        RefusalCode::InvalidSettings => 3,
        RefusalCode::BatchTooLarge => 4,
        RefusalCode::ServerFull => 5,
        RefusalCode::InvalidRequest => 6,
    }
}

fn refusal_code_from_u32(raw: u32) -> Option<RefusalCode> {
    match raw {
        1 => Some(RefusalCode::WrongVersion),
        2 => Some(RefusalCode::UnknownEnvironment),
        3 => Some(RefusalCode::InvalidSettings),
        4 => Some(RefusalCode::BatchTooLarge),
        5 => Some(RefusalCode::ServerFull),
        6 => Some(RefusalCode::InvalidRequest),
        _ => None,
    }
}

fn truncate_utf8(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn begin_message(out: &mut Vec<u8>, expected_body_len: usize) {
    out.clear();
    out.reserve(HEADER_LEN + expected_body_len);
    out.extend_from_slice(&[0u8; HEADER_LEN]);
}

fn finish_message(kind: MessageKind, out: &mut [u8]) {
    let body_len = usize_to_u32(out.len() - HEADER_LEN, "message body length");
    out[0..4].copy_from_slice(&body_len.to_le_bytes());
    out[4] = kind as u8;
}

fn write_usize_setting(value: usize, out: &mut Vec<u8>) {
    out.extend_from_slice(&usize_to_u64(value, "environment setting").to_le_bytes());
}

fn write_f32_setting(value: f32, out: &mut Vec<u8>) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn parts_byte_len(observations: Observations<'_>) -> usize {
    observations
        .parts()
        .map(|(_, data)| match data {
            PartData::Real(values) => values.len() * 4,
            PartData::Byte(values) => values.len(),
            PartData::Discrete(values) => values.len() * 4,
        })
        .sum()
}

fn write_parts(observations: Observations<'_>, out: &mut Vec<u8>) {
    for (_, data) in observations.parts() {
        match data {
            PartData::Real(values) => write_f32_slice(values, out),
            PartData::Byte(values) => out.extend_from_slice(values),
            PartData::Discrete(values) => write_u32_slice(values, out),
        }
    }
}

/// Encodes an `Open` request into `out`, clearing any previous contents.
/// Panics if `spec.count` does not fit in a `u32` or if an integer setting does not fit in a `u64`.
pub(super) fn encode_open(spec: &BatchSpec, out: &mut Vec<u8>) {
    let name = spec.env.name();
    begin_message(out, OPEN_LEN_HINT);

    out.extend_from_slice(MARKER);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&usize_to_u32(name.len(), "environment name length").to_le_bytes());
    out.extend_from_slice(name.as_bytes());

    match spec.env {
        EnvSpec::GridWorld(GridWorldConfig {
            grid_size,
            start_pos,
            goal_pos,
            max_steps,
            goal_reward,
            timeout_reward,
            step_reward,
        }) => {
            write_usize_setting(grid_size.0, out);
            write_usize_setting(grid_size.1, out);
            write_usize_setting(start_pos.0, out);
            write_usize_setting(start_pos.1, out);
            match goal_pos {
                None => out.push(0),
                Some((x, y)) => {
                    out.push(1);
                    write_usize_setting(x, out);
                    write_usize_setting(y, out);
                }
            }
            write_usize_setting(max_steps, out);
            write_f32_setting(goal_reward, out);
            write_f32_setting(timeout_reward, out);
            write_f32_setting(step_reward, out);
        }
        EnvSpec::CartPole(CartPoleConfig {
            max_steps,
            gravity,
            cart_mass,
            pole_mass,
            pole_half_length,
            force_magnitude,
            timestep,
            position_limit,
            angle_limit_degrees,
            start_range,
            step_reward,
            fall_reward,
        }) => {
            write_usize_setting(max_steps, out);
            for setting in [
                gravity,
                cart_mass,
                pole_mass,
                pole_half_length,
                force_magnitude,
                timestep,
                position_limit,
                angle_limit_degrees,
                start_range,
                step_reward,
                fall_reward,
            ] {
                write_f32_setting(setting, out);
            }
        }
        EnvSpec::Pong(PongConfig {
            max_steps,
            hit_reward,
            score_reward,
            concede_reward,
            ball_speed,
            max_vertical_ratio,
            serve_vertical_ratio,
            hit_angle_factor,
            ball_size,
            paddle_height,
            paddle_width,
            paddle_margin,
            agent_paddle_speed,
            opponent_paddle_speed,
            opponent_reaction,
            opponent_error,
        }) => {
            write_usize_setting(max_steps, out);
            for setting in [
                hit_reward,
                score_reward,
                concede_reward,
                ball_speed,
                max_vertical_ratio,
                serve_vertical_ratio,
                hit_angle_factor,
                ball_size,
                paddle_height,
                paddle_width,
                paddle_margin,
                agent_paddle_speed,
                opponent_paddle_speed,
                opponent_reaction,
                opponent_error,
            ] {
                write_f32_setting(setting, out);
            }
        }
    }

    out.extend_from_slice(&usize_to_u32(spec.count, "batch count").to_le_bytes());
    out.push(match spec.autoreset {
        Autoreset::SameStep => 0,
        Autoreset::NextStep => 1,
    });
    finish_message(MessageKind::Open, out);
}

/// Encodes a `Reset` request into `out`, clearing any previous contents.
pub(super) fn encode_reset(seed: Option<u64>, out: &mut Vec<u8>) {
    match seed {
        None => {
            begin_message(out, 1);
            out.push(0);
        }
        Some(seed) => {
            begin_message(out, 9);
            out.push(1);
            out.extend_from_slice(&seed.to_le_bytes());
        }
    }
    finish_message(MessageKind::Reset, out);
}

/// Encodes a `Step` request into `out`, clearing any previous contents.
/// Panics if the resulting body length does not fit in a `u32`.
pub(super) fn encode_step(actions: Actions<'_>, out: &mut Vec<u8>) {
    match actions {
        Actions::Discrete(values) => {
            begin_message(out, values.len() * 4);
            write_u32_slice(values, out);
        }
        Actions::Continuous(values) => {
            begin_message(out, values.len() * 4);
            write_f32_slice(values, out);
        }
    }
    finish_message(MessageKind::Step, out);
}

/// Encodes an `Opened` reply into `out`, clearing any previous contents.
pub(super) fn encode_opened(shape: &BatchShape, out: &mut Vec<u8>) {
    begin_message(out, 8);
    out.extend_from_slice(
        &usize_to_u32(shape.total_obs_values, "observation length").to_le_bytes(),
    );
    out.extend_from_slice(&usize_to_u32(shape.opened_action_size(), "action size").to_le_bytes());
    finish_message(MessageKind::Opened, out);
}

/// Encodes an `Observations` reply into `out`, clearing any previous contents.
/// Panics if the resulting body length does not fit in a `u32`.
pub(super) fn encode_observations(observations: Observations<'_>, out: &mut Vec<u8>) {
    begin_message(out, parts_byte_len(observations));
    write_parts(observations, out);
    finish_message(MessageKind::Observations, out);
}

/// Encodes a `Stepped` reply into `out`, clearing any previous contents.
/// Panics if `final_indices.len()`, any final index, or the resulting body length does not fit
/// in a `u32`.
pub(super) fn encode_stepped(step: &BatchStep<'_>, out: &mut Vec<u8>) {
    let body_len = parts_byte_len(step.observations)
        + step.rewards.len() * 4
        + step.terminated.len()
        + step.truncated.len()
        + 4
        + step.final_indices.len() * 4
        + parts_byte_len(step.final_observations)
        + step.final_returns.len() * 4
        + step.final_lengths.len() * 4;
    begin_message(out, body_len);

    write_parts(step.observations, out);
    write_f32_slice(step.rewards, out);
    out.extend(step.terminated.iter().map(|&flag| u8::from(flag)));
    out.extend(step.truncated.iter().map(|&flag| u8::from(flag)));
    out.extend_from_slice(&usize_to_u32(step.final_indices.len(), "finished count").to_le_bytes());
    for &index in step.final_indices {
        out.extend_from_slice(&usize_to_u32(index, "final index").to_le_bytes());
    }
    write_parts(step.final_observations, out);
    write_f32_slice(step.final_returns, out);
    write_u32_slice(step.final_lengths, out);

    finish_message(MessageKind::Stepped, out);
}

/// Encodes a `Failed` reply into `out`, clearing any previous contents.
/// Shortens messages that would exceed [`MAX_TEXT_MESSAGE`] without splitting a UTF-8 character.
pub(super) fn encode_failed(refusal: &Refusal, out: &mut Vec<u8>) {
    let message = truncate_utf8(&refusal.message, MAX_TEXT_MESSAGE - 4);
    begin_message(out, 4 + message.len());
    out.extend_from_slice(&refusal_code_to_u32(refusal.code).to_le_bytes());
    out.extend_from_slice(message.as_bytes());
    finish_message(MessageKind::Failed, out);
}

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Reader { bytes }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], MessageError> {
        let (head, rest) = self
            .bytes
            .split_at_checked(len)
            .ok_or(MessageError::Malformed(
                "message ended before all fields were read; send a complete message",
            ))?;
        self.bytes = rest;
        Ok(head)
    }

    fn read_u8(&mut self) -> Result<u8, MessageError> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, MessageError> {
        let bytes: [u8; 4] = self.take(4)?.try_into().unwrap();
        Ok(u32::from_le_bytes(bytes))
    }

    fn read_u64(&mut self) -> Result<u64, MessageError> {
        let bytes: [u8; 8] = self.take(8)?.try_into().unwrap();
        Ok(u64::from_le_bytes(bytes))
    }

    fn read_f32(&mut self) -> Result<f32, MessageError> {
        let bytes: [u8; 4] = self.take(4)?.try_into().unwrap();
        Ok(f32::from_le_bytes(bytes))
    }

    fn read_usize_setting(&mut self) -> Result<usize, MessageError> {
        let raw = self.read_u64()?;
        usize::try_from(raw).map_err(|_| {
            MessageError::InvalidSettings(
                "environment setting does not fit in usize; use a smaller value",
            )
        })
    }

    fn finish(self) -> Result<(), MessageError> {
        if self.bytes.is_empty() {
            Ok(())
        } else {
            Err(MessageError::Malformed(
                "message has trailing bytes; send only the fields for this kind",
            ))
        }
    }
}

// The slice helpers below handle every value of every step. They size the output first and then
// copy, because pushing one value at a time stops the compiler from copying in bulk.

fn write_f32_slice(values: &[f32], out: &mut Vec<u8>) {
    let start = out.len();
    out.resize(start + values.len() * 4, 0);
    for (chunk, value) in out[start..].as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *chunk = value.to_le_bytes();
    }
}

fn read_f32_slice(bytes: &[u8], out: &mut Vec<f32>) {
    out.clear();
    out.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk)),
    );
}

fn write_u32_slice(values: &[u32], out: &mut Vec<u8>) {
    let start = out.len();
    out.resize(start + values.len() * 4, 0);
    for (chunk, value) in out[start..].as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *chunk = value.to_le_bytes();
    }
}

fn read_u32_slice(bytes: &[u8], out: &mut Vec<u32>) {
    out.clear();
    out.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| u32::from_le_bytes(chunk)),
    );
}

fn read_discrete_slice(bytes: &[u8], limit: u32, out: &mut Vec<u32>) -> Result<(), MessageError> {
    read_u32_slice(bytes, out);
    if out.iter().any(|&value| value >= limit) {
        return Err(MessageError::Malformed(
            "discrete observation value is outside its space; send values below the limit",
        ));
    }
    Ok(())
}

fn read_parts(
    bytes: &[u8],
    shape: &BatchShape,
    rows: usize,
    out: &mut PartBuffers,
) -> Result<(), MessageError> {
    debug_assert_eq!(shape.parts.len(), out.parts.len());
    let mut reader = Reader::new(bytes);
    for (&part_shape, buf) in shape.parts.iter().zip(&mut out.parts) {
        match (part_shape, buf) {
            (PartShape::Real { len }, PartBuffer::Real(values)) => {
                let slice = reader.take(rows * len * 4)?;
                read_f32_slice(slice, values);
            }
            (PartShape::Byte { len }, PartBuffer::Byte(values)) => {
                let slice = reader.take(rows * len)?;
                values.clear();
                values.extend_from_slice(slice);
            }
            (PartShape::Discrete { limit }, PartBuffer::Discrete(values)) => {
                let slice = reader.take(rows * 4)?;
                read_discrete_slice(slice, limit, values)?;
            }
            _ => unreachable!("PartBuffers must be created from the same BatchShape"),
        }
    }
    reader.finish()
}

fn read_flags(bytes: &[u8], out: &mut Vec<bool>) -> Result<(), MessageError> {
    if bytes.iter().fold(0, |all, &byte| all | byte) > 1 {
        return Err(MessageError::Malformed(
            "flag byte must be 0 or 1; send valid boolean flags",
        ));
    }
    out.clear();
    out.extend(bytes.iter().map(|&byte| byte == 1));
    Ok(())
}

/// Decodes an `Open` request body into a [`BatchSpec`].
/// Checks the marker and version before reading any other fields, and does not validate whether
/// the environment settings or count are sensible.
/// Fails with `WrongVersion`, `UnknownEnvironment`, `InvalidSettings` or `Malformed`.
pub(super) fn decode_open(body: &[u8]) -> Result<BatchSpec, MessageError> {
    if body.len() > MAX_TEXT_MESSAGE {
        return Err(MessageError::Malformed(
            "Open body exceeds maximum size; send a shorter request",
        ));
    }

    let mut reader = Reader::new(body);
    let marker = reader.take(MARKER.len())?;
    if marker != MARKER {
        return Err(MessageError::Malformed(
            "missing protocol marker; connect with a rusty-gym client",
        ));
    }

    let version = reader.read_u32()?;
    if version != VERSION {
        return Err(MessageError::WrongVersion { got: version });
    }

    let name_len = u32_to_usize(reader.read_u32()?)?;
    let name_bytes = reader.take(name_len)?;
    let name = std::str::from_utf8(name_bytes).map_err(|_| {
        MessageError::Malformed("environment name is not valid UTF-8; send a UTF-8 name")
    })?;

    let env = match name {
        "GridWorld" => {
            let width = reader.read_usize_setting()?;
            let height = reader.read_usize_setting()?;
            let start_x = reader.read_usize_setting()?;
            let start_y = reader.read_usize_setting()?;
            let goal_pos = match reader.read_u8()? {
                0 => None,
                1 => {
                    let goal_x = reader.read_usize_setting()?;
                    let goal_y = reader.read_usize_setting()?;
                    Some((goal_x, goal_y))
                }
                _ => {
                    return Err(MessageError::Malformed(
                        "goal_pos flag must be 0 or 1; send a valid flag",
                    ));
                }
            };
            let max_steps = reader.read_usize_setting()?;
            let goal_reward = reader.read_f32()?;
            let timeout_reward = reader.read_f32()?;
            let step_reward = reader.read_f32()?;
            EnvSpec::GridWorld(GridWorldConfig {
                grid_size: (width, height),
                start_pos: (start_x, start_y),
                goal_pos,
                max_steps,
                goal_reward,
                timeout_reward,
                step_reward,
            })
        }
        "CartPole" => {
            let max_steps = reader.read_usize_setting()?;
            let gravity = reader.read_f32()?;
            let cart_mass = reader.read_f32()?;
            let pole_mass = reader.read_f32()?;
            let pole_half_length = reader.read_f32()?;
            let force_magnitude = reader.read_f32()?;
            let timestep = reader.read_f32()?;
            let position_limit = reader.read_f32()?;
            let angle_limit_degrees = reader.read_f32()?;
            let start_range = reader.read_f32()?;
            let step_reward = reader.read_f32()?;
            let fall_reward = reader.read_f32()?;
            EnvSpec::CartPole(CartPoleConfig {
                max_steps,
                gravity,
                cart_mass,
                pole_mass,
                pole_half_length,
                force_magnitude,
                timestep,
                position_limit,
                angle_limit_degrees,
                start_range,
                step_reward,
                fall_reward,
            })
        }
        "Pong" => {
            let max_steps = reader.read_usize_setting()?;
            let hit_reward = reader.read_f32()?;
            let score_reward = reader.read_f32()?;
            let concede_reward = reader.read_f32()?;
            let ball_speed = reader.read_f32()?;
            let max_vertical_ratio = reader.read_f32()?;
            let serve_vertical_ratio = reader.read_f32()?;
            let hit_angle_factor = reader.read_f32()?;
            let ball_size = reader.read_f32()?;
            let paddle_height = reader.read_f32()?;
            let paddle_width = reader.read_f32()?;
            let paddle_margin = reader.read_f32()?;
            let agent_paddle_speed = reader.read_f32()?;
            let opponent_paddle_speed = reader.read_f32()?;
            let opponent_reaction = reader.read_f32()?;
            let opponent_error = reader.read_f32()?;
            EnvSpec::Pong(PongConfig {
                max_steps,
                hit_reward,
                score_reward,
                concede_reward,
                ball_speed,
                max_vertical_ratio,
                serve_vertical_ratio,
                hit_angle_factor,
                ball_size,
                paddle_height,
                paddle_width,
                paddle_margin,
                agent_paddle_speed,
                opponent_paddle_speed,
                opponent_reaction,
                opponent_error,
            })
        }
        _ => {
            return Err(MessageError::UnknownEnvironment {
                name: name.to_string(),
            });
        }
    };

    let count = u32_to_usize(reader.read_u32()?)?;
    let autoreset = match reader.read_u8()? {
        0 => Autoreset::SameStep,
        1 => Autoreset::NextStep,
        _ => {
            return Err(MessageError::Malformed(
                "restart mode must be 0 or 1; send a valid mode",
            ));
        }
    };
    reader.finish()?;

    Ok(BatchSpec {
        env,
        count,
        autoreset,
    })
}

/// Decodes a `Reset` request body into an optional seed.
/// Fails with `Malformed` if the flag is not 0 or 1 or the body length does not match.
pub(super) fn decode_reset(body: &[u8]) -> Result<Option<u64>, MessageError> {
    let mut reader = Reader::new(body);
    let seed = match reader.read_u8()? {
        0 => None,
        1 => Some(reader.read_u64()?),
        _ => {
            return Err(MessageError::Malformed(
                "reset seed flag must be 0 or 1; send a valid flag",
            ));
        }
    };
    reader.finish()?;
    Ok(seed)
}

/// Decodes a `Step` request body into `actions`, reusing its allocation.
/// Does not check whether actions are in range or finite. On error, the contents of `actions` are
/// unspecified.
/// Fails with `Malformed` if the body length does not match `shape`.
pub(super) fn decode_step(
    body: &[u8],
    shape: &BatchShape,
    actions: &mut ActionBuffer,
) -> Result<(), MessageError> {
    if body.len() != shape.step_body_len() {
        return Err(MessageError::Malformed(
            "Step body length does not match the batch; send one action per environment",
        ));
    }

    match (shape.action, actions) {
        (ActionShape::Discrete { .. }, ActionBuffer::Discrete(buf)) => {
            read_u32_slice(body, buf);
        }
        (ActionShape::Continuous { .. }, ActionBuffer::Continuous(buf)) => {
            read_f32_slice(body, buf);
        }
        (ActionShape::Discrete { .. }, buf) => {
            let mut vec = Vec::with_capacity(shape.env_count);
            read_u32_slice(body, &mut vec);
            *buf = ActionBuffer::Discrete(vec);
        }
        (ActionShape::Continuous { len }, buf) => {
            let mut vec = Vec::with_capacity(shape.env_count * len);
            read_f32_slice(body, &mut vec);
            *buf = ActionBuffer::Continuous(vec);
        }
    }
    Ok(())
}

/// Decodes an `Opened` reply body into `(total_obs_values, action_size)`.
/// Fails with `Malformed` if the body is not 8 bytes or either value is zero.
pub(super) fn decode_opened(body: &[u8]) -> Result<(usize, usize), MessageError> {
    let mut reader = Reader::new(body);
    let obs_values = u32_to_usize(reader.read_u32()?)?;
    let action_size = u32_to_usize(reader.read_u32()?)?;
    reader.finish()?;

    if obs_values == 0 || action_size == 0 {
        return Err(MessageError::Malformed(
            "opened batch shape is invalid; use non-zero dimensions",
        ));
    }
    Ok((obs_values, action_size))
}

/// Decodes an `Observations` reply body into `observations`, reusing its allocations.
/// On error, the contents of `observations` are unspecified.
/// Fails with `Malformed` if the body length does not match `shape` or a discrete value is not
/// below its limit.
pub(super) fn decode_observations(
    body: &[u8],
    shape: &BatchShape,
    observations: &mut PartBuffers,
) -> Result<(), MessageError> {
    if body.len() != shape.observations_body_len() {
        return Err(MessageError::Malformed(
            "Observations body length does not match the batch; send one observation per environment",
        ));
    }

    read_parts(body, shape, shape.env_count, observations)
}

/// Decodes a `Stepped` reply body into `buffers`, reusing their allocations.
/// Requires every flag to be 0 or 1, every discrete observation to be below its limit, and the
/// finished indices to match the finished flags in ascending order. On error, the contents of
/// `buffers` are unspecified.
/// Fails with `Malformed` if the body length, flags, discrete values or finished indices are
/// invalid.
pub(super) fn decode_stepped(
    body: &[u8],
    shape: &BatchShape,
    buffers: &mut StepBuffers,
) -> Result<(), MessageError> {
    if body.len() < shape.min_stepped_len() || body.len() > shape.largest_reply() {
        return Err(MessageError::Malformed(
            "Stepped body length is outside the valid range for this batch; send a valid step reply",
        ));
    }

    let env_count = shape.env_count;

    let mut reader = Reader::new(body);
    let obs_bytes = reader.take(shape.observations_body_len())?;
    let reward_bytes = reader.take(env_count * 4)?;
    let terminated_bytes = reader.take(env_count)?;
    let truncated_bytes = reader.take(env_count)?;

    let finished_count = u32_to_usize(reader.read_u32()?)?;
    if finished_count > env_count {
        return Err(MessageError::Malformed(
            "finished count exceeds batch size; send at most one entry per environment",
        ));
    }

    let indices_bytes = reader.take(finished_count * 4)?;
    let final_obs_bytes = reader.take(finished_count * shape.obs_row_bytes)?;
    let final_returns_bytes = reader.take(finished_count * 4)?;
    let final_lengths_bytes = reader.take(finished_count * 4)?;
    reader.finish()?;

    read_flags(terminated_bytes, &mut buffers.terminated)?;
    read_flags(truncated_bytes, &mut buffers.truncated)?;

    let mut expected_finished = buffers
        .terminated
        .iter()
        .zip(&buffers.truncated)
        .enumerate()
        .filter(|(_, (terminated, truncated))| **terminated || **truncated)
        .map(|(index, _)| index);
    buffers.final_indices.clear();
    buffers.final_indices.reserve(finished_count);
    for &chunk in indices_bytes.as_chunks::<4>().0 {
        let raw = u32::from_le_bytes(chunk);
        let idx = u32_to_usize(raw)?;
        if idx >= env_count {
            return Err(MessageError::Malformed(
                "finished index is outside the batch; send indices below env_count",
            ));
        }
        if expected_finished.next() != Some(idx) {
            return Err(MessageError::Malformed(
                "finished indices do not match the flags in ascending order; send each finished index once in order",
            ));
        }
        buffers.final_indices.push(idx);
    }
    if expected_finished.next().is_some() {
        return Err(MessageError::Malformed(
            "finished indices are missing a finished environment; send every finished index",
        ));
    }

    read_parts(obs_bytes, shape, env_count, &mut buffers.observations)?;
    read_f32_slice(reward_bytes, &mut buffers.rewards);
    read_parts(
        final_obs_bytes,
        shape,
        finished_count,
        &mut buffers.final_observations,
    )?;
    read_f32_slice(final_returns_bytes, &mut buffers.final_returns);
    read_u32_slice(final_lengths_bytes, &mut buffers.final_lengths);

    Ok(())
}

/// Decodes a `Failed` reply body into a [`Refusal`].
/// Fails with `Malformed` if the body is shorter than 4 bytes, exceeds [`MAX_TEXT_MESSAGE`],
/// carries an unknown refusal code or contains invalid UTF-8.
pub(super) fn decode_failed(body: &[u8]) -> Result<Refusal, MessageError> {
    if body.len() > MAX_TEXT_MESSAGE {
        return Err(MessageError::Malformed(
            "Failed body exceeds maximum size; send a shorter refusal",
        ));
    }

    let mut reader = Reader::new(body);
    let raw_code = reader.read_u32()?;
    let code = refusal_code_from_u32(raw_code).ok_or(MessageError::Malformed(
        "unknown refusal code; send a defined refusal code",
    ))?;
    let message = std::str::from_utf8(reader.bytes).map_err(|_| {
        MessageError::Malformed("refusal message is not valid UTF-8; send valid UTF-8")
    })?;

    Ok(Refusal {
        code,
        message: message.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus};

    use super::*;

    struct FixedExamples {
        obs_space: ObservationSpace,
        shape: BatchShape,
        open_spec: BatchSpec,
        open_bytes: Vec<u8>,
        open_grid_none_spec: BatchSpec,
        open_grid_none_bytes: Vec<u8>,
        open_cartpole_spec: BatchSpec,
        open_cartpole_bytes: Vec<u8>,
        open_pong_spec: BatchSpec,
        open_pong_bytes: Vec<u8>,
        reset_none_bytes: Vec<u8>,
        reset_some_seed: u64,
        reset_some_bytes: Vec<u8>,
        step_actions: Vec<u32>,
        step_bytes: Vec<u8>,
        opened_bytes: Vec<u8>,
        observations: Vec<f32>,
        observations_bytes: Vec<u8>,
        stepped_bytes: Vec<u8>,
        refusal: Refusal,
        failed_bytes: Vec<u8>,
    }

    // Any change to the wire bytes below breaks compatibility and needs a new `VERSION`.
    fn fixed_examples() -> FixedExamples {
        let obs_space = ObservationSpace::single(
            "state",
            Space::Real {
                shape: vec![2],
                low: vec![-10.0, -10.0],
                high: vec![10.0, 10.0],
                labels: vec!["a".to_string(), "b".to_string()],
            },
        );
        let shape = BatchShape::for_spaces(2, &obs_space, &ActionSpace::Discrete(3)).unwrap();

        let open_spec = BatchSpec {
            env: GridWorldConfig {
                grid_size: (5, 7),
                start_pos: (1, 2),
                goal_pos: Some((3, 4)),
                max_steps: 99,
                goal_reward: 1.5,
                timeout_reward: -0.5,
                step_reward: -0.25,
            }
            .into(),
            count: 6,
            autoreset: Autoreset::NextStep,
        };
        // Body: 4 (marker) + 4 (version) + 4 (name_len) + 9 ("GridWorld") + 69 (settings) + 4 (count) + 1 (restart mode) = 95
        let open_bytes = vec![
            95, 0, 0, 0, 1, // header: len=95, kind=Open(1)
            b'R', b'G', b'Y', b'M', // marker
            5, 0, 0, 0, // version=5
            9, 0, 0, 0, // name_len=9
            b'G', b'r', b'i', b'd', b'W', b'o', b'r', b'l', b'd', // name
            5, 0, 0, 0, 0, 0, 0, 0, // grid_size.0 = 5
            7, 0, 0, 0, 0, 0, 0, 0, // grid_size.1 = 7
            1, 0, 0, 0, 0, 0, 0, 0, // start_pos.0 = 1
            2, 0, 0, 0, 0, 0, 0, 0, // start_pos.1 = 2
            1, // goal_pos = Some
            3, 0, 0, 0, 0, 0, 0, 0, // goal_pos.0 = 3
            4, 0, 0, 0, 0, 0, 0, 0, // goal_pos.1 = 4
            99, 0, 0, 0, 0, 0, 0, 0, // max_steps = 99
            0x00, 0x00, 0xc0, 0x3f, // goal_reward = 1.5
            0x00, 0x00, 0x00, 0xbf, // timeout_reward = -0.5
            0x00, 0x00, 0x80, 0xbe, // step_reward = -0.25
            6, 0, 0, 0, // count = 6
            1, // restart mode = NextStep
        ];

        let open_grid_none_spec = BatchSpec::new(
            GridWorldConfig {
                grid_size: (6, 8),
                start_pos: (2, 3),
                goal_pos: None,
                max_steps: 42,
                goal_reward: 2.0,
                timeout_reward: -1.5,
                step_reward: -0.5,
            },
            4,
        );
        // Body: 4 + 4 + 4 + 9 + 53 + 4 + 1 = 79
        let open_grid_none_bytes = vec![
            79, 0, 0, 0, 1, // header: len=79, kind=Open(1)
            b'R', b'G', b'Y', b'M', // marker
            5, 0, 0, 0, // version=5
            9, 0, 0, 0, // name_len=9
            b'G', b'r', b'i', b'd', b'W', b'o', b'r', b'l', b'd', // name
            6, 0, 0, 0, 0, 0, 0, 0, // grid_size.0 = 6
            8, 0, 0, 0, 0, 0, 0, 0, // grid_size.1 = 8
            2, 0, 0, 0, 0, 0, 0, 0, // start_pos.0 = 2
            3, 0, 0, 0, 0, 0, 0, 0, // start_pos.1 = 3
            0, // goal_pos = None
            42, 0, 0, 0, 0, 0, 0, 0, // max_steps = 42
            0x00, 0x00, 0x00, 0x40, // goal_reward = 2.0
            0x00, 0x00, 0xc0, 0xbf, // timeout_reward = -1.5
            0x00, 0x00, 0x00, 0xbf, // step_reward = -0.5
            4, 0, 0, 0, // count = 4
            0, // restart mode = SameStep
        ];

        let open_cartpole_spec = BatchSpec::new(
            CartPoleConfig {
                max_steps: 250,
                gravity: 9.0,
                cart_mass: 1.5,
                pole_mass: 0.25,
                pole_half_length: 0.75,
                force_magnitude: 12.0,
                timestep: 0.0625,
                position_limit: 3.5,
                angle_limit_degrees: 15.0,
                start_range: 0.125,
                step_reward: 2.5,
                fall_reward: -1.0,
            },
            8,
        );
        // Body: 4 + 4 + 4 + 8 ("CartPole") + 52 + 4 + 1 = 77
        let open_cartpole_bytes = vec![
            77, 0, 0, 0, 1, // header: len=77, kind=Open(1)
            b'R', b'G', b'Y', b'M', // marker
            5, 0, 0, 0, // version=5
            8, 0, 0, 0, // name_len=8
            b'C', b'a', b'r', b't', b'P', b'o', b'l', b'e', // name
            250, 0, 0, 0, 0, 0, 0, 0, // max_steps = 250
            0x00, 0x00, 0x10, 0x41, // gravity = 9.0
            0x00, 0x00, 0xc0, 0x3f, // cart_mass = 1.5
            0x00, 0x00, 0x80, 0x3e, // pole_mass = 0.25
            0x00, 0x00, 0x40, 0x3f, // pole_half_length = 0.75
            0x00, 0x00, 0x40, 0x41, // force_magnitude = 12.0
            0x00, 0x00, 0x80, 0x3d, // timestep = 0.0625
            0x00, 0x00, 0x60, 0x40, // position_limit = 3.5
            0x00, 0x00, 0x70, 0x41, // angle_limit_degrees = 15.0
            0x00, 0x00, 0x00, 0x3e, // start_range = 0.125
            0x00, 0x00, 0x20, 0x40, // step_reward = 2.5
            0x00, 0x00, 0x80, 0xbf, // fall_reward = -1.0
            8, 0, 0, 0, // count = 8
            0, // restart mode = SameStep
        ];

        let open_pong_spec = BatchSpec {
            env: PongConfig {
                max_steps: 200,
                hit_reward: 0.25,
                score_reward: 2.0,
                concede_reward: -1.5,
                ball_speed: 0.125,
                max_vertical_ratio: 1.5,
                serve_vertical_ratio: 0.75,
                hit_angle_factor: 0.5,
                ball_size: 0.03125,
                paddle_height: 0.1875,
                paddle_width: 0.0625,
                paddle_margin: 0.09375,
                agent_paddle_speed: 0.3125,
                opponent_paddle_speed: 0.375,
                opponent_reaction: 0.625,
                opponent_error: 0.875,
            }
            .into(),
            count: 3,
            autoreset: Autoreset::NextStep,
        };
        // Body: 4 + 4 + 4 + 4 ("Pong") + 68 + 4 + 1 = 89
        let open_pong_bytes = vec![
            89, 0, 0, 0, 1, // header: len=89, kind=Open(1)
            b'R', b'G', b'Y', b'M', // marker
            5, 0, 0, 0, // version=5
            4, 0, 0, 0, // name_len=4
            b'P', b'o', b'n', b'g', // name
            200, 0, 0, 0, 0, 0, 0, 0, // max_steps = 200
            0x00, 0x00, 0x80, 0x3e, // hit_reward = 0.25
            0x00, 0x00, 0x00, 0x40, // score_reward = 2.0
            0x00, 0x00, 0xc0, 0xbf, // concede_reward = -1.5
            0x00, 0x00, 0x00, 0x3e, // ball_speed = 0.125
            0x00, 0x00, 0xc0, 0x3f, // max_vertical_ratio = 1.5
            0x00, 0x00, 0x40, 0x3f, // serve_vertical_ratio = 0.75
            0x00, 0x00, 0x00, 0x3f, // hit_angle_factor = 0.5
            0x00, 0x00, 0x00, 0x3d, // ball_size = 0.03125
            0x00, 0x00, 0x40, 0x3e, // paddle_height = 0.1875
            0x00, 0x00, 0x80, 0x3d, // paddle_width = 0.0625
            0x00, 0x00, 0xc0, 0x3d, // paddle_margin = 0.09375
            0x00, 0x00, 0xa0, 0x3e, // agent_paddle_speed = 0.3125
            0x00, 0x00, 0xc0, 0x3e, // opponent_paddle_speed = 0.375
            0x00, 0x00, 0x20, 0x3f, // opponent_reaction = 0.625
            0x00, 0x00, 0x60, 0x3f, // opponent_error = 0.875
            3, 0, 0, 0, // count = 3
            1, // restart mode = NextStep
        ];

        let reset_none_bytes = vec![
            1, 0, 0, 0, 2, // header: len=1, kind=Reset(2)
            0, // no seed
        ];

        let reset_some_seed = 0x0102_0304_0506_0708;
        let reset_some_bytes = vec![
            9, 0, 0, 0, 2, // header: len=9, kind=Reset(2)
            1, // has seed
            0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, // seed
        ];

        let step_actions = vec![2, 0];
        let step_bytes = vec![
            8, 0, 0, 0, 3, // header: len=8, kind=Step(3)
            2, 0, 0, 0, // action[0] = 2
            0, 0, 0, 0, // action[1] = 0
        ];

        let opened_bytes = vec![
            8, 0, 0, 0, 129, // header: len=8, kind=Opened(129)
            2, 0, 0, 0, // total_obs_values = 2
            3, 0, 0, 0, // action_size = 3
        ];

        // Exact IEEE 754 little-endian representations:
        // 0.5 = 0x3f000000, -1.0 = 0xbf800000, 2.0 = 0x40000000, 0.25 = 0x3e800000
        let observations = vec![0.5, -1.0, 2.0, 0.25];
        let observations_bytes = vec![
            16, 0, 0, 0, 130, // header: len=16, kind=Observations(130)
            0x00, 0x00, 0x00, 0x3f, // 0.5
            0x00, 0x00, 0x80, 0xbf, // -1.0
            0x00, 0x00, 0x00, 0x40, // 2.0
            0x00, 0x00, 0x80, 0x3e, // 0.25
        ];

        // Stepped for 2 envs, 1 Real part of len 2, with environment 1 terminated:
        // obs: [0.5, -1.0, 2.0, 0.25] (16 bytes)
        // rewards: [1.0 (0x3f800000), -0.5 (0xbf000000)] (8 bytes)
        // terminated: [false, true] (2 bytes)
        // truncated: [false, false] (2 bytes)
        // finished_count: 1 (4 bytes)
        // final_indices: [1] (4 bytes)
        // final_observations: [4.0 (0x40800000), 0.0 (0x00000000)] (8 bytes)
        // final_returns: [2.5 (0x40200000)] (4 bytes)
        // final_lengths: [7] (4 bytes)
        // total body = 52 bytes
        let stepped_bytes = vec![
            52, 0, 0, 0, 131, // header: len=52, kind=Stepped(131)
            0x00, 0x00, 0x00, 0x3f, // obs 0.5
            0x00, 0x00, 0x80, 0xbf, // obs -1.0
            0x00, 0x00, 0x00, 0x40, // obs 2.0
            0x00, 0x00, 0x80, 0x3e, // obs 0.25
            0x00, 0x00, 0x80, 0x3f, // reward 1.0
            0x00, 0x00, 0x00, 0xbf, // reward -0.5
            0, 1, // terminated: [false, true]
            0, 0, // truncated: [false, false]
            1, 0, 0, 0, // finished_count = 1
            1, 0, 0, 0, // final_indices = [1]
            0x00, 0x00, 0x80, 0x40, // final_obs 4.0
            0x00, 0x00, 0x00, 0x00, // final_obs 0.0
            0x00, 0x00, 0x20, 0x40, // final_return 2.5
            7, 0, 0, 0, // final_length 7
        ];

        let refusal = Refusal {
            code: RefusalCode::ServerFull,
            message: "full".to_string(),
        };
        let failed_bytes = vec![
            8, 0, 0, 0, 255, // header: len=8, kind=Failed(255)
            5, 0, 0, 0, // code = ServerFull(5)
            b'f', b'u', b'l', b'l', // message
        ];

        FixedExamples {
            obs_space,
            shape,
            open_spec,
            open_bytes,
            open_grid_none_spec,
            open_grid_none_bytes,
            open_cartpole_spec,
            open_cartpole_bytes,
            open_pong_spec,
            open_pong_bytes,
            reset_none_bytes,
            reset_some_seed,
            reset_some_bytes,
            step_actions,
            step_bytes,
            opened_bytes,
            observations,
            observations_bytes,
            stepped_bytes,
            refusal,
            failed_bytes,
        }
    }

    fn decode_header_and_body(msg: &[u8]) -> (Header, &[u8]) {
        let header_bytes: [u8; HEADER_LEN] = msg[..HEADER_LEN].try_into().unwrap();
        let header = Header::decode(&header_bytes).unwrap();
        let body = &msg[HEADER_LEN..];
        assert_eq!(header.len, body.len());
        (header, body)
    }

    #[test]
    fn test_message_bytes_are_fixed() {
        let ex = fixed_examples();
        let mut out = vec![0xaa; 32];

        // Open (GridWorld with Some goal, GridWorld with None goal, CartPole, Pong)
        for (spec, expected_bytes) in [
            (&ex.open_spec, &ex.open_bytes),
            (&ex.open_grid_none_spec, &ex.open_grid_none_bytes),
            (&ex.open_cartpole_spec, &ex.open_cartpole_bytes),
            (&ex.open_pong_spec, &ex.open_pong_bytes),
        ] {
            encode_open(spec, &mut out);
            assert_eq!(&out, expected_bytes);
            let (header, body) = decode_header_and_body(expected_bytes);
            assert_eq!(header.kind, MessageKind::Open);
            assert_eq!(decode_open(body).unwrap(), *spec);
        }

        // Reset (None)
        encode_reset(None, &mut out);
        assert_eq!(out, ex.reset_none_bytes);
        let (header, body) = decode_header_and_body(&ex.reset_none_bytes);
        assert_eq!(header.kind, MessageKind::Reset);
        assert_eq!(decode_reset(body).unwrap(), None);

        // Reset (Some)
        encode_reset(Some(ex.reset_some_seed), &mut out);
        assert_eq!(out, ex.reset_some_bytes);
        let (header, body) = decode_header_and_body(&ex.reset_some_bytes);
        assert_eq!(header.kind, MessageKind::Reset);
        assert_eq!(decode_reset(body).unwrap(), Some(ex.reset_some_seed));

        // Step
        encode_step(Actions::Discrete(&ex.step_actions), &mut out);
        assert_eq!(out, ex.step_bytes);
        let (header, body) = decode_header_and_body(&ex.step_bytes);
        assert_eq!(header.kind, MessageKind::Step);
        let mut actions = ActionBuffer::Discrete(vec![99]);
        decode_step(body, &ex.shape, &mut actions).unwrap();
        assert_eq!(actions.as_actions(), Actions::Discrete(&ex.step_actions));

        // Opened
        encode_opened(&ex.shape, &mut out);
        assert_eq!(out, ex.opened_bytes);
        let (header, body) = decode_header_and_body(&ex.opened_bytes);
        assert_eq!(header.kind, MessageKind::Opened);
        assert_eq!(
            decode_opened(body).unwrap(),
            (ex.shape.total_obs_values(), ex.shape.opened_action_size())
        );

        // Observations
        let expected_obs = Observations::new(&ex.obs_space, &ex.observations);
        encode_observations(expected_obs, &mut out);
        assert_eq!(out, ex.observations_bytes);
        let (header, body) = decode_header_and_body(&ex.observations_bytes);
        assert_eq!(header.kind, MessageKind::Observations);
        let mut obs = PartBuffers::new(&ex.shape);
        decode_observations(body, &ex.shape, &mut obs).unwrap();
        assert_eq!(Observations::new(&ex.obs_space, &obs), expected_obs);

        // Stepped
        let final_obs_store = vec![4.0f32, 0.0];
        let stepped = BatchStep {
            observations: expected_obs,
            rewards: &[1.0, -0.5],
            terminated: &[false, true],
            truncated: &[false, false],
            final_indices: &[1],
            final_observations: Observations::new(&ex.obs_space, &final_obs_store),
            final_returns: &[2.5],
            final_lengths: &[7],
        };
        encode_stepped(&stepped, &mut out);
        assert_eq!(out, ex.stepped_bytes);
        let (header, body) = decode_header_and_body(&ex.stepped_bytes);
        assert_eq!(header.kind, MessageKind::Stepped);
        let mut buffers = StepBuffers::new(&ex.shape);
        decode_stepped(body, &ex.shape, &mut buffers).unwrap();
        assert_eq!(buffers.as_step(&ex.obs_space), stepped);

        // Failed
        encode_failed(&ex.refusal, &mut out);
        assert_eq!(out, ex.failed_bytes);
        let (header, body) = decode_header_and_body(&ex.failed_bytes);
        assert_eq!(header.kind, MessageKind::Failed);
        assert_eq!(decode_failed(body).unwrap(), ex.refusal);
    }

    #[test]
    fn test_mixed_parts_and_continuous_actions_round_trip() {
        let obs_space = ObservationSpace::new([
            (
                "image",
                Space::Byte {
                    shape: vec![1, 3],
                    low: vec![0],
                    high: vec![255],
                },
            ),
            ("dir", Space::Discrete(4)),
            (
                "state",
                Space::Real {
                    shape: vec![2],
                    low: vec![-10.0, -10.0],
                    high: vec![10.0, 10.0],
                    labels: vec![],
                },
            ),
        ]);
        let action_space = ActionSpace::Continuous {
            low: vec![-1.0, -2.0],
            high: vec![1.0, 2.0],
            labels: vec![],
        };
        let shape = BatchShape::for_spaces(2, &obs_space, &action_space).unwrap();

        let mut wire = Vec::new();

        // Continuous Step with 2 values per env (4 floats total).
        let raw_actions = [-0.5f32, 1.25, 0.75, -1.5];
        encode_step(Actions::Continuous(&raw_actions), &mut wire);
        let (header, body) = decode_header_and_body(&wire);
        assert_eq!(header.kind, MessageKind::Step);
        header.check_length(Some(&shape)).unwrap();
        let mut action_buf = ActionBuffer::new(&shape);
        decode_step(body, &shape, &mut action_buf).unwrap();
        assert_eq!(action_buf.as_actions(), Actions::Continuous(&raw_actions));

        // Mixed-part Observations.
        let store = (
            vec![1u8, 2, 3, 4, 5, 6],
            vec![0u32, 3],
            vec![0.5f32, -0.5, 1.5, -1.5],
        );
        let expected_obs = Observations::new(&obs_space, &store);
        encode_observations(expected_obs, &mut wire);
        let (header, body) = decode_header_and_body(&wire);
        assert_eq!(header.kind, MessageKind::Observations);
        header.check_length(Some(&shape)).unwrap();
        let mut obs_buf = PartBuffers::new(&shape);
        decode_observations(body, &shape, &mut obs_buf).unwrap();
        assert_eq!(Observations::new(&obs_space, &obs_buf), expected_obs);

        // Discrete observation value >= limit in Observations is rejected.
        let mut bad_obs_body = body.to_vec();
        // image: 6 bytes, then dir[0] at bytes 6..10.
        bad_obs_body[6..10].copy_from_slice(&4u32.to_le_bytes());
        assert!(matches!(
            decode_observations(&bad_obs_body, &shape, &mut obs_buf),
            Err(MessageError::Malformed(_))
        ));

        // Mixed-part Stepped.
        let final_store = (vec![9u8, 8, 7], vec![2u32], vec![3.0f32, -3.0]);
        let expected_step = BatchStep {
            observations: expected_obs,
            rewards: &[1.0, 2.0],
            terminated: &[true, false],
            truncated: &[false, false],
            final_indices: &[0],
            final_observations: Observations::new(&obs_space, &final_store),
            final_returns: &[12.5],
            final_lengths: &[5],
        };
        encode_stepped(&expected_step, &mut wire);
        let (header, body) = decode_header_and_body(&wire);
        assert_eq!(header.kind, MessageKind::Stepped);
        header.check_length(Some(&shape)).unwrap();
        let mut step_buf = StepBuffers::new(&shape);
        decode_stepped(body, &shape, &mut step_buf).unwrap();
        assert_eq!(step_buf.as_step(&obs_space), expected_step);

        // Discrete observation value >= limit in Stepped.observations is rejected.
        let mut bad_step_obs = body.to_vec();
        bad_step_obs[6..10].copy_from_slice(&4u32.to_le_bytes());
        assert!(matches!(
            decode_stepped(&bad_step_obs, &shape, &mut step_buf),
            Err(MessageError::Malformed(_))
        ));

        // Discrete observation value >= limit in Stepped.final_observations is rejected.
        // Offset of final_observations: obs(6+8+16=30) + rewards(8) + flags(4) + count(4) + indices(4) = 50.
        // Inside final_observations: image(3 bytes), then dir[0] at offset 53..57.
        let mut bad_final_obs = body.to_vec();
        bad_final_obs[53..57].copy_from_slice(&4u32.to_le_bytes());
        assert!(matches!(
            decode_stepped(&bad_final_obs, &shape, &mut step_buf),
            Err(MessageError::Malformed(_))
        ));
    }

    #[test]
    fn test_specs_survive_a_round_trip() {
        let specs = [
            BatchSpec {
                env: GridWorldConfig {
                    grid_size: (8, 9),
                    start_pos: (1, 2),
                    goal_pos: Some((3, 4)),
                    max_steps: 55,
                    goal_reward: 2.25,
                    timeout_reward: -3.5,
                    step_reward: -0.125,
                }
                .into(),
                count: u32::MAX as usize,
                autoreset: Autoreset::SameStep,
            },
            BatchSpec {
                env: GridWorldConfig {
                    grid_size: (10, 11),
                    start_pos: (2, 3),
                    goal_pos: None,
                    max_steps: 77,
                    goal_reward: 4.5,
                    timeout_reward: -2.5,
                    step_reward: -0.5,
                }
                .into(),
                count: 17,
                autoreset: Autoreset::NextStep,
            },
            BatchSpec {
                env: CartPoleConfig {
                    max_steps: 321,
                    gravity: 11.25,
                    cart_mass: 1.75,
                    pole_mass: 0.375,
                    pole_half_length: 0.625,
                    force_magnitude: 14.5,
                    timestep: 0.03125,
                    position_limit: 4.25,
                    angle_limit_degrees: 18.5,
                    start_range: 0.09375,
                    step_reward: 3.25,
                    fall_reward: -2.75,
                }
                .into(),
                count: u32::MAX as usize,
                autoreset: Autoreset::SameStep,
            },
            BatchSpec {
                env: PongConfig {
                    max_steps: 654,
                    hit_reward: 0.375,
                    score_reward: 3.5,
                    concede_reward: -2.25,
                    ball_speed: 0.0625,
                    max_vertical_ratio: 1.75,
                    serve_vertical_ratio: 0.875,
                    hit_angle_factor: 0.4375,
                    ball_size: 0.015625,
                    paddle_height: 0.25,
                    paddle_width: 0.03125,
                    paddle_margin: 0.09375,
                    agent_paddle_speed: 0.125,
                    opponent_paddle_speed: 0.1875,
                    opponent_reaction: 0.5625,
                    opponent_error: 0.6875,
                }
                .into(),
                count: u32::MAX as usize,
                autoreset: Autoreset::NextStep,
            },
        ];

        let mut buf = Vec::new();
        for spec in specs {
            encode_open(&spec, &mut buf);
            let (header, body) = decode_header_and_body(&buf);
            assert_eq!(header.kind, MessageKind::Open);
            header.check_length(None).unwrap();
            assert_eq!(decode_open(body).unwrap(), spec);
        }
    }

    #[test]
    fn test_real_steps_survive_a_round_trip() {
        const COUNT: usize = 7;
        const STEPS: usize = 1500;
        const SEED: u64 = 12345;

        let specs = [
            EnvSpec::from(GridWorldConfig {
                grid_size: (4, 4),
                start_pos: (0, 0),
                goal_pos: Some((3, 3)),
                max_steps: 20,
                ..Default::default()
            }),
            EnvSpec::from(CartPoleConfig::default()),
            EnvSpec::from(PongConfig::default()),
        ];

        let cases = specs.into_iter().flat_map(|env_spec| {
            [Autoreset::SameStep, Autoreset::NextStep].map(|autoreset| (env_spec, autoreset))
        });
        for (env_spec, autoreset) in cases {
            let mut batch = BatchSpec {
                env: env_spec,
                count: COUNT,
                autoreset,
            }
            .build()
            .unwrap();
            let obs_space = batch.observation_space().clone();
            let &ActionSpace::Discrete(num_actions) = batch.action_space() else {
                panic!("expected discrete action space");
            };
            let shape = BatchShape::for_spaces(COUNT, &obs_space, batch.action_space()).unwrap();

            let mut wire = Vec::new();
            let mut obs_buf = PartBuffers::new(&shape);
            let mut step_buf = StepBuffers::new(&shape);

            let initial = batch.reset(Some(SEED)).unwrap();
            encode_observations(initial, &mut wire);
            let (header, body) = decode_header_and_body(&wire);
            assert_eq!(header.kind, MessageKind::Observations);
            header.check_length(Some(&shape)).unwrap();
            decode_observations(body, &shape, &mut obs_buf).unwrap();
            assert_eq!(Observations::new(&obs_space, &obs_buf), initial);

            let mut saw_finish = false;
            let mut saw_no_finish_after_finish = false;

            for step_idx in 0..STEPS {
                let actions: Vec<u32> = (0..COUNT)
                    .map(|env_idx| (((step_idx % 3) * 2 + env_idx + step_idx) as u32) % num_actions)
                    .collect();
                let step = batch.step(Actions::Discrete(&actions)).unwrap();

                encode_stepped(&step, &mut wire);
                let (header, body) = decode_header_and_body(&wire);
                assert_eq!(header.kind, MessageKind::Stepped);
                header.check_length(Some(&shape)).unwrap();
                decode_stepped(body, &shape, &mut step_buf).unwrap();
                assert_eq!(step_buf.as_step(&obs_space), step);

                if !step.final_indices.is_empty() {
                    saw_finish = true;
                } else if saw_finish {
                    saw_no_finish_after_finish = true;
                }
            }

            assert!(
                saw_finish,
                "expected at least one step to finish an environment for {}",
                env_spec.name()
            );
            assert!(
                saw_no_finish_after_finish,
                "expected a step with no finished environments after a finish for {}",
                env_spec.name()
            );
        }
    }

    #[test]
    fn test_every_cut_or_extended_message_is_rejected() {
        let ex = fixed_examples();
        let mut actions = ActionBuffer::new(&ex.shape);
        let mut obs = PartBuffers::new(&ex.shape);
        let mut step_buf = StepBuffers::new(&ex.shape);

        let check_cut_and_extended = |body: &[u8], decode: &mut dyn FnMut(&[u8]) -> bool| {
            for cut in 0..body.len() {
                assert!(
                    decode(&body[..cut]),
                    "expected error for body cut to {cut} of {}",
                    body.len()
                );
            }
            let mut extended = body.to_vec();
            extended.push(0);
            assert!(
                decode(&extended),
                "expected error for body extended by 1 byte"
            );
        };

        for open_msg in [
            &ex.open_bytes,
            &ex.open_grid_none_bytes,
            &ex.open_cartpole_bytes,
            &ex.open_pong_bytes,
        ] {
            check_cut_and_extended(&open_msg[HEADER_LEN..], &mut |b| decode_open(b).is_err());
        }
        check_cut_and_extended(&ex.reset_none_bytes[HEADER_LEN..], &mut |b| {
            decode_reset(b).is_err()
        });
        check_cut_and_extended(&ex.reset_some_bytes[HEADER_LEN..], &mut |b| {
            decode_reset(b).is_err()
        });
        check_cut_and_extended(&ex.step_bytes[HEADER_LEN..], &mut |b| {
            decode_step(b, &ex.shape, &mut actions).is_err()
        });
        check_cut_and_extended(&ex.opened_bytes[HEADER_LEN..], &mut |b| {
            decode_opened(b).is_err()
        });
        check_cut_and_extended(&ex.observations_bytes[HEADER_LEN..], &mut |b| {
            decode_observations(b, &ex.shape, &mut obs).is_err()
        });
        check_cut_and_extended(&ex.stepped_bytes[HEADER_LEN..], &mut |b| {
            decode_stepped(b, &ex.shape, &mut step_buf).is_err()
        });

        let failed_body = &ex.failed_bytes[HEADER_LEN..];
        for cut in 0..4 {
            assert!(decode_failed(&failed_body[..cut]).is_err());
        }
    }

    #[test]
    fn test_invalid_values_are_rejected() {
        let ex = fixed_examples();
        let mut step_buf = StepBuffers::new(&ex.shape);

        // Wrong marker
        let mut bad_marker = ex.open_bytes[HEADER_LEN..].to_vec();
        bad_marker[0] = b'X';
        assert!(matches!(
            decode_open(&bad_marker),
            Err(MessageError::Malformed(_))
        ));

        // Wrong version with nonsense trailing bytes
        let mut bad_version = Vec::new();
        bad_version.extend_from_slice(MARKER);
        bad_version.extend_from_slice(&99u32.to_le_bytes());
        bad_version.extend_from_slice(&[0xff, 0xfe, 0x01]);
        assert_eq!(
            decode_open(&bad_version),
            Err(MessageError::WrongVersion { got: 99 })
        );

        // Unknown environment name
        let mut unknown_env = Vec::new();
        unknown_env.extend_from_slice(MARKER);
        unknown_env.extend_from_slice(&VERSION.to_le_bytes());
        unknown_env.extend_from_slice(&7u32.to_le_bytes());
        unknown_env.extend_from_slice(b"Mystery");
        unknown_env.extend_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            decode_open(&unknown_env),
            Err(MessageError::UnknownEnvironment {
                name: "Mystery".to_string()
            })
        );

        // Non-UTF-8 environment name
        let mut bad_utf8 = Vec::new();
        bad_utf8.extend_from_slice(MARKER);
        bad_utf8.extend_from_slice(&VERSION.to_le_bytes());
        bad_utf8.extend_from_slice(&2u32.to_le_bytes());
        bad_utf8.extend_from_slice(&[0xff, 0xfe]);
        bad_utf8.extend_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            decode_open(&bad_utf8),
            Err(MessageError::Malformed(_))
        ));

        // Name length far beyond body
        let mut huge_name_len = Vec::new();
        huge_name_len.extend_from_slice(MARKER);
        huge_name_len.extend_from_slice(&VERSION.to_le_bytes());
        huge_name_len.extend_from_slice(&u32::MAX.to_le_bytes());
        huge_name_len.extend_from_slice(b"ab");
        assert!(matches!(
            decode_open(&huge_name_len),
            Err(MessageError::Malformed(_))
        ));

        // goal_pos flag of 2 (at offset 4 + 4 + 4 + 9 + 32 = 53 inside open_bytes body)
        let mut bad_goal_flag = ex.open_bytes[HEADER_LEN..].to_vec();
        bad_goal_flag[53] = 2;
        assert!(matches!(
            decode_open(&bad_goal_flag),
            Err(MessageError::Malformed(_))
        ));

        // Restart mode of 2
        let mut bad_autoreset = ex.open_bytes[HEADER_LEN..].to_vec();
        *bad_autoreset.last_mut().unwrap() = 2;
        assert!(matches!(
            decode_open(&bad_autoreset),
            Err(MessageError::Malformed(_))
        ));

        // Seed flag of 2
        assert!(matches!(
            decode_reset(&[2]),
            Err(MessageError::Malformed(_))
        ));

        // Step flag of 2 (terminated and truncated)
        let mut bad_terminated = ex.stepped_bytes[HEADER_LEN..].to_vec();
        bad_terminated[24] = 2;
        assert!(matches!(
            decode_stepped(&bad_terminated, &ex.shape, &mut step_buf),
            Err(MessageError::Malformed(_))
        ));
        let mut bad_truncated = ex.stepped_bytes[HEADER_LEN..].to_vec();
        bad_truncated[26] = 2;
        assert!(matches!(
            decode_stepped(&bad_truncated, &ex.shape, &mut step_buf),
            Err(MessageError::Malformed(_))
        ));

        // Index beyond the batch
        let mut oob_index = ex.stepped_bytes[HEADER_LEN..].to_vec();
        oob_index[32..36].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            decode_stepped(&oob_index, &ex.shape, &mut step_buf),
            Err(MessageError::Malformed(_))
        ));

        // Build a valid two-finished stepped body to test repeated and out-of-order indices
        let obs_store = vec![0.5f32, -1.0, 2.0, 0.25];
        let final_store = vec![1.0f32, 2.0, 3.0, 4.0];
        let both_finished = BatchStep {
            observations: Observations::new(&ex.obs_space, &obs_store),
            rewards: &[1.0, -0.5],
            terminated: &[true, true],
            truncated: &[false, false],
            final_indices: &[0, 1],
            final_observations: Observations::new(&ex.obs_space, &final_store),
            final_returns: &[1.0, -0.5],
            final_lengths: &[1, 2],
        };
        let mut both_wire = Vec::new();
        encode_stepped(&both_finished, &mut both_wire);
        let both_body = &both_wire[HEADER_LEN..];

        // Repeated index: [0, 0]
        let mut repeated = both_body.to_vec();
        repeated[36..40].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            decode_stepped(&repeated, &ex.shape, &mut step_buf),
            Err(MessageError::Malformed(_))
        ));

        // Out-of-order indices: [1, 0]
        let mut out_of_order = both_body.to_vec();
        out_of_order[32..36].copy_from_slice(&1u32.to_le_bytes());
        out_of_order[36..40].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            decode_stepped(&out_of_order, &ex.shape, &mut step_buf),
            Err(MessageError::Malformed(_))
        ));

        // Index does not match flags (env 0 finished, but index says 1)
        let mut wrong_index = ex.stepped_bytes[HEADER_LEN..].to_vec();
        wrong_index[24] = 1;
        wrong_index[25] = 0;
        assert!(matches!(
            decode_stepped(&wrong_index, &ex.shape, &mut step_buf),
            Err(MessageError::Malformed(_))
        ));

        // Flag set with no finished indices
        let empty_finals: Vec<f32> = vec![];
        let none_finished = BatchStep {
            observations: Observations::new(&ex.obs_space, &obs_store),
            rewards: &[1.0, -0.5],
            terminated: &[false, false],
            truncated: &[false, false],
            final_indices: &[],
            final_observations: Observations::new(&ex.obs_space, &empty_finals),
            final_returns: &[],
            final_lengths: &[],
        };
        let mut none_wire = Vec::new();
        encode_stepped(&none_finished, &mut none_wire);
        let mut missing_index = none_wire[HEADER_LEN..].to_vec();
        missing_index[24] = 1;
        assert!(matches!(
            decode_stepped(&missing_index, &ex.shape, &mut step_buf),
            Err(MessageError::Malformed(_))
        ));

        // Unknown refusal code
        for raw_code in [0u32, 7u32] {
            let mut bad_code = raw_code.to_le_bytes().to_vec();
            bad_code.extend_from_slice(b"oops");
            assert!(matches!(
                decode_failed(&bad_code),
                Err(MessageError::Malformed(_))
            ));
        }

        // Unknown message kind
        for bad_kind in [0u8, 4u8, 128u8, 254u8] {
            let header = [0, 0, 0, 0, bad_kind];
            assert!(matches!(
                Header::decode(&header),
                Err(MessageError::Malformed(_))
            ));
        }
    }

    #[test]
    fn test_impossible_lengths_are_rejected() {
        let shape = BatchShape::from_parts(
            3,
            vec![PartShape::Real { len: 4 }],
            ActionShape::Discrete { limit: 2 },
        )
        .unwrap();

        let check = |kind: MessageKind, len: usize, s: Option<&BatchShape>| {
            Header { kind, len }.check_length(s)
        };

        // Open and Failed: up to MAX_TEXT_MESSAGE, with or without a shape
        for kind in [MessageKind::Open, MessageKind::Failed] {
            for s in [None, Some(&shape)] {
                assert!(check(kind, 0, s).is_ok());
                assert!(check(kind, MAX_TEXT_MESSAGE, s).is_ok());
                assert!(matches!(
                    check(kind, MAX_TEXT_MESSAGE + 1, s),
                    Err(MessageError::Malformed(_))
                ));
            }
        }

        // Opened: exactly 8, with or without a shape
        for s in [None, Some(&shape)] {
            assert!(check(MessageKind::Opened, 8, s).is_ok());
            assert!(matches!(
                check(MessageKind::Opened, 7, s),
                Err(MessageError::Malformed(_))
            ));
            assert!(matches!(
                check(MessageKind::Opened, 9, s),
                Err(MessageError::Malformed(_))
            ));
        }

        // Reset: 1 or 9 with a shape, rejected without a shape
        assert!(matches!(
            check(MessageKind::Reset, 1, None),
            Err(MessageError::Malformed(_))
        ));
        assert!(matches!(
            check(MessageKind::Reset, 9, None),
            Err(MessageError::Malformed(_))
        ));
        assert!(check(MessageKind::Reset, 1, Some(&shape)).is_ok());
        assert!(check(MessageKind::Reset, 9, Some(&shape)).is_ok());
        for bad in [0, 2, 8, 10] {
            assert!(matches!(
                check(MessageKind::Reset, bad, Some(&shape)),
                Err(MessageError::Malformed(_))
            ));
        }

        // Step: exact size with a shape, rejected without a shape
        let step_len = shape.step_body_len();
        assert!(matches!(
            check(MessageKind::Step, step_len, None),
            Err(MessageError::Malformed(_))
        ));
        assert!(check(MessageKind::Step, step_len, Some(&shape)).is_ok());
        assert!(matches!(
            check(MessageKind::Step, step_len - 1, Some(&shape)),
            Err(MessageError::Malformed(_))
        ));
        assert!(matches!(
            check(MessageKind::Step, step_len + 1, Some(&shape)),
            Err(MessageError::Malformed(_))
        ));

        // Observations: exact size with a shape, rejected without a shape
        let obs_len = shape.observations_body_len();
        assert!(matches!(
            check(MessageKind::Observations, obs_len, None),
            Err(MessageError::Malformed(_))
        ));
        assert!(check(MessageKind::Observations, obs_len, Some(&shape)).is_ok());
        assert!(matches!(
            check(MessageKind::Observations, obs_len - 1, Some(&shape)),
            Err(MessageError::Malformed(_))
        ));
        assert!(matches!(
            check(MessageKind::Observations, obs_len + 1, Some(&shape)),
            Err(MessageError::Malformed(_))
        ));

        // Stepped: between min_stepped_len and largest_reply with a shape, rejected without a shape
        let min_stepped = shape.min_stepped_len();
        let max_stepped = shape.largest_reply();
        assert!(matches!(
            check(MessageKind::Stepped, min_stepped, None),
            Err(MessageError::Malformed(_))
        ));
        assert!(check(MessageKind::Stepped, min_stepped, Some(&shape)).is_ok());
        assert!(check(MessageKind::Stepped, max_stepped, Some(&shape)).is_ok());
        assert!(matches!(
            check(MessageKind::Stepped, min_stepped - 1, Some(&shape)),
            Err(MessageError::Malformed(_))
        ));
        assert!(matches!(
            check(MessageKind::Stepped, max_stepped + 1, Some(&shape)),
            Err(MessageError::Malformed(_))
        ));
    }

    #[test]
    fn test_shapes_that_do_not_fit_are_rejected() {
        let one_real = vec![PartShape::Real { len: 1 }];
        let one_discrete = ActionShape::Discrete { limit: 1 };

        assert_eq!(
            BatchShape::from_parts(0, one_real.clone(), one_discrete),
            None
        );
        assert_eq!(BatchShape::from_parts(1, vec![], one_discrete), None);
        assert_eq!(
            BatchShape::from_parts(1, vec![PartShape::Real { len: 0 }], one_discrete),
            None
        );
        assert_eq!(
            BatchShape::from_parts(1, vec![PartShape::Byte { len: 0 }], one_discrete),
            None
        );
        assert_eq!(
            BatchShape::from_parts(1, vec![PartShape::Discrete { limit: 0 }], one_discrete),
            None
        );
        assert_eq!(
            BatchShape::from_parts(1, one_real.clone(), ActionShape::Discrete { limit: 0 }),
            None
        );
        assert_eq!(
            BatchShape::from_parts(1, one_real.clone(), ActionShape::Continuous { len: 0 }),
            None
        );

        #[cfg(target_pointer_width = "64")]
        {
            let above_u32 = u32::MAX as usize + 1;
            assert_eq!(
                BatchShape::from_parts(above_u32, one_real.clone(), one_discrete),
                None
            );
            assert_eq!(
                BatchShape::from_parts(1, vec![PartShape::Real { len: above_u32 }], one_discrete),
                None
            );
            assert_eq!(
                BatchShape::from_parts(
                    1,
                    one_real.clone(),
                    ActionShape::Continuous { len: above_u32 }
                ),
                None
            );
        }

        // For 1 Real value (4 bytes), largest_reply = 26 * env_count + 4.
        let max_count = (u32::MAX as usize - 4) / 26;
        let largest = BatchShape::from_parts(max_count, one_real.clone(), one_discrete).unwrap();
        assert_eq!(largest.env_count(), max_count);
        assert_eq!(largest.total_obs_values(), 1);
        assert_eq!(largest.opened_action_size(), 1);
        assert_eq!(largest.largest_reply(), max_count * 26 + 4);
        assert!(largest.largest_reply() <= u32::MAX as usize);
        assert_eq!(
            BatchShape::from_parts(max_count + 1, one_real.clone(), one_discrete),
            None
        );

        // Continuous Step body overflow (step_body = env_count * len * 4 > u32::MAX).
        assert_eq!(
            BatchShape::from_parts(
                2,
                one_real,
                ActionShape::Continuous {
                    len: (u32::MAX as usize / 8) + 1
                }
            ),
            None
        );
    }

    #[test]
    fn test_refusal_code_numbers_are_fixed() {
        let codes = [
            (1, RefusalCode::WrongVersion),
            (2, RefusalCode::UnknownEnvironment),
            (3, RefusalCode::InvalidSettings),
            (4, RefusalCode::BatchTooLarge),
            (5, RefusalCode::ServerFull),
            (6, RefusalCode::InvalidRequest),
        ];
        for (number, code) in codes {
            assert_eq!(refusal_code_to_u32(code), number);
            assert_eq!(refusal_code_from_u32(number), Some(code));
        }
        assert_eq!(refusal_code_from_u32(0), None);
        assert_eq!(refusal_code_from_u32(7), None);
    }

    #[test]
    fn test_long_refusals_are_shortened() {
        // Each '€' is 3 bytes in UTF-8. The space makes the limit fall inside one of them.
        let original = format!(" {}", "€".repeat(MAX_TEXT_MESSAGE));
        assert!(!original.is_char_boundary(MAX_TEXT_MESSAGE - 4));
        let refusal = Refusal {
            code: RefusalCode::InvalidRequest,
            message: original.clone(),
        };

        let mut wire = Vec::new();
        encode_failed(&refusal, &mut wire);

        let (header, body) = decode_header_and_body(&wire);
        assert_eq!(header.kind, MessageKind::Failed);
        assert!(body.len() <= MAX_TEXT_MESSAGE);
        assert!(body.len() >= MAX_TEXT_MESSAGE - 2);

        let decoded = decode_failed(body).unwrap();
        assert_eq!(decoded.code, RefusalCode::InvalidRequest);
        assert!(decoded.message.len() < original.len());
        assert!(original.starts_with(&decoded.message));
    }

    #[test]
    fn test_random_bytes_never_panic() {
        const TOTAL: usize = 20_000;
        let ex = fixed_examples();
        let valid_bodies: [&[u8]; 8] = [
            &ex.open_bytes[HEADER_LEN..],
            &ex.reset_none_bytes[HEADER_LEN..],
            &ex.reset_some_bytes[HEADER_LEN..],
            &ex.step_bytes[HEADER_LEN..],
            &ex.opened_bytes[HEADER_LEN..],
            &ex.observations_bytes[HEADER_LEN..],
            &ex.stepped_bytes[HEADER_LEN..],
            &ex.failed_bytes[HEADER_LEN..],
        ];

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_cafe);
        let mut actions = ActionBuffer::new(&ex.shape);
        let mut obs = PartBuffers::new(&ex.shape);
        let mut step_buf = StepBuffers::new(&ex.shape);
        let mut body = Vec::with_capacity(200);

        for i in 0..TOTAL {
            body.clear();
            if i < TOTAL / 2 {
                let len = rng.random_range(0..=200);
                body.resize(len, 0);
                for byte in &mut body {
                    *byte = rng.random();
                }
            } else {
                let template = valid_bodies[i % valid_bodies.len()];
                body.extend_from_slice(template);
                let mutations = rng.random_range(1..=4);
                for _ in 0..mutations {
                    if !body.is_empty() {
                        let pos = rng.random_range(0..body.len());
                        body[pos] = rng.random();
                    }
                }
            }

            if body.len() >= HEADER_LEN {
                let header_bytes: [u8; HEADER_LEN] = body[..HEADER_LEN].try_into().unwrap();
                let _ = Header::decode(&header_bytes);
            }
            let _ = decode_open(&body);
            let _ = decode_reset(&body);
            let _ = decode_step(&body, &ex.shape, &mut actions);
            let _ = decode_opened(&body);
            let _ = decode_observations(&body, &ex.shape, &mut obs);
            let _ = decode_stepped(&body, &ex.shape, &mut step_buf);
            let _ = decode_failed(&body);
        }
    }

    #[test]
    fn test_errors_become_refusals() {
        let cases = [
            (
                MessageError::WrongVersion { got: 9 },
                RefusalCode::WrongVersion,
            ),
            (
                MessageError::UnknownEnvironment {
                    name: "Other".to_string(),
                },
                RefusalCode::UnknownEnvironment,
            ),
            (
                MessageError::InvalidSettings("bad setting"),
                RefusalCode::InvalidSettings,
            ),
            (
                MessageError::Malformed("bad bytes"),
                RefusalCode::InvalidRequest,
            ),
        ];

        for (err, expected_code) in cases {
            let expected_text = err.to_string();
            let refusal = Refusal::from(err);
            assert_eq!(refusal.code, expected_code);
            assert_eq!(refusal.message, expected_text);
        }

        let version_text = MessageError::WrongVersion { got: 9 }.to_string();
        assert!(version_text.contains('9'));
        assert!(version_text.contains(&VERSION.to_string()));
    }
}
