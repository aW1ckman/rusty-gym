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
//! | `Open` | 1 | marker `b"RGYM"` (4 bytes), version `u32`, name, env version flag `u8` (0 or 1 + `u32`), settings count `u32`, settings (`name`, `Value`), count `u32`, restart mode `u8` |
//! | `Reset` | 2 | one byte `0` for no seed, or one byte `1` followed by the seed as `u64` |
//! | `Step` | 3 | one `u32` per environment for discrete actions, or `action_len` `f32` values per environment for continuous actions |
//! | `List` | 4 | marker `b"RGYM"` (4 bytes), version `u32` |
//! | `Opened` | 129 | env version `u32`, observation space, action space, settings count `u32`, settings (`name`, `Value`) |
//! | `Observations` | 130 | each observation part in order: `Real` as `f32`, `Byte` as `u8`, `Discrete` as `u32` |
//! | `Stepped` | 131 | observations by part, rewards `f32`, terminated flags, truncated flags, number of finished environments `u32`, their indices `u32`, their final observations by part, their returns `f32`, their lengths `u32` |
//! | `Listing` | 132 | environment count `u32`, then for each: name, version `u32`, settings count `u32`, settings (`name`, default `Value`, description) |
//! | `Failed` | 255 | refusal code `u32`, then a UTF-8 message filling the rest of the body |
//!
//! # Value encoding
//!
//! Each [`Value`] starts with a one-byte tag:
//! - `0`: `None`
//! - `1`: `Flag` (`0` or `1`)
//! - `2`: `Whole` (`i64`)
//! - `3`: `Real` (`f32`)
//! - `4`: `Text` (`u32` byte length, UTF-8 bytes)
//! - `5`: `List` (`u32` item count, encoded values)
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
//! | 7 | `UnknownSetting` |
//! | 8 | `WrongSettingType` |
//! | 9 | `WrongEnvironmentVersion` |
//!
//! # Stability
//!
//! The marker `b"RGYM"`, the position of the version in `Open` and `List`, the layout of `Failed`
//! and the number of each refusal code never change.

use std::fmt;

use crate::core::{
    batch::{Autoreset, BatchStep, RefusalCode},
    layout::{Actions, Observations, PartData, PartStore, sealed::PartStoreSealed},
    spaces::{ActionSpace, ObservationSpace, Part, Space},
};
use crate::envs::{
    registry::{EnvInfo, SettingInfo},
    setting::Value,
};

pub(super) const VERSION: u32 = 5;
pub(super) const HEADER_LEN: usize = 5;
pub(super) const MAX_TEXT_MESSAGE: usize = 64 * 1024;
pub(super) const MAX_OPEN_MESSAGE: usize = 64 * 1024;
pub(crate) const MAX_LISTING_MESSAGE: usize = 1024 * 1024;
pub(super) const MAX_OPENED_MESSAGE: usize = 16 * 1024 * 1024;
pub(super) const MAX_CLIENT_REPLY: usize = 1024 * 1024 * 1024;

pub(super) const MAX_PARTS: usize = 32;
pub(super) const MAX_DIMS: usize = 8;
pub(crate) const MAX_SETTINGS: usize = 256;
pub(super) const MAX_LISTING_ENVS: usize = 1_024;
pub(crate) const MAX_NAME_LEN: usize = 256;
pub(crate) const MAX_TEXT_LEN: usize = 4 * 1024;
pub(crate) const MAX_LIST_LEN: usize = 64;
pub(crate) const MAX_LIST_DEPTH: usize = 4;

const LIST_BODY_LEN: usize = 8;
const MARKER: &[u8; 4] = b"RGYM";

/// Tag identifying the kind of a wire message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum MessageKind {
    Open = 1,
    Reset = 2,
    Step = 3,
    List = 4,
    Opened = 129,
    Observations = 130,
    Stepped = 131,
    Listing = 132,
    Failed = 255,
}

#[cfg(test)]
pub(super) const ANY_KIND: &[MessageKind] = &[
    MessageKind::Open,
    MessageKind::Reset,
    MessageKind::Step,
    MessageKind::List,
    MessageKind::Opened,
    MessageKind::Observations,
    MessageKind::Stepped,
    MessageKind::Listing,
    MessageKind::Failed,
];

impl MessageKind {
    fn from_byte(byte: u8) -> Result<Self, MessageError> {
        match byte {
            1 => Ok(MessageKind::Open),
            2 => Ok(MessageKind::Reset),
            3 => Ok(MessageKind::Step),
            4 => Ok(MessageKind::List),
            129 => Ok(MessageKind::Opened),
            130 => Ok(MessageKind::Observations),
            131 => Ok(MessageKind::Stepped),
            132 => Ok(MessageKind::Listing),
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

/// Decoded fields of an `Open` request.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OpenRequest {
    pub name: String,
    pub env_version: Option<u32>,
    pub settings: Vec<(String, Value)>,
    pub count: usize,
    pub autoreset: Autoreset,
}

/// Decoded fields of an `Opened` reply.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OpenedReply {
    pub env_version: u32,
    pub observation_space: ObservationSpace,
    pub action_space: ActionSpace,
    pub settings: Vec<(String, Value)>,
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
}

/// Code and human-readable explanation carried by a `Failed` message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Refusal {
    pub code: RefusalCode,
    pub message: String,
}

/// Errors produced when encoding or decoding a message header or body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MessageError {
    WrongVersion { got: u32 },
    Malformed(&'static str),
}

impl fmt::Display for MessageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MessageError::WrongVersion { got } => write!(
                f,
                "protocol version mismatch: got version {got}, expected version {VERSION}; use a matching client and server"
            ),
            MessageError::Malformed(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for MessageError {}

impl From<MessageError> for Refusal {
    fn from(err: MessageError) -> Self {
        let code = match err {
            MessageError::WrongVersion { .. } => RefusalCode::WrongVersion,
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

    /// Returns the body size in bytes of the largest message for this batch, in either direction.
    /// A `Step` can be larger than any reply, because one continuous action holds many values.
    pub(super) fn largest_message(&self) -> usize {
        self.largest_reply().max(self.step_body_len())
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
                if self.len > MAX_OPEN_MESSAGE {
                    return Err(MessageError::Malformed(
                        "Open body exceeds maximum size; send a shorter request",
                    ));
                }
                Ok(())
            }
            MessageKind::List => {
                // The exact length is checked after the version, which decides what it should be.
                if self.len < LIST_BODY_LEN || self.len > MAX_TEXT_MESSAGE {
                    return Err(MessageError::Malformed(
                        "List body has an impossible length; send marker and protocol version",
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
                if self.len > MAX_OPENED_MESSAGE {
                    return Err(MessageError::Malformed(
                        "Opened body exceeds maximum size; send a smaller description",
                    ));
                }
                Ok(())
            }
            MessageKind::Listing => {
                if self.len > MAX_LISTING_MESSAGE {
                    return Err(MessageError::Malformed(
                        "Listing body exceeds maximum size; serve fewer environments",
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

fn checked_u32(value: usize) -> Result<u32, MessageError> {
    u32::try_from(value)
        .map_err(|_| MessageError::Malformed("number does not fit in u32; use a smaller value"))
}

fn u32_to_usize(value: u32) -> Result<usize, MessageError> {
    usize::try_from(value)
        .map_err(|_| MessageError::Malformed("number does not fit in usize; use a smaller value"))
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
        RefusalCode::UnknownSetting => 7,
        RefusalCode::WrongSettingType => 8,
        RefusalCode::WrongEnvironmentVersion => 9,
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
        7 => Some(RefusalCode::UnknownSetting),
        8 => Some(RefusalCode::WrongSettingType),
        9 => Some(RefusalCode::WrongEnvironmentVersion),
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

/// Bounded message writer that enforces the body limit before writing bytes.
struct Writer<'a> {
    out: &'a mut Vec<u8>,
    max_body: usize,
}

impl<'a> Writer<'a> {
    fn new(out: &'a mut Vec<u8>, max_body: usize) -> Self {
        out.clear();
        out.extend_from_slice(&[0u8; HEADER_LEN]);
        Writer { out, max_body }
    }

    fn ensure(&self, extra: usize) -> Result<(), MessageError> {
        let body_len = self.out.len() - HEADER_LEN;
        match body_len.checked_add(extra) {
            Some(total) if total <= self.max_body => Ok(()),
            _ => Err(MessageError::Malformed(
                "message exceeds maximum size; send fewer or shorter fields",
            )),
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), MessageError> {
        self.ensure(bytes.len())?;
        self.out.extend_from_slice(bytes);
        Ok(())
    }

    fn write_u8(&mut self, value: u8) -> Result<(), MessageError> {
        self.ensure(1)?;
        self.out.push(value);
        Ok(())
    }

    fn write_u32(&mut self, value: u32) -> Result<(), MessageError> {
        self.write_bytes(&value.to_le_bytes())
    }

    fn write_i64(&mut self, value: i64) -> Result<(), MessageError> {
        self.write_bytes(&value.to_le_bytes())
    }

    fn write_f32(&mut self, value: f32) -> Result<(), MessageError> {
        self.write_bytes(&value.to_le_bytes())
    }

    fn write_name(&mut self, name: &str) -> Result<(), MessageError> {
        if name.len() > MAX_NAME_LEN {
            return Err(MessageError::Malformed(
                "name exceeds 256 bytes; use a shorter name",
            ));
        }
        self.write_u32(checked_u32(name.len())?)?;
        self.write_bytes(name.as_bytes())
    }

    fn write_text(&mut self, text: &str) -> Result<(), MessageError> {
        if text.len() > MAX_TEXT_LEN {
            return Err(MessageError::Malformed(
                "text exceeds 4096 bytes; use shorter text",
            ));
        }
        self.write_u32(checked_u32(text.len())?)?;
        self.write_bytes(text.as_bytes())
    }

    fn write_value(&mut self, value: &Value, depth: usize) -> Result<(), MessageError> {
        match value {
            Value::None => self.write_u8(0),
            Value::Flag(flag) => {
                self.write_u8(1)?;
                self.write_u8(u8::from(*flag))
            }
            Value::Whole(n) => {
                self.write_u8(2)?;
                self.write_i64(*n)
            }
            Value::Real(x) => {
                self.write_u8(3)?;
                self.write_f32(*x)
            }
            Value::Text(text) => {
                self.write_u8(4)?;
                self.write_text(text)
            }
            Value::List(items) => {
                if depth >= MAX_LIST_DEPTH {
                    return Err(MessageError::Malformed(
                        "list value is nested too deeply; use at most 4 levels",
                    ));
                }
                if items.len() > MAX_LIST_LEN {
                    return Err(MessageError::Malformed(
                        "list value has too many items; use at most 64",
                    ));
                }
                self.write_u8(5)?;
                self.write_u32(checked_u32(items.len())?)?;
                for item in items {
                    self.write_value(item, depth + 1)?;
                }
                Ok(())
            }
        }
    }

    fn write_settings(&mut self, settings: &[(String, Value)]) -> Result<(), MessageError> {
        if settings.len() > MAX_SETTINGS {
            return Err(MessageError::Malformed(
                "too many settings; pass at most 256",
            ));
        }
        self.write_u32(checked_u32(settings.len())?)?;
        for (name, value) in settings {
            self.write_name(name)?;
            self.write_value(value, 0)?;
        }
        Ok(())
    }

    fn write_shape(&mut self, shape: &[usize]) -> Result<(), MessageError> {
        if shape.len() > MAX_DIMS {
            return Err(MessageError::Malformed(
                "space has too many dimensions; use at most 8",
            ));
        }
        self.write_u32(checked_u32(shape.len())?)?;
        for &dim in shape {
            self.write_u32(checked_u32(dim)?)?;
        }
        Ok(())
    }

    fn write_f32s(&mut self, values: &[f32]) -> Result<(), MessageError> {
        self.write_u32(checked_u32(values.len())?)?;
        let byte_len = values.len().checked_mul(4).ok_or(MessageError::Malformed(
            "float slice exceeds maximum size; use fewer values",
        ))?;
        self.ensure(byte_len)?;
        write_f32_slice(values, self.out);
        Ok(())
    }

    fn write_u8s(&mut self, values: &[u8]) -> Result<(), MessageError> {
        self.write_u32(checked_u32(values.len())?)?;
        self.write_bytes(values)
    }

    fn write_labels(&mut self, labels: &[String]) -> Result<(), MessageError> {
        self.write_u32(checked_u32(labels.len())?)?;
        for label in labels {
            self.write_name(label)?;
        }
        Ok(())
    }

    fn write_observation_space(&mut self, space: &ObservationSpace) -> Result<(), MessageError> {
        if space.parts.len() > MAX_PARTS {
            return Err(MessageError::Malformed(
                "observation space has too many parts; use at most 32",
            ));
        }
        self.write_u32(checked_u32(space.parts.len())?)?;
        for part in &space.parts {
            self.write_name(&part.name)?;
            match &part.space {
                Space::Real {
                    shape,
                    low,
                    high,
                    labels,
                } => {
                    self.write_u8(0)?;
                    self.write_shape(shape)?;
                    self.write_f32s(low)?;
                    self.write_f32s(high)?;
                    self.write_labels(labels)?;
                }
                Space::Byte { shape, low, high } => {
                    self.write_u8(1)?;
                    self.write_shape(shape)?;
                    self.write_u8s(low)?;
                    self.write_u8s(high)?;
                }
                Space::Discrete(limit) => {
                    self.write_u8(2)?;
                    self.write_u32(*limit)?;
                }
            }
        }
        Ok(())
    }

    fn write_action_space(&mut self, space: &ActionSpace) -> Result<(), MessageError> {
        match space {
            ActionSpace::Discrete(limit) => {
                self.write_u8(0)?;
                self.write_u32(*limit)
            }
            ActionSpace::Continuous { low, high, labels } => {
                self.write_u8(1)?;
                self.write_f32s(low)?;
                self.write_f32s(high)?;
                self.write_labels(labels)
            }
        }
    }

    fn finish(self, kind: MessageKind) {
        finish_message(kind, self.out);
    }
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

/// Encodes a `List` request into `out`, clearing any previous contents.
pub(super) fn encode_list(out: &mut Vec<u8>) {
    begin_message(out, LIST_BODY_LEN);
    out.extend_from_slice(MARKER);
    out.extend_from_slice(&VERSION.to_le_bytes());
    finish_message(MessageKind::List, out);
}

/// Encodes an `Open` request into `out`, clearing any previous contents.
/// Fails with [`MessageError::Malformed`] if any name, value, setting count or total size exceeds
/// the protocol limits.
pub(crate) fn encode_open(req: &OpenRequest, out: &mut Vec<u8>) -> Result<(), MessageError> {
    let mut writer = Writer::new(out, MAX_OPEN_MESSAGE);
    writer.write_bytes(MARKER)?;
    writer.write_u32(VERSION)?;
    writer.write_name(&req.name)?;
    match req.env_version {
        None => writer.write_u8(0)?,
        Some(version) => {
            writer.write_u8(1)?;
            writer.write_u32(version)?;
        }
    }
    writer.write_settings(&req.settings)?;
    writer.write_u32(checked_u32(req.count)?)?;
    writer.write_u8(match req.autoreset {
        Autoreset::SameStep => 0,
        Autoreset::NextStep => 1,
    })?;
    writer.finish(MessageKind::Open);
    Ok(())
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
/// Fails with [`MessageError::Malformed`] if spaces, settings or total size exceed the protocol
/// limits.
pub(crate) fn encode_opened(reply: &OpenedReply, out: &mut Vec<u8>) -> Result<(), MessageError> {
    let mut writer = Writer::new(out, MAX_OPENED_MESSAGE);
    writer.write_u32(reply.env_version)?;
    writer.write_observation_space(&reply.observation_space)?;
    writer.write_action_space(&reply.action_space)?;
    writer.write_settings(&reply.settings)?;
    writer.finish(MessageKind::Opened);
    Ok(())
}

/// Encodes a `Listing` reply into `out`, clearing any previous contents.
/// Fails with [`MessageError::Malformed`] if the environment count, settings, text or total size
/// exceed the protocol limits.
pub(crate) fn encode_listing(envs: &[EnvInfo], out: &mut Vec<u8>) -> Result<(), MessageError> {
    if envs.len() > MAX_LISTING_ENVS {
        return Err(MessageError::Malformed(
            "too many environments in listing; register at most 1024",
        ));
    }
    let mut writer = Writer::new(out, MAX_LISTING_MESSAGE);
    writer.write_u32(checked_u32(envs.len())?)?;
    for env in envs {
        writer.write_name(&env.name)?;
        writer.write_u32(env.version)?;
        if env.settings.len() > MAX_SETTINGS {
            return Err(MessageError::Malformed(
                "too many settings in listing; declare at most 256",
            ));
        }
        writer.write_u32(checked_u32(env.settings.len())?)?;
        for setting in &env.settings {
            writer.write_name(&setting.name)?;
            writer.write_value(&setting.default, 0)?;
            writer.write_text(&setting.description)?;
        }
    }
    writer.finish(MessageKind::Listing);
    Ok(())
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

    fn remaining(&self) -> usize {
        self.bytes.len()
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

    fn read_i64(&mut self) -> Result<i64, MessageError> {
        let bytes: [u8; 8] = self.take(8)?.try_into().unwrap();
        Ok(i64::from_le_bytes(bytes))
    }

    fn read_f32(&mut self) -> Result<f32, MessageError> {
        let bytes: [u8; 4] = self.take(4)?.try_into().unwrap();
        Ok(f32::from_le_bytes(bytes))
    }

    fn read_bounded_str(
        &mut self,
        max_len: usize,
        too_long: &'static str,
    ) -> Result<String, MessageError> {
        let len = u32_to_usize(self.read_u32()?)?;
        if len > max_len {
            return Err(MessageError::Malformed(too_long));
        }
        let bytes = self.take(len)?;
        let text = std::str::from_utf8(bytes)
            .map_err(|_| MessageError::Malformed("string is not valid UTF-8; send valid UTF-8"))?;
        Ok(text.to_string())
    }

    fn read_name(&mut self) -> Result<String, MessageError> {
        self.read_bounded_str(MAX_NAME_LEN, "name exceeds 256 bytes; send a shorter name")
    }

    fn read_text(&mut self) -> Result<String, MessageError> {
        self.read_bounded_str(MAX_TEXT_LEN, "text exceeds 4096 bytes; send shorter text")
    }

    fn read_value(&mut self, depth: usize) -> Result<Value, MessageError> {
        match self.read_u8()? {
            0 => Ok(Value::None),
            1 => match self.read_u8()? {
                0 => Ok(Value::Flag(false)),
                1 => Ok(Value::Flag(true)),
                _ => Err(MessageError::Malformed(
                    "boolean value must be 0 or 1; send a valid flag",
                )),
            },
            2 => Ok(Value::Whole(self.read_i64()?)),
            3 => Ok(Value::Real(self.read_f32()?)),
            4 => Ok(Value::Text(self.read_text()?)),
            5 => {
                if depth >= MAX_LIST_DEPTH {
                    return Err(MessageError::Malformed(
                        "list value is nested too deeply; use at most 4 levels",
                    ));
                }
                let len = u32_to_usize(self.read_u32()?)?;
                if len > MAX_LIST_LEN {
                    return Err(MessageError::Malformed(
                        "list value has too many items; use at most 64",
                    ));
                }
                if len > self.remaining() {
                    return Err(MessageError::Malformed(
                        "message ended before all list values were read; send a complete message",
                    ));
                }
                let mut items = Vec::with_capacity(len);
                for _ in 0..len {
                    items.push(self.read_value(depth + 1)?);
                }
                Ok(Value::List(items))
            }
            _ => Err(MessageError::Malformed(
                "unknown value kind; send a valid setting value",
            )),
        }
    }

    fn read_settings(&mut self) -> Result<Vec<(String, Value)>, MessageError> {
        let count = u32_to_usize(self.read_u32()?)?;
        if count > MAX_SETTINGS {
            return Err(MessageError::Malformed(
                "too many settings; send at most 256",
            ));
        }
        // Every setting needs at least a 4-byte name length and a 1-byte value tag.
        if count > self.remaining() / 5 {
            return Err(MessageError::Malformed(
                "message ended before all settings were read; send a complete message",
            ));
        }
        let mut settings = Vec::with_capacity(count);
        for _ in 0..count {
            let name = self.read_name()?;
            let value = self.read_value(0)?;
            settings.push((name, value));
        }
        Ok(settings)
    }

    fn read_shape(&mut self) -> Result<Vec<usize>, MessageError> {
        let dims = u32_to_usize(self.read_u32()?)?;
        if dims > MAX_DIMS {
            return Err(MessageError::Malformed(
                "space has too many dimensions; use at most 8",
            ));
        }
        let bytes = self.take(dims * 4)?;
        let mut shape = Vec::with_capacity(dims);
        for &chunk in bytes.as_chunks::<4>().0 {
            shape.push(u32_to_usize(u32::from_le_bytes(chunk))?);
        }
        Ok(shape)
    }

    fn read_f32s(&mut self) -> Result<Vec<f32>, MessageError> {
        let count = u32_to_usize(self.read_u32()?)?;
        let byte_len = count.checked_mul(4).ok_or(MessageError::Malformed(
            "float count overflows message size; send a valid space",
        ))?;
        let bytes = self.take(byte_len)?;
        let mut values = Vec::with_capacity(count);
        read_f32_slice(bytes, &mut values);
        Ok(values)
    }

    fn read_u8s(&mut self) -> Result<Vec<u8>, MessageError> {
        let count = u32_to_usize(self.read_u32()?)?;
        let bytes = self.take(count)?;
        Ok(bytes.to_vec())
    }

    fn read_labels(&mut self) -> Result<Vec<String>, MessageError> {
        let count = u32_to_usize(self.read_u32()?)?;
        // Each label carries at least a 4-byte length prefix.
        if count > self.remaining() / 4 {
            return Err(MessageError::Malformed(
                "message ended before all labels were read; send a complete message",
            ));
        }
        let mut labels = Vec::with_capacity(count);
        for _ in 0..count {
            labels.push(self.read_name()?);
        }
        Ok(labels)
    }

    fn read_observation_space(&mut self) -> Result<ObservationSpace, MessageError> {
        let part_count = u32_to_usize(self.read_u32()?)?;
        if part_count == 0 || part_count > MAX_PARTS {
            return Err(MessageError::Malformed(
                "observation space must have between 1 and 32 parts",
            ));
        }
        // Every part carries at least a 4-byte name length and a 1-byte space kind.
        if part_count > self.remaining() / 5 {
            return Err(MessageError::Malformed(
                "message ended before all observation parts were read; send a complete message",
            ));
        }
        let mut parts = Vec::with_capacity(part_count);
        for _ in 0..part_count {
            let name = self.read_name()?;
            let space = match self.read_u8()? {
                0 => {
                    let shape = self.read_shape()?;
                    let low = self.read_f32s()?;
                    let high = self.read_f32s()?;
                    let labels = self.read_labels()?;
                    Space::Real {
                        shape,
                        low,
                        high,
                        labels,
                    }
                }
                1 => {
                    let shape = self.read_shape()?;
                    let low = self.read_u8s()?;
                    let high = self.read_u8s()?;
                    Space::Byte { shape, low, high }
                }
                2 => Space::Discrete(self.read_u32()?),
                _ => {
                    return Err(MessageError::Malformed(
                        "unknown observation space kind; send a valid space",
                    ));
                }
            };
            parts.push(Part { name, space });
        }
        let space = ObservationSpace { parts };
        space.validate().map_err(|_| {
            MessageError::Malformed("observation space in Opened is invalid; send a valid space")
        })?;
        Ok(space)
    }

    fn read_action_space(&mut self) -> Result<ActionSpace, MessageError> {
        let space = match self.read_u8()? {
            0 => ActionSpace::Discrete(self.read_u32()?),
            1 => {
                let low = self.read_f32s()?;
                let high = self.read_f32s()?;
                let labels = self.read_labels()?;
                ActionSpace::Continuous { low, high, labels }
            }
            _ => {
                return Err(MessageError::Malformed(
                    "unknown action space kind; send a valid space",
                ));
            }
        };
        space.validate().map_err(|_| {
            MessageError::Malformed("action space in Opened is invalid; send a valid space")
        })?;
        Ok(space)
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

/// Decodes a `List` request body, verifying marker and protocol version.
/// Fails with `WrongVersion` or `Malformed`.
pub(super) fn decode_list(body: &[u8]) -> Result<(), MessageError> {
    let mut reader = Reader::new(body);
    if reader.take(MARKER.len())? != MARKER {
        return Err(MessageError::Malformed(
            "missing protocol marker; connect with a rusty-gym client",
        ));
    }
    let version = reader.read_u32()?;
    if version != VERSION {
        return Err(MessageError::WrongVersion { got: version });
    }
    reader.finish()
}

/// Decodes an `Open` request body into an [`OpenRequest`].
/// Checks the marker and version before reading any other fields, and enforces protocol limits
/// without validating environment names, versions or setting rules.
/// Fails with `WrongVersion` or `Malformed`.
pub(super) fn decode_open(body: &[u8]) -> Result<OpenRequest, MessageError> {
    if body.len() > MAX_OPEN_MESSAGE {
        return Err(MessageError::Malformed(
            "Open body exceeds maximum size; send a shorter request",
        ));
    }

    let mut reader = Reader::new(body);
    if reader.take(MARKER.len())? != MARKER {
        return Err(MessageError::Malformed(
            "missing protocol marker; connect with a rusty-gym client",
        ));
    }

    let version = reader.read_u32()?;
    if version != VERSION {
        return Err(MessageError::WrongVersion { got: version });
    }

    let name = reader.read_name()?;
    let env_version = match reader.read_u8()? {
        0 => None,
        1 => Some(reader.read_u32()?),
        _ => {
            return Err(MessageError::Malformed(
                "environment version flag must be 0 or 1; send a valid flag",
            ));
        }
    };
    let settings = reader.read_settings()?;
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

    Ok(OpenRequest {
        name,
        env_version,
        settings,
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

/// Decodes an `Opened` reply body into an [`OpenedReply`].
/// Validates both spaces and enforces every protocol limit before allocating.
/// Fails with `Malformed` if any field is invalid or out of bounds.
pub(super) fn decode_opened(body: &[u8]) -> Result<OpenedReply, MessageError> {
    if body.len() > MAX_OPENED_MESSAGE {
        return Err(MessageError::Malformed(
            "Opened body exceeds maximum size; send a smaller description",
        ));
    }
    let mut reader = Reader::new(body);
    let env_version = reader.read_u32()?;
    let observation_space = reader.read_observation_space()?;
    let action_space = reader.read_action_space()?;
    let settings = reader.read_settings()?;
    reader.finish()?;

    Ok(OpenedReply {
        env_version,
        observation_space,
        action_space,
        settings,
    })
}

/// Decodes a `Listing` reply body into a list of [`EnvInfo`].
/// Enforces every protocol limit before allocating.
/// Fails with `Malformed` if any field is invalid or out of bounds.
pub(super) fn decode_listing(body: &[u8]) -> Result<Vec<EnvInfo>, MessageError> {
    if body.len() > MAX_LISTING_MESSAGE {
        return Err(MessageError::Malformed(
            "Listing body exceeds maximum size; serve fewer environments",
        ));
    }
    let mut reader = Reader::new(body);
    let env_count = u32_to_usize(reader.read_u32()?)?;
    if env_count > MAX_LISTING_ENVS {
        return Err(MessageError::Malformed(
            "Listing has too many environments; serve at most 1024",
        ));
    }
    // Every environment carries at least a 4-byte name len, 4-byte version and 4-byte setting count.
    if env_count > reader.remaining() / 12 {
        return Err(MessageError::Malformed(
            "message ended before all environments were read; send a complete message",
        ));
    }
    let mut envs = Vec::with_capacity(env_count);
    for _ in 0..env_count {
        let name = reader.read_name()?;
        let version = reader.read_u32()?;
        let setting_count = u32_to_usize(reader.read_u32()?)?;
        if setting_count > MAX_SETTINGS {
            return Err(MessageError::Malformed(
                "too many settings in listing; send at most 256",
            ));
        }
        // Every setting carries at least a 4-byte name len, 1-byte value tag and 4-byte desc len.
        if setting_count > reader.remaining() / 9 {
            return Err(MessageError::Malformed(
                "message ended before all listing settings were read; send a complete message",
            ));
        }
        let mut settings = Vec::with_capacity(setting_count);
        for _ in 0..setting_count {
            let setting_name = reader.read_name()?;
            let default = reader.read_value(0)?;
            let description = reader.read_text()?;
            settings.push(SettingInfo {
                name: setting_name,
                default,
                description,
            });
        }
        envs.push(EnvInfo {
            name,
            version,
            settings,
        });
    }
    reader.finish()?;
    Ok(envs)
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
    use crate::envs::{
        cartpole::CartPoleConfig, gridworld::GridWorldConfig, pong::PongConfig, registry::Registry,
        spec::BatchSpec,
    };

    struct FixedExamples {
        obs_space: ObservationSpace,
        shape: BatchShape,
        open_req: OpenRequest,
        open_bytes: Vec<u8>,
        open_named_req: OpenRequest,
        open_named_bytes: Vec<u8>,
        list_bytes: Vec<u8>,
        opened_reply: OpenedReply,
        opened_bytes: Vec<u8>,
        listing: Vec<EnvInfo>,
        listing_bytes: Vec<u8>,
        reset_none_bytes: Vec<u8>,
        reset_some_seed: u64,
        reset_some_bytes: Vec<u8>,
        step_actions: Vec<u32>,
        step_bytes: Vec<u8>,
        observations: Vec<f32>,
        observations_bytes: Vec<u8>,
        stepped_bytes: Vec<u8>,
        refusal: Refusal,
        failed_bytes: Vec<u8>,
    }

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

        let open_req = OpenRequest {
            name: "Maze".to_string(),
            env_version: Some(2),
            settings: vec![
                ("size".to_string(), Value::Whole(8)),
                ("goal".to_string(), Value::None),
            ],
            count: 6,
            autoreset: Autoreset::NextStep,
        };
        // Body: marker(4) + ver(4) + name(4+4) + env_ver(1+4) + settings_count(4)
        // + ("size": 4+4 + Whole: 1+8 = 17) + ("goal": 4+4 + None: 1 = 9)
        // + count(4) + autoreset(1) = 56
        let open_bytes = vec![
            56, 0, 0, 0, 1, // header: len=56, kind=Open(1)
            b'R', b'G', b'Y', b'M', // marker
            5, 0, 0, 0, // version=5
            4, 0, 0, 0, b'M', b'a', b'z', b'e', // name="Maze"
            1, 2, 0, 0, 0, // env_version=Some(2)
            2, 0, 0, 0, // 2 settings
            4, 0, 0, 0, b's', b'i', b'z', b'e', // "size"
            2, 8, 0, 0, 0, 0, 0, 0, 0, // Whole(8)
            4, 0, 0, 0, b'g', b'o', b'a', b'l', // "goal"
            0,    // None
            6, 0, 0, 0, // count=6
            1, // NextStep
        ];

        let open_named_req = OpenRequest {
            name: "Pong".to_string(),
            env_version: None,
            settings: vec![],
            count: 4,
            autoreset: Autoreset::SameStep,
        };
        // Body: 4 + 4 + 8 + 1 + 4 + 4 + 1 = 26
        let open_named_bytes = vec![
            26, 0, 0, 0, 1, // header: len=26, kind=Open(1)
            b'R', b'G', b'Y', b'M', // marker
            5, 0, 0, 0, // version=5
            4, 0, 0, 0, b'P', b'o', b'n', b'g', // name="Pong"
            0,    // env_version=None
            0, 0, 0, 0, // 0 settings
            4, 0, 0, 0, // count=4
            0, // SameStep
        ];

        let list_bytes = vec![
            8, 0, 0, 0, 4, // header: len=8, kind=List(4)
            b'R', b'G', b'Y', b'M', // marker
            5, 0, 0, 0, // version=5
        ];

        let opened_reply = OpenedReply {
            env_version: 1,
            observation_space: obs_space.clone(),
            action_space: ActionSpace::Discrete(3),
            settings: vec![("k".to_string(), Value::Flag(true))],
        };
        let mut opened_bytes = Vec::new();
        encode_opened(&opened_reply, &mut opened_bytes).unwrap();

        let listing = vec![EnvInfo {
            name: "Tiny".to_string(),
            version: 1,
            settings: vec![SettingInfo {
                name: "n".to_string(),
                default: Value::Whole(3),
                description: "count".to_string(),
            }],
        }];
        let mut listing_bytes = Vec::new();
        encode_listing(&listing, &mut listing_bytes).unwrap();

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

        let observations = vec![0.5, -1.0, 2.0, 0.25];
        let observations_bytes = vec![
            16, 0, 0, 0, 130, // header: len=16, kind=Observations(130)
            0x00, 0x00, 0x00, 0x3f, // 0.5
            0x00, 0x00, 0x80, 0xbf, // -1.0
            0x00, 0x00, 0x00, 0x40, // 2.0
            0x00, 0x00, 0x80, 0x3e, // 0.25
        ];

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
            open_req,
            open_bytes,
            open_named_req,
            open_named_bytes,
            list_bytes,
            opened_reply,
            opened_bytes,
            listing,
            listing_bytes,
            reset_none_bytes,
            reset_some_seed,
            reset_some_bytes,
            step_actions,
            step_bytes,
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

        for (req, expected_bytes) in [
            (&ex.open_req, &ex.open_bytes),
            (&ex.open_named_req, &ex.open_named_bytes),
        ] {
            encode_open(req, &mut out).unwrap();
            assert_eq!(&out, expected_bytes);
            let (header, body) = decode_header_and_body(expected_bytes);
            assert_eq!(header.kind, MessageKind::Open);
            assert_eq!(decode_open(body).unwrap(), *req);
        }

        // List
        encode_list(&mut out);
        assert_eq!(out, ex.list_bytes);
        let (header, body) = decode_header_and_body(&ex.list_bytes);
        assert_eq!(header.kind, MessageKind::List);
        assert_eq!(decode_list(body), Ok(()));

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
        encode_opened(&ex.opened_reply, &mut out).unwrap();
        assert_eq!(out, ex.opened_bytes);
        let (header, body) = decode_header_and_body(&ex.opened_bytes);
        assert_eq!(header.kind, MessageKind::Opened);
        assert_eq!(decode_opened(body).unwrap(), ex.opened_reply);

        // Listing
        encode_listing(&ex.listing, &mut out).unwrap();
        assert_eq!(out, ex.listing_bytes);
        let (header, body) = decode_header_and_body(&ex.listing_bytes);
        assert_eq!(header.kind, MessageKind::Listing);
        assert_eq!(decode_listing(body).unwrap(), ex.listing);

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
    fn test_every_value_round_trips() {
        let nested_4 = Value::List(vec![Value::List(vec![Value::List(vec![Value::List(
            vec![Value::Whole(-9)],
        )])])]);
        let values = vec![
            ("none".to_string(), Value::None),
            ("flag_false".to_string(), Value::Flag(false)),
            ("flag_true".to_string(), Value::Flag(true)),
            ("whole_min".to_string(), Value::Whole(i64::MIN)),
            ("whole_max".to_string(), Value::Whole(i64::MAX)),
            ("real".to_string(), Value::Real(-12.375)),
            ("text_empty".to_string(), Value::Text(String::new())),
            ("text_utf8".to_string(), Value::Text("héllo €".to_string())),
            ("list_empty".to_string(), Value::List(vec![])),
            (
                "list_mixed".to_string(),
                Value::List(vec![
                    Value::None,
                    Value::Flag(true),
                    Value::Whole(7),
                    Value::Real(0.5),
                    Value::Text("a".to_string()),
                ]),
            ),
            ("list_depth_4".to_string(), nested_4),
        ];

        let req = OpenRequest {
            name: "Custom".to_string(),
            env_version: Some(3),
            settings: values.clone(),
            count: 5,
            autoreset: Autoreset::SameStep,
        };
        let mut wire = Vec::new();
        encode_open(&req, &mut wire).unwrap();
        let (header, body) = decode_header_and_body(&wire);
        assert_eq!(header.kind, MessageKind::Open);
        header.check_length(None).unwrap();
        assert_eq!(decode_open(body).unwrap(), req);

        // Also round-trip every value through Opened and Listing.
        let opened = OpenedReply {
            env_version: 3,
            observation_space: ObservationSpace::new([
                (
                    "image",
                    Space::Byte {
                        shape: vec![2, 3],
                        low: vec![0],
                        high: vec![255],
                    },
                ),
                ("dir", Space::Discrete(4)),
                (
                    "state",
                    Space::Real {
                        shape: vec![2],
                        low: vec![-1.0, -2.0],
                        high: vec![1.0, 2.0],
                        labels: vec!["x".to_string(), "y".to_string()],
                    },
                ),
            ]),
            action_space: ActionSpace::Continuous {
                low: vec![-2.0],
                high: vec![2.0],
                labels: vec!["torque".to_string()],
            },
            settings: values.clone(),
        };
        encode_opened(&opened, &mut wire).unwrap();
        let (header, body) = decode_header_and_body(&wire);
        assert_eq!(header.kind, MessageKind::Opened);
        header.check_length(None).unwrap();
        assert_eq!(decode_opened(body).unwrap(), opened);

        let listing = vec![EnvInfo {
            name: "Custom".to_string(),
            version: 3,
            settings: values
                .into_iter()
                .map(|(name, default)| SettingInfo {
                    description: format!("desc of {name}"),
                    name,
                    default,
                })
                .collect(),
        }];
        encode_listing(&listing, &mut wire).unwrap();
        let (header, body) = decode_header_and_body(&wire);
        assert_eq!(header.kind, MessageKind::Listing);
        header.check_length(None).unwrap();
        assert_eq!(decode_listing(body).unwrap(), listing);

        // Built-in registry listing round-trips intact.
        let builtins = Registry::with_builtins().environments();
        encode_listing(&builtins, &mut wire).unwrap();
        let (_, body) = decode_header_and_body(&wire);
        assert_eq!(decode_listing(body).unwrap(), builtins);
    }

    #[test]
    fn test_protocol_limits_are_enforced() {
        let mut wire = Vec::new();
        let valid_obs = ObservationSpace::single("d", Space::Discrete(2));
        let valid_action = ActionSpace::Discrete(2);

        // Name > MAX_NAME_LEN (256)
        let long_name = "a".repeat(MAX_NAME_LEN + 1);
        let ok_name = "a".repeat(MAX_NAME_LEN);
        let req_ok = OpenRequest {
            name: ok_name.clone(),
            env_version: None,
            settings: vec![],
            count: 1,
            autoreset: Autoreset::SameStep,
        };
        encode_open(&req_ok, &mut wire).unwrap();
        assert_eq!(decode_open(&wire[HEADER_LEN..]).unwrap(), req_ok);
        let req_bad_name = OpenRequest {
            name: long_name.clone(),
            ..req_ok.clone()
        };
        assert!(encode_open(&req_bad_name, &mut wire).is_err());

        // Raw Open with name len = MAX_NAME_LEN + 1 is rejected by decode_open.
        let mut raw_open = Vec::new();
        raw_open.extend_from_slice(MARKER);
        raw_open.extend_from_slice(&VERSION.to_le_bytes());
        raw_open.extend_from_slice(&((MAX_NAME_LEN + 1) as u32).to_le_bytes());
        raw_open.extend_from_slice(long_name.as_bytes());
        raw_open.extend_from_slice(&[0, 0, 0, 0, 0, 1, 0, 0, 0, 0]);
        assert!(decode_open(&raw_open).is_err());

        // Text > MAX_TEXT_LEN (4 KiB)
        let ok_text = "x".repeat(MAX_TEXT_LEN);
        let long_text = "x".repeat(MAX_TEXT_LEN + 1);
        let req_ok_text = OpenRequest {
            name: "E".to_string(),
            env_version: None,
            settings: vec![("t".to_string(), Value::Text(ok_text.clone()))],
            count: 1,
            autoreset: Autoreset::SameStep,
        };
        encode_open(&req_ok_text, &mut wire).unwrap();
        assert_eq!(decode_open(&wire[HEADER_LEN..]).unwrap(), req_ok_text);
        let req_long_text = OpenRequest {
            settings: vec![("t".to_string(), Value::Text(long_text.clone()))],
            ..req_ok_text.clone()
        };
        assert!(encode_open(&req_long_text, &mut wire).is_err());

        // Raw Open with text len = MAX_TEXT_LEN + 1 is rejected by decode_open.
        let mut raw_text = Vec::new();
        raw_text.extend_from_slice(MARKER);
        raw_text.extend_from_slice(&VERSION.to_le_bytes());
        raw_text.extend_from_slice(&1u32.to_le_bytes());
        raw_text.push(b'E');
        raw_text.push(0); // no version
        raw_text.extend_from_slice(&1u32.to_le_bytes()); // 1 setting
        raw_text.extend_from_slice(&1u32.to_le_bytes());
        raw_text.push(b't');
        raw_text.push(4); // Text tag
        raw_text.extend_from_slice(&((MAX_TEXT_LEN + 1) as u32).to_le_bytes());
        raw_text.extend_from_slice(long_text.as_bytes());
        raw_text.extend_from_slice(&1u32.to_le_bytes());
        raw_text.push(0);
        assert!(decode_open(&raw_text).is_err());

        // Description > MAX_TEXT_LEN in Listing (both encode and raw decode)
        let bad_desc = vec![EnvInfo {
            name: "E".to_string(),
            version: 1,
            settings: vec![SettingInfo {
                name: "s".to_string(),
                default: Value::None,
                description: long_text.clone(),
            }],
        }];
        assert!(encode_listing(&bad_desc, &mut wire).is_err());
        let mut raw_bad_desc = Vec::new();
        raw_bad_desc.extend_from_slice(&1u32.to_le_bytes()); // 1 env
        raw_bad_desc.extend_from_slice(&1u32.to_le_bytes());
        raw_bad_desc.push(b'E');
        raw_bad_desc.extend_from_slice(&1u32.to_le_bytes()); // version
        raw_bad_desc.extend_from_slice(&1u32.to_le_bytes()); // 1 setting
        raw_bad_desc.extend_from_slice(&1u32.to_le_bytes());
        raw_bad_desc.push(b's');
        raw_bad_desc.push(0); // Value::None
        raw_bad_desc.extend_from_slice(&((MAX_TEXT_LEN + 1) as u32).to_le_bytes());
        raw_bad_desc.extend_from_slice(long_text.as_bytes());
        assert!(decode_listing(&raw_bad_desc).is_err());

        // Settings > MAX_SETTINGS (256) (both encode and raw decode)
        let max_settings: Vec<(String, Value)> = (0..MAX_SETTINGS)
            .map(|i| (format!("s{i}"), Value::None))
            .collect();
        let req_max_settings = OpenRequest {
            settings: max_settings.clone(),
            ..req_ok_text.clone()
        };
        encode_open(&req_max_settings, &mut wire).unwrap();
        assert_eq!(decode_open(&wire[HEADER_LEN..]).unwrap(), req_max_settings);
        let mut too_many_settings = max_settings;
        too_many_settings.push(("extra".to_string(), Value::None));
        assert!(
            encode_open(
                &OpenRequest {
                    settings: too_many_settings,
                    ..req_ok_text.clone()
                },
                &mut wire,
            )
            .is_err()
        );
        let mut raw_too_many_settings = Vec::new();
        raw_too_many_settings.extend_from_slice(MARKER);
        raw_too_many_settings.extend_from_slice(&VERSION.to_le_bytes());
        raw_too_many_settings.extend_from_slice(&1u32.to_le_bytes());
        raw_too_many_settings.push(b'E');
        raw_too_many_settings.push(0);
        raw_too_many_settings.extend_from_slice(&((MAX_SETTINGS + 1) as u32).to_le_bytes());
        assert!(decode_open(&raw_too_many_settings).is_err());

        // List len > MAX_LIST_LEN (64) (both encode and raw decode)
        let ok_list = Value::List(vec![Value::None; MAX_LIST_LEN]);
        let bad_list = Value::List(vec![Value::None; MAX_LIST_LEN + 1]);
        let req_ok_list = OpenRequest {
            settings: vec![("l".to_string(), ok_list)],
            ..req_ok_text.clone()
        };
        encode_open(&req_ok_list, &mut wire).unwrap();
        assert_eq!(decode_open(&wire[HEADER_LEN..]).unwrap(), req_ok_list);
        assert!(
            encode_open(
                &OpenRequest {
                    settings: vec![("l".to_string(), bad_list)],
                    ..req_ok_text.clone()
                },
                &mut wire,
            )
            .is_err()
        );
        let mut raw_bad_list = Vec::new();
        raw_bad_list.extend_from_slice(MARKER);
        raw_bad_list.extend_from_slice(&VERSION.to_le_bytes());
        raw_bad_list.extend_from_slice(&1u32.to_le_bytes());
        raw_bad_list.push(b'E');
        raw_bad_list.push(0);
        raw_bad_list.extend_from_slice(&1u32.to_le_bytes());
        raw_bad_list.extend_from_slice(&1u32.to_le_bytes());
        raw_bad_list.push(b'l');
        raw_bad_list.push(5); // List
        raw_bad_list.extend_from_slice(&((MAX_LIST_LEN + 1) as u32).to_le_bytes());
        raw_bad_list.extend(std::iter::repeat_n(0u8, MAX_LIST_LEN + 1));
        raw_bad_list.extend_from_slice(&1u32.to_le_bytes());
        raw_bad_list.push(0);
        assert!(decode_open(&raw_bad_list).is_err());

        // List depth > MAX_LIST_DEPTH (4)
        let mut deep_5 = Value::None;
        for _ in 0..=MAX_LIST_DEPTH {
            deep_5 = Value::List(vec![deep_5]);
        }
        assert!(
            encode_open(
                &OpenRequest {
                    settings: vec![("d".to_string(), deep_5)],
                    ..req_ok_text.clone()
                },
                &mut wire,
            )
            .is_err()
        );

        // Raw Open with depth 5 list is rejected by decode_open.
        let mut raw_deep = Vec::new();
        raw_deep.extend_from_slice(MARKER);
        raw_deep.extend_from_slice(&VERSION.to_le_bytes());
        raw_deep.extend_from_slice(&1u32.to_le_bytes());
        raw_deep.push(b'E');
        raw_deep.push(0);
        raw_deep.extend_from_slice(&1u32.to_le_bytes());
        raw_deep.extend_from_slice(&1u32.to_le_bytes());
        raw_deep.push(b'd');
        for _ in 0..=MAX_LIST_DEPTH {
            raw_deep.push(5); // List
            raw_deep.extend_from_slice(&1u32.to_le_bytes());
        }
        raw_deep.push(0); // None
        raw_deep.extend_from_slice(&1u32.to_le_bytes());
        raw_deep.push(0);
        assert!(decode_open(&raw_deep).is_err());

        // Open > MAX_OPEN_MESSAGE (64 KiB): 20 settings of 4 KiB text exceeds 64 KiB.
        let big_open = OpenRequest {
            settings: (0..20)
                .map(|i| (format!("t{i}"), Value::Text(ok_text.clone())))
                .collect(),
            ..req_ok_text.clone()
        };
        assert!(encode_open(&big_open, &mut wire).is_err());
        assert!(decode_open(&vec![0u8; MAX_OPEN_MESSAGE + 1]).is_err());

        // Parts > MAX_PARTS (32)
        let ok_parts = ObservationSpace {
            parts: (0..MAX_PARTS)
                .map(|i| Part {
                    name: format!("p{i}"),
                    space: Space::Discrete(2),
                })
                .collect(),
        };
        let reply_ok_parts = OpenedReply {
            env_version: 1,
            observation_space: ok_parts,
            action_space: valid_action.clone(),
            settings: vec![],
        };
        encode_opened(&reply_ok_parts, &mut wire).unwrap();
        assert_eq!(decode_opened(&wire[HEADER_LEN..]).unwrap(), reply_ok_parts);
        let too_many_parts = ObservationSpace {
            parts: (0..=MAX_PARTS)
                .map(|i| Part {
                    name: format!("p{i}"),
                    space: Space::Discrete(2),
                })
                .collect(),
        };
        assert!(
            encode_opened(
                &OpenedReply {
                    observation_space: too_many_parts,
                    ..reply_ok_parts.clone()
                },
                &mut wire,
            )
            .is_err()
        );

        // Raw Opened with MAX_PARTS + 1 parts is rejected by decode_opened.
        let mut raw_parts = Vec::new();
        raw_parts.extend_from_slice(&1u32.to_le_bytes());
        raw_parts.extend_from_slice(&((MAX_PARTS + 1) as u32).to_le_bytes());
        assert!(decode_opened(&raw_parts).is_err());

        // Dims > MAX_DIMS (8)
        let ok_dims = ObservationSpace::single(
            "x",
            Space::Byte {
                shape: vec![1; MAX_DIMS],
                low: vec![0],
                high: vec![255],
            },
        );
        let reply_ok_dims = OpenedReply {
            observation_space: ok_dims,
            ..reply_ok_parts.clone()
        };
        encode_opened(&reply_ok_dims, &mut wire).unwrap();
        assert_eq!(decode_opened(&wire[HEADER_LEN..]).unwrap(), reply_ok_dims);
        let bad_dims = ObservationSpace::single(
            "x",
            Space::Byte {
                shape: vec![1; MAX_DIMS + 1],
                low: vec![0],
                high: vec![255],
            },
        );
        assert!(
            encode_opened(
                &OpenedReply {
                    observation_space: bad_dims,
                    ..reply_ok_parts.clone()
                },
                &mut wire,
            )
            .is_err()
        );
        let mut raw_bad_dims = Vec::new();
        raw_bad_dims.extend_from_slice(&1u32.to_le_bytes()); // env_version
        raw_bad_dims.extend_from_slice(&1u32.to_le_bytes()); // 1 part
        raw_bad_dims.extend_from_slice(&1u32.to_le_bytes());
        raw_bad_dims.push(b'x');
        raw_bad_dims.push(1); // Byte
        raw_bad_dims.extend_from_slice(&((MAX_DIMS + 1) as u32).to_le_bytes());
        assert!(decode_opened(&raw_bad_dims).is_err());

        // Raw Opened with invalid space (low > high) fails validate inside decode_opened.
        let bad_space_reply = OpenedReply {
            env_version: 1,
            observation_space: ObservationSpace::single(
                "s",
                Space::Real {
                    shape: vec![1],
                    low: vec![2.0],
                    high: vec![1.0],
                    labels: vec![],
                },
            ),
            action_space: valid_action.clone(),
            settings: vec![],
        };
        encode_opened(&bad_space_reply, &mut wire).unwrap();
        assert!(decode_opened(&wire[HEADER_LEN..]).is_err());

        // Raw Opened with invalid action space (Discrete(0)) fails validate inside decode_opened.
        let bad_action_reply = OpenedReply {
            env_version: 1,
            observation_space: valid_obs,
            action_space: ActionSpace::Discrete(0),
            settings: vec![],
        };
        encode_opened(&bad_action_reply, &mut wire).unwrap();
        assert!(decode_opened(&wire[HEADER_LEN..]).is_err());

        // Listing envs > MAX_LISTING_ENVS (1,024)
        let max_envs: Vec<EnvInfo> = (0..MAX_LISTING_ENVS)
            .map(|i| EnvInfo {
                name: format!("E{i}"),
                version: 1,
                settings: vec![],
            })
            .collect();
        encode_listing(&max_envs, &mut wire).unwrap();
        assert_eq!(decode_listing(&wire[HEADER_LEN..]).unwrap(), max_envs);
        let mut too_many_envs = max_envs;
        too_many_envs.push(EnvInfo {
            name: "Extra".to_string(),
            version: 1,
            settings: vec![],
        });
        assert!(encode_listing(&too_many_envs, &mut wire).is_err());
        let raw_too_many_envs = ((MAX_LISTING_ENVS + 1) as u32).to_le_bytes();
        assert!(decode_listing(&raw_too_many_envs).is_err());

        // Listing > MAX_LISTING_MESSAGE (1 MiB): 300 envs with 4 KiB description each.
        let huge_listing: Vec<EnvInfo> = (0..300)
            .map(|i| EnvInfo {
                name: format!("E{i}"),
                version: 1,
                settings: vec![SettingInfo {
                    name: "s".to_string(),
                    default: Value::None,
                    description: ok_text.clone(),
                }],
            })
            .collect();
        assert!(encode_listing(&huge_listing, &mut wire).is_err());
        assert!(decode_listing(&vec![0u8; MAX_LISTING_MESSAGE + 1]).is_err());

        // Opened > MAX_OPENED_MESSAGE (16 MiB)
        let huge_opened = OpenedReply {
            env_version: 1,
            observation_space: ObservationSpace::single(
                "img",
                Space::Byte {
                    shape: vec![MAX_OPENED_MESSAGE],
                    low: vec![0; MAX_OPENED_MESSAGE],
                    high: vec![255; MAX_OPENED_MESSAGE],
                },
            ),
            action_space: valid_action,
            settings: vec![],
        };
        assert!(encode_opened(&huge_opened, &mut wire).is_err());
        assert!(decode_opened(&vec![0u8; MAX_OPENED_MESSAGE + 1]).is_err());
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
        let mut bad_final_obs = body.to_vec();
        bad_final_obs[53..57].copy_from_slice(&4u32.to_le_bytes());
        assert!(matches!(
            decode_stepped(&bad_final_obs, &shape, &mut step_buf),
            Err(MessageError::Malformed(_))
        ));
    }

    #[test]
    fn test_real_steps_survive_a_round_trip() {
        const COUNT: usize = 7;
        const STEPS: usize = 1500;
        const SEED: u64 = 12345;

        let specs = [
            BatchSpec::new(
                GridWorldConfig {
                    grid_size: (4, 4),
                    start_pos: (0, 0),
                    goal_pos: Some((3, 3)),
                    max_steps: 20,
                    ..Default::default()
                },
                COUNT,
            ),
            BatchSpec::new(CartPoleConfig::default(), COUNT),
            BatchSpec::new(PongConfig::default(), COUNT),
        ];

        for base_spec in specs {
            for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
                let mut spec = base_spec.clone();
                spec.autoreset = autoreset;
                let mut batch = spec.build().unwrap();
                let obs_space = batch.observation_space().clone();
                let &ActionSpace::Discrete(num_actions) = batch.action_space() else {
                    panic!("expected discrete action space");
                };
                let shape =
                    BatchShape::for_spaces(COUNT, &obs_space, batch.action_space()).unwrap();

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
                        .map(|env_idx| {
                            (((step_idx % 3) * 2 + env_idx + step_idx) as u32) % num_actions
                        })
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

                assert!(saw_finish, "expected at least one episode to finish");
                assert!(
                    saw_no_finish_after_finish,
                    "expected a step with no finished environments after a finish"
                );
            }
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

        for open_msg in [&ex.open_bytes, &ex.open_named_bytes] {
            check_cut_and_extended(&open_msg[HEADER_LEN..], &mut |b| decode_open(b).is_err());
        }
        check_cut_and_extended(&ex.list_bytes[HEADER_LEN..], &mut |b| {
            decode_list(b).is_err()
        });
        check_cut_and_extended(&ex.opened_bytes[HEADER_LEN..], &mut |b| {
            decode_opened(b).is_err()
        });
        check_cut_and_extended(&ex.listing_bytes[HEADER_LEN..], &mut |b| {
            decode_listing(b).is_err()
        });
        check_cut_and_extended(&ex.reset_none_bytes[HEADER_LEN..], &mut |b| {
            decode_reset(b).is_err()
        });
        check_cut_and_extended(&ex.reset_some_bytes[HEADER_LEN..], &mut |b| {
            decode_reset(b).is_err()
        });
        check_cut_and_extended(&ex.step_bytes[HEADER_LEN..], &mut |b| {
            decode_step(b, &ex.shape, &mut actions).is_err()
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

        // Wrong marker on Open and List
        let mut bad_marker = ex.open_bytes[HEADER_LEN..].to_vec();
        bad_marker[0] = b'X';
        assert!(matches!(
            decode_open(&bad_marker),
            Err(MessageError::Malformed(_))
        ));
        let mut bad_list_marker = ex.list_bytes[HEADER_LEN..].to_vec();
        bad_list_marker[0] = b'X';
        assert!(matches!(
            decode_list(&bad_list_marker),
            Err(MessageError::Malformed(_))
        ));

        // Wrong version on Open and List
        let mut bad_version = Vec::new();
        bad_version.extend_from_slice(MARKER);
        bad_version.extend_from_slice(&99u32.to_le_bytes());
        assert_eq!(
            decode_list(&bad_version),
            Err(MessageError::WrongVersion { got: 99 })
        );
        bad_version.extend_from_slice(&[0xff, 0xfe, 0x01]);
        assert_eq!(
            decode_open(&bad_version),
            Err(MessageError::WrongVersion { got: 99 })
        );

        // Non-UTF-8 environment name
        let mut bad_utf8 = Vec::new();
        bad_utf8.extend_from_slice(MARKER);
        bad_utf8.extend_from_slice(&VERSION.to_le_bytes());
        bad_utf8.extend_from_slice(&2u32.to_le_bytes());
        bad_utf8.extend_from_slice(&[0xff, 0xfe]);
        bad_utf8.extend_from_slice(&[0, 0, 0, 0, 0, 1, 0, 0, 0, 0]);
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

        // env_version flag of 2
        let mut bad_env_flag = ex.open_named_bytes[HEADER_LEN..].to_vec();
        bad_env_flag[16] = 2;
        assert!(matches!(
            decode_open(&bad_env_flag),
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

        let mut repeated = both_body.to_vec();
        repeated[36..40].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            decode_stepped(&repeated, &ex.shape, &mut step_buf),
            Err(MessageError::Malformed(_))
        ));

        let mut out_of_order = both_body.to_vec();
        out_of_order[32..36].copy_from_slice(&1u32.to_le_bytes());
        out_of_order[36..40].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            decode_stepped(&out_of_order, &ex.shape, &mut step_buf),
            Err(MessageError::Malformed(_))
        ));

        let mut wrong_index = ex.stepped_bytes[HEADER_LEN..].to_vec();
        wrong_index[24] = 1;
        wrong_index[25] = 0;
        assert!(matches!(
            decode_stepped(&wrong_index, &ex.shape, &mut step_buf),
            Err(MessageError::Malformed(_))
        ));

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
        for raw_code in [0u32, 10u32] {
            let mut bad_code = raw_code.to_le_bytes().to_vec();
            bad_code.extend_from_slice(b"oops");
            assert!(matches!(
                decode_failed(&bad_code),
                Err(MessageError::Malformed(_))
            ));
        }

        // Unknown message kind
        for bad_kind in [0u8, 5u8, 128u8, 133u8, 254u8] {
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

        // Open and Failed: up to MAX_OPEN_MESSAGE / MAX_TEXT_MESSAGE
        for (kind, limit) in [
            (MessageKind::Open, MAX_OPEN_MESSAGE),
            (MessageKind::Failed, MAX_TEXT_MESSAGE),
            (MessageKind::Listing, MAX_LISTING_MESSAGE),
            (MessageKind::Opened, MAX_OPENED_MESSAGE),
        ] {
            for s in [None, Some(&shape)] {
                assert!(check(kind, 0, s).is_ok());
                assert!(check(kind, limit, s).is_ok());
                assert!(matches!(
                    check(kind, limit + 1, s),
                    Err(MessageError::Malformed(_))
                ));
            }
        }

        // List: exact 8 bytes
        for s in [None, Some(&shape)] {
            assert!(check(MessageKind::List, 8, s).is_ok());
            assert!(matches!(
                check(MessageKind::List, 7, s),
                Err(MessageError::Malformed(_))
            ));
            assert!(matches!(
                check(MessageKind::List, MAX_TEXT_MESSAGE + 1, s),
                Err(MessageError::Malformed(_))
            ));
        }

        // Reset, Step, Observations, Stepped
        assert!(matches!(
            check(MessageKind::Reset, 1, None),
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

        let obs_len = shape.observations_body_len();
        assert!(matches!(
            check(MessageKind::Observations, obs_len, None),
            Err(MessageError::Malformed(_))
        ));
        assert!(check(MessageKind::Observations, obs_len, Some(&shape)).is_ok());
        assert!(matches!(
            check(MessageKind::Observations, obs_len + 1, Some(&shape)),
            Err(MessageError::Malformed(_))
        ));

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

        let max_count = (u32::MAX as usize - 4) / 26;
        let largest = BatchShape::from_parts(max_count, one_real.clone(), one_discrete).unwrap();
        assert_eq!(largest.env_count(), max_count);
        assert_eq!(largest.largest_reply(), max_count * 26 + 4);
        assert!(largest.largest_reply() <= u32::MAX as usize);
        assert_eq!(
            BatchShape::from_parts(max_count + 1, one_real.clone(), one_discrete),
            None
        );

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
    fn test_wide_actions_count_towards_the_largest_message() {
        let space = ObservationSpace::single("state", Space::Discrete(2));
        let action = ActionSpace::Continuous {
            low: vec![-1.0; 1000],
            high: vec![1.0; 1000],
            labels: vec![],
        };
        let shape = BatchShape::for_spaces(10, &space, &action).unwrap();
        assert!(shape.largest_reply() < 1000);
        assert_eq!(shape.largest_message(), 10 * 1000 * 4);
    }

    #[test]
    fn test_newer_list_is_refused_for_its_version() {
        let mut body = MARKER.to_vec();
        body.extend_from_slice(&(VERSION + 1).to_le_bytes());
        body.extend_from_slice(b"a field added later");
        let header = Header {
            kind: MessageKind::List,
            len: body.len(),
        };
        assert_eq!(header.check_length(None), Ok(()));
        assert_eq!(
            decode_list(&body),
            Err(MessageError::WrongVersion { got: VERSION + 1 })
        );

        let mut long = Vec::new();
        encode_list(&mut long);
        long.push(0);
        assert!(matches!(
            decode_list(&long[HEADER_LEN..]),
            Err(MessageError::Malformed(_))
        ));
    }

    // The encoders refuse these as well, so the messages are written by hand.
    #[test]
    fn test_too_many_received_items_are_rejected() {
        let open_with = |count: u32| {
            let mut body = MARKER.to_vec();
            body.extend_from_slice(&VERSION.to_le_bytes());
            body.extend_from_slice(&1u32.to_le_bytes());
            body.push(b'e');
            body.push(0);
            body.extend_from_slice(&count.to_le_bytes());
            for _ in 0..count {
                body.extend_from_slice(&1u32.to_le_bytes());
                body.extend_from_slice(b"s\0");
            }
            body.extend_from_slice(&1u32.to_le_bytes());
            body.push(0);
            decode_open(&body)
        };
        assert_eq!(open_with(256).unwrap().settings.len(), 256);
        let err = open_with(257).unwrap_err();
        assert!(err.to_string().contains("too many settings"), "{err}");

        let opened_with = |dims: u32| {
            let mut body = Vec::new();
            for value in [1, 1, 1] {
                body.extend_from_slice(&u32::to_le_bytes(value));
            }
            body.extend_from_slice(b"p\x01");
            body.extend_from_slice(&dims.to_le_bytes());
            for _ in 0..dims {
                body.extend_from_slice(&1u32.to_le_bytes());
            }
            for bound in [0, 255] {
                body.extend_from_slice(&1u32.to_le_bytes());
                body.push(bound);
            }
            body.push(0);
            body.extend_from_slice(&2u32.to_le_bytes());
            body.extend_from_slice(&0u32.to_le_bytes());
            decode_opened(&body)
        };
        let part = opened_with(8).unwrap().observation_space.parts.remove(0);
        assert!(matches!(part.space, Space::Byte { shape, .. } if shape == [1; 8]));
        let err = opened_with(9).unwrap_err();
        assert!(err.to_string().contains("too many dimensions"), "{err}");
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
            (7, RefusalCode::UnknownSetting),
            (8, RefusalCode::WrongSettingType),
            (9, RefusalCode::WrongEnvironmentVersion),
        ];
        for (number, code) in codes {
            assert_eq!(refusal_code_to_u32(code), number);
            assert_eq!(refusal_code_from_u32(number), Some(code));
        }
        assert_eq!(refusal_code_from_u32(0), None);
        assert_eq!(refusal_code_from_u32(10), None);
    }

    #[test]
    fn test_long_refusals_are_shortened() {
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
        let valid_bodies: [&[u8]; 10] = [
            &ex.open_bytes[HEADER_LEN..],
            &ex.open_named_bytes[HEADER_LEN..],
            &ex.list_bytes[HEADER_LEN..],
            &ex.opened_bytes[HEADER_LEN..],
            &ex.listing_bytes[HEADER_LEN..],
            &ex.reset_none_bytes[HEADER_LEN..],
            &ex.reset_some_bytes[HEADER_LEN..],
            &ex.step_bytes[HEADER_LEN..],
            &ex.observations_bytes[HEADER_LEN..],
            &ex.stepped_bytes[HEADER_LEN..],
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
            let _ = decode_list(&body);
            let _ = decode_opened(&body);
            let _ = decode_listing(&body);
            let _ = decode_reset(&body);
            let _ = decode_step(&body, &ex.shape, &mut actions);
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
