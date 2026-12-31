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
//! | `Login` | 5 | marker `b"RGYM"` (4 bytes), version `u32`, UTF-8 token filling the rest of the body (at most 512 bytes) |
//! | `Opened` | 129 | env version `u32`, observation space, action space, settings count `u32`, settings (`name`, `Value`) |
//! | `Observations` | 130 | each observation part in order: `Real` as `f32`, `Byte` as `u8`, `Discrete` as `u32` |
//! | `Stepped` | 131 | observations by part, rewards `f32`, terminated flags, truncated flags, number of finished environments `u32`, their indices `u32`, their final observations by part, their returns `f32`, their lengths `u32` |
//! | `Listing` | 132 | environment count `u32`, then for each: name, version `u32`, settings count `u32`, settings (`name`, default `Value`, description) |
//! | `LoggedIn` | 133 | empty |
//! | `Failed` | 255 | refusal code `u32`, then a UTF-8 message filling the rest of the body |
//!
//! # Value encoding
//!
//! Each [`Value`](crate::envs::setting::Value) starts with a one-byte tag:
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
//! | 10 | `Idle` |
//! | 11 | `LoginRequired` |
//! | 12 | `LoginRefused` |
//! | 13 | `UserLimit` |
//!
//! Any other number decodes to `Unknown(number)` and keeps the message.
//!
//! # Stability
//!
//! The marker `b"RGYM"`, the position of the version in `Open`, `List` and `Login`, the layout of
//! `Failed` and the number of each refusal code never change.

mod bytes;
mod description;
mod shape;
mod step;

use std::fmt;

use crate::core::batch::RefusalCode;
use bytes::{Reader, begin_message, finish_message, u32_to_usize};

pub(crate) use description::{
    OpenRequest, OpenedReply, encode_listing, encode_open, encode_opened,
};
pub(super) use description::{
    decode_list, decode_listing, decode_open, decode_opened, encode_list,
};
pub(super) use shape::{ActionBuffer, BatchShape, StepBuffers};
pub(super) use step::{
    decode_observations, decode_reset, decode_step, decode_stepped, encode_observations,
    encode_reset, encode_step, encode_stepped,
};

pub(super) const VERSION: u32 = 7;
pub(super) const HEADER_LEN: usize = 5;
pub(super) const MAX_TOKEN_LEN: usize = 512;
pub(super) const MAX_TEXT_MESSAGE: usize = 64 * 1024;
pub(super) const MAX_OPEN_MESSAGE: usize = 64 * 1024;
pub(crate) const MAX_LISTING_MESSAGE: usize = 1024 * 1024;
pub(super) const MAX_OPENED_MESSAGE: usize = 16 * 1024 * 1024;

pub(super) const MAX_PARTS: usize = 32;
pub(super) const MAX_DIMS: usize = 8;
pub(crate) const MAX_SETTINGS: usize = 256;
pub(crate) const MAX_VALUES: usize = 16 * 1024;
pub(super) const MAX_LISTING_ENVS: usize = 1_024;
pub(crate) const MAX_NAME_LEN: usize = 256;
pub(crate) const MAX_TEXT_LEN: usize = 4 * 1024;
pub(crate) const MAX_LIST_LEN: usize = 64;
pub(crate) const MAX_LIST_DEPTH: usize = 4;

const VERSION_PREFIX_LEN: usize = 8;
const MAX_LOGIN_MESSAGE: usize = VERSION_PREFIX_LEN + MAX_TOKEN_LEN;
const MARKER: &[u8; 4] = b"RGYM";

/// Tag identifying the kind of a wire message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum MessageKind {
    Open = 1,
    Reset = 2,
    Step = 3,
    List = 4,
    Login = 5,
    Opened = 129,
    Observations = 130,
    Stepped = 131,
    Listing = 132,
    LoggedIn = 133,
    Failed = 255,
}

#[cfg(test)]
pub(super) const ANY_KIND: &[MessageKind] = &[
    MessageKind::Open,
    MessageKind::Reset,
    MessageKind::Step,
    MessageKind::List,
    MessageKind::Login,
    MessageKind::Opened,
    MessageKind::Observations,
    MessageKind::Stepped,
    MessageKind::Listing,
    MessageKind::LoggedIn,
    MessageKind::Failed,
];

impl MessageKind {
    fn from_byte(byte: u8) -> Result<Self, MessageError> {
        match byte {
            1 => Ok(MessageKind::Open),
            2 => Ok(MessageKind::Reset),
            3 => Ok(MessageKind::Step),
            4 => Ok(MessageKind::List),
            5 => Ok(MessageKind::Login),
            129 => Ok(MessageKind::Opened),
            130 => Ok(MessageKind::Observations),
            131 => Ok(MessageKind::Stepped),
            132 => Ok(MessageKind::Listing),
            133 => Ok(MessageKind::LoggedIn),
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
                "this server needs a rusty-gym {}.{} client, and yours is from a release with other messages (version {got}, not {VERSION}); install that release of rusty-gym",
                env!("CARGO_PKG_VERSION_MAJOR"),
                env!("CARGO_PKG_VERSION_MINOR"),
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
                if self.len < VERSION_PREFIX_LEN || self.len > MAX_TEXT_MESSAGE {
                    return Err(MessageError::Malformed(
                        "List body has an impossible length; send marker and protocol version",
                    ));
                }
                Ok(())
            }
            MessageKind::Login => {
                if self.len < VERSION_PREFIX_LEN || self.len > MAX_LOGIN_MESSAGE {
                    return Err(MessageError::Malformed(
                        "Login body has an impossible length; send marker, protocol version and token",
                    ));
                }
                Ok(())
            }
            MessageKind::LoggedIn => {
                if self.len != 0 {
                    return Err(MessageError::Malformed(
                        "LoggedIn body must be empty; send no fields",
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

/// Checks the protocol marker and version at the start of a request body.
/// Fails with [`MessageError::Malformed`] if `body` is shorter than 8 bytes or lacks the marker,
/// or with [`MessageError::WrongVersion`] if the version does not match [`VERSION`].
pub(super) fn check_version(body: &[u8]) -> Result<(), MessageError> {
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
    Ok(())
}

/// Encodes a `Login` request carrying `token` into `out`, clearing any previous contents.
/// Panics if `token` exceeds [`MAX_TOKEN_LEN`] bytes.
pub(super) fn encode_login(token: &str, out: &mut Vec<u8>) {
    assert!(
        token.len() <= MAX_TOKEN_LEN,
        "token length ({}) exceeds MAX_TOKEN_LEN ({MAX_TOKEN_LEN})",
        token.len()
    );
    begin_message(out, VERSION_PREFIX_LEN + token.len());
    out.extend_from_slice(MARKER);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(token.as_bytes());
    finish_message(MessageKind::Login, out);
}

/// Decodes a `Login` request body into the token text, verifying length, marker, version and
/// UTF-8 without checking the form of the token.
/// Fails with `WrongVersion` or `Malformed`.
pub(super) fn decode_login(body: &[u8]) -> Result<&str, MessageError> {
    if body.len() > MAX_LOGIN_MESSAGE {
        return Err(MessageError::Malformed(
            "Login body exceeds maximum size; send a shorter token",
        ));
    }
    check_version(body)?;
    std::str::from_utf8(&body[VERSION_PREFIX_LEN..])
        .map_err(|_| MessageError::Malformed("token is not valid UTF-8; send valid UTF-8"))
}

/// Encodes a `LoggedIn` reply into `out`, clearing any previous contents.
pub(super) fn encode_logged_in(out: &mut Vec<u8>) {
    begin_message(out, 0);
    finish_message(MessageKind::LoggedIn, out);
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
        RefusalCode::Idle => 10,
        RefusalCode::LoginRequired => 11,
        RefusalCode::LoginRefused => 12,
        RefusalCode::UserLimit => 13,
        RefusalCode::Unknown(number) => number,
    }
}

fn refusal_code_from_u32(raw: u32) -> RefusalCode {
    match raw {
        1 => RefusalCode::WrongVersion,
        2 => RefusalCode::UnknownEnvironment,
        3 => RefusalCode::InvalidSettings,
        4 => RefusalCode::BatchTooLarge,
        5 => RefusalCode::ServerFull,
        6 => RefusalCode::InvalidRequest,
        7 => RefusalCode::UnknownSetting,
        8 => RefusalCode::WrongSettingType,
        9 => RefusalCode::WrongEnvironmentVersion,
        10 => RefusalCode::Idle,
        11 => RefusalCode::LoginRequired,
        12 => RefusalCode::LoginRefused,
        13 => RefusalCode::UserLimit,
        other => RefusalCode::Unknown(other),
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

/// Encodes a `Failed` reply into `out`, clearing any previous contents.
/// Shortens messages that would exceed [`MAX_TEXT_MESSAGE`] without splitting a UTF-8 character.
pub(super) fn encode_failed(refusal: &Refusal, out: &mut Vec<u8>) {
    let message = truncate_utf8(&refusal.message, MAX_TEXT_MESSAGE - 4);
    begin_message(out, 4 + message.len());
    out.extend_from_slice(&refusal_code_to_u32(refusal.code).to_le_bytes());
    out.extend_from_slice(message.as_bytes());
    finish_message(MessageKind::Failed, out);
}

/// Decodes a `Failed` reply body into a [`Refusal`].
/// Any unrecognised code number decodes to [`RefusalCode::Unknown`] and keeps its message.
/// Fails with `Malformed` if the body is shorter than 4 bytes, exceeds [`MAX_TEXT_MESSAGE`] or
/// contains invalid UTF-8.
pub(super) fn decode_failed(body: &[u8]) -> Result<Refusal, MessageError> {
    if body.len() > MAX_TEXT_MESSAGE {
        return Err(MessageError::Malformed(
            "Failed body exceeds maximum size; send a shorter refusal",
        ));
    }

    let mut reader = Reader::new(body);
    let code = refusal_code_from_u32(reader.read_u32()?);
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
    use crate::core::{
        batch::{Autoreset, BatchStep},
        layout::{Actions, Observations},
        spaces::{ActionSpace, ObservationSpace, Space},
    };
    use crate::envs::{
        registry::{EnvInfo, SettingInfo},
        setting::Value,
    };
    use crate::remote::protocol::shape::{ActionShape, PartShape};

    struct FixedExamples {
        obs_space: ObservationSpace,
        shape: BatchShape,
        open_req: OpenRequest,
        open_bytes: Vec<u8>,
        open_named_req: OpenRequest,
        open_named_bytes: Vec<u8>,
        list_bytes: Vec<u8>,
        login_token: String,
        login_bytes: Vec<u8>,
        logged_in_bytes: Vec<u8>,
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
            7, 0, 0, 0, // version=7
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
            7, 0, 0, 0, // version=7
            4, 0, 0, 0, b'P', b'o', b'n', b'g', // name="Pong"
            0,    // env_version=None
            0, 0, 0, 0, // 0 settings
            4, 0, 0, 0, // count=4
            0, // SameStep
        ];

        let list_bytes = vec![
            8, 0, 0, 0, 4, // header: len=8, kind=List(4)
            b'R', b'G', b'Y', b'M', // marker
            7, 0, 0, 0, // version=7
        ];

        let login_token = "tok".to_string();
        let login_bytes = vec![
            11, 0, 0, 0, 5, // header: len=11, kind=Login(5)
            b'R', b'G', b'Y', b'M', // marker
            7, 0, 0, 0, // version=7
            b't', b'o', b'k', // token
        ];

        let logged_in_bytes = vec![
            0, 0, 0, 0, 133, // header: len=0, kind=LoggedIn(133)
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
            login_token,
            login_bytes,
            logged_in_bytes,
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

    pub(super) fn decode_header_and_body(msg: &[u8]) -> (Header, &[u8]) {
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

        // Login
        encode_login(&ex.login_token, &mut out);
        assert_eq!(out, ex.login_bytes);
        let (header, body) = decode_header_and_body(&ex.login_bytes);
        assert_eq!(header.kind, MessageKind::Login);
        assert_eq!(decode_login(body), Ok(ex.login_token.as_str()));

        // LoggedIn
        encode_logged_in(&mut out);
        assert_eq!(out, ex.logged_in_bytes);
        let (header, body) = decode_header_and_body(&ex.logged_in_bytes);
        assert_eq!(header.kind, MessageKind::LoggedIn);
        assert!(body.is_empty());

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
        let mut obs = ex.shape.part_store();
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
    fn test_every_cut_or_extended_message_is_rejected() {
        let ex = fixed_examples();
        let mut actions = ActionBuffer::new(&ex.shape);
        let mut obs = ex.shape.part_store();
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

        let login_body = &ex.login_bytes[HEADER_LEN..];
        for cut in 0..VERSION_PREFIX_LEN {
            assert!(decode_login(&login_body[..cut]).is_err());
        }
        // An empty token is still a valid Login message because messages ignore token form.
        assert_eq!(decode_login(&login_body[..VERSION_PREFIX_LEN]), Ok(""));
    }

    #[test]
    fn test_invalid_values_are_rejected() {
        let ex = fixed_examples();
        let mut step_buf = StepBuffers::new(&ex.shape);

        // Wrong marker on Open, List and Login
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
        let mut bad_login_marker = ex.login_bytes[HEADER_LEN..].to_vec();
        bad_login_marker[0] = b'X';
        assert!(matches!(
            decode_login(&bad_login_marker),
            Err(MessageError::Malformed(_))
        ));

        // Wrong version on Open, List and Login
        let mut bad_version = Vec::new();
        bad_version.extend_from_slice(MARKER);
        bad_version.extend_from_slice(&99u32.to_le_bytes());
        assert_eq!(
            decode_list(&bad_version),
            Err(MessageError::WrongVersion { got: 99 })
        );
        assert_eq!(
            decode_login(&bad_version),
            Err(MessageError::WrongVersion { got: 99 })
        );
        bad_version.extend_from_slice(&[0xff, 0xfe, 0x01]);
        assert_eq!(
            decode_open(&bad_version),
            Err(MessageError::WrongVersion { got: 99 })
        );

        // Non-UTF-8 token on Login
        let mut bad_login_utf8 = Vec::new();
        bad_login_utf8.extend_from_slice(MARKER);
        bad_login_utf8.extend_from_slice(&VERSION.to_le_bytes());
        bad_login_utf8.extend_from_slice(&[0xff, 0xfe]);
        assert!(matches!(
            decode_login(&bad_login_utf8),
            Err(MessageError::Malformed(_))
        ));

        // Hand-written Login exceeding MAX_TOKEN_LEN
        let mut long_login = Vec::new();
        long_login.extend_from_slice(MARKER);
        long_login.extend_from_slice(&VERSION.to_le_bytes());
        long_login.extend(std::iter::repeat_n(b'a', MAX_TOKEN_LEN));
        assert_eq!(decode_login(&long_login).unwrap().len(), MAX_TOKEN_LEN);
        long_login.push(b'a');
        assert!(matches!(
            decode_login(&long_login),
            Err(MessageError::Malformed(_))
        ));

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

        // Unknown message kind
        for bad_kind in [0u8, 6u8, 128u8, 134u8, 254u8] {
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

        // List: at least 8 bytes, at most MAX_TEXT_MESSAGE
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

        // Login: 8..=8 + MAX_TOKEN_LEN bytes; LoggedIn: empty
        for s in [None, Some(&shape)] {
            assert!(check(MessageKind::Login, VERSION_PREFIX_LEN, s).is_ok());
            assert!(check(MessageKind::Login, MAX_LOGIN_MESSAGE, s).is_ok());
            assert!(matches!(
                check(MessageKind::Login, VERSION_PREFIX_LEN - 1, s),
                Err(MessageError::Malformed(_))
            ));
            assert!(matches!(
                check(MessageKind::Login, MAX_LOGIN_MESSAGE + 1, s),
                Err(MessageError::Malformed(_))
            ));
            assert!(check(MessageKind::LoggedIn, 0, s).is_ok());
            assert!(matches!(
                check(MessageKind::LoggedIn, 1, s),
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
            (10, RefusalCode::Idle),
            (11, RefusalCode::LoginRequired),
            (12, RefusalCode::LoginRefused),
            (13, RefusalCode::UserLimit),
        ];
        let mut wire = Vec::new();
        for (number, code) in codes {
            assert_eq!(refusal_code_to_u32(code), number);
            assert_eq!(refusal_code_from_u32(number), code);
            let refusal = Refusal {
                code,
                message: format!("code {number}"),
            };
            encode_failed(&refusal, &mut wire);
            let (header, body) = decode_header_and_body(&wire);
            assert_eq!(header.kind, MessageKind::Failed);
            assert_eq!(decode_failed(body).unwrap(), refusal);
        }
        for unknown in [0u32, 14, 999, u32::MAX] {
            let refusal = Refusal {
                code: RefusalCode::Unknown(unknown),
                message: format!("future reason {unknown}"),
            };
            assert_eq!(refusal_code_to_u32(refusal.code), unknown);
            assert_eq!(
                refusal_code_from_u32(unknown),
                RefusalCode::Unknown(unknown)
            );
            encode_failed(&refusal, &mut wire);
            let (header, body) = decode_header_and_body(&wire);
            assert_eq!(header.kind, MessageKind::Failed);
            assert_eq!(decode_failed(body).unwrap(), refusal);
        }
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
        let valid_bodies: [&[u8]; 11] = [
            &ex.open_bytes[HEADER_LEN..],
            &ex.open_named_bytes[HEADER_LEN..],
            &ex.list_bytes[HEADER_LEN..],
            &ex.login_bytes[HEADER_LEN..],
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
        let mut obs = ex.shape.part_store();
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
            let _ = decode_login(&body);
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
        assert!(version_text.contains(concat!(
            "rusty-gym ",
            env!("CARGO_PKG_VERSION_MAJOR"),
            ".",
            env!("CARGO_PKG_VERSION_MINOR"),
            " client"
        )));
        assert!(version_text.contains('9'));
        assert!(version_text.contains(&VERSION.to_string()));
    }
}
