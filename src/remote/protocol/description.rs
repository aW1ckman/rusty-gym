//! Messages that describe environments: `List`, `Listing`, `Open` and `Opened`.

use crate::core::{
    batch::Autoreset,
    spaces::{ActionSpace, ObservationSpace, Part, Space},
};
use crate::envs::{
    registry::{EnvInfo, SettingInfo},
    setting::Value,
};
use crate::remote::protocol::{
    HEADER_LEN, LIST_BODY_LEN, MARKER, MAX_DIMS, MAX_LIST_DEPTH, MAX_LIST_LEN, MAX_LISTING_ENVS,
    MAX_LISTING_MESSAGE, MAX_NAME_LEN, MAX_OPEN_MESSAGE, MAX_OPENED_MESSAGE, MAX_PARTS,
    MAX_SETTINGS, MAX_TEXT_LEN, MAX_VALUES, MessageError, MessageKind, VERSION,
    bytes::{
        Reader, begin_message, checked_u32, finish_message, read_f32_slice, u32_to_usize,
        write_f32_slice,
    },
};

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

    fn write_value(
        &mut self,
        value: &Value,
        depth: usize,
        values: &mut usize,
    ) -> Result<(), MessageError> {
        if *values >= MAX_VALUES {
            return Err(MessageError::Malformed(
                "settings hold too many values; use at most 16384",
            ));
        }
        *values += 1;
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
                    self.write_value(item, depth + 1, values)?;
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
        let mut values = 0;
        for (name, value) in settings {
            self.write_name(name)?;
            self.write_value(value, 0, &mut values)?;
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

impl Reader<'_> {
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

    fn read_value(&mut self, depth: usize, values: &mut usize) -> Result<Value, MessageError> {
        if *values >= MAX_VALUES {
            return Err(MessageError::Malformed(
                "settings hold too many values; send at most 16384",
            ));
        }
        *values += 1;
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
                if len > MAX_VALUES - *values {
                    return Err(MessageError::Malformed(
                        "settings hold too many values; send at most 16384",
                    ));
                }
                let mut items = Vec::with_capacity(len);
                for _ in 0..len {
                    items.push(self.read_value(depth + 1, values)?);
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
        let mut values = 0;
        for _ in 0..count {
            let name = self.read_name()?;
            let value = self.read_value(0, &mut values)?;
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
}

/// Encodes a `List` request into `out`, clearing any previous contents.
pub(in crate::remote) fn encode_list(out: &mut Vec<u8>) {
    begin_message(out, LIST_BODY_LEN);
    out.extend_from_slice(MARKER);
    out.extend_from_slice(&VERSION.to_le_bytes());
    finish_message(MessageKind::List, out);
}

/// Decodes a `List` request body, verifying marker and protocol version.
/// Fails with `WrongVersion` or `Malformed`.
pub(in crate::remote) fn decode_list(body: &[u8]) -> Result<(), MessageError> {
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

/// Decodes an `Open` request body into an [`OpenRequest`].
/// Checks the marker and version before reading any other fields, and enforces protocol limits
/// without validating environment names, versions or setting rules.
/// Fails with `WrongVersion` or `Malformed`.
pub(in crate::remote) fn decode_open(body: &[u8]) -> Result<OpenRequest, MessageError> {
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

/// Decodes an `Opened` reply body into an [`OpenedReply`].
/// Validates both spaces and enforces every protocol limit before allocating.
/// Fails with `Malformed` if any field is invalid or out of bounds.
pub(in crate::remote) fn decode_opened(body: &[u8]) -> Result<OpenedReply, MessageError> {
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
        let mut values = 0;
        for setting in &env.settings {
            writer.write_name(&setting.name)?;
            writer.write_value(&setting.default, 0, &mut values)?;
            writer.write_text(&setting.description)?;
        }
    }
    writer.finish(MessageKind::Listing);
    Ok(())
}

/// Decodes a `Listing` reply body into a list of [`EnvInfo`].
/// Enforces every protocol limit before allocating.
/// Fails with `Malformed` if any field is invalid or out of bounds.
pub(in crate::remote) fn decode_listing(body: &[u8]) -> Result<Vec<EnvInfo>, MessageError> {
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
        let mut values = 0;
        for _ in 0..setting_count {
            let setting_name = reader.read_name()?;
            let default = reader.read_value(0, &mut values)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envs::registry::Registry;
    use crate::remote::protocol::{Header, tests::decode_header_and_body};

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

    fn settings_with_values(mut remaining: usize) -> Vec<(String, Value)> {
        let leaf_list = Value::List(vec![Value::None; MAX_LIST_LEN]);
        let two_level = Value::List(vec![leaf_list.clone(); MAX_LIST_LEN]);
        let two_level_values = 1 + MAX_LIST_LEN * (1 + MAX_LIST_LEN);
        let one_level_values = 1 + MAX_LIST_LEN;

        let mut settings = Vec::new();
        let mut idx = 0usize;
        while remaining >= two_level_values {
            settings.push((format!("a{idx}"), two_level.clone()));
            remaining -= two_level_values;
            idx += 1;
        }
        while remaining >= one_level_values {
            settings.push((format!("b{idx}"), leaf_list.clone()));
            remaining -= one_level_values;
            idx += 1;
        }
        if remaining >= 2 {
            settings.push((
                format!("c{idx}"),
                Value::List(vec![Value::None; remaining - 1]),
            ));
            remaining = 0;
            idx += 1;
        }
        if remaining == 1 {
            settings.push((format!("d{idx}"), Value::None));
        }
        settings
    }

    fn write_raw_value(out: &mut Vec<u8>, value: &Value) {
        match value {
            Value::None => out.push(0),
            Value::List(items) => {
                out.push(5);
                out.extend_from_slice(&(items.len() as u32).to_le_bytes());
                for item in items {
                    write_raw_value(out, item);
                }
            }
            _ => unreachable!("test only uses None and List"),
        }
    }

    #[test]
    fn test_value_count_limit_is_exact() {
        let ok_settings = settings_with_values(MAX_VALUES);
        let bad_settings = settings_with_values(MAX_VALUES + 1);
        let mut wire = Vec::new();

        // Open: MAX_VALUES passes, MAX_VALUES + 1 fails both encoding and hand-written decoding.
        let ok_open = OpenRequest {
            name: "E".to_string(),
            env_version: None,
            settings: ok_settings.clone(),
            count: 1,
            autoreset: Autoreset::SameStep,
        };
        encode_open(&ok_open, &mut wire).unwrap();
        assert_eq!(decode_open(&wire[HEADER_LEN..]).unwrap(), ok_open);

        let bad_open = OpenRequest {
            settings: bad_settings.clone(),
            ..ok_open
        };
        assert!(encode_open(&bad_open, &mut wire).is_err());

        let mut raw_open = MARKER.to_vec();
        raw_open.extend_from_slice(&VERSION.to_le_bytes());
        raw_open.extend_from_slice(&1u32.to_le_bytes());
        raw_open.push(b'E');
        raw_open.push(0);
        raw_open.extend_from_slice(&(bad_settings.len() as u32).to_le_bytes());
        for (name, value) in &bad_settings {
            raw_open.extend_from_slice(&(name.len() as u32).to_le_bytes());
            raw_open.extend_from_slice(name.as_bytes());
            write_raw_value(&mut raw_open, value);
        }
        raw_open.extend_from_slice(&1u32.to_le_bytes());
        raw_open.push(0);
        assert!(decode_open(&raw_open).is_err());

        // Opened: MAX_VALUES passes, MAX_VALUES + 1 fails both encoding and hand-written decoding.
        let ok_opened = OpenedReply {
            env_version: 1,
            observation_space: ObservationSpace::single("s", Space::Discrete(2)),
            action_space: ActionSpace::Discrete(2),
            settings: ok_settings.clone(),
        };
        encode_opened(&ok_opened, &mut wire).unwrap();
        assert_eq!(decode_opened(&wire[HEADER_LEN..]).unwrap(), ok_opened);

        let bad_opened = OpenedReply {
            settings: bad_settings.clone(),
            ..ok_opened
        };
        assert!(encode_opened(&bad_opened, &mut wire).is_err());

        let mut raw_opened = Vec::new();
        raw_opened.extend_from_slice(&1u32.to_le_bytes()); // env_version
        raw_opened.extend_from_slice(&1u32.to_le_bytes()); // 1 part
        raw_opened.extend_from_slice(&1u32.to_le_bytes());
        raw_opened.push(b's');
        raw_opened.push(2); // Discrete
        raw_opened.extend_from_slice(&2u32.to_le_bytes());
        raw_opened.push(0); // ActionSpace::Discrete
        raw_opened.extend_from_slice(&2u32.to_le_bytes());
        raw_opened.extend_from_slice(&(bad_settings.len() as u32).to_le_bytes());
        for (name, value) in &bad_settings {
            raw_opened.extend_from_slice(&(name.len() as u32).to_le_bytes());
            raw_opened.extend_from_slice(name.as_bytes());
            write_raw_value(&mut raw_opened, value);
        }
        assert!(decode_opened(&raw_opened).is_err());

        // Listing: limit applies per environment, so two environments at MAX_VALUES both pass.
        let to_setting_infos = |settings: &[(String, Value)]| -> Vec<SettingInfo> {
            settings
                .iter()
                .map(|(name, default)| SettingInfo {
                    name: name.clone(),
                    default: default.clone(),
                    description: String::new(),
                })
                .collect()
        };
        let ok_listing = vec![
            EnvInfo {
                name: "A".to_string(),
                version: 1,
                settings: to_setting_infos(&ok_settings),
            },
            EnvInfo {
                name: "B".to_string(),
                version: 1,
                settings: to_setting_infos(&ok_settings),
            },
        ];
        encode_listing(&ok_listing, &mut wire).unwrap();
        assert_eq!(decode_listing(&wire[HEADER_LEN..]).unwrap(), ok_listing);

        let bad_listing = vec![EnvInfo {
            name: "A".to_string(),
            version: 1,
            settings: to_setting_infos(&bad_settings),
        }];
        assert!(encode_listing(&bad_listing, &mut wire).is_err());

        let mut raw_listing = Vec::new();
        raw_listing.extend_from_slice(&1u32.to_le_bytes()); // 1 env
        raw_listing.extend_from_slice(&1u32.to_le_bytes());
        raw_listing.push(b'A');
        raw_listing.extend_from_slice(&1u32.to_le_bytes()); // version
        raw_listing.extend_from_slice(&(bad_settings.len() as u32).to_le_bytes());
        for (name, value) in &bad_settings {
            raw_listing.extend_from_slice(&(name.len() as u32).to_le_bytes());
            raw_listing.extend_from_slice(name.as_bytes());
            write_raw_value(&mut raw_listing, value);
            raw_listing.extend_from_slice(&0u32.to_le_bytes()); // empty description
        }
        assert!(decode_listing(&raw_listing).is_err());
    }
}
