//! Reads and writes the numbers and slices that every message is made of.

use crate::remote::protocol::{HEADER_LEN, MessageError, MessageKind};

pub(super) fn usize_to_u32(value: usize, what: &str) -> u32 {
    u32::try_from(value).unwrap_or_else(|_| panic!("{what} ({value}) does not fit in a u32"))
}

pub(super) fn checked_u32(value: usize) -> Result<u32, MessageError> {
    u32::try_from(value)
        .map_err(|_| MessageError::Malformed("number does not fit in u32; use a smaller value"))
}

pub(super) fn u32_to_usize(value: u32) -> Result<usize, MessageError> {
    usize::try_from(value)
        .map_err(|_| MessageError::Malformed("number does not fit in usize; use a smaller value"))
}

pub(super) fn begin_message(out: &mut Vec<u8>, expected_body_len: usize) {
    out.clear();
    out.reserve(HEADER_LEN + expected_body_len);
    out.extend_from_slice(&[0u8; HEADER_LEN]);
}

pub(super) fn finish_message(kind: MessageKind, out: &mut [u8]) {
    let body_len = usize_to_u32(out.len() - HEADER_LEN, "message body length");
    out[0..4].copy_from_slice(&body_len.to_le_bytes());
    out[4] = kind as u8;
}

pub(super) struct Reader<'a> {
    pub(super) bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Reader { bytes }
    }

    pub(super) fn remaining(&self) -> usize {
        self.bytes.len()
    }

    pub(super) fn take(&mut self, len: usize) -> Result<&'a [u8], MessageError> {
        let (head, rest) = self
            .bytes
            .split_at_checked(len)
            .ok_or(MessageError::Malformed(
                "message ended before all fields were read; send a complete message",
            ))?;
        self.bytes = rest;
        Ok(head)
    }

    pub(super) fn read_u8(&mut self) -> Result<u8, MessageError> {
        Ok(self.take(1)?[0])
    }

    pub(super) fn read_u32(&mut self) -> Result<u32, MessageError> {
        let bytes: [u8; 4] = self.take(4)?.try_into().unwrap();
        Ok(u32::from_le_bytes(bytes))
    }

    pub(super) fn read_u64(&mut self) -> Result<u64, MessageError> {
        let bytes: [u8; 8] = self.take(8)?.try_into().unwrap();
        Ok(u64::from_le_bytes(bytes))
    }

    pub(super) fn read_i64(&mut self) -> Result<i64, MessageError> {
        let bytes: [u8; 8] = self.take(8)?.try_into().unwrap();
        Ok(i64::from_le_bytes(bytes))
    }

    pub(super) fn read_f32(&mut self) -> Result<f32, MessageError> {
        let bytes: [u8; 4] = self.take(4)?.try_into().unwrap();
        Ok(f32::from_le_bytes(bytes))
    }

    pub(super) fn finish(self) -> Result<(), MessageError> {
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

pub(super) fn write_f32_slice(values: &[f32], out: &mut Vec<u8>) {
    let start = out.len();
    out.resize(start + values.len() * 4, 0);
    for (chunk, value) in out[start..].as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *chunk = value.to_le_bytes();
    }
}

pub(super) fn read_f32_slice(bytes: &[u8], out: &mut Vec<f32>) {
    out.clear();
    out.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk)),
    );
}

pub(super) fn write_u32_slice(values: &[u32], out: &mut Vec<u8>) {
    let start = out.len();
    out.resize(start + values.len() * 4, 0);
    for (chunk, value) in out[start..].as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *chunk = value.to_le_bytes();
    }
}

pub(super) fn read_u32_slice(bytes: &[u8], out: &mut Vec<u32>) {
    out.clear();
    out.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| u32::from_le_bytes(chunk)),
    );
}
