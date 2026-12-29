//! Messages that reset and step an open batch: `Reset`, `Step`, `Observations` and `Stepped`.

use crate::core::{
    batch::BatchStep,
    layout::{Actions, Observations, PartData},
};
use crate::remote::protocol::{
    MessageError, MessageKind,
    bytes::{
        Reader, begin_message, finish_message, read_f32_slice, read_u32_slice, u32_to_usize,
        usize_to_u32, write_f32_slice, write_u32_slice,
    },
    shape::{
        ActionBuffer, ActionShape, BatchShape, PartBuffer, PartBuffers, PartShape, StepBuffers,
    },
};

/// Encodes a `Reset` request into `out`, clearing any previous contents.
pub(in crate::remote) fn encode_reset(seed: Option<u64>, out: &mut Vec<u8>) {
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

/// Decodes a `Reset` request body into an optional seed.
/// Fails with `Malformed` if the flag is not 0 or 1 or the body length does not match.
pub(in crate::remote) fn decode_reset(body: &[u8]) -> Result<Option<u64>, MessageError> {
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

/// Encodes a `Step` request into `out`, clearing any previous contents.
/// Panics if the resulting body length does not fit in a `u32`.
pub(in crate::remote) fn encode_step(actions: Actions<'_>, out: &mut Vec<u8>) {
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

/// Decodes a `Step` request body into `actions`, reusing its allocation.
/// Does not check whether actions are in range or finite. On error, the contents of `actions` are
/// unspecified.
/// Fails with `Malformed` if the body length does not match `shape`.
pub(in crate::remote) fn decode_step(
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

/// Encodes an `Observations` reply into `out`, clearing any previous contents.
/// Panics if the resulting body length does not fit in a `u32`.
pub(in crate::remote) fn encode_observations(observations: Observations<'_>, out: &mut Vec<u8>) {
    begin_message(out, parts_byte_len(observations));
    write_parts(observations, out);
    finish_message(MessageKind::Observations, out);
}

/// Decodes an `Observations` reply body into `observations`, reusing its allocations.
/// On error, the contents of `observations` are unspecified.
/// Fails with `Malformed` if the body length does not match `shape` or a discrete value is not
/// below its limit.
pub(in crate::remote) fn decode_observations(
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

/// Encodes a `Stepped` reply into `out`, clearing any previous contents.
/// Panics if `final_indices.len()`, any final index, or the resulting body length does not fit
/// in a `u32`.
pub(in crate::remote) fn encode_stepped(step: &BatchStep<'_>, out: &mut Vec<u8>) {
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

/// Decodes a `Stepped` reply body into `buffers`, reusing their allocations.
/// Requires every flag to be 0 or 1, every discrete observation to be below its limit, and the
/// finished indices to match the finished flags in ascending order. On error, the contents of
/// `buffers` are unspecified.
/// Fails with `Malformed` if the body length, flags, discrete values or finished indices are
/// invalid.
pub(in crate::remote) fn decode_stepped(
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

fn read_discrete_slice(bytes: &[u8], limit: u32, out: &mut Vec<u32>) -> Result<(), MessageError> {
    read_u32_slice(bytes, out);
    if out.iter().any(|&value| value >= limit) {
        return Err(MessageError::Malformed(
            "discrete observation value is outside its space; send values below the limit",
        ));
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        batch::Autoreset,
        spaces::{ActionSpace, ObservationSpace, Space},
    };
    use crate::envs::{
        cartpole::CartPoleConfig, gridworld::GridWorldConfig, pong::PongConfig, spec::BatchSpec,
    };
    use crate::remote::protocol::tests::decode_header_and_body;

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
}
