//! Works out the sizes of a batch's messages, and holds what they are decoded into.

use crate::core::{
    batch::BatchStep,
    layout::{Actions, DynamicStore, Observations, PartKind},
    spaces::{ActionSpace, ObservationSpace, Space},
};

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
pub(in crate::remote) struct BatchShape {
    pub(super) env_count: usize,
    pub(super) parts: Vec<PartShape>,
    pub(super) action: ActionShape,
    pub(super) obs_row_bytes: usize,
}

/// Reusable buffer that owns the decoded actions of a `Step` request on the server.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::remote) enum ActionBuffer {
    Discrete(Vec<u32>),
    Continuous(Vec<f32>),
}

impl ActionBuffer {
    /// Allocates an action buffer matching `shape`.
    pub(in crate::remote) fn new(shape: &BatchShape) -> Self {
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
    pub(in crate::remote) fn as_actions(&self) -> Actions<'_> {
        match self {
            ActionBuffer::Discrete(values) => Actions::Discrete(values),
            ActionBuffer::Continuous(values) => Actions::Continuous(values),
        }
    }
}

/// Reusable buffers that own the decoded fields of a `Stepped` message.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::remote) struct StepBuffers {
    pub(super) observations: DynamicStore,
    pub(super) rewards: Vec<f32>,
    pub(super) terminated: Vec<bool>,
    pub(super) truncated: Vec<bool>,
    pub(super) final_indices: Vec<usize>,
    pub(super) final_observations: DynamicStore,
    pub(super) final_returns: Vec<f32>,
    pub(super) final_lengths: Vec<u32>,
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
    pub(in crate::remote) fn for_spaces(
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

    /// Creates empty observation storage with no capacity for the parts in this shape.
    pub(in crate::remote) fn part_store(&self) -> DynamicStore {
        DynamicStore::with_capacity(
            0,
            self.parts.iter().map(|&part| match part {
                PartShape::Real { len } => PartKind::Real(len),
                PartShape::Byte { len } => PartKind::Byte(len),
                PartShape::Discrete { .. } => PartKind::Discrete,
            }),
        )
    }

    /// Returns the number of environments in the batch.
    pub(in crate::remote) fn env_count(&self) -> usize {
        self.env_count
    }

    /// Returns the body size in bytes of the largest message for this batch, in either direction.
    /// A `Step` can be larger than any reply, because one continuous action holds many values.
    pub(in crate::remote) fn largest_message(&self) -> usize {
        self.largest_reply().max(self.step_body_len())
    }

    /// Returns the body size in bytes of the largest request for an open batch (`Reset` or `Step`).
    pub(in crate::remote) fn largest_request(&self) -> usize {
        // A seeded `Reset` body is 9 bytes, which can be larger than a 1-env discrete `Step`.
        self.step_body_len().max(9)
    }

    /// Returns the bytes held by an [`ActionBuffer`] for this batch.
    pub(in crate::remote) fn action_buffer_bytes(&self) -> usize {
        self.step_body_len()
    }

    /// Returns the body size in bytes of a `Stepped` message when every environment finished.
    pub(in crate::remote) fn largest_reply(&self) -> usize {
        self.env_count * (self.obs_row_bytes * 2 + 18) + 4
    }

    pub(super) fn min_stepped_len(&self) -> usize {
        self.env_count * (self.obs_row_bytes + 6) + 4
    }

    pub(super) fn step_body_len(&self) -> usize {
        match self.action {
            ActionShape::Discrete { .. } => self.env_count * 4,
            ActionShape::Continuous { len } => self.env_count * len * 4,
        }
    }

    pub(super) fn observations_body_len(&self) -> usize {
        self.env_count * self.obs_row_bytes
    }
}

impl StepBuffers {
    /// Creates empty step buffers with no capacity for `shape`.
    pub(in crate::remote) fn new(shape: &BatchShape) -> Self {
        StepBuffers {
            observations: shape.part_store(),
            rewards: Vec::new(),
            terminated: Vec::new(),
            truncated: Vec::new(),
            final_indices: Vec::new(),
            final_observations: shape.part_store(),
            final_returns: Vec::new(),
            final_lengths: Vec::new(),
        }
    }

    /// Borrows the decoded step fields as a [`BatchStep`].
    pub(in crate::remote) fn as_step<'a>(
        &'a self,
        observation_space: &'a ObservationSpace,
    ) -> BatchStep<'a> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::layout::PartVecMut;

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

    // A client makes these from what a server describes, before any observation has arrived.
    #[test]
    fn test_client_buffers_start_without_memory() {
        let space = ObservationSpace::new([
            (
                "image",
                Space::Byte {
                    shape: vec![100],
                    low: vec![0],
                    high: vec![255],
                },
            ),
            ("direction", Space::Discrete(4)),
        ]);
        let shape = BatchShape::for_spaces(10, &space, &ActionSpace::Discrete(2)).unwrap();
        let mut buffers = StepBuffers::new(&shape);
        for store in [
            &mut shape.part_store(),
            &mut buffers.observations,
            &mut buffers.final_observations,
        ] {
            for part in store.parts_mut() {
                let capacity = match part {
                    PartVecMut::Real(values) => values.capacity(),
                    PartVecMut::Byte(values) => values.capacity(),
                    PartVecMut::Discrete(values) => values.capacity(),
                };
                assert_eq!(capacity, 0);
            }
        }
        assert_eq!(buffers.rewards.capacity(), 0);
    }
}
