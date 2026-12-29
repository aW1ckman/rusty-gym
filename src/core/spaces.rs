use std::fmt;

/// A space that an environment cannot use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceError {
    pub part: String,
    pub rule: &'static str,
}

impl fmt::Display for SpaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} must {}", self.part, self.rule)
    }
}

impl std::error::Error for SpaceError {}

/// What one part of an observation holds.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Space {
    /// `low` and `high` hold one bound for the whole part, or one for each value.
    Real {
        shape: Vec<usize>,
        low: Vec<f32>,
        high: Vec<f32>,
        labels: Vec<String>,
    },
    /// `low` and `high` hold one bound for the whole part, or one for each value.
    Byte {
        shape: Vec<usize>,
        low: Vec<u8>,
        high: Vec<u8>,
    },
    /// One whole number below the limit.
    Discrete(u32),
}

impl Space {
    /// Returns the number of values this part holds for one observation.
    pub fn len(&self) -> usize {
        match self {
            Space::Real { shape, .. } | Space::Byte { shape, .. } => {
                shape.iter().copied().product()
            }
            Space::Discrete(_) => 1,
        }
    }

    /// Returns whether this part holds no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Checks that this space has a valid shape, valid bounds and valid labels.
    /// Fails with a [`SpaceError`] naming `part` and the rule that is broken.
    pub fn validate(&self, part: &str) -> Result<(), SpaceError> {
        match self {
            Space::Real {
                shape,
                low,
                high,
                labels,
            } => {
                let len = checked_shape_len(shape, part)?;
                check_bound_counts(low.len(), high.len(), len, part)?;
                for (&lo, &hi) in low.iter().zip(high) {
                    if lo.is_nan() || hi.is_nan() || lo > hi {
                        return Err(SpaceError {
                            part: part.to_string(),
                            rule: "have every low bound at most its high bound and not NaN",
                        });
                    }
                }
                if !labels.is_empty() && labels.len() != len {
                    return Err(SpaceError {
                        part: part.to_string(),
                        rule: "have no labels or one for each value",
                    });
                }
                Ok(())
            }
            Space::Byte { shape, low, high } => {
                let len = checked_shape_len(shape, part)?;
                check_bound_counts(low.len(), high.len(), len, part)?;
                for (&lo, &hi) in low.iter().zip(high) {
                    if lo > hi {
                        return Err(SpaceError {
                            part: part.to_string(),
                            rule: "have every low bound at most its high bound",
                        });
                    }
                }
                Ok(())
            }
            Space::Discrete(limit) => {
                if *limit == 0 {
                    return Err(SpaceError {
                        part: part.to_string(),
                        rule: "have a limit of at least 1",
                    });
                }
                Ok(())
            }
        }
    }
}

/// One named part of an [`ObservationSpace`].
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub name: String,
    pub space: Space,
}

/// Description of every named part of an environment's observation.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservationSpace {
    pub parts: Vec<Part>,
}

impl ObservationSpace {
    /// Creates an observation space with a single named part.
    pub fn single(name: &str, space: Space) -> Self {
        ObservationSpace {
            parts: vec![Part {
                name: name.to_string(),
                space,
            }],
        }
    }

    /// Creates an observation space from `(name, space)` pairs in order.
    pub fn new(parts: impl IntoIterator<Item = (&'static str, Space)>) -> Self {
        ObservationSpace {
            parts: parts
                .into_iter()
                .map(|(name, space)| Part {
                    name: name.to_string(),
                    space,
                })
                .collect(),
        }
    }

    /// Checks that every part has a valid, unique name and a valid space.
    /// Fails if there are no parts, a name is empty or repeated, a part has no values, bounds have
    /// the wrong number of values, a low bound is above its high bound or is NaN, or labels are
    /// given but not one for each value. Shape products must not overflow.
    pub fn validate(&self) -> Result<(), SpaceError> {
        if self.parts.is_empty() {
            return Err(SpaceError {
                part: "observation space".to_string(),
                rule: "have at least one part",
            });
        }
        for (index, part) in self.parts.iter().enumerate() {
            if part.name.is_empty() {
                return Err(SpaceError {
                    part: format!("part {index}"),
                    rule: "have a non-empty name",
                });
            }
            if self.parts[..index]
                .iter()
                .any(|earlier| earlier.name == part.name)
            {
                return Err(SpaceError {
                    part: part.name.clone(),
                    rule: "have a unique name",
                });
            }
            part.space.validate(&part.name)?;
        }
        Ok(())
    }
}

/// Description of the actions an environment accepts.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ActionSpace {
    /// One whole number below the limit.
    Discrete(u32),
    /// One bound for each value of the action.
    Continuous {
        low: Vec<f32>,
        high: Vec<f32>,
        labels: Vec<String>,
    },
}

impl ActionSpace {
    /// Returns the number of values in one action, or 1 for a discrete space.
    pub fn len(&self) -> usize {
        match self {
            ActionSpace::Discrete(_) => 1,
            ActionSpace::Continuous { low, .. } => low.len(),
        }
    }

    /// Returns whether the space holds no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Checks that the action space has at least one valid action, matching bounds and valid labels.
    /// Fails with a [`SpaceError`] naming the rule that is broken.
    pub fn validate(&self) -> Result<(), SpaceError> {
        match self {
            ActionSpace::Discrete(limit) => {
                if *limit == 0 {
                    return Err(SpaceError {
                        part: "action".to_string(),
                        rule: "have a limit of at least 1",
                    });
                }
                Ok(())
            }
            ActionSpace::Continuous { low, high, labels } => {
                if low.is_empty() {
                    return Err(SpaceError {
                        part: "action".to_string(),
                        rule: "have at least one value",
                    });
                }
                if low.len() != high.len() {
                    return Err(SpaceError {
                        part: "action".to_string(),
                        rule: "have the same number of low and high bounds",
                    });
                }
                for (&lo, &hi) in low.iter().zip(high) {
                    if lo.is_nan() || hi.is_nan() || lo > hi {
                        return Err(SpaceError {
                            part: "action".to_string(),
                            rule: "have every low bound at most its high bound and not NaN",
                        });
                    }
                }
                if !labels.is_empty() && labels.len() != low.len() {
                    return Err(SpaceError {
                        part: "action".to_string(),
                        rule: "have no labels or one for each value",
                    });
                }
                Ok(())
            }
        }
    }
}

fn checked_shape_len(shape: &[usize], part: &str) -> Result<usize, SpaceError> {
    let mut len: usize = 1;
    for &dim in shape {
        if dim == 0 {
            return Err(SpaceError {
                part: part.to_string(),
                rule: "have at least one value",
            });
        }
        len = len.checked_mul(dim).ok_or_else(|| SpaceError {
            part: part.to_string(),
            rule: "have a shape product that fits in usize",
        })?;
    }
    Ok(len)
}

fn check_bound_counts(
    low_len: usize,
    high_len: usize,
    value_len: usize,
    part: &str,
) -> Result<(), SpaceError> {
    if low_len != high_len || (low_len != 1 && low_len != value_len) {
        return Err(SpaceError {
            part: part.to_string(),
            rule: "have one bound or one for each value in both low and high",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_space_error_display() {
        let err = SpaceError {
            part: "image".to_string(),
            rule: "have at least one value",
        };
        assert_eq!(err.to_string(), "image must have at least one value");
    }

    #[test]
    fn test_valid_spaces_pass() {
        let obs = ObservationSpace::new([
            (
                "image",
                Space::Byte {
                    shape: vec![7, 7, 3],
                    low: vec![0],
                    high: vec![255],
                },
            ),
            ("direction", Space::Discrete(4)),
            (
                "state",
                Space::Real {
                    shape: vec![2],
                    low: vec![-f32::INFINITY, -1.0],
                    high: vec![f32::INFINITY, 1.0],
                    labels: vec!["x".to_string(), "y".to_string()],
                },
            ),
            (
                "scalar",
                Space::Real {
                    shape: vec![],
                    low: vec![0.0],
                    high: vec![0.0],
                    labels: vec![],
                },
            ),
        ]);
        assert_eq!(obs.validate(), Ok(()));
        assert_eq!(obs.parts[0].space.len(), 147);
        assert_eq!(obs.parts[1].space.len(), 1);
        assert_eq!(obs.parts[2].space.len(), 2);
        assert_eq!(obs.parts[3].space.len(), 1);

        assert_eq!(ActionSpace::Discrete(3).len(), 1);
        assert_eq!(ActionSpace::Discrete(3).validate(), Ok(()));

        let continuous = ActionSpace::Continuous {
            low: vec![-2.0, -1.0],
            high: vec![2.0, 1.0],
            labels: vec!["torque".to_string(), "brake".to_string()],
        };
        assert_eq!(continuous.len(), 2);
        assert_eq!(continuous.validate(), Ok(()));

        let unlabelled = ActionSpace::Continuous {
            low: vec![-1.0],
            high: vec![1.0],
            labels: vec![],
        };
        assert_eq!(unlabelled.validate(), Ok(()));
    }

    #[test]
    fn test_invalid_observation_spaces_are_rejected() {
        // No parts.
        let empty = ObservationSpace { parts: vec![] };
        assert_eq!(empty.validate().unwrap_err().part, "observation space");

        // Empty name.
        let unnamed = ObservationSpace::single("", Space::Discrete(2));
        assert_eq!(unnamed.validate().unwrap_err().part, "part 0");

        // Repeated name.
        let repeated =
            ObservationSpace::new([("dup", Space::Discrete(2)), ("dup", Space::Discrete(3))]);
        assert_eq!(repeated.validate().unwrap_err().part, "dup");

        // Discrete limit 0.
        let zero_discrete = ObservationSpace::single("dir", Space::Discrete(0));
        assert_eq!(zero_discrete.validate().unwrap_err().part, "dir");

        // Real: zero in shape, shape overflow, bad bound counts, low > high, NaN bounds, bad labels.
        let bad_reals = [
            Space::Real {
                shape: vec![3, 0],
                low: vec![0.0],
                high: vec![1.0],
                labels: vec![],
            },
            Space::Real {
                shape: vec![usize::MAX, 2],
                low: vec![0.0],
                high: vec![1.0],
                labels: vec![],
            },
            Space::Real {
                shape: vec![3],
                low: vec![],
                high: vec![],
                labels: vec![],
            },
            Space::Real {
                shape: vec![3],
                low: vec![0.0],
                high: vec![1.0, 1.0, 1.0],
                labels: vec![],
            },
            Space::Real {
                shape: vec![3],
                low: vec![0.0, 0.0],
                high: vec![1.0, 1.0],
                labels: vec![],
            },
            Space::Real {
                shape: vec![2],
                low: vec![0.0, 2.0],
                high: vec![1.0, 1.0],
                labels: vec![],
            },
            Space::Real {
                shape: vec![2],
                low: vec![f32::NAN, 0.0],
                high: vec![1.0, 1.0],
                labels: vec![],
            },
            Space::Real {
                shape: vec![2],
                low: vec![0.0, 0.0],
                high: vec![1.0, f32::NAN],
                labels: vec![],
            },
            Space::Real {
                shape: vec![2],
                low: vec![0.0],
                high: vec![1.0],
                labels: vec!["only_one".to_string()],
            },
        ];
        for space in bad_reals {
            let err = ObservationSpace::single("state", space)
                .validate()
                .unwrap_err();
            assert_eq!(err.part, "state");
        }

        // Byte: zero in shape, shape overflow, bad bound counts, low > high.
        let bad_bytes = [
            Space::Byte {
                shape: vec![0, 4],
                low: vec![0],
                high: vec![255],
            },
            Space::Byte {
                shape: vec![usize::MAX, 2],
                low: vec![0],
                high: vec![255],
            },
            Space::Byte {
                shape: vec![2, 2],
                low: vec![0, 0],
                high: vec![255, 255],
            },
            Space::Byte {
                shape: vec![2],
                low: vec![0],
                high: vec![255, 255],
            },
            Space::Byte {
                shape: vec![2],
                low: vec![10, 20],
                high: vec![10, 19],
            },
        ];
        for space in bad_bytes {
            let err = ObservationSpace::single("image", space)
                .validate()
                .unwrap_err();
            assert_eq!(err.part, "image");
        }
    }

    #[test]
    fn test_invalid_action_spaces_are_rejected() {
        let cases = [
            ActionSpace::Discrete(0),
            ActionSpace::Continuous {
                low: vec![],
                high: vec![],
                labels: vec![],
            },
            ActionSpace::Continuous {
                low: vec![-1.0],
                high: vec![1.0, 2.0],
                labels: vec![],
            },
            ActionSpace::Continuous {
                low: vec![2.0],
                high: vec![1.0],
                labels: vec![],
            },
            ActionSpace::Continuous {
                low: vec![f32::NAN],
                high: vec![1.0],
                labels: vec![],
            },
            ActionSpace::Continuous {
                low: vec![-1.0],
                high: vec![f32::NAN],
                labels: vec![],
            },
            ActionSpace::Continuous {
                low: vec![-1.0, -1.0],
                high: vec![1.0, 1.0],
                labels: vec!["only_one".to_string()],
            },
        ];
        for space in cases {
            assert_eq!(space.validate().unwrap_err().part, "action");
        }
    }
}
