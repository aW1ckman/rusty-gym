//! Calls Numba-compiled environment functions through Rust's [`Environment`] and [`Batch`] traits.
//! Holds all `unsafe` code in the project.

use std::{
    ffi::c_void,
    mem, ptr,
    sync::{Arc, OnceLock},
};

use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyDict},
};
use rand::RngExt;
use rusty_gym::{
    core::{
        batch::{
            Autoreset, Batch, BatchCreateError, BatchEnv, BatchError, BatchStep, EnvDescription,
        },
        environment::{Environment, StepError, StepOutcome},
        layout::{Actions, Dynamic, DynamicAction, DynamicRow, Observations, PartMut},
        spaces::{ActionSpace, ObservationSpace, Space as RustSpace},
    },
    envs::check::{RuleError, check_built_environment},
};

use crate::{arguments, spaces, spaces::Space};

/// Maximum number of observation parts in a compiled environment, so part pointers stay on the
/// stack during every reset and step.
pub(crate) const MAX_OBSERVATION_PARTS: usize = 16;

/// Number of `u64` words in the Xoshiro256++ generator state at the start of every environment's
/// state buffer.
const RNG_WORDS: usize = 4;

#[repr(C)]
struct Outcome {
    reward: f32,
    terminated: u8,
    truncated: u8,
    finished: u8,
}

type ResetFn = unsafe extern "C" fn(
    state: *mut c_void,
    settings: *const c_void,
    parts: *const *mut c_void,
    outcome: *mut Outcome,
);

type StepFn = unsafe extern "C" fn(
    state: *mut c_void,
    settings: *const c_void,
    action: *mut c_void,
    parts: *const *mut c_void,
    outcome: *mut Outcome,
);

pub(crate) struct Shared {
    env: EnvDescription,
    observation_space: ObservationSpace,
    action_space: ActionSpace,
    reset_fn: ResetFn,
    step_fn: StepFn,
    author_words: usize,
    // Stored as `u64` words so the record is always aligned to 8 bytes and non-empty.
    settings_record: Box<[u64]>,
    // Keeps the compiled Numba `cfunc` objects alive for as long as any batch uses their code.
    _code: Py<PyAny>,
}

/// Handle to a Numba-compiled environment, constructed only by `rusty_gym.numba`.
#[pyclass(frozen, module = "rusty_gym._native")]
pub(crate) struct CompiledEnvironment {
    shared: Arc<Shared>,
}

impl CompiledEnvironment {
    /// Returns a shared handle to the compiled environment for opening a [`CompiledBatch`].
    pub(crate) fn shared(&self) -> Arc<Shared> {
        Arc::clone(&self.shared)
    }
}

#[pymethods]
impl CompiledEnvironment {
    #[new]
    #[pyo3(signature = (
        *,
        name,
        version,
        reset_address,
        step_address,
        state_size,
        settings_record,
        settings,
        observation_parts,
        action_space,
        code,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        name: String,
        version: &Bound<'_, PyAny>,
        reset_address: &Bound<'_, PyAny>,
        step_address: &Bound<'_, PyAny>,
        state_size: &Bound<'_, PyAny>,
        settings_record: &Bound<'_, PyBytes>,
        settings: &Bound<'_, PyDict>,
        observation_parts: Vec<(String, Space)>,
        action_space: Space,
        code: Py<PyAny>,
    ) -> PyResult<Self> {
        if name.is_empty() {
            return Err(PyValueError::new_err(
                "environment name must not be empty; pass a non-empty name",
            ));
        }
        let version: u32 = arguments::whole_numbers(version, "version")?;
        let reset_address: usize = arguments::whole_numbers(reset_address, "reset_address")?;
        let step_address: usize = arguments::whole_numbers(step_address, "step_address")?;
        if reset_address == 0 || step_address == 0 {
            return Err(PyValueError::new_err(
                "compiled function address must not be zero; pass valid cfunc addresses",
            ));
        }
        let state_size: usize = arguments::whole_numbers(state_size, "state_size")?;
        if state_size == 0 {
            return Err(PyValueError::new_err(
                "state_size must be at least 1; declare at least one state field",
            ));
        }
        let author_words = state_size.div_ceil(mem::size_of::<u64>());
        if RNG_WORDS.checked_add(author_words).is_none() {
            return Err(PyValueError::new_err(
                "state_size is too large; reduce the size of the state fields",
            ));
        }

        if observation_parts.len() > MAX_OBSERVATION_PARTS {
            return Err(PyValueError::new_err(format!(
                "observation space has {} parts, which exceeds the limit of {MAX_OBSERVATION_PARTS}; combine parts into at most {MAX_OBSERVATION_PARTS}",
                observation_parts.len()
            )));
        }
        let observation_space = spaces::observation_space_from_py(&observation_parts)?;
        let action_space = action_space.to_action_space()?;
        let settings = arguments::settings_from_dict(settings)?;
        let aligned_settings = pack_aligned_words(settings_record.as_bytes());

        // SAFETY: `CompiledEnvironment` is private to `rusty_gym.numba`, which passes the non-null
        // native addresses of Numba `cfunc` wrappers compiled with the `ResetFn` and `StepFn`
        // C signatures. `code` is stored inside `Shared` alongside these pointers so the compiled
        // machine code remains mapped for their entire lifetime.
        let (reset_fn, step_fn) = unsafe {
            (
                mem::transmute::<usize, ResetFn>(reset_address),
                mem::transmute::<usize, StepFn>(step_address),
            )
        };

        Ok(CompiledEnvironment {
            shared: Arc::new(Shared {
                env: EnvDescription {
                    name,
                    version,
                    settings,
                },
                observation_space,
                action_space,
                reset_fn,
                step_fn,
                author_words,
                settings_record: aligned_settings,
                _code: code,
            }),
        })
    }

    /// Tests the compiled functions against the rules that every batch relies on.
    /// Returns the first broken rule with what happened, or None if there is none.
    /// Fails with `RuntimeError` if a function raises an exception.
    fn broken_rule(&self, py: Python<'_>) -> PyResult<Option<(&'static str, String)>> {
        let failure = Arc::new(OnceLock::new());
        let result = py.detach(|| {
            check_built_environment(|| {
                let (shared, failure) = (Arc::clone(&self.shared), Arc::clone(&failure));
                let mut env = CompiledEnv::new(shared, 0, failure, rand::rng().random());
                // A batch never steps an environment before its first reset, and the rules expect
                // one that is ready to step.
                env.reset(None);
                Ok(env)
            })
        });
        // An environment that failed ends its episodes early, so any broken rule is only an effect.
        if let Some(Failure { function, .. }) = failure.get() {
            return Err(PyRuntimeError::new_err(format!(
                "the {function} function of {:?} raised an exception, which Python printed above",
                self.shared.env.name
            )));
        }
        Ok(result
            .err()
            .map(|RuleError { rule, detail, .. }| (rule, detail)))
    }
}

#[derive(Debug, Clone, Copy)]
struct Failure {
    function: &'static str,
    index: usize,
}

fn failure_message(name: &str, failure: &Failure) -> String {
    format!(
        "the {} function of {name:?} raised an exception in environment {}, which Python printed above; correct it and open a new batch",
        failure.function, failure.index
    )
}

/// One instance of a Numba-compiled environment, implementing [`Environment`] with [`Dynamic`]
/// actions and observations.
pub(crate) struct CompiledEnv {
    shared: Arc<Shared>,
    state: Box<[u64]>,
    // A copy of a continuous action, because the author's code may write to it.
    action: Box<[f32]>,
    done: bool,
    index: usize,
    failure: Arc<OnceLock<Failure>>,
}

impl CompiledEnv {
    fn new(shared: Arc<Shared>, index: usize, failure: Arc<OnceLock<Failure>>, seed: u64) -> Self {
        let mut state = vec![0u64; RNG_WORDS + shared.author_words].into_boxed_slice();
        seed_rng(
            (&mut state[..RNG_WORDS])
                .try_into()
                .expect("state starts with RNG_WORDS words"),
            seed,
        );
        let action = match &shared.action_space {
            ActionSpace::Continuous { low, .. } => vec![0.0; low.len()].into_boxed_slice(),
            _ => Box::default(),
        };
        CompiledEnv {
            shared,
            state,
            action,
            done: false,
            index,
            failure,
        }
    }
}

impl Environment for CompiledEnv {
    type Action = Dynamic;
    type Observation = Dynamic;

    fn action_space(&self) -> ActionSpace {
        self.shared.action_space.clone()
    }

    fn observation_space(&self) -> ObservationSpace {
        self.shared.observation_space.clone()
    }

    fn reset_into(&mut self, seed: Option<u64>, mut observation: DynamicRow<'_>) {
        if self.failure.get().is_some() {
            self.done = true;
            return;
        }
        if let Some(seed) = seed {
            seed_rng(
                (&mut self.state[..RNG_WORDS])
                    .try_into()
                    .expect("state starts with RNG_WORDS words"),
                seed,
            );
        }
        self.state[RNG_WORDS..].fill(0);
        self.done = false;

        let part_ptrs = collect_part_ptrs(&mut observation, &self.shared.observation_space);
        let mut outcome = Outcome {
            reward: 0.0,
            terminated: 0,
            truncated: 0,
            finished: 0,
        };

        // SAFETY: `self.state` is 8-byte aligned and holds 4 `u64` words followed by at least
        // `state_size` zeroed bytes for the author's fields. `settings_record` is 8-byte aligned
        // and holds the exact bytes of the compiled settings record. `part_ptrs` holds one valid,
        // non-null, properly aligned, non-zero-sized mutable pointer per observation part, each
        // pointing into a disjoint heap vector owned by `observation`, which remains alive and
        // untouched for the duration of the call. `outcome` is a valid C-layout struct on the
        // stack. `self.shared._code` keeps the compiled function alive.
        unsafe {
            (self.shared.reset_fn)(
                self.state.as_mut_ptr().cast::<c_void>(),
                self.shared.settings_record.as_ptr().cast::<c_void>(),
                part_ptrs.as_ptr(),
                ptr::from_mut(&mut outcome),
            );
        }

        if outcome.finished == 0 {
            let _ = self.failure.set(Failure {
                function: "reset",
                index: self.index,
            });
            self.done = true;
        }
    }

    fn step_into(
        &mut self,
        action: DynamicAction<'_>,
        mut observation: DynamicRow<'_>,
    ) -> Result<StepOutcome, StepError> {
        if self.done {
            return Err(StepError::EpisodeEnded);
        }

        let mut action_word: u32;
        let action_ptr: *mut c_void = match (&self.shared.action_space, action) {
            (ActionSpace::Discrete(limit), DynamicAction::Discrete(value)) if value < *limit => {
                action_word = value;
                ptr::from_mut(&mut action_word).cast::<c_void>()
            }
            (ActionSpace::Continuous { low, high, .. }, DynamicAction::Continuous(values))
                if values.len() == low.len()
                    && values
                        .iter()
                        .zip(low)
                        .zip(high)
                        .all(|((&value, &lo), &hi)| {
                            value.is_finite() && value >= lo && value <= hi
                        }) =>
            {
                self.action.copy_from_slice(values);
                self.action.as_mut_ptr().cast::<c_void>()
            }
            _ => return Err(StepError::InvalidAction),
        };

        if self.failure.get().is_some() {
            self.done = true;
            return Ok(StepOutcome {
                reward: 0.0,
                terminated: true,
                truncated: false,
            });
        }

        let part_ptrs = collect_part_ptrs(&mut observation, &self.shared.observation_space);
        let mut outcome = Outcome {
            reward: 0.0,
            terminated: 0,
            truncated: 0,
            finished: 0,
        };

        // SAFETY: `self.state` is 8-byte aligned and sized for the 4 RNG words and the author's
        // fields. `settings_record` is 8-byte aligned and holds the settings record. `action_ptr`
        // points to either a valid `u32` on the stack or `self.action`, which holds the action and
        // has its exact length, and nothing else uses either during the call. `part_ptrs` holds one valid, non-null, properly aligned,
        // non-zero-sized mutable pointer per observation part into disjoint heap allocations owned
        // by `observation`, which stays alive and untouched during the call. `outcome` is a valid
        // C-layout struct on the stack, and `self.shared._code` keeps the compiled function alive.
        unsafe {
            (self.shared.step_fn)(
                self.state.as_mut_ptr().cast::<c_void>(),
                self.shared.settings_record.as_ptr().cast::<c_void>(),
                action_ptr,
                part_ptrs.as_ptr(),
                ptr::from_mut(&mut outcome),
            );
        }

        if outcome.finished == 0 {
            let _ = self.failure.set(Failure {
                function: "step",
                index: self.index,
            });
            self.done = true;
            return Ok(StepOutcome {
                reward: 0.0,
                terminated: true,
                truncated: false,
            });
        }

        let terminated = outcome.terminated != 0;
        let truncated = outcome.truncated != 0;
        self.done = terminated || truncated;
        Ok(StepOutcome {
            reward: outcome.reward,
            terminated,
            truncated,
        })
    }
}

/// Errors returned when opening a [`CompiledBatch`].
pub(crate) enum CompiledOpenError {
    Create(BatchCreateError),
    Failed(String),
}

/// Runs a batch of [`CompiledEnv`] instances inside [`BatchEnv`] and reports any exception raised
/// by compiled code as [`BatchError::EnvironmentFailed`].
pub(crate) struct CompiledBatch {
    inner: BatchEnv<CompiledEnv>,
    shared: Arc<Shared>,
    failure: Arc<OnceLock<Failure>>,
}

impl CompiledBatch {
    /// Opens `count` environments from `shared` and resets every one of them.
    /// Fails with [`CompiledOpenError::Create`] if `count` is zero or spaces are invalid, or with
    /// [`CompiledOpenError::Failed`] if `reset` raises an exception in any environment.
    pub(crate) fn new(
        shared: Arc<Shared>,
        count: usize,
        autoreset: Autoreset,
    ) -> Result<Self, CompiledOpenError> {
        let failure = Arc::new(OnceLock::new());
        let mut rng = rand::rng();
        let envs = (0..count)
            .map(|index| {
                let seed: u64 = rng.random();
                CompiledEnv::new(Arc::clone(&shared), index, Arc::clone(&failure), seed)
            })
            .collect();
        let inner = BatchEnv::new(envs, autoreset).map_err(CompiledOpenError::Create)?;
        if let Some(fail) = failure.get() {
            return Err(CompiledOpenError::Failed(failure_message(
                &shared.env.name,
                fail,
            )));
        }
        Ok(CompiledBatch {
            inner,
            shared,
            failure,
        })
    }
}

impl Batch for CompiledBatch {
    fn env_count(&self) -> usize {
        self.inner.env_count()
    }

    fn observation_space(&self) -> &ObservationSpace {
        self.inner.observation_space()
    }

    fn action_space(&self) -> &ActionSpace {
        self.inner.action_space()
    }

    fn env(&self) -> Option<&EnvDescription> {
        Some(&self.shared.env)
    }

    fn reset(&mut self, seed: Option<u64>) -> Result<Observations<'_>, BatchError> {
        if let Some(fail) = self.failure.get() {
            return Err(BatchError::EnvironmentFailed {
                message: failure_message(&self.shared.env.name, fail),
            });
        }
        let observations = self.inner.reset(seed)?;
        if let Some(fail) = self.failure.get() {
            return Err(BatchError::EnvironmentFailed {
                message: failure_message(&self.shared.env.name, fail),
            });
        }
        Ok(observations)
    }

    fn step(&mut self, actions: Actions<'_>) -> Result<BatchStep<'_>, BatchError> {
        if let Some(fail) = self.failure.get() {
            return Err(BatchError::EnvironmentFailed {
                message: failure_message(&self.shared.env.name, fail),
            });
        }
        let step = self.inner.step(actions)?;
        if let Some(fail) = self.failure.get() {
            return Err(BatchError::EnvironmentFailed {
                message: failure_message(&self.shared.env.name, fail),
            });
        }
        Ok(step)
    }
}

fn collect_part_ptrs(
    observation: &mut DynamicRow<'_>,
    space: &ObservationSpace,
) -> [*mut c_void; MAX_OBSERVATION_PARTS] {
    let part_count = observation.part_count();
    assert_eq!(
        part_count,
        space.parts.len(),
        "observation row has the wrong number of parts"
    );
    let mut ptrs = [ptr::null_mut(); MAX_OBSERVATION_PARTS];
    for (index, part) in space.parts.iter().enumerate() {
        let expected_len = part.space.len();
        ptrs[index] = match (&part.space, observation.part(index)) {
            (RustSpace::Real { .. }, PartMut::Real(slice)) => {
                assert_eq!(
                    slice.len(),
                    expected_len,
                    "observation slice has the wrong length"
                );
                slice.as_mut_ptr().cast::<c_void>()
            }
            (RustSpace::Byte { .. }, PartMut::Byte(slice)) => {
                assert_eq!(
                    slice.len(),
                    expected_len,
                    "observation slice has the wrong length"
                );
                slice.as_mut_ptr().cast::<c_void>()
            }
            (RustSpace::Discrete(_), PartMut::Discrete(value)) => {
                ptr::from_mut(value).cast::<c_void>()
            }
            _ => panic!("observation part {index} does not match its space"),
        };
    }
    ptrs
}

fn pack_aligned_words(bytes: &[u8]) -> Box<[u64]> {
    let word_count = bytes.len().div_ceil(mem::size_of::<u64>()).max(1);
    let mut words = vec![0u64; word_count].into_boxed_slice();
    for (word, chunk) in words.iter_mut().zip(bytes.chunks(mem::size_of::<u64>())) {
        let mut buf = [0u8; mem::size_of::<u64>()];
        buf[..chunk.len()].copy_from_slice(chunk);
        *word = u64::from_ne_bytes(buf);
    }
    words
}

/// Fills four words with SplitMix64, matching `Xoshiro256PlusPlus::seed_from_u64`.
fn seed_rng(words: &mut [u64; RNG_WORDS], mut state: u64) {
    for word in words {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        *word = z ^ (z >> 31);
    }
}
