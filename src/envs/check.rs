//! Tests an environment against the rules that every batch relies on.

use std::{fmt, slice};

use crate::core::{
    batch::{Autoreset, validate_env_spaces},
    environment::{Environment, StepError, StepOutcome},
    layout::{ActionKind, Actions, Layout, PartData, PartStore},
    spaces::{ActionSpace, ObservationSpace, Space},
};
use crate::envs::{
    registry::{describe_env, message_problem},
    setting::Value,
    spec::EnvConfig,
};
use crate::remote::protocol::{OpenRequest, OpenedReply, encode_open, encode_opened};

const SEEDS: u64 = 5;
/// Some environments have episodes with no end.
const STEP_LIMIT: u32 = 10_000;
/// How often each invalid action is tried at the start, so that a counter it moves shows up.
const REFUSALS: usize = 20;

const SPACES: &str =
    "the config builds, and its spaces are valid, match the types and are the same every time";
const BOUNDS: &str = "every observation stays within its space, and every reward is finite";
const ACCEPTS: &str = "every action in the action space steps a running episode";
const REPEATS: &str = "the same seed and actions repeat an episode exactly";
const CONTINUES: &str =
    "reset(None) after a seeded reset gives the same episode on environments with the same history";
const INVALID: &str = "an invalid action gives InvalidAction and changes nothing";
const ENDED: &str = "a step after the end gives EpisodeEnded and changes nothing";
const SETTINGS: &str =
    "every setting can be listed and put back, and the resolved config behaves the same";
const LIMITS: &str = "the name, settings, descriptions and defaults fit the limits of a message";

/// A rule that an environment breaks, and what happened.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RuleError {
    pub rule: &'static str,
    pub detail: String,
}

impl fmt::Display for RuleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "broken rule: {}. {}", self.rule, self.detail)
    }
}

impl std::error::Error for RuleError {}

fn broken(rule: &'static str, detail: impl Into<String>) -> RuleError {
    RuleError {
        rule,
        detail: detail.into(),
    }
}

/// Tests the environment that `config` builds against the rules that every batch relies on.
/// Meant for an author's own tests: `check_environment(&MazeConfig::default()).unwrap()`.
///
/// It plays several seeded episodes with fixed actions, and stops each after 10,000 steps.
/// Fails with the first rule that is broken. A step after the end must give `EpisodeEnded` even if
/// its action is invalid. A panic in the environment, such as for a slice of the wrong length, is
/// passed on.
pub fn check_environment<C: EnvConfig>(config: &C) -> Result<(), RuleError> {
    let build = || build_from_config(config);
    let spaces = check_spaces(&build)?;
    check_limits(config, &spaces)?;
    play_alone(&build, &spaces, SEEDS, |_| None)?;
    check_repeats(&build, &spaces)?;
    check_continues(&build, &spaces)?;
    check_invalid_actions(&build, &spaces)?;
    check_ended(&build, &spaces)?;
    check_settings(config, &spaces)
}

/// Tests the environments that `build` returns against the rules that every batch relies on,
/// without those about settings and the size of messages. For environments that have no config.
///
/// It plays several seeded episodes with fixed actions, and stops each after 10,000 steps.
/// Fails with the first rule that is broken. A step after the end must give `EpisodeEnded` even if
/// its action is invalid. A panic in the environment, such as for a slice of the wrong length, is
/// passed on.
pub fn check_built_environment<E: Environment>(
    build: impl Fn() -> Result<E, String>,
) -> Result<(), RuleError> {
    let build =
        || build().map_err(|err| broken(SPACES, format!("the environment does not build: {err}")));
    let spaces = check_spaces(&build)?;
    play_alone(&build, &spaces, SEEDS, |_| None)?;
    check_repeats(&build, &spaces)?;
    check_continues(&build, &spaces)?;
    check_invalid_actions(&build, &spaces)?;
    check_ended(&build, &spaces)
}

/// Plays `seeds` episodes and also fails if a real value is infinite, which the built-in
/// environments promise even where their bounds are.
#[cfg(test)]
pub(crate) fn check_finite_episodes<C: EnvConfig>(config: &C, seeds: u64) -> Result<(), RuleError> {
    let build = || build_from_config(config);
    let spaces = check_spaces(&build)?;
    play_alone(&build, &spaces, seeds, |store: &Store<C::Env>| {
        (0..spaces.lens.len()).find_map(|index| match store.part(index) {
            PartData::Real(values) if !values.iter().all(|value| value.is_finite()) => Some(
                format!("part {index} holds a value that is not finite: {values:?}"),
            ),
            _ => None,
        })
    })
}

type Store<E> = <<E as Environment>::Observation as Layout>::Store;

struct Spaces {
    observation: ObservationSpace,
    action: ActionSpace,
    /// The action space without bounds. Preparing an action against it clamps nothing, so that
    /// infinity reaches the environment.
    unclamped: ActionSpace,
    lens: Vec<usize>,
}

#[derive(Debug, Clone)]
enum Act {
    Discrete(u32),
    Continuous(Vec<f32>),
}

impl Spaces {
    fn store<E: Environment>(&self) -> Store<E> {
        E::Observation::store(1, &self.observation.parts)
    }

    fn copy<E: Environment>(&self, from: &Store<E>) -> Store<E> {
        let mut to = E::Observation::store(0, &self.observation.parts);
        E::Observation::push(&mut to, from, &self.lens, 0);
        to
    }

    /// Cycles, holds each end and jumps about, so that different parts of an environment are
    /// reached.
    fn action(&self, pattern: u64, step: u32) -> Act {
        match &self.action {
            &ActionSpace::Discrete(limit) => Act::Discrete(match pattern % 4 {
                0 => step % limit,
                1 => 0,
                2 => limit - 1,
                _ => (scramble(pattern, step, 0) % u64::from(limit)) as u32,
            }),
            ActionSpace::Continuous { low, high, .. } => Act::Continuous(
                low.iter()
                    .zip(high)
                    .enumerate()
                    .map(|(index, (&low, &high))| {
                        let share = match pattern % 4 {
                            0 => (step % 5) as f32 / 4.0,
                            1 => 0.0,
                            2 => 1.0,
                            _ => (scramble(pattern, step, index) % 1001) as f32 / 1000.0,
                        };
                        between(low, high, share)
                    })
                    .collect(),
            ),
        }
    }

    fn invalid_actions(&self) -> Vec<Act> {
        match &self.action {
            &ActionSpace::Discrete(limit) => {
                vec![Act::Discrete(limit), Act::Discrete(u32::MAX)]
            }
            ActionSpace::Continuous { low, .. } => {
                let Act::Continuous(valid) = self.action(0, 0) else {
                    unreachable!("a continuous space gives continuous actions")
                };
                let mut actions = Vec::new();
                for index in 0..low.len() {
                    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                        let mut action = valid.clone();
                        action[index] = bad;
                        actions.push(Act::Continuous(action));
                    }
                }
                actions
            }
        }
    }

    /// Says which value of `store` is outside its space.
    fn outside(&self, store: &impl PartStore) -> Option<String> {
        for (index, part) in self.observation.parts.iter().enumerate() {
            let name = &part.name;
            match (&part.space, store.part(index)) {
                (Space::Real { low, high, .. }, PartData::Real(values)) => {
                    for (i, &value) in values.iter().enumerate() {
                        let (low, high) = (bound(low, i), bound(high, i));
                        if value.is_nan() || value < low || value > high {
                            return Some(format!(
                                "value {i} of part {name:?} is {value}, not from {low} to {high}"
                            ));
                        }
                    }
                }
                (Space::Byte { low, high, .. }, PartData::Byte(values)) => {
                    for (i, &value) in values.iter().enumerate() {
                        let (low, high) = (bound(low, i), bound(high, i));
                        if value < low || value > high {
                            return Some(format!(
                                "value {i} of part {name:?} is {value}, not from {low} to {high}"
                            ));
                        }
                    }
                }
                (&Space::Discrete(limit), PartData::Discrete(values)) => {
                    if let Some(&value) = values.iter().find(|&&value| value >= limit) {
                        return Some(format!(
                            "part {name:?} is {value}, which is not below its limit of {limit}"
                        ));
                    }
                }
                _ => {
                    return Some(format!(
                        "part {name:?} does not hold the type that its space names"
                    ));
                }
            }
        }
        None
    }

    /// Says where two observations first differ, comparing real values bit by bit.
    fn difference(&self, left: &impl PartStore, right: &impl PartStore) -> Option<String> {
        fn first<T: Copy + fmt::Display>(
            left: &[T],
            right: &[T],
            same: impl Fn(T, T) -> bool,
        ) -> Option<String> {
            left.iter()
                .zip(right)
                .enumerate()
                .find(|&(_, (&a, &b))| !same(a, b))
                .map(|(i, (a, b))| format!("value {i} is {a} in one and {b} in the other"))
        }

        self.observation
            .parts
            .iter()
            .enumerate()
            .find_map(|(index, part)| {
                let found = match (left.part(index), right.part(index)) {
                    (PartData::Real(a), PartData::Real(b)) => {
                        first(a, b, |a, b| a.to_bits() == b.to_bits())
                    }
                    (PartData::Byte(a), PartData::Byte(b)) => first(a, b, |a, b| a == b),
                    (PartData::Discrete(a), PartData::Discrete(b)) => first(a, b, |a, b| a == b),
                    _ => Some("the types differ".to_string()),
                };
                found.map(|found| format!("part {:?}: {found}", part.name))
            })
    }
}

fn bound<T: Copy>(bounds: &[T], index: usize) -> T {
    bounds[if bounds.len() == 1 { 0 } else { index }]
}

/// Returns a value `share` of the way from `low` to `high`, using a span of 2 where one is
/// infinite.
fn between(low: f32, high: f32, share: f32) -> f32 {
    let from = if low.is_finite() {
        low
    } else if high.is_finite() {
        high - 2.0
    } else {
        -1.0
    };
    let to = if high.is_finite() { high } else { from + 2.0 };
    // `to - from` can overflow, and this form cannot.
    (from * (1.0 - share) + to * share).clamp(low, high)
}

/// A fixed number that looks random, from SplitMix64.
fn scramble(pattern: u64, step: u32, index: usize) -> u64 {
    let mut z = (pattern << 40 ^ (index as u64) << 32 ^ u64::from(step))
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn step_env<E: Environment>(
    env: &mut E,
    spaces: &Spaces,
    action: &Act,
    store: &mut Store<E>,
) -> Result<StepOutcome, StepError> {
    let actions = match action {
        Act::Discrete(value) => Actions::Discrete(slice::from_ref(value)),
        Act::Continuous(values) => Actions::Continuous(values),
    };
    let mut buffer = E::Action::buffer(1, &spaces.unclamped);
    let prepared = E::Action::prepare(actions, &spaces.unclamped, &mut buffer);
    env.step_into(
        E::Action::get(prepared, spaces.action.len(), 0),
        E::Observation::row(store, &spaces.lens, 0),
    )
}

/// An environment with the buffer that it writes into. Every observation is checked against its
/// space.
struct Runner<E: Environment> {
    env: E,
    store: Store<E>,
    /// Whether each call gets a zeroed buffer instead of the last one. Two runners that differ in
    /// this show a value that the environment leaves unwritten.
    fresh: bool,
}

impl<E: Environment> Runner<E> {
    fn new(env: E, spaces: &Spaces, fresh: bool) -> Self {
        Runner {
            env,
            store: spaces.store::<E>(),
            fresh,
        }
    }

    fn reset(
        &mut self,
        spaces: &Spaces,
        seed: Option<u64>,
        at: fmt::Arguments<'_>,
    ) -> Result<(), RuleError> {
        if self.fresh {
            self.store = spaces.store::<E>();
        }
        self.env
            .reset_into(seed, E::Observation::row(&mut self.store, &spaces.lens, 0));
        match spaces.outside(&self.store) {
            Some(problem) => Err(broken(
                BOUNDS,
                format!("{at}, first observation: {problem}"),
            )),
            None => Ok(()),
        }
    }

    /// Takes a valid action. The environment's own refusal is returned for the caller to judge.
    fn step(
        &mut self,
        spaces: &Spaces,
        action: &Act,
        at: fmt::Arguments<'_>,
    ) -> Result<Result<StepOutcome, StepError>, RuleError> {
        if self.fresh {
            self.store = spaces.store::<E>();
        }
        let result = step_env(&mut self.env, spaces, action, &mut self.store);
        if let Ok(outcome) = result {
            if !outcome.reward.is_finite() {
                return Err(broken(
                    BOUNDS,
                    format!("{at}, {action:?}: the reward is {}", outcome.reward),
                ));
            }
            if let Some(problem) = spaces.outside(&self.store) {
                return Err(broken(BOUNDS, format!("{at}, {action:?}: {problem}")));
            }
        }
        Ok(result)
    }
}

fn build_from_config<C: EnvConfig>(config: &C) -> Result<C::Env, RuleError> {
    config
        .build()
        .map_err(|err| broken(SPACES, format!("the config does not build: {err}")))
}

fn runner<E: Environment>(
    build: &impl Fn() -> Result<E, RuleError>,
    spaces: &Spaces,
    fresh: bool,
) -> Result<Runner<E>, RuleError> {
    Ok(Runner::new(build()?, spaces, fresh))
}

/// Gives both environments one valid action and fails under `rule` if they disagree.
/// Returns whether the episode ended.
fn step_pair<E: Environment>(
    rule: &'static str,
    first: &mut Runner<E>,
    second: &mut Runner<E>,
    spaces: &Spaces,
    action: &Act,
    at: fmt::Arguments<'_>,
) -> Result<bool, RuleError> {
    let one = first.step(spaces, action, at)?;
    let other = second.step(spaces, action, at)?;
    let bits = |result: Result<StepOutcome, StepError>| {
        result.map(|o| (o.reward.to_bits(), o.terminated, o.truncated))
    };
    if bits(one) != bits(other) {
        return Err(broken(
            rule,
            format!("{at}, {action:?}: one environment gave {one:?} and the other {other:?}"),
        ));
    }
    let outcome = one.map_err(|err| {
        broken(
            ACCEPTS,
            format!("{at}: {action:?} was refused in a running episode with {err:?}"),
        )
    })?;
    if let Some(difference) = spaces.difference(&first.store, &second.store) {
        return Err(broken(
            rule,
            format!(
                "{at}, {action:?}: the observations differ, {difference}. Check that reset restores every field and that every call writes every value"
            ),
        ));
    }
    Ok(outcome.terminated || outcome.truncated)
}

/// Resets both environments alike and plays one episode on both. Returns whether it ended.
fn play_pair<E: Environment>(
    rule: &'static str,
    first: &mut Runner<E>,
    second: &mut Runner<E>,
    spaces: &Spaces,
    seed: Option<u64>,
    pattern: u64,
    at: fmt::Arguments<'_>,
) -> Result<bool, RuleError> {
    first.reset(spaces, seed, at)?;
    second.reset(spaces, seed, at)?;
    if let Some(difference) = spaces.difference(&first.store, &second.store) {
        return Err(broken(
            rule,
            format!("{at}: the first observations differ, {difference}"),
        ));
    }
    for step in 0..STEP_LIMIT {
        let action = spaces.action(pattern, step);
        let done = step_pair(
            rule,
            first,
            second,
            spaces,
            &action,
            format_args!("{at}, step {step}"),
        )?;
        if done {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Fails under `rule` unless `action` is refused with `expected` and leaves each of `held` as it
/// was.
fn refuse<E: Environment>(
    rule: &'static str,
    runner: &mut Runner<E>,
    spaces: &Spaces,
    action: &Act,
    expected: StepError,
    held: &[Store<E>],
    at: fmt::Arguments<'_>,
) -> Result<(), RuleError> {
    for before in held {
        let mut store = spaces.copy::<E>(before);
        let result = step_env(&mut runner.env, spaces, action, &mut store);
        if result != Err(expected) {
            return Err(broken(
                rule,
                format!("{at}: {action:?} gave {result:?} instead of Err({expected:?})"),
            ));
        }
        if let Some(difference) = spaces.difference(before, &store) {
            return Err(broken(
                rule,
                format!("{at}: refusing {action:?} wrote into the buffer, {difference}"),
            ));
        }
    }
    Ok(())
}

/// A zeroed buffer and one holding another episode's observation. A refused step that writes to
/// its buffer changes at least one of them.
fn held_buffers<E: Environment>(
    build: &impl Fn() -> Result<E, RuleError>,
    spaces: &Spaces,
    seed: u64,
) -> Result<[Store<E>; 2], RuleError> {
    let mut other = runner(build, spaces, false)?;
    let at = format_args!("seed {}", seed + 1000);
    other.reset(spaces, Some(seed + 1000), at)?;
    for step in 0..3 {
        let action = spaces.action(3, step);
        // The episode may be shorter than this, which leaves its last observation in place.
        let _ = other.step(spaces, &action, format_args!("seed {}", seed + 1000))?;
    }
    Ok([spaces.store::<E>(), other.store])
}

fn check_spaces<E: Environment>(
    build: &impl Fn() -> Result<E, RuleError>,
) -> Result<Spaces, RuleError> {
    let env = build()?;
    let (observation, action) = validate_env_spaces(&env)
        .map_err(|err| broken(SPACES, format!("a batch would refuse the spaces: {err}")))?;
    let unclamped = match &action {
        ActionSpace::Discrete(limit) => ActionSpace::Discrete(*limit),
        ActionSpace::Continuous { low, .. } => ActionSpace::Continuous {
            low: vec![f32::NEG_INFINITY; low.len()],
            high: vec![f32::INFINITY; low.len()],
            labels: Vec::new(),
        },
    };
    let lens = observation
        .parts
        .iter()
        .map(|part| part.space.len())
        .collect();
    let spaces = Spaces {
        observation,
        action,
        unclamped,
        lens,
    };

    let mut second = build()?;
    second.reset(Some(1));
    same_spaces(SPACES, "a second environment", &spaces, &second)?;
    Ok(spaces)
}

fn same_spaces<E: Environment>(
    rule: &'static str,
    what: &str,
    spaces: &Spaces,
    env: &E,
) -> Result<(), RuleError> {
    let observation = env.observation_space();
    if observation != spaces.observation {
        return Err(broken(
            rule,
            format!(
                "{what} has the observation space {observation:?} instead of {:?}",
                spaces.observation
            ),
        ));
    }
    let action = env.action_space();
    if action != spaces.action {
        return Err(broken(
            rule,
            format!(
                "{what} has the action space {action:?} instead of {:?}",
                spaces.action
            ),
        ));
    }
    Ok(())
}

fn check_limits<C: EnvConfig>(config: &C, spaces: &Spaces) -> Result<(), RuleError> {
    if C::NAME.is_empty() {
        return Err(broken(LIMITS, "the name is empty; give EnvConfig::NAME"));
    }
    for (what, info) in [
        ("the default config", describe_env(&C::default())),
        ("this config", describe_env(config)),
    ] {
        if let Some(problem) = message_problem(&info) {
            return Err(broken(LIMITS, format!("in {what}, {problem}")));
        }
    }

    // The messages that open a batch on a server, in the form that the server and client send.
    let too_large = |what: &str, err| {
        broken(
            LIMITS,
            format!("a server could not serve it: {what} do not fit ({err})"),
        )
    };
    let owned = |config: &C| -> Vec<(String, Value)> {
        let settings = config.list().into_iter();
        settings
            .map(|(name, value)| (name.to_string(), value))
            .collect()
    };
    let request = OpenRequest {
        name: C::NAME.to_string(),
        env_version: Some(C::VERSION),
        settings: owned(config),
        count: 1,
        autoreset: Autoreset::SameStep,
    };
    encode_open(&request, &mut Vec::new())
        .map_err(|err| too_large("the settings together", err))?;
    let reply = OpenedReply {
        env_version: C::VERSION,
        observation_space: spaces.observation.clone(),
        action_space: spaces.action.clone(),
        settings: owned(&config.resolved()),
    };
    encode_opened(&reply, &mut Vec::new())
        .map_err(|err| too_large("the names, labels, shapes and bounds of the spaces", err))?;
    Ok(())
}

/// Plays `seeds` episodes on one environment. `inspect` may report a further problem with an
/// observation.
fn play_alone<E: Environment>(
    build: &impl Fn() -> Result<E, RuleError>,
    spaces: &Spaces,
    seeds: u64,
    inspect: impl Fn(&Store<E>) -> Option<String>,
) -> Result<(), RuleError> {
    let mut alone = runner(build, spaces, false)?;
    let action = spaces.action(0, 0);
    alone
        .step(spaces, &action, format_args!("the first step after build"))?
        .map_err(|err| {
            broken(
                ACCEPTS,
                format!(
                    "an environment straight from build refused {action:?} with {err:?}; return it ready to step"
                ),
            )
        })?;
    let inspect = |store: &Store<E>, at: fmt::Arguments<'_>| match inspect(store) {
        Some(problem) => Err(broken(BOUNDS, format!("{at}: {problem}"))),
        None => Ok(()),
    };
    for seed in 0..seeds {
        alone.reset(spaces, Some(seed), format_args!("seed {seed}"))?;
        inspect(&alone.store, format_args!("seed {seed}, first observation"))?;
        for step in 0..STEP_LIMIT {
            let action = spaces.action(seed, step);
            let at = |err| {
                broken(
                    ACCEPTS,
                    format!(
                        "seed {seed}, step {step}: {action:?} was refused in a running episode with {err:?}"
                    ),
                )
            };
            let outcome = alone
                .step(spaces, &action, format_args!("seed {seed}, step {step}"))?
                .map_err(at)?;
            inspect(&alone.store, format_args!("seed {seed}, step {step}"))?;
            if outcome.terminated || outcome.truncated {
                break;
            }
        }
    }
    Ok(())
}

fn check_repeats<E: Environment>(
    build: &impl Fn() -> Result<E, RuleError>,
    spaces: &Spaces,
) -> Result<(), RuleError> {
    let mut used = runner(build, spaces, false)?;
    for seed in 0..SEEDS {
        // Part of another episode must leave nothing behind.
        let other = seed + 100;
        used.reset(spaces, Some(other), format_args!("seed {other}"))?;
        for step in 0..5 {
            let action = spaces.action(seed, step);
            let result = used.step(spaces, &action, format_args!("seed {other}, step {step}"))?;
            if !matches!(result, Ok(o) if !o.terminated && !o.truncated) {
                break;
            }
        }
        let mut new = runner(build, spaces, true)?;
        play_pair(
            REPEATS,
            &mut used,
            &mut new,
            spaces,
            Some(seed),
            seed,
            format_args!("seed {seed}, on a used and a new environment"),
        )?;
    }
    Ok(())
}

fn check_continues<E: Environment>(
    build: &impl Fn() -> Result<E, RuleError>,
    spaces: &Spaces,
) -> Result<(), RuleError> {
    for seed in 0..SEEDS {
        let mut first = runner(build, spaces, false)?;
        let mut second = runner(build, spaces, true)?;
        for (episode, reset) in [Some(seed), None, None].into_iter().enumerate() {
            play_pair(
                CONTINUES,
                &mut first,
                &mut second,
                spaces,
                reset,
                seed,
                format_args!("seed {seed}, episode {episode} after it"),
            )?;
        }
    }
    Ok(())
}

fn check_invalid_actions<E: Environment>(
    build: &impl Fn() -> Result<E, RuleError>,
    spaces: &Spaces,
) -> Result<(), RuleError> {
    let invalid = spaces.invalid_actions();
    for seed in 0..SEEDS {
        let held = held_buffers(build, spaces, seed)?;
        let mut tried = runner(build, spaces, false)?;
        let mut twin = runner(build, spaces, true)?;
        let at = format_args!("seed {seed}");
        tried.reset(spaces, Some(seed), at)?;
        twin.reset(spaces, Some(seed), format_args!("seed {seed}"))?;
        for _ in 0..REFUSALS {
            for action in &invalid {
                refuse(
                    INVALID,
                    &mut tried,
                    spaces,
                    action,
                    StepError::InvalidAction,
                    &held,
                    format_args!("seed {seed}, before the first step"),
                )?;
            }
        }
        for step in 0..STEP_LIMIT {
            if step > 0 {
                refuse(
                    INVALID,
                    &mut tried,
                    spaces,
                    &invalid[step as usize % invalid.len()],
                    StepError::InvalidAction,
                    &held,
                    format_args!("seed {seed}, before step {step}"),
                )?;
            }
            let action = spaces.action(seed, step);
            let done = step_pair(
                INVALID,
                &mut tried,
                &mut twin,
                spaces,
                &action,
                format_args!(
                    "seed {seed}, step {step}, where only one environment was given invalid actions"
                ),
            )?;
            if done {
                break;
            }
        }
        // Random numbers that a refused step drew show only in a later episode.
        play_pair(
            INVALID,
            &mut tried,
            &mut twin,
            spaces,
            None,
            seed,
            format_args!(
                "the episode after seed {seed}, where only one environment was given invalid actions"
            ),
        )?;
    }
    Ok(())
}

fn check_ended<E: Environment>(
    build: &impl Fn() -> Result<E, RuleError>,
    spaces: &Spaces,
) -> Result<(), RuleError> {
    let invalid = spaces.invalid_actions();
    for seed in 0..SEEDS {
        let mut tried = runner(build, spaces, false)?;
        let mut twin = runner(build, spaces, true)?;
        let ended = play_pair(
            ENDED,
            &mut tried,
            &mut twin,
            spaces,
            Some(seed),
            seed,
            format_args!("seed {seed}"),
        )?;
        if !ended {
            continue;
        }
        let held = held_buffers(build, spaces, seed)?;
        let valid = (0..10).map(|step| spaces.action(3, step));
        for action in valid.chain(invalid.iter().cloned()) {
            refuse(
                ENDED,
                &mut tried,
                spaces,
                &action,
                StepError::EpisodeEnded,
                &held,
                format_args!("seed {seed}, after the episode ended"),
            )?;
        }
        play_pair(
            ENDED,
            &mut tried,
            &mut twin,
            spaces,
            None,
            seed,
            format_args!(
                "the episode after seed {seed}, where only one environment was stepped after the end"
            ),
        )?;
    }
    Ok(())
}

/// Returns the default config with each of `settings` put into it, as a server would build it.
fn from_listed<C: EnvConfig>(settings: &[(&str, Value)]) -> Result<C, RuleError> {
    let mut config = C::default();
    for (name, value) in settings {
        config.set(name, value).map_err(|err| {
            broken(
                SETTINGS,
                format!("setting {name} cannot be put back as {value:?}: {err}"),
            )
        })?;
    }
    Ok(config)
}

fn check_settings<C: EnvConfig>(config: &C, spaces: &Spaces) -> Result<(), RuleError> {
    let listed = config.list();
    // Compared as text, so that a NaN equals itself.
    let text = |settings: &[(&str, Value)]| format!("{settings:?}");
    for (name, value) in &listed {
        let mut copy = config.clone();
        copy.set(name, value).map_err(|err| {
            broken(
                SETTINGS,
                format!("setting {name} cannot be put back as {value:?}: {err}"),
            )
        })?;
        if text(&copy.list()) != text(&listed) {
            return Err(broken(
                SETTINGS,
                format!(
                    "putting setting {name} back as {value:?} changed the settings from {listed:?} to {:?}",
                    copy.list()
                ),
            ));
        }
    }

    let resolved = config.resolved();
    let others = [
        ("the config from resolved()", resolved.clone()),
        (
            "the default config with the listed settings put into it",
            from_listed::<C>(&listed)?,
        ),
        (
            "the default config with the resolved settings put into it",
            from_listed::<C>(&resolved.list())?,
        ),
    ];
    for (what, other) in others {
        let env = other
            .build()
            .map_err(|err| broken(SETTINGS, format!("{what} does not build: {err}")))?;
        same_spaces(SETTINGS, what, spaces, &env)?;
        for seed in 0..SEEDS {
            let build = || build_from_config(config);
            let mut original = runner(&build, spaces, false)?;
            let env = other
                .build()
                .map_err(|err| broken(SETTINGS, format!("{what} does not build: {err}")))?;
            play_pair(
                SETTINGS,
                &mut original,
                &mut Runner::new(env, spaces, true),
                spaces,
                Some(seed),
                seed,
                format_args!("seed {seed}, on this config and {what}"),
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::core::layout::{
        Array, Continuous, Discrete, Dynamic, DynamicAction, DynamicRow, PartMut,
    };
    use crate::envs::setting::{Setting, SettingError, check};
    use crate::settings;

    /// Grows when put back if it is odd.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Even(u32);

    impl Setting for Even {
        fn expected() -> String {
            u32::expected()
        }

        fn to_value(&self) -> Value {
            self.0.to_value()
        }

        fn from_value(setting: &str, value: &Value) -> Result<Self, SettingError> {
            u32::from_value(setting, value).map(|n| Even(n + n % 2))
        }
    }

    /// Lists only its tens, so the rest is lost on the way to a server.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Tens(u32);

    impl Setting for Tens {
        fn expected() -> String {
            u32::expected()
        }

        fn to_value(&self) -> Value {
            (self.0 / 10).to_value()
        }

        fn from_value(setting: &str, value: &Value) -> Result<Self, SettingError> {
            u32::from_value(setting, value).map(|n| Tens(n * 10))
        }
    }

    settings! {
        struct FaultyConfig {
            pub fault: String = String::new(),
            pub max_steps: u32 = 6,
            pub even: Even = Even(0),
            pub tens: Tens = Tens(0),
        }
    }

    /// Numbers that differ on each call, for the faults that make an environment unrepeatable.
    static CLOCK: AtomicU64 = AtomicU64::new(1);

    struct Faulty {
        config: FaultyConfig,
        seed: u64,
        random: u64,
        start: u32,
        steps: u32,
        carried: u32,
        done: bool,
    }

    impl Faulty {
        fn has(&self, fault: &str) -> bool {
            self.config.fault == fault
        }

        fn draw(&mut self) -> u32 {
            self.random = scramble(self.random, 0, 0);
            (self.random % 50) as u32
        }

        fn restart(&mut self) {
            self.start = self.draw();
            self.steps = 0;
            self.done = self.done && self.has("stays ended");
        }

        fn write(&self, (state, cells, phase): (&mut [f32], &mut [u8], &mut u32)) {
            assert_eq!(state.len(), 2);
            assert_eq!(cells.len(), 2);
            state[0] = (self.start + self.steps) as f32;
            state[1] = self.carried as f32;
            cells[0] = self.steps.min(100) as u8;
            if !(self.has("partial write") && self.steps == 2) {
                cells[1] = self.start as u8;
            }
            *phase = self.steps % 4;
            if self.has("nan") {
                state[0] = f32::NAN;
            }
            if self.has("real outside") {
                state[1] = -1.0;
            }
            if self.has("byte outside") {
                cells[0] = 200;
            }
            if self.has("discrete at limit") {
                *phase = 4;
            }
            if self.has("last outside") && self.done {
                state[1] = -1.0;
            }
        }
    }

    impl EnvConfig for FaultyConfig {
        const NAME: &'static str = "Faulty";
        const VERSION: u32 = 1;
        type Env = Faulty;

        fn build(&self) -> Result<Faulty, SettingError> {
            check(self.fault != "does not build", "fault", "something else")?;
            let mut env = Faulty {
                config: self.clone(),
                seed: 0,
                random: 0,
                start: 0,
                steps: 0,
                carried: 0,
                done: false,
            };
            env.restart();
            env.done = env.has("not ready when built");
            Ok(env)
        }

        fn resolved(&self) -> Self {
            let mut resolved = self.clone();
            if self.fault == "resolved differs" {
                resolved.max_steps += 1;
            }
            resolved
        }
    }

    impl Environment for Faulty {
        type Action = Discrete;
        type Observation = (Array<f32>, Array<u8>, Discrete);

        fn action_space(&self) -> ActionSpace {
            ActionSpace::Discrete(if self.has("no actions") { 0 } else { 3 })
        }

        fn observation_space(&self) -> ObservationSpace {
            let high = if self.has("space follows the seed") {
                1e6 + (self.seed % 2) as f32
            } else {
                1e6
            };
            ObservationSpace::new([
                (
                    "state",
                    Space::Real {
                        shape: vec![2],
                        low: vec![0.0, 0.0],
                        high: vec![high, f32::INFINITY],
                        labels: if self.has("long label") {
                            vec!["l".repeat(300), "short".to_string()]
                        } else {
                            Vec::new()
                        },
                    },
                ),
                (
                    "cells",
                    Space::Byte {
                        shape: vec![2],
                        low: vec![0],
                        high: vec![100],
                    },
                ),
                ("phase", Space::Discrete(4)),
            ])
        }

        fn reset_into(&mut self, seed: Option<u64>, obs: (&mut [f32], &mut [u8], &mut u32)) {
            if let Some(seed) = seed {
                self.seed = seed;
                self.random = seed;
                if self.has("ignores the seed") {
                    self.random = CLOCK.fetch_add(1, Ordering::Relaxed);
                }
            } else if self.has("reset(None) differs") {
                self.random = CLOCK.fetch_add(1, Ordering::Relaxed);
            }
            self.restart();
            self.write(obs);
        }

        fn step_into(
            &mut self,
            action: u32,
            (state, cells, phase): (&mut [f32], &mut [u8], &mut u32),
        ) -> Result<StepOutcome, StepError> {
            let invalid = action >= 3;
            if invalid && self.has("checks the action first") {
                return Err(StepError::InvalidAction);
            }
            if self.done && !self.has("steps after the end") {
                if self.has("draws after the end") {
                    self.draw();
                }
                if self.has("writes after the end") {
                    self.write((&mut *state, &mut *cells, &mut *phase));
                }
                return Err(if self.has("wrong error after the end") {
                    StepError::InvalidAction
                } else {
                    StepError::EpisodeEnded
                });
            }
            if invalid {
                if self.has("draws for an invalid action") {
                    self.draw();
                }
                if self.has("counts an invalid action") {
                    self.steps += 1;
                }
                if self.has("writes for an invalid action") {
                    self.write((&mut *state, &mut *cells, &mut *phase));
                }
                if !self.has("accepts an invalid action") {
                    return Err(if self.has("wrong error for an invalid action") {
                        StepError::EpisodeEnded
                    } else {
                        StepError::InvalidAction
                    });
                }
            }
            if action == 2 && self.has("refuses a valid action") {
                return Err(StepError::InvalidAction);
            }
            self.steps += 1;
            if self.has("reset keeps a field") {
                self.carried += 1;
            }
            let terminated = false;
            // A limit of 0 means that episodes never end.
            let truncated = self.config.max_steps > 0 && self.steps >= self.config.max_steps;
            self.done = terminated || truncated;
            self.write((&mut *state, &mut *cells, &mut *phase));
            let reward = if self.has("infinite reward") {
                f32::INFINITY
            } else {
                (self.config.tens.0 + action) as f32
            };
            Ok(StepOutcome {
                reward,
                terminated,
                truncated,
            })
        }
    }

    fn faulty(fault: &str) -> FaultyConfig {
        FaultyConfig {
            fault: fault.to_string(),
            ..Default::default()
        }
    }

    #[track_caller]
    fn assert_breaks(config: &impl EnvConfig, rule: &'static str) -> String {
        let err = check_environment(config).expect_err("the fault was not reported");
        assert_eq!(err.rule, rule, "{}", err.detail);
        err.detail
    }

    #[test]
    fn test_sound_environment_passes() {
        assert_eq!(check_environment(&faulty("")), Ok(()));
        let endless = FaultyConfig {
            max_steps: 0,
            ..Default::default()
        };
        assert_eq!(check_environment(&endless), Ok(()));
    }

    #[test]
    fn test_spaces_rule_is_reported() {
        for fault in ["does not build", "no actions", "space follows the seed"] {
            assert_breaks(&faulty(fault), SPACES);
        }
    }

    #[test]
    fn test_bounds_rule_is_reported() {
        for (fault, named) in [
            ("nan", "value 0 of part \"state\" is NaN"),
            ("real outside", "value 1 of part \"state\" is -1"),
            ("byte outside", "value 0 of part \"cells\" is 200"),
            ("discrete at limit", "part \"phase\" is 4"),
            ("last outside", "seed 0, step 5"),
            ("infinite reward", "the reward is inf"),
        ] {
            let detail = assert_breaks(&faulty(fault), BOUNDS);
            assert!(detail.contains(named), "{fault}: {detail}");
        }
    }

    #[test]
    fn test_accepted_actions_rule_is_reported() {
        for fault in [
            "refuses a valid action",
            "stays ended",
            "not ready when built",
        ] {
            assert_breaks(&faulty(fault), ACCEPTS);
        }
    }

    #[test]
    fn test_repeats_rule_is_reported() {
        for fault in ["reset keeps a field", "ignores the seed", "partial write"] {
            assert_breaks(&faulty(fault), REPEATS);
        }
    }

    #[test]
    fn test_reset_without_seed_rule_is_reported() {
        assert_breaks(&faulty("reset(None) differs"), CONTINUES);
    }

    #[test]
    fn test_invalid_action_rule_is_reported() {
        for fault in [
            "accepts an invalid action",
            "wrong error for an invalid action",
            "draws for an invalid action",
            "counts an invalid action",
            "writes for an invalid action",
        ] {
            assert_breaks(&faulty(fault), INVALID);
        }
    }

    #[test]
    fn test_ended_episode_rule_is_reported() {
        for fault in [
            "steps after the end",
            "draws after the end",
            "writes after the end",
            "wrong error after the end",
            "checks the action first",
        ] {
            assert_breaks(&faulty(fault), ENDED);
        }
    }

    #[test]
    fn test_settings_rule_is_reported() {
        assert_breaks(
            &FaultyConfig {
                even: Even(3),
                ..Default::default()
            },
            SETTINGS,
        );
        assert_breaks(
            &FaultyConfig {
                tens: Tens(5),
                ..Default::default()
            },
            SETTINGS,
        );
        assert_breaks(&faulty("resolved differs"), SETTINGS);
    }

    #[test]
    fn test_message_limits_rule_is_reported() {
        let detail = assert_breaks(&faulty(&"x".repeat(5000)), LIMITS);
        assert!(detail.contains("fault"), "{detail}");
        let detail = assert_breaks(&faulty("long label"), LIMITS);
        assert!(detail.contains("labels"), "{detail}");
    }

    settings! {
        #[derive(Copy)]
        struct PushConfig {
            /// Which infinite or missing value the environment wrongly accepts.
            pub accepts: u32 = 0,
        }
    }

    struct Push {
        accepts: u32,
        total: f32,
        steps: u32,
    }

    impl EnvConfig for PushConfig {
        const NAME: &'static str = "Push";
        const VERSION: u32 = 1;
        type Env = Push;

        fn build(&self) -> Result<Push, SettingError> {
            Ok(Push {
                accepts: self.accepts,
                total: 0.0,
                steps: 0,
            })
        }
    }

    impl Environment for Push {
        type Action = Continuous;
        type Observation = Array<f32>;

        fn action_space(&self) -> ActionSpace {
            ActionSpace::Continuous {
                low: vec![-1.0, f32::NEG_INFINITY],
                high: vec![1.0, f32::INFINITY],
                labels: Vec::new(),
            }
        }

        fn observation_space(&self) -> ObservationSpace {
            ObservationSpace::single(
                "total",
                Space::Real {
                    shape: vec![1],
                    low: vec![-100.0],
                    high: vec![100.0],
                    labels: Vec::new(),
                },
            )
        }

        fn reset_into(&mut self, _seed: Option<u64>, obs: &mut [f32]) {
            self.total = 0.0;
            self.steps = 0;
            obs.copy_from_slice(&[self.total]);
        }

        fn step_into(&mut self, action: &[f32], obs: &mut [f32]) -> Result<StepOutcome, StepError> {
            if self.steps == 8 {
                return Err(StepError::EpisodeEnded);
            }
            let allowed = |index: usize, value: f32| {
                value.is_finite()
                    || (self.accepts == 1 && index == 1 && value.is_nan())
                    || (self.accepts == 2 && index == 0 && value == f32::INFINITY)
            };
            if !action.iter().enumerate().all(|(i, &v)| allowed(i, v)) {
                return Err(StepError::InvalidAction);
            }
            self.steps += 1;
            if action[0].is_finite() {
                self.total += action[0];
            }
            obs.copy_from_slice(&[self.total]);
            Ok(StepOutcome {
                reward: 0.0,
                terminated: self.steps == 8,
                truncated: false,
            })
        }
    }

    #[test]
    fn test_every_continuous_value_is_tried_with_nan_and_infinity() {
        assert_eq!(check_environment(&PushConfig { accepts: 0 }), Ok(()));
        for accepts in [1, 2] {
            assert_breaks(&PushConfig { accepts }, INVALID);
        }
    }

    struct DynamicTestEnv {
        fault: &'static str,
        continuous: bool,
        random: u64,
        start: u32,
        steps: u32,
        done: bool,
    }

    impl DynamicTestEnv {
        fn new(fault: &'static str, continuous: bool) -> Self {
            let mut env = DynamicTestEnv {
                fault,
                continuous,
                random: 0,
                start: 0,
                steps: 0,
                done: false,
            };
            env.restart();
            env.done = fault == "unready";
            env
        }

        fn draw(&mut self) -> u32 {
            self.random = scramble(self.random, 0, 0);
            (self.random % 50) as u32
        }

        fn restart(&mut self) {
            self.start = self.draw();
            self.steps = 0;
            self.done = false;
        }

        fn write(&self, mut obs: DynamicRow<'_>) {
            let PartMut::Real(state) = obs.part(0) else {
                panic!("expected real part");
            };
            state[0] = (self.start + self.steps) as f32;
            state[1] = if self.fault == "outside" && self.steps == 2 {
                -1.0
            } else {
                self.steps as f32
            };
            let PartMut::Byte(cells) = obs.part(1) else {
                panic!("expected byte part");
            };
            cells[0] = self.steps.min(100) as u8;
            cells[1] = self.start as u8;
            let PartMut::Discrete(phase) = obs.part(2) else {
                panic!("expected discrete part");
            };
            *phase = self.steps % 4;
        }
    }

    impl Environment for DynamicTestEnv {
        type Action = Dynamic;
        type Observation = Dynamic;

        fn action_space(&self) -> ActionSpace {
            if self.continuous {
                ActionSpace::Continuous {
                    low: vec![-1.0, -2.0],
                    high: vec![1.0, 2.0],
                    labels: Vec::new(),
                }
            } else {
                ActionSpace::Discrete(3)
            }
        }

        fn observation_space(&self) -> ObservationSpace {
            ObservationSpace::new([
                (
                    "state",
                    Space::Real {
                        shape: vec![2],
                        low: vec![0.0, 0.0],
                        high: vec![1000.0, 1000.0],
                        labels: Vec::new(),
                    },
                ),
                (
                    "cells",
                    Space::Byte {
                        shape: vec![2],
                        low: vec![0],
                        high: vec![100],
                    },
                ),
                ("phase", Space::Discrete(4)),
            ])
        }

        fn reset_into(&mut self, seed: Option<u64>, obs: DynamicRow<'_>) {
            if let Some(seed) = seed {
                self.random = if self.fault == "ignores seed" {
                    CLOCK.fetch_add(1, Ordering::Relaxed)
                } else {
                    seed
                };
            }
            self.restart();
            self.write(obs);
        }

        fn step_into(
            &mut self,
            action: DynamicAction<'_>,
            obs: DynamicRow<'_>,
        ) -> Result<StepOutcome, StepError> {
            if self.done && self.fault != "plays on" {
                return Err(StepError::EpisodeEnded);
            }
            let reward = match (self.continuous, action) {
                (false, DynamicAction::Discrete(a)) if a < 3 || self.fault == "takes any" => {
                    (a % 3) as f32
                }
                (true, DynamicAction::Continuous(values))
                    if values.len() == 2 && values.iter().all(|v| v.is_finite()) =>
                {
                    values[0] + values[1]
                }
                _ => return Err(StepError::InvalidAction),
            };
            self.steps += 1;
            let truncated = self.steps >= 5;
            self.done = truncated;
            self.write(obs);
            Ok(StepOutcome {
                reward,
                terminated: false,
                truncated,
            })
        }
    }

    #[test]
    fn test_check_built_environment_with_dynamic_env() {
        assert_eq!(
            check_built_environment(|| Ok(DynamicTestEnv::new("", false))),
            Ok(())
        );
        assert_eq!(
            check_built_environment(|| Ok(DynamicTestEnv::new("", true))),
            Ok(())
        );

        for (fault, rule) in [
            ("ignores seed", REPEATS),
            ("outside", BOUNDS),
            ("unready", ACCEPTS),
            ("takes any", INVALID),
            ("plays on", ENDED),
        ] {
            let err =
                check_built_environment(|| Ok(DynamicTestEnv::new(fault, false))).expect_err(fault);
            assert_eq!(err.rule, rule, "{fault}: {}", err.detail);
        }

        let err = check_built_environment(|| Err::<DynamicTestEnv, _>("boom".to_string()))
            .expect_err("build error was not reported");
        assert_eq!(err.rule, SPACES, "{}", err.detail);
        assert!(err.detail.contains("boom"), "{}", err.detail);
    }
}
