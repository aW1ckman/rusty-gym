//! Compares this copy of rusty-gym with the last release.
//!
//! Without options, it lets the client of each play on the server of the other, and fails if any
//! result differs from the release, unless the changelog announces a breaking change. With
//! `--speed` it times both in turn.

use std::{env, fs, process::ExitCode};

const CHANGELOG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../CHANGELOG.md");
const SPEED_RUNS: usize = 101;

/// Writes the same functions for one version of the library, because the types of two versions
/// have nothing in common.
macro_rules! version {
    ($name:ident) => {
        mod $name {
            use std::{hint::black_box, thread, time::Instant};

            use $name::{
                core::{
                    batch::{Autoreset, Batch, BatchError, BatchStep},
                    layout::{Actions, PartData},
                    spaces::ActionSpace,
                },
                envs::{registry::Registry, spec::BatchSpec},
                open::{Location, environments, open},
                remote::{
                    client::RemoteConfig,
                    server::{Server, ServerConfig},
                },
            };

            /// Starts a server that runs until the program ends, and returns its address.
            pub fn serve() -> String {
                let config = ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    ..ServerConfig::default()
                };
                let server = Server::bind(config, Registry::with_builtins()).unwrap();
                let address = server.local_addr().unwrap().to_string();
                thread::spawn(move || server.run());
                address
            }

            fn location(address: Option<&str>) -> Location {
                address.map_or(Location::InProcess, |address| {
                    Location::Remote(RemoteConfig::new(address))
                })
            }

            /// Lists every environment with its version and settings, as text.
            pub fn list(address: Option<&str>) -> Result<Vec<(String, String)>, String> {
                let environments = environments(&location(address)).map_err(|e| e.to_string())?;
                Ok(environments
                    .into_iter()
                    .map(|env| {
                        let settings: Vec<_> = env
                            .settings
                            .iter()
                            .map(|setting| format!("{}={:?}", setting.name, setting.default))
                            .collect();
                        let about = format!("version {}, {}", env.version, settings.join(", "));
                        (env.name, about)
                    })
                    .collect())
            }

            /// Plays 16 copies of `env` for 400 steps and returns every number of every step.
            pub fn play(
                address: Option<&str>,
                env: &str,
                next_step: bool,
            ) -> Result<Vec<u32>, String> {
                let mut spec = BatchSpec::named(env, 16);
                if next_step {
                    spec.autoreset = Autoreset::NextStep;
                }
                let mut batch = open(&spec, &location(address)).map_err(|e| e.to_string())?;
                batch.reset(Some(3)).map_err(|e| e.to_string())?;
                let mut numbers = Vec::new();
                for time in 0..400 {
                    let step = act(batch.as_mut(), time).map_err(|e| e.to_string())?;
                    record(&step, &mut numbers);
                }
                Ok(numbers)
            }

            fn act(batch: &mut dyn Batch, time: usize) -> Result<BatchStep<'_>, BatchError> {
                let count = batch.env_count();
                let choice = |i: usize| (time * 5 + time / 3 + i * 3) % 7;
                let limit = match batch.action_space() {
                    ActionSpace::Discrete(limit) => Some(*limit),
                    _ => None,
                };
                match limit {
                    Some(limit) => {
                        let actions: Vec<_> =
                            (0..count).map(|i| choice(i) as u32 % limit).collect();
                        batch.step(Actions::Discrete(&actions))
                    }
                    // Pendulum is the only one, with one value for each environment.
                    None => {
                        let actions: Vec<_> =
                            (0..count).map(|i| choice(i) as f32 * 0.5 - 1.5).collect();
                        batch.step(Actions::Continuous(&actions))
                    }
                }
            }

            fn record(step: &BatchStep<'_>, numbers: &mut Vec<u32>) {
                for observations in [step.observations, step.final_observations] {
                    for (_, part) in observations.parts() {
                        match part {
                            PartData::Real(values) => {
                                numbers.extend(values.iter().map(|value| value.to_bits()));
                            }
                            PartData::Byte(values) => {
                                numbers.extend(values.iter().map(|&value| u32::from(value)));
                            }
                            PartData::Discrete(values) => numbers.extend(values),
                            _ => panic!("unknown kind of observation; teach it to this program"),
                        }
                    }
                }
                numbers.extend(step.rewards.iter().map(|reward| reward.to_bits()));
                numbers.extend(step.terminated.iter().map(|&flag| u32::from(flag)));
                numbers.extend(step.truncated.iter().map(|&flag| u32::from(flag)));
                numbers.extend(step.final_indices.iter().map(|&index| index as u32));
                numbers.extend(step.final_returns.iter().map(|total| total.to_bits()));
                numbers.extend(step.final_lengths);
            }

            /// Returns the microseconds that one step of `count` copies of `env` takes.
            pub fn time(address: Option<&str>, env: &str, count: usize, steps: usize) -> f64 {
                let mut batch = open(&BatchSpec::named(env, count), &location(address)).unwrap();
                batch.reset(Some(1)).unwrap();
                let actions = vec![1; count];
                let start = Instant::now();
                for _ in 0..steps {
                    black_box(batch.step(Actions::Discrete(&actions)).unwrap());
                }
                start.elapsed().as_secs_f64() * 1e6 / steps as f64
            }
        }
    };
}

version!(current);
version!(released);

fn main() -> ExitCode {
    match env::args().nth(1).as_deref() {
        None => compare_results(),
        Some("--speed") => {
            compare_speed();
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("error: unknown option {other}; use --speed or nothing");
            ExitCode::FAILURE
        }
    }
}

fn compare_results() -> ExitCode {
    let new_server = self::current::serve();
    let old_server = self::released::serve();
    let mut differences = Vec::new();

    let expected = self::released::list(None).expect("the release lists its environments");
    // This copy may have more environments than the release, and must still have all of those.
    for (who, list) in [
        ("this copy", self::current::list(None)),
        (
            "new client, old server",
            self::current::list(Some(&old_server)),
        ),
        (
            "old client, new server",
            self::released::list(Some(&new_server)),
        ),
    ] {
        match list {
            Ok(list) => differences.extend(
                expected
                    .iter()
                    .filter(|env| !list.contains(env))
                    .map(|(name, _)| format!("{name}: {who} lists it differently")),
            ),
            Err(err) => differences.push(format!("{who} cannot list environments: {err}")),
        }
    }

    for (name, _) in &expected {
        for next_step in [false, true] {
            let old = self::released::play(None, name, next_step).expect("the release plays");
            let mode = if next_step { "next step" } else { "same step" };
            for (who, new) in [
                ("this copy", self::current::play(None, name, next_step)),
                (
                    "new client, old server",
                    self::current::play(Some(&old_server), name, next_step),
                ),
                (
                    "old client, new server",
                    self::released::play(Some(&new_server), name, next_step),
                ),
            ] {
                match new {
                    Ok(new) if new == old => {}
                    Ok(_) => differences.push(format!("{name}, {mode}: {who} gives other results")),
                    Err(err) => differences.push(format!("{name}, {mode}: {who} fails: {err}")),
                }
            }
        }
    }

    if differences.is_empty() {
        println!(
            "{} environments agree with the last release",
            expected.len()
        );
        return ExitCode::SUCCESS;
    }
    println!("{}", differences.join("\n"));
    if announces_breaking_change(&fs::read_to_string(CHANGELOG).expect("cannot read CHANGELOG.md"))
    {
        println!("accepted, because the changelog announces a breaking change");
        return ExitCode::SUCCESS;
    }
    eprintln!(
        "error: this copy does not work with the last release; undo the change, or announce it \
         under \"Unreleased\" in CHANGELOG.md with a line that starts with **Breaking.**"
    );
    ExitCode::FAILURE
}

/// Whether the section of `changelog` for unreleased changes has a breaking one.
fn announces_breaking_change(changelog: &str) -> bool {
    changelog
        .split("\n## ")
        .find(|section| section.starts_with("[Unreleased]"))
        .is_some_and(|section| section.contains("\n- **Breaking.**"))
}

fn compare_speed() {
    let new_server = self::current::serve();
    let old_server = self::released::serve();
    println!("microseconds for one step of a whole batch, as the median of {SPEED_RUNS} runs");
    println!(
        "{:<28} {:>10} {:>10} {:>8}",
        "", "released", "this copy", "change"
    );
    for (env, count) in [
        ("CartPole", 1),
        ("CartPole", 256),
        ("CartPole", 4_096),
        ("CartPole", 32_768),
        ("Pong", 4_096),
        ("MiniGridDoorKey", 4_096),
    ] {
        report(env, count, "", None, None);
        if count <= 4_096 && env == "CartPole" {
            report(env, count, " server", Some(&new_server), Some(&old_server));
        }
    }
}

fn report(env: &str, count: usize, place: &str, new: Option<&str>, old: Option<&str>) {
    let steps = if new.is_some() {
        100
    } else {
        (100_000 / count).clamp(5, 5_000)
    };
    let (mut current, mut released) = (Vec::new(), Vec::new());
    for run in 0..SPEED_RUNS {
        // Taking turns at going first spreads any slow moment of the machine over both.
        if run % 2 == 0 {
            current.push(self::current::time(new, env, count, steps));
            released.push(self::released::time(old, env, count, steps));
        } else {
            released.push(self::released::time(old, env, count, steps));
            current.push(self::current::time(new, env, count, steps));
        }
    }
    let (current, released) = (median(current), median(released));
    println!(
        "{:<28} {released:>10.3} {current:>10.3} {:>+7.1}%",
        format!("{env} {count}{place}"),
        (current / released - 1.0) * 100.0
    );
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_only_unreleased_breaking_changes_count() {
        let changelog = |unreleased: &str, released: &str| {
            format!(
                "# Changelog\n\n## [Unreleased]\n\n{unreleased}\n\n## [0.1.0] (2026-12-30)\n\n{released}\n"
            )
        };
        assert!(announces_breaking_change(&changelog(
            "- A fix\n- **Breaking.** A change",
            "- A fix"
        )));
        assert!(!announces_breaking_change(&changelog(
            "- A fix",
            "- **Breaking.** A change"
        )));
        assert!(!announces_breaking_change("# Changelog\n"));
    }
}
