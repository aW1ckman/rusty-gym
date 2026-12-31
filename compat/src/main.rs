//! Compares this copy of rusty-gym with the last release.
//!
//! Without options, it lets the client of each play on the server of the other, and fails if
//! anything differs from the release, unless the changelog announces a breaking change since then.
//! With `--speed` it times both in turn.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::ExitCode,
};

const MANIFEST: &str = include_str!("../Cargo.toml");
const CHANGELOG: &str = include_str!("../../CHANGELOG.md");
const CERTIFICATES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data/tls");
const SPEED_RUNS: usize = 101;

/// A running server, and what a client needs to reach it.
struct Peer {
    address: String,
    /// Set for a server that asks for a login, over an encrypted connection.
    token: Option<String>,
}

/// How a client names the environment that it opens.
#[derive(Debug, Clone, Copy)]
enum Client {
    /// By name, with every default. This is what Python does.
    Named,
    /// By name, with one setting changed.
    Changed,
    /// By type, which sends every setting and the version of the environment.
    Typed,
}

/// Writes the same functions for one version of the library, because the types of two versions
/// have nothing in common.
macro_rules! version {
    ($name:ident) => {
        mod $name {
            use std::{fs, hint::black_box, path::Path, thread, time::Instant};

            use super::{CERTIFICATES, Client, Peer};
            use $name::{
                core::{
                    batch::{Autoreset, Batch, BatchError, BatchStep, ConnectionError},
                    layout::{Actions, Observations, PartData},
                    spaces::ActionSpace,
                },
                envs::{
                    cartpole::CartPoleConfig,
                    gridworld::GridWorldConfig,
                    minigrid::{MiniGridDoorKeyConfig, MiniGridEmptyConfig},
                    pendulum::PendulumConfig,
                    pong::PongConfig,
                    registry::Registry,
                    spec::BatchSpec,
                },
                open::{Location, OpenError, environments, open},
                remote::{
                    client::{RemoteConfig, Tls, Token},
                    server::{CertificateFiles, LogTarget, Server, ServerConfig},
                },
            };

            const COUNT: usize = 16;

            /// Starts a server that runs until the program ends, and returns its address. With a
            /// list of users, it asks for a login and encrypts every connection.
            pub fn serve(users: Option<&Path>) -> String {
                let mut config = ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    ..ServerConfig::default()
                };
                if let Some(users) = users {
                    config.users = Some(users.to_path_buf());
                    config.certificate = Some(CertificateFiles {
                        chain: Path::new(CERTIFICATES).join("server.pem"),
                        key: Path::new(CERTIFICATES).join("server.key"),
                    });
                    config.log.target = LogTarget::Off;
                }
                let server = Server::bind(config, Registry::with_builtins()).unwrap();
                let address = server.local_addr().unwrap().to_string();
                thread::spawn(move || server.run());
                address
            }

            fn location(server: Option<&Peer>) -> Location {
                let Some(server) = server else {
                    return Location::InProcess;
                };
                let mut config = RemoteConfig::new(server.address.as_str());
                if let Some(token) = &server.token {
                    let certificate = Path::new(CERTIFICATES).join("server.pem");
                    config.tls = Tls::Certificate(fs::read(certificate).unwrap());
                    config.token = Some(Token::new(token).unwrap());
                }
                Location::Remote(config)
            }

            /// Lists every environment with its version and settings, as text.
            pub fn list(server: Option<&Peer>) -> Result<Vec<(String, String)>, String> {
                let environments = environments(&location(server)).map_err(|e| e.to_string())?;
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

            fn typed(env: &str) -> BatchSpec {
                match env {
                    "CartPole" => BatchSpec::new(CartPoleConfig::default(), COUNT),
                    "GridWorld" => BatchSpec::new(GridWorldConfig::default(), COUNT),
                    "MiniGridDoorKey" => BatchSpec::new(MiniGridDoorKeyConfig::default(), COUNT),
                    "MiniGridEmpty" => BatchSpec::new(MiniGridEmptyConfig::default(), COUNT),
                    "Pendulum" => BatchSpec::new(PendulumConfig::default(), COUNT),
                    "Pong" => BatchSpec::new(PongConfig::default(), COUNT),
                    _ => panic!("no type for {env}; add it to this program"),
                }
            }

            /// Plays `env` for 400 steps, with one reset on the way. Returns the description of the
            /// batch and every number that it gave.
            pub fn play(
                server: Option<&Peer>,
                env: &str,
                client: Client,
                next_step: bool,
            ) -> Result<(String, Vec<u32>), String> {
                let mut spec = match client {
                    Client::Named => BatchSpec::named(env, COUNT),
                    Client::Changed => BatchSpec::named(env, COUNT).set("max_steps", 15),
                    Client::Typed => typed(env),
                };
                if next_step {
                    spec.autoreset = Autoreset::NextStep;
                }
                let mut batch = open(&spec, &location(server)).map_err(|e| e.to_string())?;
                let about = format!(
                    "{:?} {:?} {:?}",
                    batch.observation_space(),
                    batch.action_space(),
                    batch.env()
                );
                let mut numbers = Vec::new();
                for (seed, steps) in [(Some(3), 0..200), (None, 200..400)] {
                    let first = batch.reset(seed).map_err(|e| e.to_string())?;
                    record_observations(first, &mut numbers);
                    for time in steps {
                        let step = act(batch.as_mut(), time).map_err(|e| e.to_string())?;
                        record(&step, &mut numbers);
                    }
                }
                Ok((about, numbers))
            }

            /// Opens batches that `server` has to refuse, and returns the code of each refusal.
            pub fn refusals(server: &Peer) -> Vec<String> {
                let mut attempts = vec![
                    (BatchSpec::named("Chess", 1), location(Some(server))),
                    (
                        BatchSpec::named("CartPole", 1).set("wings", 2),
                        location(Some(server)),
                    ),
                    (
                        BatchSpec::named("CartPole", 1).set("gravity", "strong"),
                        location(Some(server)),
                    ),
                    (
                        BatchSpec::named("CartPole", 1).set("max_steps", 0),
                        location(Some(server)),
                    ),
                ];
                if server.token.is_some() {
                    let stranger = Peer {
                        address: server.address.clone(),
                        token: Some("0123456789abcdef".repeat(4)),
                    };
                    attempts.push((BatchSpec::named("CartPole", 1), location(Some(&stranger))));
                }
                attempts
                    .iter()
                    .map(|(spec, location)| match open(spec, location) {
                        Ok(_) => "opened".to_string(),
                        Err(OpenError::Connection(ConnectionError::Refused { code, .. })) => {
                            format!("{code:?}")
                        }
                        Err(err) => err.to_string(),
                    })
                    .collect()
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
                record_observations(step.observations, numbers);
                record_observations(step.final_observations, numbers);
                numbers.extend(step.rewards.iter().map(|reward| reward.to_bits()));
                numbers.extend(step.terminated.iter().map(|&flag| u32::from(flag)));
                numbers.extend(step.truncated.iter().map(|&flag| u32::from(flag)));
                numbers.extend(step.final_indices.iter().map(|&index| index as u32));
                numbers.extend(step.final_returns.iter().map(|total| total.to_bits()));
                numbers.extend(step.final_lengths);
            }

            fn record_observations(observations: Observations<'_>, numbers: &mut Vec<u32>) {
                for (_, part) in observations.parts() {
                    match part {
                        PartData::Real(values) => {
                            numbers.extend(values.iter().map(|value| value.to_bits()));
                        }
                        PartData::Byte(values) => {
                            numbers.extend(values.iter().map(|&value| u32::from(value)));
                        }
                        PartData::Discrete(values) => numbers.extend(values),
                        _ => panic!("unknown kind of observation; add it to this program"),
                    }
                }
            }

            /// Returns the microseconds that one step of `count` copies of `env` takes.
            pub fn time(server: Option<&Peer>, env: &str, count: usize, steps: usize) -> f64 {
                let mut batch = open(&BatchSpec::named(env, count), &location(server)).unwrap();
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
    let users = UsersFile::new();
    // The release writes the list, because an owner keeps theirs when they upgrade.
    let added = ::released::remote::users::add_users(&users.0, &["alice".to_string()]);
    let token = added.expect("the release adds a user").remove(0).1;
    let peer = |address, token| Peer { address, token };
    let mut differences = Vec::new();
    for (place, new_server, old_server) in [
        (
            "",
            peer(self::current::serve(None), None),
            peer(self::released::serve(None), None),
        ),
        (
            " with login",
            peer(self::current::serve(Some(&users.0)), Some(token.clone())),
            peer(self::released::serve(Some(&users.0)), Some(token.clone())),
        ),
    ] {
        compare_servers(place, &new_server, &old_server, &mut differences);
    }

    if differences.is_empty() {
        println!("this copy works with the last release, and gives the same results");
        return ExitCode::SUCCESS;
    }
    println!("{}", differences.join("\n"));
    if announces_breaking_change(CHANGELOG, released_version()) {
        println!("accepted, because the changelog announces a breaking change");
        return ExitCode::SUCCESS;
    }
    eprintln!(
        "error: this copy does not work with the last release; undo the change, or announce it \
         under \"Unreleased\" in CHANGELOG.md with a line that starts with **Breaking.**"
    );
    ExitCode::FAILURE
}

/// Adds everything that differs from the release to `differences`, in-process and with each client
/// on the other server.
fn compare_servers(
    place: &str,
    new_server: &Peer,
    old_server: &Peer,
    differences: &mut Vec<String>,
) {
    let here = "this copy".to_string();
    let new_client = format!("new client, old server{place}");
    let old_client = format!("old client, new server{place}");

    let expected = self::released::list(None).expect("the release lists its environments");
    // This copy may have more environments than the release, and must still have all of those.
    for (who, list) in [
        (&here, self::current::list(None)),
        (&new_client, self::current::list(Some(old_server))),
        (&old_client, self::released::list(Some(new_server))),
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

    let refusals = self::released::refusals(old_server);
    for (who, codes) in [
        (&new_client, self::current::refusals(old_server)),
        (&old_client, self::released::refusals(new_server)),
    ] {
        if codes != refusals {
            differences.push(format!("{who}: refusals are {codes:?}, not {refusals:?}"));
        }
    }

    for (name, _) in &expected {
        for client in [Client::Named, Client::Changed, Client::Typed] {
            for next_step in [false, true] {
                let (about, numbers) =
                    self::released::play(None, name, client, next_step).expect("the release plays");
                for (who, new) in [
                    (&here, self::current::play(None, name, client, next_step)),
                    (
                        &new_client,
                        self::current::play(Some(old_server), name, client, next_step),
                    ),
                    (
                        &old_client,
                        self::released::play(Some(new_server), name, client, next_step),
                    ),
                ] {
                    let what = match new {
                        Ok((new_about, _)) if new_about != about => {
                            "describes it differently".into()
                        }
                        Ok((_, new_numbers)) if new_numbers != numbers => {
                            "gives other results".into()
                        }
                        Ok(_) => continue,
                        Err(err) => format!("fails: {err}"),
                    };
                    let mode = if next_step { "next step" } else { "same step" };
                    differences.push(format!("{name} ({client:?}, {mode}): {who} {what}"));
                }
            }
        }
    }
}

/// A place for a list of users, removed at the end.
struct UsersFile(PathBuf);

impl UsersFile {
    fn new() -> Self {
        let name = format!("rusty-gym-compat-{}.txt", std::process::id());
        UsersFile(env::temp_dir().join(name))
    }
}

impl Drop for UsersFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(Path::new(&self.0));
    }
}

/// The version of the last release, from this program's manifest.
fn released_version() -> &'static str {
    MANIFEST
        .lines()
        .find(|line| line.starts_with("released ="))
        .and_then(|line| line.split("version = \"=").nth(1))
        .and_then(|rest| rest.split('"').next())
        .expect("Cargo.toml names the exact version of `released`")
}

/// Whether `changelog` has a breaking change that is newer than the release `last`.
fn announces_breaking_change(changelog: &str, last: &str) -> bool {
    changelog
        .split(&format!("\n## [{last}]"))
        .next()
        .is_some_and(|newer| newer.contains("\n- **Breaking.**"))
}

fn compare_speed() {
    let peer = |address| Peer {
        address,
        token: None,
    };
    let new_server = peer(self::current::serve(None));
    let old_server = peer(self::released::serve(None));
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

fn report(env: &str, count: usize, place: &str, new: Option<&Peer>, old: Option<&Peer>) {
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
    fn test_only_newer_breaking_changes_count() {
        let changelog = |unreleased: &str, newer: &str, last: &str| {
            format!(
                "# Changelog\n\n## [Unreleased]\n\n{unreleased}\n\n## [0.2.0] (2027-01-02)\n\n{newer}\n\n\
                 ## [0.1.0] (2026-12-30)\n\n{last}\n"
            )
        };
        let (fix, breaking) = ("- A fix", "- **Breaking.** A change");
        assert!(announces_breaking_change(
            &changelog(breaking, fix, fix),
            "0.1.0"
        ));
        // The entry has its number already, but the release is not published yet.
        assert!(announces_breaking_change(
            &changelog(fix, breaking, fix),
            "0.1.0"
        ));
        assert!(!announces_breaking_change(
            &changelog(fix, fix, breaking),
            "0.1.0"
        ));
        assert!(!announces_breaking_change(
            &changelog(fix, breaking, fix),
            "0.2.0"
        ));
    }

    #[test]
    fn test_the_manifest_names_a_release() {
        let parts: Vec<_> = released_version().split('.').collect();
        assert_eq!(parts.len(), 3);
        assert!(parts.iter().all(|part| part.parse::<u32>().is_ok()));
        assert!(CHANGELOG.contains(&format!("\n## [{}]", released_version())));
    }
}
