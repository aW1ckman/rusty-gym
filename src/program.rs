//! The server program, which `src/main.rs` and the Python package both run.

use std::{
    ffi::OsString,
    io::{self, Write},
    net::SocketAddr,
    path::{Path, PathBuf},
    process::ExitCode,
    time::Duration,
};

use crate::{
    envs::registry::Registry,
    remote::{
        server::{CertificateFiles, LogTarget, Server, ServerConfig},
        users,
    },
};

const USAGE: &str = "\
Usage:
  rusty-gym [ADDRESS] [OPTIONS]
  rusty-gym add-user FILE NAME...
  rusty-gym remove-user FILE NAME

Serves batches of environments to rusty-gym clients until it is stopped,
or edits a server's list of users.

ADDRESS is an IP address or host name with a port, such as 0.0.0.0:7450.
Without it, the server listens on 127.0.0.1:7450, which only this machine can reach.

Options:
  --max-memory-mib N  Memory for all batches together, in MiB (default 4096)
  --idle-minutes N    End a batch after N minutes without a request (default 60, 0 for never)
  --users FILE        Require a login, with the users in FILE (needs --features tls)
  --cert FILE         Encrypt connections with the PEM certificate in FILE (needs --key and --features tls)
  --key FILE          Private key for --cert, in PEM form (needs --cert and --features tls)
  --log WHERE         Record logins, refusals and batches: stderr, off or a directory for
                      one file a day (default stderr with --users, otherwise off)
  --log-days N        Delete files in the log directory after N days (default 14)
  --log-without-addresses
                      Leave the addresses of clients out of the log
  -h, --help          Show this message

Commands (need --features tls):
  add-user FILE NAME...  Add one or more users to FILE and print each token once
  remove-user FILE NAME  Remove NAME from FILE

The Python package always has the feature tls.";

const DEFAULT_LOG_DAYS: u32 = 14;

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Serve(ServerConfig),
    AddUser { file: PathBuf, names: Vec<String> },
    RemoveUser { file: PathBuf, name: String },
    ShowUsage,
}

/// Runs the server program with `args`, which leave out the name of the program.
///
/// Serves until the process ends, or edits a list of users and returns. Prints to stdout and
/// stderr. Returns a failure after printing the reason if an option is wrong, the server cannot
/// start or the list cannot be changed.
pub fn run(args: impl Iterator<Item = OsString>) -> ExitCode {
    let command = match parse_args(args) {
        Ok(command) => command,
        Err(message) => {
            eprintln!("error: {message}");
            return ExitCode::FAILURE;
        }
    };

    match command {
        Command::ShowUsage => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Command::AddUser { file, names } => {
            let mut out = io::stdout().lock();
            let mut err = io::stderr().lock();
            match run_add_user(&file, &names, &mut out, &mut err) {
                Ok(()) => ExitCode::SUCCESS,
                Err(message) => {
                    eprintln!("error: {message}");
                    ExitCode::FAILURE
                }
            }
        }
        Command::RemoveUser { file, name } => match run_remove_user(&file, &name) {
            Ok(()) => ExitCode::SUCCESS,
            Err(message) => {
                eprintln!("error: {message}");
                ExitCode::FAILURE
            }
        },
        Command::Serve(config) => {
            let has_users = config.users.is_some();
            let has_certificate = config.certificate.is_some();
            let (server, address) = match bind(config) {
                Ok(bound) => bound,
                Err(message) => {
                    eprintln!("error: {message}");
                    return ExitCode::FAILURE;
                }
            };
            println!("rusty-gym server listening on {address}");
            if let Some(warning) = exposure_warning(address, has_users, has_certificate) {
                eprintln!("{warning}");
            }
            server.run()
        }
    }
}

fn exposure_warning(
    address: SocketAddr,
    has_users: bool,
    has_certificate: bool,
) -> Option<&'static str> {
    // A server with users and no certificate never listens on an address that others can reach.
    if address.ip().is_loopback() || has_users {
        return None;
    }
    match has_certificate {
        true => Some(
            "warning: other machines can reach this server, and it has no login; anyone who can reach the server can use it",
        ),
        false => Some(
            "warning: other machines can reach this server, and it has no login or encryption; use it only on a network where you trust everyone, and never on the public internet",
        ),
    }
}

fn run_add_user(
    file: &Path,
    names: &[String],
    out: &mut impl Write,
    err: &mut impl Write,
) -> Result<(), String> {
    let created = users::add_users(file, names).map_err(|e| e.to_string())?;
    let width = created
        .iter()
        .map(|(name, _)| name.len())
        .max()
        .unwrap_or(0);
    for (name, token) in created {
        writeln!(out, "{name:<width$}  {token}")
            .map_err(|e| format!("cannot write output ({e})"))?;
    }
    writeln!(
        err,
        "each token is shown only this once; store it safely and pass it on privately"
    )
    .map_err(|e| format!("cannot write message ({e})"))?;
    Ok(())
}

fn run_remove_user(file: &Path, name: &str) -> Result<(), String> {
    users::remove_user(file, name).map_err(|e| e.to_string())
}

fn parse_args(mut args: impl Iterator<Item = OsString>) -> Result<Command, String> {
    let Some(first) = args.next() else {
        return Ok(Command::Serve(ServerConfig::default()));
    };
    if first == "add-user" {
        return parse_add_user(args);
    }
    if first == "remove-user" {
        return parse_remove_user(args);
    }

    let mut config = ServerConfig::default();
    let mut address = None;
    let mut cert = None;
    let mut key = None;
    let mut log_days = None;
    let mut rest = std::iter::once(first).chain(args);

    while let Some(raw_arg) = rest.next() {
        let arg = raw_arg.to_string_lossy();
        match arg.as_ref() {
            "-h" | "--help" => return Ok(Command::ShowUsage),
            "--max-memory-mib" => {
                config.max_memory = whole_number(&arg, rest.next())?
                    .checked_mul(1024 * 1024)
                    .filter(|&bytes| bytes > 0)
                    .ok_or_else(|| {
                        format!("{arg} is zero or too large; pass a number such as 4096")
                    })?;
            }
            "--idle-minutes" => {
                let seconds = whole_number(&arg, rest.next())?
                    .checked_mul(60)
                    .ok_or_else(|| format!("{arg} is too large; pass 0 for no limit"))?;
                config.idle_timeout = (seconds > 0).then(|| Duration::from_secs(seconds));
            }
            "--users" => {
                config.users = Some(file_path(&arg, rest.next())?);
            }
            "--cert" => {
                cert = Some(file_path(&arg, rest.next())?);
            }
            "--key" => {
                key = Some(file_path(&arg, rest.next())?);
            }
            "--log" => {
                let value = rest.next().ok_or_else(|| {
                    format!("{arg} needs a value; pass stderr, off or a directory")
                })?;
                config.log.target = match value.to_str() {
                    Some("stderr") => LogTarget::Stderr,
                    Some("off") => LogTarget::Off,
                    _ => LogTarget::Directory {
                        path: PathBuf::from(value),
                        days: DEFAULT_LOG_DAYS,
                    },
                };
            }
            "--log-days" => {
                let days = whole_number(&arg, rest.next())?;
                let days = u32::try_from(days).ok().filter(|&days| days > 0);
                log_days = Some(days.ok_or_else(|| {
                    format!("{arg} is zero or too large; pass a number such as 14")
                })?);
            }
            "--log-without-addresses" => config.log.addresses = false,
            option if option.starts_with('-') => {
                return Err(format!(
                    "unknown option {option}; run with --help for usage"
                ));
            }
            _ if address.is_some() => {
                return Err("more than one address given; pass one address or none".to_string());
            }
            _ => address = Some(arg.into_owned()),
        }
    }

    config.certificate = match (cert, key) {
        (Some(chain), Some(key)) => Some(CertificateFiles { chain, key }),
        (Some(_), None) | (None, Some(_)) => {
            return Err(
                "--cert and --key must be used together; pass both --cert FILE and --key FILE"
                    .to_string(),
            );
        }
        (None, None) => None,
    };

    if let Some(wanted) = log_days {
        match &mut config.log.target {
            LogTarget::Directory { days, .. } => *days = wanted,
            _ => {
                return Err(
                    "--log-days needs a directory; pass --log DIRECTORY as well".to_string()
                );
            }
        }
    }

    if let Some(address) = address {
        config.address = address;
    }
    Ok(Command::Serve(config))
}

fn parse_add_user(mut args: impl Iterator<Item = OsString>) -> Result<Command, String> {
    let Some(first) = args.next() else {
        return Err(
            "add-user needs a users file and at least one user name; run with --help for usage"
                .to_string(),
        );
    };
    if first == "-h" || first == "--help" {
        return Ok(Command::ShowUsage);
    }
    let file = PathBuf::from(first);
    let names: Vec<String> = args.map(|arg| arg.to_string_lossy().into_owned()).collect();
    if names.is_empty() {
        return Err(
            "add-user needs at least one user name; usage: rusty-gym add-user FILE NAME..."
                .to_string(),
        );
    }
    Ok(Command::AddUser { file, names })
}

fn parse_remove_user(mut args: impl Iterator<Item = OsString>) -> Result<Command, String> {
    let Some(first) = args.next() else {
        return Err(
            "remove-user needs a users file and a user name; run with --help for usage".to_string(),
        );
    };
    if first == "-h" || first == "--help" {
        return Ok(Command::ShowUsage);
    }
    let file = PathBuf::from(first);
    let Some(name) = args.next() else {
        return Err(
            "remove-user needs a user name; usage: rusty-gym remove-user FILE NAME".to_string(),
        );
    };
    if args.next().is_some() {
        return Err(
            "remove-user takes one user name; usage: rusty-gym remove-user FILE NAME".to_string(),
        );
    }
    Ok(Command::RemoveUser {
        file,
        name: name.to_string_lossy().into_owned(),
    })
}

fn file_path(option: &str, value: Option<OsString>) -> Result<PathBuf, String> {
    value
        .map(PathBuf::from)
        .ok_or_else(|| format!("{option} needs a file path; pass a path after {option}"))
}

fn whole_number(option: &str, value: Option<OsString>) -> Result<u64, String> {
    let value = value
        .ok_or_else(|| format!("{option} needs a value; pass a whole number"))?
        .to_string_lossy()
        .into_owned();
    value
        .parse()
        .map_err(|_| format!("{option} cannot be {value:?}; pass a whole number"))
}

fn bind(config: ServerConfig) -> Result<(Server, SocketAddr), String> {
    let requested = config.address.clone();
    Server::bind(config, Registry::with_builtins())
        .and_then(|server| {
            let address = server.local_addr()?;
            Ok((server, address))
        })
        .map_err(|err| {
            // An error with a message of its own already says what to do.
            if err.get_ref().is_some() {
                return format!("cannot start on {requested}: {err}");
            }
            format!(
                "cannot listen on {requested} ({err}); use a free address with a port, such as 127.0.0.1:7450"
            )
        })
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        net::{IpAddr, Ipv4Addr, Ipv6Addr, TcpListener},
        sync::atomic::{AtomicU64, Ordering},
    };

    use super::*;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("rusty-gym-main-test-{}-{id}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            TempDir { path }
        }

        fn file(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn parse(args: &[&str]) -> Result<Command, String> {
        parse_args(args.iter().map(OsString::from))
    }

    fn config(address: &str) -> ServerConfig {
        ServerConfig {
            address: address.to_string(),
            ..ServerConfig::default()
        }
    }

    #[test]
    fn test_arguments_choose_the_address() {
        assert_eq!(parse(&[]), Ok(Command::Serve(ServerConfig::default())));
        assert_eq!(
            parse(&["0.0.0.0:9000"]),
            Ok(Command::Serve(config("0.0.0.0:9000")))
        );
        assert_eq!(parse(&["--help"]), Ok(Command::ShowUsage));
        assert_eq!(parse(&["127.0.0.1:1", "-h"]), Ok(Command::ShowUsage));
    }

    #[test]
    fn test_options_change_the_limits() {
        let expected = ServerConfig {
            max_memory: 512 * 1024 * 1024,
            idle_timeout: Some(Duration::from_secs(5 * 60)),
            ..config("0.0.0.0:9000")
        };
        for args in [
            [
                "0.0.0.0:9000",
                "--max-memory-mib",
                "512",
                "--idle-minutes",
                "5",
            ],
            [
                "--idle-minutes",
                "5",
                "--max-memory-mib",
                "512",
                "0.0.0.0:9000",
            ],
        ] {
            assert_eq!(parse(&args), Ok(Command::Serve(expected.clone())));
        }
        let Ok(Command::Serve(never)) = parse(&["--idle-minutes", "0"]) else {
            panic!("0 minutes means no limit");
        };
        assert_eq!(never.idle_timeout, None);
    }

    #[test]
    fn test_access_options_and_commands_parse() {
        let expected = ServerConfig {
            users: Some(PathBuf::from("users.txt")),
            certificate: Some(CertificateFiles {
                chain: PathBuf::from("cert.pem"),
                key: PathBuf::from("key.pem"),
            }),
            ..config("0.0.0.0:7450")
        };
        assert_eq!(
            parse(&[
                "0.0.0.0:7450",
                "--users",
                "users.txt",
                "--cert",
                "cert.pem",
                "--key",
                "key.pem",
            ]),
            Ok(Command::Serve(expected))
        );
        assert_eq!(
            parse(&["add-user", "users.txt", "alice", "bob"]),
            Ok(Command::AddUser {
                file: PathBuf::from("users.txt"),
                names: vec!["alice".to_string(), "bob".to_string()],
            })
        );
        assert_eq!(
            parse(&["remove-user", "users.txt", "alice"]),
            Ok(Command::RemoveUser {
                file: PathBuf::from("users.txt"),
                name: "alice".to_string(),
            })
        );
        assert_eq!(parse(&["add-user", "--help"]), Ok(Command::ShowUsage));
        assert_eq!(parse(&["remove-user", "-h"]), Ok(Command::ShowUsage));
        assert!(USAGE.contains("--features tls"));
        assert!(USAGE.contains("--users"));
        assert!(USAGE.contains("--cert"));
        assert!(USAGE.contains("--key"));
        assert!(USAGE.contains("add-user"));
        assert!(USAGE.contains("remove-user"));
    }

    #[test]
    fn test_options_choose_the_log() {
        let log = |args: &[&str]| match parse(args) {
            Ok(Command::Serve(config)) => config.log,
            other => panic!("{args:?} gave {other:?}"),
        };
        assert_eq!(log(&[]).target, LogTarget::Auto);
        assert!(log(&[]).addresses);
        assert_eq!(log(&["--log", "stderr"]).target, LogTarget::Stderr);
        assert_eq!(log(&["--log", "off"]).target, LogTarget::Off);
        let directory = |path: &str, days| LogTarget::Directory {
            path: PathBuf::from(path),
            days,
        };
        assert_eq!(log(&["--log", "logs"]).target, directory("logs", 14));
        assert_eq!(log(&["--log", "./off"]).target, directory("./off", 14));
        for args in [
            ["--log", "logs", "--log-days", "3"],
            ["--log-days", "3", "--log", "logs"],
        ] {
            assert_eq!(log(&args).target, directory("logs", 3));
        }
        assert!(!log(&["--log-without-addresses"]).addresses);

        for args in [
            vec!["--log"],
            vec!["--log", "logs", "--log-days"],
            vec!["--log", "logs", "--log-days", "0"],
            vec!["--log", "logs", "--log-days", "4294967296"],
            vec!["--log-days", "3"],
            vec!["--log", "stderr", "--log-days", "3"],
        ] {
            let message = parse(&args).unwrap_err();
            assert!(message.contains("--log"), "{message}");
        }
        for option in ["--log WHERE", "--log-days N", "--log-without-addresses"] {
            assert!(USAGE.contains(option));
        }
    }

    #[test]
    fn test_bad_arguments_are_rejected() {
        assert!(parse(&["--port"]).unwrap_err().contains("--port"));
        assert!(parse(&["127.0.0.1:1", "127.0.0.1:2"]).is_err());
        let huge = u64::MAX.to_string();
        for option in ["--max-memory-mib", "--idle-minutes"] {
            for args in [
                vec![option],
                vec![option, "-1"],
                vec![option, "ten"],
                vec![option, &huge],
            ] {
                let message = parse(&args).unwrap_err();
                assert!(message.contains(option), "{message}");
            }
        }
        assert!(parse(&["--max-memory-mib", "0"]).is_err());

        for option in ["--users", "--cert", "--key"] {
            let message = parse(&[option]).unwrap_err();
            assert!(message.contains(option), "{message}");
        }
        for args in [vec!["--cert", "cert.pem"], vec!["--key", "key.pem"]] {
            let message = parse(&args).unwrap_err();
            assert!(
                message.contains("--cert") && message.contains("--key"),
                "{message}"
            );
        }
        assert!(parse(&["add-user"]).is_err());
        assert!(parse(&["add-user", "users.txt"]).is_err());
        assert!(parse(&["remove-user"]).is_err());
        assert!(parse(&["remove-user", "users.txt"]).is_err());
        assert!(parse(&["remove-user", "users.txt", "alice", "bob"]).is_err());
    }

    #[test]
    fn test_exposure_warnings() {
        let loopback_v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 7450);
        let loopback_v6 = SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 7450);
        for addr in [loopback_v4, loopback_v6] {
            for users in [false, true] {
                for cert in [false, true] {
                    assert_eq!(exposure_warning(addr, users, cert), None);
                }
            }
        }

        let public = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 7450);
        let plain = exposure_warning(public, false, false).unwrap();
        assert!(plain.contains("no login or encryption"), "{plain}");

        let cert_only = exposure_warning(public, false, true).unwrap();
        assert!(
            cert_only.contains("anyone who can reach the server can use it"),
            "{cert_only}"
        );

        assert_eq!(exposure_warning(public, true, true), None);
    }

    #[test]
    fn test_add_and_remove_user_commands() {
        let dir = TempDir::new();
        let path = dir.file("users.txt");
        let mut out = Vec::new();
        let mut err = Vec::new();

        #[cfg(feature = "tls")]
        {
            run_add_user(
                &path,
                &["alice".to_string(), "bob".to_string()],
                &mut out,
                &mut err,
            )
            .unwrap();
            let stdout = String::from_utf8(out).unwrap();
            let stderr = String::from_utf8(err).unwrap();

            let lines: Vec<&str> = stdout.lines().collect();
            assert_eq!(lines.len(), 2, "{stdout}");
            assert!(lines[0].starts_with("alice  rgym_"), "{stdout}");
            assert!(lines[1].starts_with("bob    rgym_"), "{stdout}");
            assert_eq!(lines[0].find("rgym_"), lines[1].find("rgym_"));

            let alice_token = lines[0].split_whitespace().nth(1).unwrap();
            let bob_token = lines[1].split_whitespace().nth(1).unwrap();
            assert_eq!(stderr.lines().count(), 1, "{stderr}");
            assert!(stderr.contains("only this once"), "{stderr}");
            assert!(!stderr.contains(alice_token), "{stderr}");
            assert!(!stderr.contains(bob_token), "{stderr}");

            let dup_err = run_add_user(
                &path,
                &["alice".to_string()],
                &mut Vec::new(),
                &mut Vec::new(),
            )
            .unwrap_err();
            assert!(dup_err.contains("already exists"), "{dup_err}");

            run_remove_user(&path, "alice").unwrap();
            let missing_err = run_remove_user(&path, "alice").unwrap_err();
            assert!(
                missing_err.contains("not in the users file"),
                "{missing_err}"
            );
        }

        #[cfg(not(feature = "tls"))]
        {
            let add_err =
                run_add_user(&path, &["alice".to_string()], &mut out, &mut err).unwrap_err();
            assert!(add_err.contains("--features tls"), "{add_err}");
            assert!(out.is_empty());
            assert!(err.is_empty());

            let remove_err = run_remove_user(&path, "alice").unwrap_err();
            assert!(remove_err.contains("--features tls"), "{remove_err}");
        }
    }

    #[test]
    fn test_bind_with_access_options() {
        let dir = TempDir::new();
        let users_file = dir.file("users.txt");
        let tls_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tls");
        let cert = CertificateFiles {
            chain: tls_dir.join("server.pem"),
            key: tls_dir.join("server.key"),
        };

        #[cfg(feature = "tls")]
        {
            users::add_users(&users_file, &["alice".to_string()]).unwrap();
            let cfg = ServerConfig {
                users: Some(users_file),
                certificate: Some(cert),
                ..config("127.0.0.1:0")
            };
            let (_server, address) = bind(cfg).unwrap();
            assert!(address.ip().is_loopback());
        }

        #[cfg(not(feature = "tls"))]
        {
            let users_err = bind(ServerConfig {
                users: Some(users_file),
                ..config("127.0.0.1:0")
            })
            .err()
            .unwrap();
            assert!(users_err.contains("--features tls"), "{users_err}");

            let cert_err = bind(ServerConfig {
                certificate: Some(cert),
                ..config("127.0.0.1:0")
            })
            .err()
            .unwrap();
            assert!(cert_err.contains("--features tls"), "{cert_err}");
        }
    }

    #[test]
    fn test_bind_reports_the_address_it_could_not_use() {
        let taken = TcpListener::bind("127.0.0.1:0").unwrap();
        let taken_address = taken.local_addr().unwrap().to_string();
        for address in [taken_address.as_str(), "127.0.0.1"] {
            let message = bind(config(address)).err().unwrap();
            assert!(message.contains(address), "{message}");
        }
    }

    #[test]
    fn test_bind_explains_what_is_wrong_with_a_file() {
        let config = ServerConfig {
            users: Some(PathBuf::from("no-such-users-file")),
            ..config("127.0.0.1:0")
        };
        let message = bind(config).err().unwrap();
        assert!(
            message.starts_with("cannot start on 127.0.0.1:0: "),
            "{message}"
        );
        assert!(!message.contains("free address"), "{message}");
    }

    #[test]
    fn test_bind_uses_the_address_given() {
        let (_server, address) = bind(config("127.0.0.1:0")).unwrap();
        assert!(address.ip().is_loopback());
        assert_ne!(address.port(), 0);
    }
}
