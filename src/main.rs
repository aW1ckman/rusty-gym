use std::{env, net::SocketAddr, process::ExitCode, time::Duration};

use rusty_gym::{
    envs::registry::Registry,
    remote::server::{Server, ServerConfig},
};

const USAGE: &str = "\
Usage: rusty-gym [ADDRESS] [OPTIONS]

Serves batches of environments to rusty-gym clients until it is stopped.

ADDRESS is an IP address or host name with a port, such as 0.0.0.0:7450.
Without it, the server listens on 127.0.0.1:7450, which only this machine can reach.

Options:
  --max-memory-mib N  Memory for all batches together, in MiB (default 4096)
  --idle-minutes N    End a batch after N minutes without a request (default 60, 0 for never)
  -h, --help          Show this message";

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Serve(ServerConfig),
    ShowUsage,
}

fn main() -> ExitCode {
    // An argument that is not valid Unicode cannot be an address, so it may be changed here and
    // fail later with a clear message.
    let args = env::args_os()
        .skip(1)
        .map(|arg| arg.to_string_lossy().into_owned());
    let result = match parse_args(args) {
        Ok(Command::ShowUsage) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Ok(Command::Serve(config)) => bind(config),
        Err(message) => Err(message),
    };

    let (server, address) = match result {
        Ok(bound) => bound,
        Err(message) => {
            eprintln!("error: {message}");
            return ExitCode::FAILURE;
        }
    };
    println!("rusty-gym server listening on {address}");
    if !address.ip().is_loopback() {
        eprintln!(
            "warning: other machines can reach this server, and it has no login or encryption; use it only on a network where you trust everyone, and never on the public internet"
        );
    }
    server.run()
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let mut config = ServerConfig::default();
    let mut address = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(Command::ShowUsage),
            "--max-memory-mib" => {
                config.max_memory = whole_number(&arg, args.next())?
                    .checked_mul(1024 * 1024)
                    .filter(|&bytes| bytes > 0)
                    .ok_or_else(|| {
                        format!("{arg} is zero or too large; pass a number such as 4096")
                    })?;
            }
            "--idle-minutes" => {
                let seconds = whole_number(&arg, args.next())?
                    .checked_mul(60)
                    .ok_or_else(|| format!("{arg} is too large; pass 0 for no limit"))?;
                config.idle_timeout = (seconds > 0).then(|| Duration::from_secs(seconds));
            }
            option if option.starts_with('-') => {
                return Err(format!(
                    "unknown option {option}; run with --help for usage"
                ));
            }
            _ if address.is_some() => {
                return Err("more than one address given; pass one address or none".to_string());
            }
            _ => address = Some(arg),
        }
    }
    if let Some(address) = address {
        config.address = address;
    }
    Ok(Command::Serve(config))
}

fn whole_number(option: &str, value: Option<String>) -> Result<u64, String> {
    let value = value.ok_or_else(|| format!("{option} needs a value; pass a whole number"))?;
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
            format!(
                "cannot listen on {requested} ({err}); use a free address with a port, such as 127.0.0.1:7450"
            )
        })
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use super::*;

    fn parse(args: &[&str]) -> Result<Command, String> {
        parse_args(args.iter().map(|arg| arg.to_string()))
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
    fn test_bind_uses_the_address_given() {
        let (_server, address) = bind(config("127.0.0.1:0")).unwrap();
        assert!(address.ip().is_loopback());
        assert_ne!(address.port(), 0);
    }
}
