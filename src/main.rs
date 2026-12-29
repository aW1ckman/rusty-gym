use std::{env, net::SocketAddr, process::ExitCode};

use rusty_gym::{
    envs::registry::Registry,
    remote::server::{Server, ServerConfig},
};

const USAGE: &str = "\
Usage: rusty-gym [ADDRESS]

Serves batches of environments to rusty-gym clients until it is stopped.

ADDRESS is an IP address or host name with a port, such as 0.0.0.0:7450.
Without it, the server listens on 127.0.0.1:7450, which only this machine can reach.";

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Serve { address: Option<String> },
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
        Ok(Command::Serve { address }) => bind(address),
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
            "warning: other machines can reach this server, and it has no login or encryption; use it only on a network you trust"
        );
    }
    server.run()
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Command, String> {
    let Some(first) = args.next() else {
        return Ok(Command::Serve { address: None });
    };
    if first == "-h" || first == "--help" {
        return Ok(Command::ShowUsage);
    }
    if first.starts_with('-') {
        return Err(format!("unknown option {first}; run with --help for usage"));
    }
    if args.next().is_some() {
        return Err("more than one address given; pass one address or none".to_string());
    }
    Ok(Command::Serve {
        address: Some(first),
    })
}

fn bind(address: Option<String>) -> Result<(Server, SocketAddr), String> {
    let mut config = ServerConfig::default();
    if let Some(address) = address {
        config.address = address;
    }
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

    #[test]
    fn test_arguments_choose_the_address() {
        assert_eq!(parse(&[]), Ok(Command::Serve { address: None }));
        assert_eq!(
            parse(&["0.0.0.0:9000"]),
            Ok(Command::Serve {
                address: Some("0.0.0.0:9000".to_string())
            })
        );
        assert_eq!(parse(&["--help"]), Ok(Command::ShowUsage));
        assert_eq!(parse(&["-h"]), Ok(Command::ShowUsage));
    }

    #[test]
    fn test_bad_arguments_are_rejected() {
        assert!(parse(&["--port"]).unwrap_err().contains("--port"));
        assert!(parse(&["127.0.0.1:1", "127.0.0.1:2"]).is_err());
    }

    #[test]
    fn test_bind_reports_the_address_it_could_not_use() {
        let taken = TcpListener::bind("127.0.0.1:0").unwrap();
        let taken_address = taken.local_addr().unwrap().to_string();
        for address in [taken_address.as_str(), "127.0.0.1"] {
            let message = bind(Some(address.to_string())).err().unwrap();
            assert!(message.contains(address), "{message}");
        }
    }

    #[test]
    fn test_bind_uses_the_address_given() {
        let (_server, address) = bind(Some("127.0.0.1:0".to_string())).unwrap();
        assert!(address.ip().is_loopback());
        assert_ne!(address.port(), 0);
    }
}
