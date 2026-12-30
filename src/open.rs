use std::fmt;

use crate::core::batch::{Batch, ConnectionError};
use crate::envs::{
    registry::{EnvInfo, Registry},
    spec::{BatchSpec, BatchSpecError},
};
use crate::remote::client::{RemoteBatch, RemoteConfig, check_request, list_environments};

/// Where a batch opened with [`open`] runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Location {
    InProcess,
    Remote(RemoteConfig),
}

/// Errors returned by [`open`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum OpenError {
    Spec(BatchSpecError),
    Connection(ConnectionError),
}

impl fmt::Display for OpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OpenError::Spec(err) => err.fmt(f),
            OpenError::Connection(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for OpenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            OpenError::Spec(err) => err.source(),
            OpenError::Connection(err) => err.source(),
        }
    }
}

/// Opens a [`Batch`] described by `spec`, either in-process or on a remote server.
/// In-process, a named spec uses the built-in environments; a spec made from a config needs no
/// registry. For a typed spec, validates `spec` before connecting so invalid settings fail the
/// same way in both locations.
/// Fails with [`OpenError::Spec`] if `spec` is invalid or [`OpenError::Connection`] if a remote
/// connection cannot be opened.
pub fn open(spec: &BatchSpec, location: &Location) -> Result<Box<dyn Batch>, OpenError> {
    match location {
        Location::InProcess => {
            let prepared = spec.prepare_in_process(None).map_err(OpenError::Spec)?;
            prepared
                .build(spec.count, spec.autoreset)
                .map_err(OpenError::Spec)
        }
        Location::Remote(config) => {
            let remote_spec = spec.prepare_remote().map_err(OpenError::Spec)?;
            check_request(&remote_spec, spec.count, spec.autoreset).map_err(OpenError::Spec)?;
            let batch = RemoteBatch::connect(&remote_spec, spec.count, spec.autoreset, config)
                .map_err(OpenError::Connection)?;
            Ok(Box::new(batch))
        }
    }
}

/// Lists the built-in environments for [`Location::InProcess`], or the environments registered on
/// the server at [`Location::Remote`].
/// Fails with [`ConnectionError`] if talking to the server fails or the server sends an invalid
/// reply.
pub fn environments(location: &Location) -> Result<Vec<EnvInfo>, ConnectionError> {
    match location {
        Location::InProcess => Ok(Registry::with_builtins().environments()),
        Location::Remote(config) => list_environments(config),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        error::Error,
        io,
        net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener},
        thread,
        time::Duration,
    };

    use socket2::{Domain, Protocol, Socket, Type};

    use super::*;
    use crate::core::{
        batch::{Autoreset, BatchCreateError, BatchError, RefusalCode},
        layout::Actions,
        spaces::ActionSpace,
    };
    use crate::envs::{
        cartpole::CartPoleConfig, gridworld::GridWorldConfig, pong::PongConfig,
        setting::SettingError,
    };
    use crate::remote::server::{Server, ServerConfig};

    fn start_server() -> SocketAddr {
        let server = Server::bind(
            ServerConfig {
                address: "127.0.0.1:0".to_string(),
                timeout: Duration::from_secs(5),
                ..ServerConfig::default()
            },
            Registry::with_builtins(),
        )
        .unwrap();
        let addr = server.local_addr().unwrap();
        thread::spawn(move || server.run());
        addr
    }

    // Returns an address that refuses connections while the sockets are kept. The port belongs to
    // the near end of a connection, because macOS ignores attempts to reach one that is only bound.
    fn refused_socket() -> ((Socket, TcpListener), SocketAddr) {
        let socket = Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP)).unwrap();
        let addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0);
        socket.bind(&addr.into()).unwrap();
        let bound = socket.local_addr().unwrap().as_socket().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        socket
            .connect(&listener.local_addr().unwrap().into())
            .unwrap();
        ((socket, listener), bound)
    }

    #[test]
    fn test_both_locations_give_the_same_results() {
        const COUNT: usize = 6;
        const STEPS: usize = 1000;
        const HALFWAY: usize = 500;
        const SEED: u64 = 5;

        let addr = start_server();
        let remote_loc = Location::Remote(RemoteConfig {
            timeout: Duration::from_secs(5),
            ..RemoteConfig::new(addr.to_string())
        });

        let base_specs = [
            BatchSpec::new(
                GridWorldConfig {
                    grid_size: (4, 5),
                    start_pos: (0, 0),
                    goal_pos: Some((3, 4)),
                    max_steps: 20,
                    goal_reward: 2.5,
                    timeout_reward: -0.5,
                    step_reward: -0.05,
                },
                COUNT,
            ),
            BatchSpec::new(
                CartPoleConfig {
                    max_steps: 120,
                    gravity: 12.0,
                    force_magnitude: 15.0,
                    angle_limit_degrees: 15.0,
                    step_reward: 2.0,
                    fall_reward: -1.0,
                    ..Default::default()
                },
                COUNT,
            ),
            BatchSpec::new(
                PongConfig {
                    max_steps: 200,
                    hit_reward: 0.25,
                    score_reward: 2.0,
                    concede_reward: -2.0,
                    ball_speed: 0.04,
                    paddle_height: 0.15,
                    opponent_reaction: 0.8,
                    opponent_error: 0.3,
                    ..Default::default()
                },
                COUNT,
            ),
            BatchSpec::named("GridWorld", COUNT)
                .set("grid_size", (4, 5))
                .set("max_steps", 20),
        ];

        for base in base_specs {
            for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
                let mut spec = base.clone();
                spec.autoreset = autoreset;
                let mut local = open(&spec, &Location::InProcess).unwrap();
                let mut remote = open(&spec, &remote_loc).unwrap();

                assert_eq!(local.env_count(), remote.env_count());
                assert_eq!(local.observation_space(), remote.observation_space());
                assert_eq!(local.action_space(), remote.action_space());
                assert_eq!(local.env(), remote.env());
                assert!(local.env().is_some());

                let &ActionSpace::Discrete(num_actions) = local.action_space() else {
                    panic!("expected discrete action space");
                };

                assert_eq!(
                    local.reset(Some(SEED)).unwrap(),
                    remote.reset(Some(SEED)).unwrap()
                );

                let mut any_finished = false;
                for step_idx in 0..STEPS {
                    if step_idx == HALFWAY {
                        let short_actions = [0u32; COUNT - 1];
                        let local_short = local.step(Actions::Discrete(&short_actions));
                        let remote_short = remote.step(Actions::Discrete(&short_actions));
                        assert_eq!(
                            local_short,
                            Err(BatchError::WrongActionCount {
                                expected: COUNT,
                                got: COUNT - 1,
                            })
                        );
                        assert_eq!(local_short, remote_short);

                        let mut invalid_actions = [0u32; COUNT];
                        invalid_actions[COUNT - 1] = num_actions;
                        let local_invalid = local.step(Actions::Discrete(&invalid_actions));
                        let remote_invalid = remote.step(Actions::Discrete(&invalid_actions));
                        assert_eq!(
                            local_invalid,
                            Err(BatchError::InvalidAction {
                                index: COUNT - 1,
                                action: num_actions,
                            })
                        );
                        assert_eq!(local_invalid, remote_invalid);
                    }

                    let actions: Vec<u32> = (0..COUNT)
                        .map(|env_idx| {
                            (((step_idx % 3) * 2 + env_idx + step_idx) as u32) % num_actions
                        })
                        .collect();
                    let local_step = local.step(Actions::Discrete(&actions)).unwrap();
                    let remote_step = remote.step(Actions::Discrete(&actions)).unwrap();
                    assert_eq!(local_step, remote_step);

                    if !local_step.final_indices.is_empty() {
                        any_finished = true;
                    }
                }

                assert!(any_finished, "expected at least one episode to finish");
                assert_eq!(local.reset(None).unwrap(), remote.reset(None).unwrap());
            }
        }
    }

    #[test]
    fn test_environments_lists_in_process_and_remote() {
        let addr = start_server();
        let remote_loc = Location::Remote(RemoteConfig {
            timeout: Duration::from_secs(5),
            ..RemoteConfig::new(addr.to_string())
        });
        let local = environments(&Location::InProcess).unwrap();
        let remote = environments(&remote_loc).unwrap();
        assert_eq!(local, remote);
        let names: Vec<&str> = local.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "CartPole",
                "GridWorld",
                #[cfg(feature = "minigrid")]
                "MiniGridDoorKey",
                #[cfg(feature = "minigrid")]
                "MiniGridEmpty",
                "Pendulum",
                "Pong"
            ]
        );
    }

    #[test]
    fn test_bad_specs_fail_the_same_way() {
        let (_guard, refused_addr) = refused_socket();
        let remote_loc = Location::Remote(RemoteConfig {
            timeout: Duration::from_secs(5),
            ..RemoteConfig::new(refused_addr.to_string())
        });

        let zero = BatchSpec::new(CartPoleConfig::default(), 0);
        let local_zero = open(&zero, &Location::InProcess).err().unwrap();
        let remote_zero = open(&zero, &remote_loc).err().unwrap();
        assert_eq!(
            local_zero,
            OpenError::Spec(BatchSpecError::Batch(BatchCreateError::Empty))
        );
        assert_eq!(local_zero, remote_zero);

        let bad_grid = BatchSpec::new(
            GridWorldConfig {
                grid_size: (4, 4),
                start_pos: (1, 1),
                goal_pos: Some((1, 1)),
                max_steps: 10,
                ..Default::default()
            },
            2,
        );
        let local_grid = open(&bad_grid, &Location::InProcess).err().unwrap();
        let remote_grid = open(&bad_grid, &remote_loc).err().unwrap();
        assert_eq!(
            local_grid,
            OpenError::Spec(BatchSpecError::Environment(SettingError::Invalid {
                setting: "goal_pos".to_string(),
                rule: "different from start_pos".to_string(),
            }))
        );
        assert_eq!(local_grid, remote_grid);
    }

    #[test]
    fn test_connection_failures_are_reported() {
        let (_guard, refused_addr) = refused_socket();
        let spec = BatchSpec::new(CartPoleConfig::default(), 2);

        let refused_loc = Location::Remote(RemoteConfig {
            timeout: Duration::from_secs(5),
            ..RemoteConfig::new(refused_addr.to_string())
        });
        assert_eq!(
            open(&spec, &refused_loc).err(),
            Some(OpenError::Connection(ConnectionError::Lost(
                io::ErrorKind::ConnectionRefused,
            )))
        );

        let missing_port = Location::Remote(RemoteConfig {
            timeout: Duration::from_secs(5),
            ..RemoteConfig::new("127.0.0.1")
        });
        assert_eq!(
            open(&spec, &missing_port).err(),
            Some(OpenError::Connection(ConnectionError::Lost(
                io::ErrorKind::InvalidInput,
            )))
        );
    }

    #[test]
    fn test_open_error_displays_inner_error() {
        let spec_err = BatchSpecError::Environment(SettingError::Invalid {
            setting: "goal_pos".to_string(),
            rule: "different from start_pos".to_string(),
        });
        let open_spec = OpenError::Spec(spec_err.clone());
        assert_eq!(open_spec.to_string(), spec_err.to_string());
        assert!(open_spec.source().is_none());

        let conn_cases = [
            ConnectionError::Lost(io::ErrorKind::ConnectionRefused),
            ConnectionError::TimedOut,
            ConnectionError::Refused {
                code: RefusalCode::BatchTooLarge,
                message: "too many environments; request fewer".to_string(),
            },
            ConnectionError::InvalidReply,
            ConnectionError::Insecure {
                message: "cannot send a token without encryption".to_string(),
            },
        ];
        for conn_err in conn_cases {
            let open_conn = OpenError::Connection(conn_err.clone());
            assert_eq!(open_conn.to_string(), conn_err.to_string());
            assert!(open_conn.source().is_none());
        }
    }

    #[test]
    fn test_settings_too_large_to_send_fail_before_connecting() {
        // Nothing listens here, so an attempt to connect would give another error.
        let (_guard, refused_addr) = refused_socket();
        let location = Location::Remote(RemoteConfig::new(refused_addr.to_string()));
        let spec = BatchSpec::named("CartPole", 2).set("gravity", "g".repeat(5000));
        let err = open(&spec, &location).err().unwrap();
        assert!(
            matches!(err, OpenError::Spec(BatchSpecError::TooLarge { .. })),
            "{err}"
        );
        assert!(!err.to_string().contains("refused"), "{err}");
    }

    #[cfg(feature = "tls")]
    #[test]
    fn test_tls_matches_in_process_and_lists_environments() {
        use std::{fs, path::PathBuf};

        use crate::remote::{client::Tls, server::CertificateFiles};

        const COUNT: usize = 6;
        const STEPS: usize = 200;
        const SEED: u64 = 11;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tls");
        let server = Server::bind(
            ServerConfig {
                address: "127.0.0.1:0".to_string(),
                timeout: Duration::from_secs(5),
                certificate: Some(CertificateFiles {
                    chain: dir.join("server.pem"),
                    key: dir.join("server.key"),
                }),
                ..ServerConfig::default()
            },
            Registry::with_builtins(),
        )
        .unwrap();
        let addr = server.local_addr().unwrap();
        thread::spawn(move || server.run());

        let pem = fs::read(dir.join("server.pem")).unwrap();
        let tls_loc = Location::Remote(RemoteConfig {
            timeout: Duration::from_secs(5),
            tls: Tls::Certificate(pem),
            ..RemoteConfig::new(addr.to_string())
        });

        assert_eq!(
            environments(&Location::InProcess).unwrap(),
            environments(&tls_loc).unwrap()
        );

        let specs = [
            BatchSpec::new(CartPoleConfig::default(), COUNT),
            BatchSpec::new(GridWorldConfig::default(), COUNT),
            BatchSpec::new(PongConfig::default(), COUNT),
        ];
        for base in specs {
            for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
                let mut spec = base.clone();
                spec.autoreset = autoreset;
                let mut local = open(&spec, &Location::InProcess).unwrap();
                let mut remote = open(&spec, &tls_loc).unwrap();

                assert_eq!(local.env(), remote.env());
                assert_eq!(
                    local.reset(Some(SEED)).unwrap(),
                    remote.reset(Some(SEED)).unwrap()
                );

                let &ActionSpace::Discrete(num_actions) = local.action_space() else {
                    panic!("expected discrete action space");
                };
                for step_idx in 0..STEPS {
                    let actions: Vec<u32> = (0..COUNT)
                        .map(|env_idx| ((step_idx + env_idx) as u32) % num_actions)
                        .collect();
                    assert_eq!(
                        local.step(Actions::Discrete(&actions)).unwrap(),
                        remote.step(Actions::Discrete(&actions)).unwrap()
                    );
                }
            }
        }
    }
}
