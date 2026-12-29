use std::{
    convert::Infallible,
    io,
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::Duration,
};

use socket2::{SockRef, TcpKeepalive};

use crate::core::batch::{Batch, BatchError, ConnectionError, RefusalCode};
use crate::envs::spec::{BatchSpec, BatchSpecError, BuiltEnv};
use crate::remote::{
    connection::{Connection, ReceiveError},
    protocol::{
        ActionBuffer, BatchShape, MessageError, MessageKind, Refusal, decode_open, decode_reset,
        decode_step, encode_failed, encode_observations, encode_opened, encode_stepped,
    },
};

type BatchBuilder = fn(&BatchSpec, BuiltEnv) -> Result<Box<dyn Batch>, BatchSpecError>;

/// Settings and resource limits for a [`Server`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerConfig {
    pub address: String,
    pub max_batches: usize,
    pub max_connections: usize,
    pub max_envs_per_batch: usize,
    pub max_message_len: usize,
    pub timeout: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            address: "127.0.0.1:7450".to_string(),
            max_batches: 64,
            max_connections: 128,
            max_envs_per_batch: 65_536,
            max_message_len: 64 * 1024 * 1024,
            timeout: Duration::from_secs(30),
        }
    }
}

struct Slots {
    in_use: AtomicUsize,
    limit: usize,
}

struct SlotGuard {
    slots: Arc<Slots>,
}

impl Slots {
    fn new(limit: usize) -> Self {
        Slots {
            in_use: AtomicUsize::new(0),
            limit,
        }
    }

    fn try_claim(self: &Arc<Self>) -> Option<SlotGuard> {
        let mut current = self.in_use.load(Ordering::Acquire);
        loop {
            if current >= self.limit {
                return None;
            }
            match self.in_use.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(SlotGuard {
                        slots: Arc::clone(self),
                    });
                }
                Err(actual) => current = actual,
            }
        }
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        self.slots.in_use.fetch_sub(1, Ordering::Release);
    }
}

/// TCP server that runs one batch per client connection.
pub struct Server {
    listener: TcpListener,
    config: Arc<ServerConfig>,
    connections: Arc<Slots>,
    batches: Arc<Slots>,
    build_batch: BatchBuilder,
}

impl Server {
    /// Binds a server to `config.address` without starting to accept connections.
    /// Fails with [`io::ErrorKind::InvalidInput`] if `config.timeout` is zero, or with any error
    /// from binding the TCP listener.
    pub fn bind(config: ServerConfig) -> io::Result<Self> {
        if config.timeout.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "server timeout must be greater than zero; pass a positive duration",
            ));
        }

        let listener = TcpListener::bind(&config.address)?;
        let connections = Arc::new(Slots::new(config.max_connections));
        let batches = Arc::new(Slots::new(config.max_batches));

        Ok(Server {
            listener,
            config: Arc::new(config),
            connections,
            batches,
            build_batch: BatchSpec::build_from,
        })
    }

    /// Returns the local socket address the server is bound to.
    /// Fails if the operating system cannot report the listener address.
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Accepts connections indefinitely, serving one batch per connection on its own thread.
    pub fn run(self) -> ! {
        loop {
            let stream = match self.listener.accept() {
                Ok((stream, _)) => stream,
                Err(_) => {
                    // Pause briefly so a persistent error such as running out of file descriptors
                    // neither stops the server nor spins a CPU core.
                    thread::sleep(Duration::from_millis(50));
                    continue;
                }
            };

            let Some(conn_slot) = self.connections.try_claim() else {
                drop(stream);
                continue;
            };

            let config = Arc::clone(&self.config);
            let batches = Arc::clone(&self.batches);
            let build_batch = self.build_batch;

            let _ = thread::Builder::new()
                .name("rusty-gym-conn".to_string())
                .spawn(move || {
                    let _conn_slot = conn_slot;
                    serve_connection(stream, &config, &batches, build_batch);
                });
        }
    }
}

fn enable_keepalive(stream: &TcpStream) -> io::Result<()> {
    let keepalive = TcpKeepalive::new()
        .with_time(Duration::from_secs(60))
        .with_interval(Duration::from_secs(10));
    SockRef::from(stream).set_tcp_keepalive(&keepalive)
}

/// Why a connection ends.
enum Ending {
    /// The client asked for something it cannot have, and is told so.
    Refused(Refusal),
    /// The connection itself failed or was closed, so nothing more can be said.
    Disconnected,
}

impl Ending {
    fn refused(code: RefusalCode, message: impl Into<String>) -> Self {
        Ending::Refused(Refusal {
            code,
            message: message.into(),
        })
    }
}

impl From<ConnectionError> for Ending {
    fn from(_: ConnectionError) -> Self {
        Ending::Disconnected
    }
}

impl From<MessageError> for Ending {
    fn from(err: MessageError) -> Self {
        Ending::Refused(err.into())
    }
}

impl From<ReceiveError> for Ending {
    fn from(err: ReceiveError) -> Self {
        match err {
            ReceiveError::Connection(err) => err.into(),
            ReceiveError::Message(err) => err.into(),
        }
    }
}

impl From<BatchError> for Ending {
    fn from(err: BatchError) -> Self {
        Ending::refused(RefusalCode::InvalidRequest, err.to_string())
    }
}

impl From<BatchSpecError> for Ending {
    fn from(err: BatchSpecError) -> Self {
        Ending::refused(RefusalCode::InvalidSettings, err.to_string())
    }
}

fn serve_connection(
    stream: TcpStream,
    config: &ServerConfig,
    batches: &Arc<Slots>,
    build_batch: BatchBuilder,
) {
    if enable_keepalive(&stream).is_err() {
        return;
    }
    let Ok(mut conn) = Connection::new(stream, config.timeout) else {
        return;
    };
    let Err(ending) = serve_batch(&mut conn, config, batches, build_batch);
    if let Ending::Refused(refusal) = ending {
        let mut wire_out = Vec::new();
        encode_failed(&refusal, &mut wire_out);
        // The connection closes next, whether or not the client gets this.
        let _ = conn.send(&wire_out);
    }
}

fn serve_batch(
    conn: &mut Connection,
    config: &ServerConfig,
    batches: &Arc<Slots>,
    build_batch: BatchBuilder,
) -> Result<Infallible, Ending> {
    let mut open_body = Vec::new();
    conn.receive(&[MessageKind::Open], None, &mut open_body)?;
    let spec = decode_open(&open_body)?;
    let first = check_limits(&spec, config)?;
    let Some(_batch_slot) = batches.try_claim() else {
        return Err(Ending::refused(
            RefusalCode::ServerFull,
            format!(
                "server already holds its limit of {} open batches; try again later",
                config.max_batches
            ),
        ));
    };
    // Everything whose size depends on the batch is declared after `_batch_slot`, so that its
    // memory is freed before the place is given back, including while unwinding from a panic.
    let mut batch = build_batch(&spec, first)?;
    let shape = BatchShape::for_spaces(
        batch.env_count(),
        batch.observation_space(),
        batch.action_space(),
    )
    .ok_or_else(|| {
        Ending::refused(
            RefusalCode::BatchTooLarge,
            format!(
                "replies for this batch could exceed {} bytes, the limit of this server; request fewer environments",
                config.max_message_len
            ),
        )
    })?;
    let mut wire_in = Vec::new();
    let mut wire_out = Vec::new();

    encode_opened(&shape, &mut wire_out);
    conn.send(&wire_out)?;

    let mut actions = ActionBuffer::new(&shape);
    loop {
        conn.wait_for_message()?;
        let allowed = [MessageKind::Reset, MessageKind::Step];
        if conn.receive(&allowed, Some(&shape), &mut wire_in)? == MessageKind::Reset {
            let seed = decode_reset(&wire_in)?;
            encode_observations(batch.reset(seed)?, &mut wire_out);
        } else {
            decode_step(&wire_in, &shape, &mut actions)?;
            encode_stepped(&batch.step(actions.as_actions())?, &mut wire_out);
        }
        conn.send(&wire_out)?;
    }
}

// Builds only one environment, so that a batch beyond a limit costs almost nothing to refuse.
fn check_limits(spec: &BatchSpec, config: &ServerConfig) -> Result<BuiltEnv, Ending> {
    if spec.count > config.max_envs_per_batch {
        return Err(Ending::refused(
            RefusalCode::BatchTooLarge,
            format!(
                "batch has {} environments; request at most {}, the limit of this server",
                spec.count, config.max_envs_per_batch
            ),
        ));
    }
    let first = spec.validate_one()?;
    match BatchShape::for_spaces(
        spec.count,
        &first.observation_space(),
        &first.action_space(),
    ) {
        Some(shape) if shape.largest_reply() <= config.max_message_len => Ok(first),
        _ => Err(Ending::refused(
            RefusalCode::BatchTooLarge,
            format!(
                "replies for this batch could exceed {} bytes, the limit of this server; request fewer environments",
                config.max_message_len
            ),
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        io::Write,
        time::{Duration, Instant},
    };

    use super::*;
    use crate::core::{
        batch::{Autoreset, BatchEnv},
        environment::{Environment, StepError, StepOutcome},
        layout::{Actions, Array, Continuous, Discrete, Observations},
        spaces::{ActionSpace, ObservationSpace, Space},
    };
    use crate::envs::{
        cartpole::{CartPole, CartPoleConfig},
        gridworld::GridWorldConfig,
        pong::PongConfig,
    };
    use crate::remote::{
        client::{RemoteBatch, RemoteConfig},
        protocol::{
            ANY_KIND, HEADER_LEN, MAX_TEXT_MESSAGE, PartBuffers, StepBuffers, VERSION,
            decode_failed, decode_observations, decode_opened, decode_stepped, encode_open,
            encode_reset, encode_step,
        },
    };

    const TEST_TIMEOUT: Duration = Duration::from_secs(5);

    fn start_server(config: ServerConfig) -> SocketAddr {
        let server = Server::bind(config).unwrap();
        let addr = server.local_addr().unwrap();
        thread::spawn(move || server.run());
        addr
    }

    fn raw_connect(addr: SocketAddr) -> Connection {
        let stream = TcpStream::connect(addr).unwrap();
        Connection::new(stream, TEST_TIMEOUT).unwrap()
    }

    fn open_raw_cartpole(addr: SocketAddr, count: usize) -> (Connection, BatchShape) {
        let mut conn = raw_connect(addr);
        let spec = BatchSpec::new(CartPoleConfig::default(), count);
        let mut out = Vec::new();
        let mut body = Vec::new();
        encode_open(&spec, &mut out);
        conn.send(&out).unwrap();
        assert_eq!(
            conn.receive(ANY_KIND, None, &mut body).unwrap(),
            MessageKind::Opened
        );
        let (obs_values, action_size) = decode_opened(&body).unwrap();
        let env = CartPole::default();
        let shape =
            BatchShape::for_spaces(count, &env.observation_space(), &env.action_space()).unwrap();
        assert_eq!(obs_values, shape.total_obs_values());
        assert_eq!(action_size, shape.opened_action_size());
        (conn, shape)
    }

    fn expect_refusal_and_close(
        conn: &mut Connection,
        shape: Option<&BatchShape>,
        expected_code: RefusalCode,
    ) -> Refusal {
        let mut body = Vec::new();
        assert_eq!(
            conn.receive(ANY_KIND, shape, &mut body).unwrap(),
            MessageKind::Failed
        );
        let refusal = decode_failed(&body).unwrap();
        assert_eq!(refusal.code, expected_code);
        assert!(matches!(
            conn.receive(ANY_KIND, None, &mut body),
            Err(ReceiveError::Connection(ConnectionError::Lost(_)))
        ));
        refusal
    }

    fn retry_until<T, E, F>(limit: Duration, mut op: F) -> T
    where
        F: FnMut() -> Result<T, E>,
        E: std::fmt::Debug,
    {
        let deadline = Instant::now() + limit;
        loop {
            match op() {
                Ok(value) => return value,
                Err(err) => {
                    assert!(
                        Instant::now() < deadline,
                        "timed out waiting for retry to succeed; last error: {err:?}"
                    );
                    thread::sleep(Duration::from_millis(10));
                }
            }
        }
    }

    fn connect_remote_cartpole(
        addr: SocketAddr,
        count: usize,
    ) -> Result<RemoteBatch, ConnectionError> {
        let spec = BatchSpec::new(CartPoleConfig::default(), count);
        let first = spec.validate_one().unwrap();
        let config = RemoteConfig {
            address: addr.to_string(),
            timeout: TEST_TIMEOUT,
        };
        RemoteBatch::connect_with_spaces(
            &spec,
            first.observation_space(),
            first.action_space(),
            &config,
        )
    }

    #[test]
    fn test_bad_requests_are_refused() {
        let addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            timeout: TEST_TIMEOUT,
            ..ServerConfig::default()
        });

        let mut healthy = connect_remote_cartpole(addr, 2).unwrap();
        healthy.reset(Some(1)).unwrap();

        // Another version.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(&BatchSpec::new(CartPoleConfig::default(), 2), &mut out);
            let bad_version = VERSION + 1;
            out[9..13].copy_from_slice(&bad_version.to_le_bytes());
            conn.send(&out).unwrap();
            expect_refusal_and_close(&mut conn, None, RefusalCode::WrongVersion);
        }

        // Unknown environment.
        {
            let mut conn = raw_connect(addr);
            let mut body = Vec::new();
            body.extend_from_slice(b"RGYM");
            body.extend_from_slice(&VERSION.to_le_bytes());
            body.extend_from_slice(&7u32.to_le_bytes());
            body.extend_from_slice(b"Mystery");
            body.extend_from_slice(&1u32.to_le_bytes());
            let mut msg = Vec::new();
            msg.extend_from_slice(&(body.len() as u32).to_le_bytes());
            msg.push(MessageKind::Open as u8);
            msg.extend_from_slice(&body);
            conn.send(&msg).unwrap();
            expect_refusal_and_close(&mut conn, None, RefusalCode::UnknownEnvironment);
        }

        // Bad settings (each environment returns InvalidSettings with the SettingError text).
        let bad_specs = [
            (
                BatchSpec::new(
                    GridWorldConfig {
                        grid_size: (4, 4),
                        start_pos: (1, 1),
                        goal_pos: Some((1, 1)),
                        max_steps: 10,
                        ..Default::default()
                    },
                    2,
                ),
                "goal_pos must be different from start_pos",
            ),
            (
                BatchSpec::new(
                    CartPoleConfig {
                        gravity: f32::NAN,
                        ..Default::default()
                    },
                    2,
                ),
                "gravity must be between 0 and 100",
            ),
            (
                BatchSpec::new(
                    PongConfig {
                        ball_size: 0.0,
                        ..Default::default()
                    },
                    2,
                ),
                "ball_size must be above 0 and below 0.5",
            ),
        ];
        for (spec, expected_message) in bad_specs {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(&spec, &mut out);
            conn.send(&out).unwrap();
            let refusal = expect_refusal_and_close(&mut conn, None, RefusalCode::InvalidSettings);
            assert_eq!(refusal.message, expected_message);
        }

        // Step before Open. Like the next few requests, it is refused on its header. Sending more
        // than that could reset the connection on some systems and lose the reply.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_step(Actions::Discrete(&[0, 1]), &mut out);
            conn.send(&out[..HEADER_LEN]).unwrap();
            expect_refusal_and_close(&mut conn, None, RefusalCode::InvalidRequest);
        }

        // A second Open.
        {
            let (mut conn, shape) = open_raw_cartpole(addr, 2);
            let mut out = Vec::new();
            encode_open(&BatchSpec::new(CartPoleConfig::default(), 2), &mut out);
            conn.send(&out[..HEADER_LEN]).unwrap();
            expect_refusal_and_close(&mut conn, Some(&shape), RefusalCode::InvalidRequest);
        }

        // An unknown kind.
        {
            let mut conn = raw_connect(addr);
            conn.send(&[0, 0, 0, 0, 99]).unwrap();
            expect_refusal_and_close(&mut conn, None, RefusalCode::InvalidRequest);
        }

        // A header with an impossible length.
        {
            let mut conn = raw_connect(addr);
            let too_long = (MAX_TEXT_MESSAGE as u32) + 1;
            let mut header = [0u8; 5];
            header[0..4].copy_from_slice(&too_long.to_le_bytes());
            header[4] = MessageKind::Open as u8;
            conn.send(&header).unwrap();
            expect_refusal_and_close(&mut conn, None, RefusalCode::InvalidRequest);
        }

        // A kind that only a server sends. Its header alone is refused, so that a client cannot
        // make the server hold memory for a message that it will not accept.
        {
            let (mut conn, shape) = open_raw_cartpole(addr, 2);
            let mut header = [0u8; 5];
            header[0..4].copy_from_slice(&(shape.largest_reply() as u32).to_le_bytes());
            header[4] = MessageKind::Stepped as u8;
            conn.send(&header).unwrap();
            expect_refusal_and_close(&mut conn, Some(&shape), RefusalCode::InvalidRequest);
        }

        // An invalid action.
        {
            let (mut conn, shape) = open_raw_cartpole(addr, 2);
            let mut out = Vec::new();
            encode_step(Actions::Discrete(&[0, 2]), &mut out);
            conn.send(&out).unwrap();
            expect_refusal_and_close(&mut conn, Some(&shape), RefusalCode::InvalidRequest);
        }

        // The batch opened before all bad requests still works afterwards.
        assert!(healthy.step(Actions::Discrete(&[0, 1])).is_ok());
    }

    #[test]
    fn test_limits_are_enforced() {
        // CartPole has 1 Real part of 4 floats (16 bytes), so largest_reply = count * 50 + 4:
        // count = 2 -> 104 bytes (fits in 120), count = 3 -> 154 bytes (exceeds 120).
        let addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            max_batches: 1,
            max_connections: 4,
            max_envs_per_batch: 4,
            max_message_len: 120,
            timeout: TEST_TIMEOUT,
        });

        // Too many environments.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(&BatchSpec::new(CartPoleConfig::default(), 5), &mut out);
            conn.send(&out).unwrap();
            let refusal = expect_refusal_and_close(&mut conn, None, RefusalCode::BatchTooLarge);
            assert!(refusal.message.contains('4'));
        }

        // Reply above max_message_len.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(&BatchSpec::new(CartPoleConfig::default(), 3), &mut out);
            conn.send(&out).unwrap();
            let refusal = expect_refusal_and_close(&mut conn, None, RefusalCode::BatchTooLarge);
            assert!(refusal.message.contains("120"));
        }

        // Fill the single batch slot, then verify a second batch is refused with ServerFull.
        let mut first = connect_remote_cartpole(addr, 2).unwrap();
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(&BatchSpec::new(CartPoleConfig::default(), 2), &mut out);
            conn.send(&out).unwrap();
            let refusal = expect_refusal_and_close(&mut conn, None, RefusalCode::ServerFull);
            assert!(refusal.message.contains('1'));
        }
        assert!(first.reset(Some(1)).is_ok());

        // Close the first batch and verify its place can be used again.
        drop(first);
        let mut replacement = retry_until(TEST_TIMEOUT, || connect_remote_cartpole(addr, 2));
        assert!(replacement.reset(Some(2)).is_ok());
    }

    #[test]
    fn test_too_many_connections_are_closed() {
        let addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            max_batches: 1,
            max_connections: 1,
            timeout: TEST_TIMEOUT,
            ..ServerConfig::default()
        });

        let first = connect_remote_cartpole(addr, 2).unwrap();

        let mut extra = raw_connect(addr);
        let mut body = Vec::new();
        assert!(matches!(
            extra.receive(ANY_KIND, None, &mut body),
            Err(ReceiveError::Connection(ConnectionError::Lost(_)))
        ));

        drop(first);
        let mut replacement = retry_until(TEST_TIMEOUT, || connect_remote_cartpole(addr, 2));
        assert!(replacement.reset(Some(3)).is_ok());
    }

    #[test]
    fn test_stalled_clients_are_dropped() {
        let addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            max_batches: 2,
            max_connections: 2,
            timeout: Duration::from_millis(500),
            ..ServerConfig::default()
        });

        // Keep one idle batch open throughout so we also test waiting 1,000 ms between requests.
        let mut idle = connect_remote_cartpole(addr, 2).unwrap();
        idle.reset(Some(10)).unwrap();
        let idle_since = Instant::now();

        // Client that sends half an Open.
        {
            let mut stream = TcpStream::connect(addr).unwrap();
            let mut open_msg = Vec::new();
            encode_open(&BatchSpec::new(CartPoleConfig::default(), 2), &mut open_msg);
            stream.write_all(&open_msg[..open_msg.len() / 2]).unwrap();
            let mut conn = Connection::new(stream, TEST_TIMEOUT).unwrap();
            let mut body = Vec::new();
            assert!(matches!(
                conn.receive(ANY_KIND, None, &mut body),
                Err(ReceiveError::Connection(ConnectionError::Lost(_)))
            ));
        }

        // Client that sends half a Step (retrying open also confirms the previous slot returned).
        {
            let (mut conn, shape) = retry_until(TEST_TIMEOUT, || {
                let stream = TcpStream::connect(addr).map_err(|e| e.to_string())?;
                let mut conn = Connection::new(stream, TEST_TIMEOUT).map_err(|e| e.to_string())?;
                let mut open_msg = Vec::new();
                encode_open(&BatchSpec::new(CartPoleConfig::default(), 2), &mut open_msg);
                conn.send(&open_msg).map_err(|e| format!("{e:?}"))?;
                let mut body = Vec::new();
                match conn.receive(ANY_KIND, None, &mut body) {
                    Ok(MessageKind::Opened) => {
                        let _ = decode_opened(&body).unwrap();
                        let env = CartPole::default();
                        let shape = BatchShape::for_spaces(
                            2,
                            &env.observation_space(),
                            &env.action_space(),
                        )
                        .unwrap();
                        Ok((conn, shape))
                    }
                    other => Err(format!("{other:?}")),
                }
            });

            let mut step_msg = Vec::new();
            encode_step(Actions::Discrete(&[0, 1]), &mut step_msg);
            conn.send(&step_msg[..step_msg.len() / 2]).unwrap();
            let mut body = Vec::new();
            assert!(matches!(
                conn.receive(ANY_KIND, Some(&shape), &mut body),
                Err(ReceiveError::Connection(ConnectionError::Lost(_)))
            ));
        }

        // Client that trickles a Step byte by byte, each well inside 500 ms.
        {
            const TRICKLE_COUNT: usize = 60;
            let mut stream = retry_until(TEST_TIMEOUT, || {
                let stream = TcpStream::connect(addr).map_err(|e| e.to_string())?;
                let raw = stream.try_clone().map_err(|e| e.to_string())?;
                let mut conn = Connection::new(stream, TEST_TIMEOUT).map_err(|e| e.to_string())?;
                let mut open_msg = Vec::new();
                encode_open(
                    &BatchSpec::new(CartPoleConfig::default(), TRICKLE_COUNT),
                    &mut open_msg,
                );
                conn.send(&open_msg).map_err(|e| format!("{e:?}"))?;
                let mut body = Vec::new();
                match conn.receive(ANY_KIND, None, &mut body) {
                    Ok(MessageKind::Opened) => Ok(raw),
                    other => Err(format!("{other:?}")),
                }
            });

            let mut step_msg = Vec::new();
            encode_step(Actions::Discrete(&[0u32; TRICKLE_COUNT]), &mut step_msg);
            let start = Instant::now();
            let mut closed_during_write = false;
            for &byte in &step_msg {
                if stream.write_all(&[byte]).is_err() {
                    closed_during_write = true;
                    break;
                }
                thread::sleep(Duration::from_millis(15));
            }
            if !closed_during_write {
                let mut conn = Connection::new(stream, TEST_TIMEOUT).unwrap();
                let mut body = Vec::new();
                assert!(matches!(
                    conn.receive(ANY_KIND, None, &mut body),
                    Err(ReceiveError::Connection(ConnectionError::Lost(_)))
                ));
            }
            assert!(
                start.elapsed() < Duration::from_millis(3000),
                "trickling client was not closed within the message deadline"
            );
        }

        // Confirm the second slot is free again.
        let mut recovered = retry_until(TEST_TIMEOUT, || connect_remote_cartpole(addr, 2));
        assert!(recovered.reset(Some(11)).is_ok());
        drop(recovered);

        // Confirm the idle client survived waiting at least 1,000 ms between whole requests.
        if let Some(remaining) = Duration::from_millis(1000).checked_sub(idle_since.elapsed()) {
            thread::sleep(remaining);
        }
        assert!(idle.step(Actions::Discrete(&[0, 1])).is_ok());
    }

    struct PanickingEnv;

    impl Environment for PanickingEnv {
        type Action = Discrete;
        type Observation = Array<f32>;

        fn action_space(&self) -> ActionSpace {
            ActionSpace::Discrete(2)
        }

        fn observation_space(&self) -> ObservationSpace {
            ObservationSpace::single(
                "state",
                Space::Real {
                    shape: vec![4],
                    low: vec![-1.0; 4],
                    high: vec![1.0; 4],
                    labels: vec![
                        "a".to_string(),
                        "b".to_string(),
                        "c".to_string(),
                        "d".to_string(),
                    ],
                },
            )
        }

        fn reset_into(&mut self, _seed: Option<u64>, observation: &mut [f32]) {
            observation.fill(0.0);
        }

        fn step_into(
            &mut self,
            _action: u32,
            _observation: &mut [f32],
        ) -> Result<StepOutcome, StepError> {
            panic!("intentional test panic inside environment");
        }
    }

    fn build_or_panic(spec: &BatchSpec, first: BuiltEnv) -> Result<Box<dyn Batch>, BatchSpecError> {
        if spec.count == 1 {
            let batch = BatchEnv::new(vec![PanickingEnv], Autoreset::SameStep)
                .map_err(BatchSpecError::Batch)?;
            return Ok(Box::new(batch));
        }
        spec.build_from(first)
    }

    #[test]
    fn test_panic_ends_only_its_own_batch() {
        let mut server = Server::bind(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            max_batches: 2,
            max_connections: 2,
            timeout: TEST_TIMEOUT,
            ..ServerConfig::default()
        })
        .unwrap();
        server.build_batch = build_or_panic;
        let addr = server.local_addr().unwrap();
        thread::spawn(move || server.run());

        let mut survivor = connect_remote_cartpole(addr, 2).unwrap();
        survivor.reset(Some(7)).unwrap();

        let mut doomed = connect_remote_cartpole(addr, 1).unwrap();
        let err = doomed.step(Actions::Discrete(&[0])).unwrap_err();
        assert!(matches!(
            err,
            BatchError::Connection(ConnectionError::Lost(_))
        ));

        assert!(survivor.step(Actions::Discrete(&[0, 1])).is_ok());

        let mut replacement = retry_until(TEST_TIMEOUT, || connect_remote_cartpole(addr, 2));
        assert!(replacement.reset(Some(8)).is_ok());
    }

    struct MixedStubEnv {
        limit: u32,
        step: u32,
        tag: u8,
        done: bool,
    }

    impl MixedStubEnv {
        fn new(limit: u32) -> Self {
            MixedStubEnv {
                limit,
                step: 0,
                tag: 0,
                done: false,
            }
        }

        fn write(&self, (image, dir, state): (&mut [u8], &mut u32, &mut [f32])) {
            image[0] = self.tag;
            image[1] = self.step as u8;
            image[2] = self.tag.wrapping_add(self.step as u8);
            *dir = self.step % 4;
            state[0] = self.step as f32 * 0.25;
            state[1] = -(self.step as f32);
        }
    }

    impl Environment for MixedStubEnv {
        type Action = Discrete;
        type Observation = (Array<u8>, Discrete, Array<f32>);

        fn action_space(&self) -> ActionSpace {
            ActionSpace::Discrete(3)
        }

        fn observation_space(&self) -> ObservationSpace {
            ObservationSpace::new([
                (
                    "image",
                    Space::Byte {
                        shape: vec![1, 3],
                        low: vec![0],
                        high: vec![255],
                    },
                ),
                ("dir", Space::Discrete(4)),
                (
                    "state",
                    Space::Real {
                        shape: vec![2],
                        low: vec![0.0, -100.0],
                        high: vec![100.0, 0.0],
                        labels: vec![],
                    },
                ),
            ])
        }

        fn reset_into(&mut self, seed: Option<u64>, obs: (&mut [u8], &mut u32, &mut [f32])) {
            if let Some(seed) = seed {
                self.tag = (seed % 200) as u8;
            }
            self.step = 0;
            self.done = false;
            self.write(obs);
        }

        fn step_into(
            &mut self,
            action: u32,
            obs: (&mut [u8], &mut u32, &mut [f32]),
        ) -> Result<StepOutcome, StepError> {
            if self.done {
                return Err(StepError::EpisodeEnded);
            }
            if action >= 3 {
                return Err(StepError::InvalidAction);
            }
            self.step += 1;
            let terminated = self.step >= self.limit;
            self.done = terminated;
            self.write(obs);
            Ok(StepOutcome {
                reward: action as f32 + 0.5,
                terminated,
                truncated: false,
            })
        }
    }

    struct ContinuousStubEnv {
        limit: u32,
        step: u32,
        x: f32,
        y: f32,
        done: bool,
    }

    impl ContinuousStubEnv {
        fn new(limit: u32) -> Self {
            ContinuousStubEnv {
                limit,
                step: 0,
                x: 0.0,
                y: 0.0,
                done: false,
            }
        }
    }

    impl Environment for ContinuousStubEnv {
        type Action = Continuous;
        type Observation = Array<f32>;

        fn action_space(&self) -> ActionSpace {
            ActionSpace::Continuous {
                low: vec![-1.0, -2.0],
                high: vec![1.0, 3.0],
                labels: vec!["dx".to_string(), "dy".to_string()],
            }
        }

        fn observation_space(&self) -> ObservationSpace {
            ObservationSpace::single(
                "state",
                Space::Real {
                    shape: vec![2],
                    low: vec![-100.0, -100.0],
                    high: vec![100.0, 100.0],
                    labels: vec![],
                },
            )
        }

        fn reset_into(&mut self, seed: Option<u64>, observation: &mut [f32]) {
            self.x = seed.map_or(0.0, |s| (s % 11) as f32);
            self.y = 0.0;
            self.step = 0;
            self.done = false;
            observation.copy_from_slice(&[self.x, self.y]);
        }

        fn step_into(
            &mut self,
            action: &[f32],
            observation: &mut [f32],
        ) -> Result<StepOutcome, StepError> {
            if self.done {
                return Err(StepError::EpisodeEnded);
            }
            if action.len() != 2 || action.iter().any(|v| !v.is_finite()) {
                return Err(StepError::InvalidAction);
            }
            self.step += 1;
            self.x += action[0];
            self.y += action[1];
            let truncated = self.step >= self.limit;
            self.done = truncated;
            observation.copy_from_slice(&[self.x, self.y]);
            Ok(StepOutcome {
                reward: action[0] + action[1],
                terminated: false,
                truncated,
            })
        }
    }

    fn build_mixed_batch(
        spec: &BatchSpec,
        _first: BuiltEnv,
    ) -> Result<Box<dyn Batch>, BatchSpecError> {
        let envs = (0..spec.count)
            .map(|i| MixedStubEnv::new((i as u32) + 2))
            .collect();
        let batch = BatchEnv::new(envs, spec.autoreset).map_err(BatchSpecError::Batch)?;
        Ok(Box::new(batch))
    }

    fn build_continuous_batch(
        spec: &BatchSpec,
        _first: BuiltEnv,
    ) -> Result<Box<dyn Batch>, BatchSpecError> {
        let envs = (0..spec.count)
            .map(|i| ContinuousStubEnv::new((i as u32) + 2))
            .collect();
        let batch = BatchEnv::new(envs, spec.autoreset).map_err(BatchSpecError::Batch)?;
        Ok(Box::new(batch))
    }

    #[test]
    fn test_mixed_parts_over_real_server() {
        let mut server = Server::bind(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            timeout: TEST_TIMEOUT,
            ..ServerConfig::default()
        })
        .unwrap();
        server.build_batch = build_mixed_batch;
        let addr = server.local_addr().unwrap();
        thread::spawn(move || server.run());

        let sample = MixedStubEnv::new(2);
        let obs_space = sample.observation_space();
        let action_space = sample.action_space();

        for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
            let spec = BatchSpec {
                env: CartPoleConfig::default().into(),
                count: 3,
                autoreset,
            };
            let mut local = BatchEnv::new(
                vec![
                    MixedStubEnv::new(2),
                    MixedStubEnv::new(3),
                    MixedStubEnv::new(4),
                ],
                autoreset,
            )
            .unwrap();
            let mut remote = RemoteBatch::connect_with_spaces(
                &spec,
                obs_space.clone(),
                action_space.clone(),
                &RemoteConfig {
                    address: addr.to_string(),
                    timeout: TEST_TIMEOUT,
                },
            )
            .unwrap();

            assert_eq!(
                local.reset(Some(7)).unwrap(),
                remote.reset(Some(7)).unwrap()
            );
            let mut finished = 0usize;
            for step_idx in 0..20 {
                let actions = [
                    (step_idx % 3) as u32,
                    ((step_idx + 1) % 3) as u32,
                    ((step_idx + 2) % 3) as u32,
                ];
                let local_step = local.step(Actions::Discrete(&actions)).unwrap();
                let remote_step = remote.step(Actions::Discrete(&actions)).unwrap();
                assert_eq!(local_step, remote_step);
                finished += local_step.final_indices.len();
            }
            assert!(finished >= 10);
            assert_eq!(local.reset(None).unwrap(), remote.reset(None).unwrap());
        }
    }

    #[test]
    fn test_continuous_actions_over_real_server() {
        let mut server = Server::bind(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            timeout: TEST_TIMEOUT,
            ..ServerConfig::default()
        })
        .unwrap();
        server.build_batch = build_continuous_batch;
        let addr = server.local_addr().unwrap();
        thread::spawn(move || server.run());

        let sample = ContinuousStubEnv::new(2);
        let obs_space = sample.observation_space();
        let action_space = sample.action_space();

        for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
            let spec = BatchSpec {
                env: CartPoleConfig::default().into(),
                count: 2,
                autoreset,
            };
            let mut local = BatchEnv::new(
                vec![ContinuousStubEnv::new(2), ContinuousStubEnv::new(3)],
                autoreset,
            )
            .unwrap();
            let mut remote = RemoteBatch::connect_with_spaces(
                &spec,
                obs_space.clone(),
                action_space.clone(),
                &RemoteConfig {
                    address: addr.to_string(),
                    timeout: TEST_TIMEOUT,
                },
            )
            .unwrap();

            assert_eq!(
                local.reset(Some(9)).unwrap(),
                remote.reset(Some(9)).unwrap()
            );

            // Non-finite action fails locally on both without breaking the remote batch or moving
            // either batch.
            let bad = Actions::Continuous(&[0.5, 0.5, f32::NAN, 0.0]);
            assert_eq!(
                local.step(bad),
                Err(BatchError::NonFiniteAction { index: 1 })
            );
            assert_eq!(
                remote.step(bad),
                Err(BatchError::NonFiniteAction { index: 1 })
            );

            // Out-of-bounds finite actions are clamped identically in-process and on the server.
            let mut finished = 0usize;
            for step_idx in 0..15 {
                let raw = [
                    (step_idx as f32) - 4.0,
                    (step_idx as f32) * 1.5 - 5.0,
                    -((step_idx as f32) - 3.0),
                    (step_idx as f32) - 6.0,
                ];
                let local_step = local.step(Actions::Continuous(&raw)).unwrap();
                let remote_step = remote.step(Actions::Continuous(&raw)).unwrap();
                assert_eq!(local_step, remote_step);
                finished += local_step.final_indices.len();
            }
            assert!(finished >= 6);
            assert_eq!(local.reset(None).unwrap(), remote.reset(None).unwrap());
        }

        // A raw client sending a non-finite continuous action is refused by the server.
        let mut conn = raw_connect(addr);
        let spec = BatchSpec::new(CartPoleConfig::default(), 2);
        let mut out = Vec::new();
        let mut body = Vec::new();
        encode_open(&spec, &mut out);
        conn.send(&out).unwrap();
        assert_eq!(
            conn.receive(ANY_KIND, None, &mut body).unwrap(),
            MessageKind::Opened
        );
        let shape = BatchShape::for_spaces(2, &obs_space, &action_space).unwrap();
        encode_step(
            Actions::Continuous(&[0.0, 0.0, f32::INFINITY, 0.0]),
            &mut out,
        );
        conn.send(&out).unwrap();
        expect_refusal_and_close(&mut conn, Some(&shape), RefusalCode::InvalidRequest);
    }

    #[test]
    fn test_requests_sent_ahead_are_answered_in_order() {
        const COUNT: usize = 4;
        const SEED: u64 = 42;
        const ACTIONS_1: [u32; COUNT] = [0, 1, 0, 1];
        const ACTIONS_2: [u32; COUNT] = [1, 0, 1, 0];

        let addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            timeout: TEST_TIMEOUT,
            ..ServerConfig::default()
        });

        let mut reference = BatchSpec::new(CartPoleConfig::default(), COUNT)
            .build()
            .unwrap();
        let obs_space = reference.observation_space().clone();

        let (mut conn, shape) = open_raw_cartpole(addr, COUNT);

        let mut combined = Vec::new();
        let mut part = Vec::new();
        encode_reset(Some(SEED), &mut part);
        combined.extend_from_slice(&part);
        encode_step(Actions::Discrete(&ACTIONS_1), &mut part);
        combined.extend_from_slice(&part);
        encode_step(Actions::Discrete(&ACTIONS_2), &mut part);
        combined.extend_from_slice(&part);

        conn.send(&combined).unwrap();

        let mut body = Vec::new();
        let mut obs = PartBuffers::new(&shape);
        let mut step_buf = StepBuffers::new(&shape);

        assert_eq!(
            conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
            MessageKind::Observations
        );
        decode_observations(&body, &shape, &mut obs).unwrap();
        assert_eq!(
            Observations::new(&obs_space, &obs),
            reference.reset(Some(SEED)).unwrap()
        );

        assert_eq!(
            conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
            MessageKind::Stepped
        );
        decode_stepped(&body, &shape, &mut step_buf).unwrap();
        assert_eq!(
            step_buf.as_step(&obs_space),
            reference.step(Actions::Discrete(&ACTIONS_1)).unwrap()
        );

        assert_eq!(
            conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
            MessageKind::Stepped
        );
        decode_stepped(&body, &shape, &mut step_buf).unwrap();
        assert_eq!(
            step_buf.as_step(&obs_space),
            reference.step(Actions::Discrete(&ACTIONS_2)).unwrap()
        );
    }

    #[test]
    fn test_keepalive_is_turned_on() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        assert!(!SockRef::from(&stream).keepalive().unwrap());
        enable_keepalive(&stream).unwrap();
        assert!(SockRef::from(&stream).keepalive().unwrap());
    }

    #[test]
    fn test_zero_timeout_is_rejected() {
        let err = Server::bind(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            timeout: Duration::ZERO,
            ..ServerConfig::default()
        })
        .err()
        .unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }
}
