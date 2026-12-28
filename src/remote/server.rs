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

use crate::core::{
    batch::{Batch, BatchEnv, BatchError, ConnectionError, RefusalCode},
    environment::Environment,
};
use crate::envs::spec::{BatchSpec, BatchSpecError};
use crate::remote::{
    connection::{Connection, ReceiveError},
    protocol::{
        BatchShape, MessageError, MessageKind, Refusal, decode_open, decode_reset, decode_step,
        encode_failed, encode_observations, encode_opened, encode_stepped,
    },
};

type BatchBuilder = fn(&BatchSpec, Box<dyn Environment>) -> Result<BatchEnv, BatchSpecError>;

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

/// TCP server that runs one [`BatchEnv`] per client connection.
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
    let (first, shape) = check_limits(&spec, config)?;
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
    let mut wire_in = Vec::new();
    let mut wire_out = Vec::new();

    encode_opened(&shape, &mut wire_out);
    conn.send(&wire_out)?;

    let mut actions = Vec::with_capacity(shape.env_count());
    loop {
        conn.wait_for_message()?;
        let allowed = [MessageKind::Reset, MessageKind::Step];
        if conn.receive(&allowed, Some(&shape), &mut wire_in)? == MessageKind::Reset {
            let seed = decode_reset(&wire_in)?;
            encode_observations(batch.reset(seed)?, &mut wire_out);
        } else {
            decode_step(&wire_in, &shape, &mut actions)?;
            encode_stepped(&batch.step(&actions)?, &mut wire_out);
        }
        conn.send(&wire_out)?;
    }
}

// Builds only one environment, so that a batch beyond a limit costs almost nothing to refuse.
fn check_limits(
    spec: &BatchSpec,
    config: &ServerConfig,
) -> Result<(Box<dyn Environment>, BatchShape), Ending> {
    if spec.count > config.max_envs_per_batch {
        return Err(Ending::refused(
            RefusalCode::BatchTooLarge,
            format!(
                "batch has {} environments; request at most {}, the limit of this server",
                spec.count, config.max_envs_per_batch
            ),
        ));
    }
    let first = spec.validate()?;
    match BatchShape::for_batch(spec.count, first.as_ref()) {
        Some(shape) if shape.largest_reply() <= config.max_message_len => Ok((first, shape)),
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
        batch::Autoreset,
        environment::{StepError, StepOutcome},
        spaces::Space,
    };
    use crate::envs::spec::EnvSpec;
    use crate::remote::{
        client::{RemoteBatch, RemoteConfig},
        protocol::{
            ANY_KIND, MAX_TEXT_MESSAGE, StepBuffers, VERSION, decode_failed, decode_observations,
            decode_opened, decode_stepped, encode_open, encode_reset, encode_step,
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
        let spec = BatchSpec {
            env: EnvSpec::CartPole,
            count,
            autoreset: Autoreset::SameStep,
        };
        let mut out = Vec::new();
        let mut body = Vec::new();
        encode_open(&spec, &mut out);
        conn.send(&out).unwrap();
        assert_eq!(
            conn.receive(ANY_KIND, None, &mut body).unwrap(),
            MessageKind::Opened
        );
        let shape = decode_opened(&body, count).unwrap();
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
        let spec = BatchSpec {
            env: EnvSpec::CartPole,
            count,
            autoreset: Autoreset::SameStep,
        };
        let first = spec.validate().unwrap();
        let config = RemoteConfig {
            address: addr.to_string(),
            timeout: TEST_TIMEOUT,
        };
        RemoteBatch::connect(&spec, first.as_ref(), &config)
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
            encode_open(
                &BatchSpec {
                    env: EnvSpec::CartPole,
                    count: 2,
                    autoreset: Autoreset::SameStep,
                },
                &mut out,
            );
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

        // Bad settings.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(
                &BatchSpec {
                    env: EnvSpec::GridWorld {
                        grid_size: (4, 4),
                        start_pos: (1, 1),
                        goal_pos: (1, 1),
                        max_steps: 10,
                    },
                    count: 2,
                    autoreset: Autoreset::SameStep,
                },
                &mut out,
            );
            conn.send(&out).unwrap();
            expect_refusal_and_close(&mut conn, None, RefusalCode::InvalidSettings);
        }

        // Step before Open.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_step(&[0, 1], &mut out);
            conn.send(&out).unwrap();
            expect_refusal_and_close(&mut conn, None, RefusalCode::InvalidRequest);
        }

        // A second Open.
        {
            let (mut conn, shape) = open_raw_cartpole(addr, 2);
            let mut out = Vec::new();
            encode_open(
                &BatchSpec {
                    env: EnvSpec::CartPole,
                    count: 2,
                    autoreset: Autoreset::SameStep,
                },
                &mut out,
            );
            conn.send(&out).unwrap();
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
            encode_step(&[0, 2], &mut out);
            conn.send(&out).unwrap();
            expect_refusal_and_close(&mut conn, Some(&shape), RefusalCode::InvalidRequest);
        }

        // The batch opened before all bad requests still works afterwards.
        assert!(healthy.step(&[0, 1]).is_ok());
    }

    #[test]
    fn test_limits_are_enforced() {
        // CartPole has observation_len = 4, so largest_reply = count * 42 + 4:
        // count = 2 -> 88 bytes (fits in 100), count = 3 -> 130 bytes (exceeds 100).
        let addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            max_batches: 1,
            max_connections: 4,
            max_envs_per_batch: 4,
            max_message_len: 100,
            timeout: TEST_TIMEOUT,
        });

        // Too many environments.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(
                &BatchSpec {
                    env: EnvSpec::CartPole,
                    count: 5,
                    autoreset: Autoreset::SameStep,
                },
                &mut out,
            );
            conn.send(&out).unwrap();
            let refusal = expect_refusal_and_close(&mut conn, None, RefusalCode::BatchTooLarge);
            assert!(refusal.message.contains('4'));
        }

        // Reply above max_message_len.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(
                &BatchSpec {
                    env: EnvSpec::CartPole,
                    count: 3,
                    autoreset: Autoreset::SameStep,
                },
                &mut out,
            );
            conn.send(&out).unwrap();
            let refusal = expect_refusal_and_close(&mut conn, None, RefusalCode::BatchTooLarge);
            assert!(refusal.message.contains("100"));
        }

        // Fill the single batch slot, then verify a second batch is refused with ServerFull.
        let mut first = connect_remote_cartpole(addr, 2).unwrap();
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(
                &BatchSpec {
                    env: EnvSpec::CartPole,
                    count: 2,
                    autoreset: Autoreset::SameStep,
                },
                &mut out,
            );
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
            encode_open(
                &BatchSpec {
                    env: EnvSpec::CartPole,
                    count: 2,
                    autoreset: Autoreset::SameStep,
                },
                &mut open_msg,
            );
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
                encode_open(
                    &BatchSpec {
                        env: EnvSpec::CartPole,
                        count: 2,
                        autoreset: Autoreset::SameStep,
                    },
                    &mut open_msg,
                );
                conn.send(&open_msg).map_err(|e| format!("{e:?}"))?;
                let mut body = Vec::new();
                match conn.receive(ANY_KIND, None, &mut body) {
                    Ok(MessageKind::Opened) => {
                        let shape = decode_opened(&body, 2).unwrap();
                        Ok((conn, shape))
                    }
                    other => Err(format!("{other:?}")),
                }
            });

            let mut step_msg = Vec::new();
            encode_step(&[0, 1], &mut step_msg);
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
                    &BatchSpec {
                        env: EnvSpec::CartPole,
                        count: TRICKLE_COUNT,
                        autoreset: Autoreset::SameStep,
                    },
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
            encode_step(&[0usize; TRICKLE_COUNT], &mut step_msg);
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
        assert!(idle.step(&[0, 1]).is_ok());
    }

    struct PanickingEnv;

    impl Environment for PanickingEnv {
        fn observation_len(&self) -> usize {
            4
        }

        fn reset_into(&mut self, _seed: Option<u64>, observation: &mut [f32]) {
            observation.fill(0.0);
        }

        fn step_into(
            &mut self,
            _action: usize,
            _observation: &mut [f32],
        ) -> Result<StepOutcome, StepError> {
            panic!("intentional test panic inside environment");
        }

        fn is_terminal(&self) -> bool {
            false
        }

        fn observation_bounds(&self) -> Space {
            Space::Box {
                low: vec![-1.0; 4],
                high: vec![1.0; 4],
                labels: vec![
                    "a".to_string(),
                    "b".to_string(),
                    "c".to_string(),
                    "d".to_string(),
                ],
            }
        }

        fn action_space(&self) -> Space {
            Space::Discrete(2)
        }

        fn name(&self) -> &str {
            "CartPole"
        }
    }

    fn build_or_panic(
        spec: &BatchSpec,
        first: Box<dyn Environment>,
    ) -> Result<BatchEnv, BatchSpecError> {
        if spec.count == 1 {
            return BatchEnv::new(vec![Box::new(PanickingEnv)], Autoreset::SameStep)
                .map_err(BatchSpecError::Batch);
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
        let err = doomed.step(&[0]).unwrap_err();
        assert!(matches!(
            err,
            BatchError::Connection(ConnectionError::Lost(_))
        ));

        assert!(survivor.step(&[0, 1]).is_ok());

        let mut replacement = retry_until(TEST_TIMEOUT, || connect_remote_cartpole(addr, 2));
        assert!(replacement.reset(Some(8)).is_ok());
    }

    #[test]
    fn test_requests_sent_ahead_are_answered_in_order() {
        const COUNT: usize = 4;
        const SEED: u64 = 42;
        const ACTIONS_1: [usize; COUNT] = [0, 1, 0, 1];
        const ACTIONS_2: [usize; COUNT] = [1, 0, 1, 0];

        let addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            timeout: TEST_TIMEOUT,
            ..ServerConfig::default()
        });

        let mut reference = BatchSpec {
            env: EnvSpec::CartPole,
            count: COUNT,
            autoreset: Autoreset::SameStep,
        }
        .build()
        .unwrap();

        let (mut conn, shape) = open_raw_cartpole(addr, COUNT);

        let mut combined = Vec::new();
        let mut part = Vec::new();
        encode_reset(Some(SEED), &mut part);
        combined.extend_from_slice(&part);
        encode_step(&ACTIONS_1, &mut part);
        combined.extend_from_slice(&part);
        encode_step(&ACTIONS_2, &mut part);
        combined.extend_from_slice(&part);

        conn.send(&combined).unwrap();

        let mut body = Vec::new();
        let mut obs = Vec::new();
        let mut step_buf = StepBuffers::new(&shape);

        assert_eq!(
            conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
            MessageKind::Observations
        );
        decode_observations(&body, &shape, &mut obs).unwrap();
        assert_eq!(obs.as_slice(), reference.reset(Some(SEED)).unwrap());

        assert_eq!(
            conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
            MessageKind::Stepped
        );
        decode_stepped(&body, &shape, &mut step_buf).unwrap();
        assert_eq!(step_buf.as_step(), reference.step(&ACTIONS_1).unwrap());

        assert_eq!(
            conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
            MessageKind::Stepped
        );
        decode_stepped(&body, &shape, &mut step_buf).unwrap();
        assert_eq!(step_buf.as_step(), reference.step(&ACTIONS_2).unwrap());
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
