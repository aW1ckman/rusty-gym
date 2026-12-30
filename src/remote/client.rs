use std::{
    env,
    ffi::OsString,
    fmt,
    fs::File,
    io::{self, Read},
    net::{SocketAddr, TcpStream, ToSocketAddrs},
    path::{Path, PathBuf},
    time::Duration,
};

use crate::core::{
    batch::{
        Autoreset, Batch, BatchError, BatchStep, ConnectionError, EnvDescription, RefusalCode,
        validate_actions,
    },
    layout::{Actions, DynamicStore, Observations},
    spaces::{ActionSpace, ObservationSpace},
};
use crate::envs::{
    registry::EnvInfo,
    spec::{BatchSpecError, RemoteSpec},
};
use crate::remote::{
    connection::{Connection, Deadline, ReceiveError, map_io_error},
    is_loopback,
    protocol::{
        BatchShape, MAX_TOKEN_LEN, MessageError, MessageKind, OpenRequest, Refusal, StepBuffers,
        decode_failed, decode_listing, decode_observations, decode_opened, decode_stepped,
        encode_list, encode_login, encode_open, encode_reset, encode_step,
    },
    tls::ClientTls,
};

const MAX_TOKEN_FILE_LEN: u64 = 64 * 1024;

/// Errors returned when reading or checking a [`Token`].
/// No variant contains any part of the token text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenError {
    Empty,
    TooLong,
    NotPrintable,
    Variable { name: String },
    File { path: PathBuf, kind: io::ErrorKind },
}

impl fmt::Display for TokenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenError::Empty => write!(f, "token is empty; pass a non-empty token"),
            TokenError::TooLong => write!(
                f,
                "token exceeds {MAX_TOKEN_LEN} bytes; pass a shorter token"
            ),
            TokenError::NotPrintable => write!(
                f,
                "token contains spaces or non-printable characters; use printable ASCII characters without spaces"
            ),
            TokenError::Variable { name } => write!(
                f,
                "environment variable {name:?} is not set; set it to your token"
            ),
            TokenError::File { path, kind } => write!(
                f,
                "cannot read token file {} ({kind}); check the path and permissions",
                path.display()
            ),
        }
    }
}

impl std::error::Error for TokenError {}

/// Secret that says who a client is. Never shown by `Debug`.
#[derive(Clone, PartialEq, Eq)]
pub struct Token(String);

impl fmt::Debug for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Token(hidden)")
    }
}

impl Token {
    /// Creates a token from `text` after trimming surrounding white space.
    /// Expects 1 to 512 printable ASCII characters without spaces.
    /// Fails with [`TokenError::Empty`], [`TokenError::TooLong`] or [`TokenError::NotPrintable`].
    pub fn new(text: &str) -> Result<Self, TokenError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(TokenError::Empty);
        }
        if trimmed.len() > MAX_TOKEN_LEN {
            return Err(TokenError::TooLong);
        }
        if !trimmed.bytes().all(|byte| byte.is_ascii_graphic()) {
            return Err(TokenError::NotPrintable);
        }
        Ok(Token(trimmed.to_string()))
    }

    /// Reads a token from the environment variable `name`.
    /// Fails with [`TokenError::Variable`] if `name` is not set, or any error from [`Token::new`].
    pub fn from_env(name: &str) -> Result<Self, TokenError> {
        Self::from_env_with(name, |var| env::var_os(var))
    }

    fn from_env_with(
        name: &str,
        lookup: impl FnOnce(&str) -> Option<OsString>,
    ) -> Result<Self, TokenError> {
        let value = lookup(name).ok_or_else(|| TokenError::Variable {
            name: name.to_string(),
        })?;
        let text = value.to_str().ok_or(TokenError::NotPrintable)?;
        Token::new(text)
    }

    /// Reads a token from the file at `path`, trimming surrounding white space.
    /// Fails with [`TokenError::File`] if the file cannot be read, or any error from
    /// [`Token::new`].
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenError> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|err| TokenError::File {
            path: path.to_path_buf(),
            kind: err.kind(),
        })?;
        let mut bytes = Vec::new();
        file.take(MAX_TOKEN_FILE_LEN + 1)
            .read_to_end(&mut bytes)
            .map_err(|err| TokenError::File {
                path: path.to_path_buf(),
                kind: err.kind(),
            })?;
        if bytes.len() as u64 > MAX_TOKEN_FILE_LEN {
            return Err(TokenError::TooLong);
        }
        let text = std::str::from_utf8(&bytes).map_err(|_| TokenError::NotPrintable)?;
        Token::new(text)
    }

    fn as_str(&self) -> &str {
        &self.0
    }
}

/// How a client protects a connection, and which servers it trusts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tls {
    Off,
    /// Trust the public certificate authorities in Mozilla's list.
    PublicAuthorities,
    /// Trust only the certificates in this PEM text, such as an owner's own.
    Certificate(Vec<u8>),
}

/// Address, time limit, message size limit, encryption and optional login token for a remote batch.
/// `timeout` covers each call as a whole, including connecting, encryption and logging in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteConfig {
    pub address: String,
    pub timeout: Duration,
    pub max_message_len: usize,
    pub tls: Tls,
    pub token: Option<Token>,
}

impl RemoteConfig {
    /// Creates a configuration for `address` with a 30-second timeout, a 64 MiB message limit, no
    /// encryption and no login token.
    pub fn new(address: impl Into<String>) -> Self {
        RemoteConfig {
            address: address.into(),
            timeout: Duration::from_secs(30),
            max_message_len: 64 * 1024 * 1024,
            tls: Tls::Off,
            token: None,
        }
    }
}

/// Client that implements [`Batch`] by forwarding `reset` and `step` to a server.
pub(crate) struct RemoteBatch {
    shape: BatchShape,
    observation_space: ObservationSpace,
    action_space: ActionSpace,
    env: EnvDescription,
    state: Result<Connection, ConnectionError>,
    wire_out: Vec<u8>,
    wire_in: Vec<u8>,
    observations: DynamicStore,
    step_buffers: StepBuffers,
}

// Extracts the host part of `host:port`, removing brackets from an IPv6 address.
fn host_from_address(address: &str) -> Option<&str> {
    if let Some(rest) = address.strip_prefix('[') {
        let (host, port) = rest.split_once("]:")?;
        if host.is_empty() || port.is_empty() {
            return None;
        }
        Some(host)
    } else {
        let (host, port) = address.rsplit_once(':')?;
        if host.is_empty() || port.is_empty() || host.contains(':') {
            return None;
        }
        Some(host)
    }
}

fn connect_with_timeout(
    addrs: &[SocketAddr],
    timeout: Duration,
    require_loopback: bool,
) -> Result<(Connection, Deadline), ConnectionError> {
    let deadline = Deadline::from_timeout(timeout);
    let mut last_err = None;
    for &addr in addrs {
        if require_loopback && !is_loopback(addr.ip()) {
            return Err(ConnectionError::Insecure {
                message: "cannot send a token without encryption to a non-loopback address; turn on tls, or connect to a loopback address on this machine".to_string(),
            });
        }
        let attempt_timeout = match deadline.remaining() {
            Ok(Some(left)) => left,
            Ok(None) => timeout,
            Err(err) => {
                last_err = Some(err);
                break;
            }
        };
        match TcpStream::connect_timeout(&addr, attempt_timeout) {
            Ok(stream) => {
                let conn = Connection::new(stream, timeout).map_err(map_io_error)?;
                return Ok((conn, deadline));
            }
            Err(err) => last_err = Some(map_io_error(err)),
        }
    }

    Err(last_err.unwrap_or(ConnectionError::Lost(io::ErrorKind::NotFound)))
}

// Connects, completes the TLS handshake if configured, and logs in when a token is configured,
// all under one call deadline.
fn connect_and_login(
    config: &RemoteConfig,
    wire_in: &mut Vec<u8>,
) -> Result<(Connection, Deadline), ConnectionError> {
    let client_tls = match &config.tls {
        Tls::Off => None,
        tls => Some(ClientTls::new(tls)?),
    };

    let addrs: Vec<SocketAddr> = config
        .address
        .to_socket_addrs()
        .map_err(|err| ConnectionError::Lost(err.kind()))?
        .collect();
    if addrs.is_empty() {
        return Err(ConnectionError::Lost(io::ErrorKind::NotFound));
    }

    let tls_session = match &client_tls {
        Some(client_tls) => {
            let host = host_from_address(&config.address)
                .ok_or(ConnectionError::Lost(io::ErrorKind::InvalidInput))?;
            Some(client_tls.new_session(host)?)
        }
        None => None,
    };

    let require_loopback = config.token.is_some() && config.tls == Tls::Off;
    let (mut conn, deadline) = connect_with_timeout(&addrs, config.timeout, require_loopback)?;

    if let Some(session) = tls_session {
        conn.handshake_by(session, &deadline)?;
    }
    if let Some(token) = &config.token {
        let mut login_out = Vec::new();
        encode_login(token.as_str(), &mut login_out);
        conn.send_by(&login_out, &deadline)?;
        receive_reply(&mut conn, MessageKind::LoggedIn, None, wire_in, &deadline)?;
    }
    Ok((conn, deadline))
}

// What a server sends does not matter to the caller beyond being wrong.
impl From<MessageError> for ConnectionError {
    fn from(_: MessageError) -> Self {
        ConnectionError::InvalidReply
    }
}

impl From<ReceiveError> for ConnectionError {
    fn from(err: ReceiveError) -> Self {
        match err {
            ReceiveError::Connection(err) => err,
            ReceiveError::Message(err) => err.into(),
        }
    }
}

// Leaves the body of the reply in `body`, or reports the refusal that came instead.
fn receive_reply(
    conn: &mut Connection,
    expected: MessageKind,
    shape: Option<&BatchShape>,
    body: &mut Vec<u8>,
    deadline: &Deadline,
) -> Result<(), ConnectionError> {
    if conn.receive_by(&[expected, MessageKind::Failed], shape, body, deadline)? == expected {
        return Ok(());
    }
    let Refusal { code, message } = decode_failed(body)?;
    Err(ConnectionError::Refused { code, message })
}

/// Connects to a server, logs in if configured, requests its list of environments and closes the
/// connection.
/// Fails with a [`ConnectionError`] if the connection would send a token unencrypted to another
/// machine, connecting fails, the server refuses the request, the reply is invalid or the timeout
/// expires.
pub(crate) fn list_environments(config: &RemoteConfig) -> Result<Vec<EnvInfo>, ConnectionError> {
    let mut wire_out = Vec::new();
    let mut wire_in = Vec::new();
    let (mut conn, deadline) = connect_and_login(config, &mut wire_in)?;

    encode_list(&mut wire_out);
    conn.send_by(&wire_out, &deadline)?;
    receive_reply(
        &mut conn,
        MessageKind::Listing,
        None,
        &mut wire_in,
        &deadline,
    )?;
    Ok(decode_listing(&wire_in)?)
}

fn open_request(spec: &RemoteSpec, count: usize, autoreset: Autoreset) -> OpenRequest {
    match spec {
        RemoteSpec::Typed {
            name,
            version,
            settings,
            ..
        } => OpenRequest {
            name: (*name).to_string(),
            env_version: Some(*version),
            settings: settings.clone(),
            count,
            autoreset,
        },
        RemoteSpec::Named { name, settings } => OpenRequest {
            name: name.clone(),
            env_version: None,
            settings: settings.clone(),
            count,
            autoreset,
        },
    }
}

/// Fails with [`BatchSpecError::TooLarge`] if the request for this batch does not fit in a message,
/// so that the caller learns this without a server.
pub(crate) fn check_request(
    spec: &RemoteSpec,
    count: usize,
    autoreset: Autoreset,
) -> Result<(), BatchSpecError> {
    let request = open_request(spec, count, autoreset);
    encode_open(&request, &mut Vec::new()).map_err(|err| BatchSpecError::TooLarge {
        reason: err.to_string(),
    })
}

impl RemoteBatch {
    /// Connects to a server and opens the batch described by `spec`.
    /// For a typed spec, checks that the server's version and spaces match what was built locally.
    /// For a named spec, accepts the spaces and version reported by the server.
    /// Fails with a [`ConnectionError`] if encoding the request violates wire limits, connecting
    /// fails, the server refuses the batch, the reply is invalid or exceeds client limits, or the
    /// timeout expires.
    pub(crate) fn connect(
        spec: &RemoteSpec,
        count: usize,
        autoreset: Autoreset,
        config: &RemoteConfig,
    ) -> Result<Self, ConnectionError> {
        let req = open_request(spec, count, autoreset);

        let mut wire_out = Vec::new();
        encode_open(&req, &mut wire_out).map_err(|err| ConnectionError::Refused {
            code: RefusalCode::InvalidRequest,
            message: err.to_string(),
        })?;

        let mut wire_in = Vec::new();
        let (mut conn, deadline) = connect_and_login(config, &mut wire_in)?;

        conn.send_by(&wire_out, &deadline)?;

        receive_reply(
            &mut conn,
            MessageKind::Opened,
            None,
            &mut wire_in,
            &deadline,
        )?;
        let opened = decode_opened(&wire_in)?;

        if let RemoteSpec::Typed {
            version,
            observation_space,
            action_space,
            ..
        } = spec
            && (opened.env_version != *version
                || opened.observation_space != *observation_space
                || opened.action_space != *action_space)
        {
            return Err(ConnectionError::InvalidReply);
        }

        let shape = BatchShape::for_spaces(count, &opened.observation_space, &opened.action_space)
            .ok_or(ConnectionError::InvalidReply)?;
        if shape.largest_message() > config.max_message_len {
            return Err(ConnectionError::Refused {
                code: RefusalCode::BatchTooLarge,
                message: format!(
                    "messages for this batch could exceed {} bytes, the limit of this client; request fewer environments, or in Rust raise RemoteConfig::max_message_len",
                    config.max_message_len
                ),
            });
        }

        let env = EnvDescription {
            name: req.name,
            version: opened.env_version,
            settings: opened.settings,
        };
        let observations = shape.part_store();
        let step_buffers = StepBuffers::new(&shape);

        Ok(RemoteBatch {
            shape,
            observation_space: opened.observation_space,
            action_space: opened.action_space,
            env,
            state: Ok(conn),
            wire_out,
            wire_in,
            observations,
            step_buffers,
        })
    }

    // Ends the batch on any error, so that later calls return the same one.
    fn end_on_error<T>(&mut self, result: Result<T, ConnectionError>) -> Result<T, BatchError> {
        result.map_err(|err| {
            self.state = Err(err.clone());
            BatchError::Connection(err)
        })
    }

    // Sends `wire_out` and leaves the body of the reply in `wire_in`.
    fn exchange(&mut self, expected: MessageKind) -> Result<(), ConnectionError> {
        let conn = self.state.as_mut().map_err(|err| err.clone())?;
        let deadline = conn.deadline();
        if let Err(err) = conn.send_by(&self.wire_out, &deadline) {
            // A server that ended an idle batch sends Failed and closes before the client sends
            // its next request. A large send then fails with Lost while that Failed message is
            // still waiting to be read, so check for it once before reporting the lost connection.
            if matches!(err, ConnectionError::Lost(_))
                && let Ok(MessageKind::Failed) =
                    conn.receive_by(&[MessageKind::Failed], None, &mut self.wire_in, &deadline)
                && let Ok(Refusal { code, message }) = decode_failed(&self.wire_in)
            {
                return Err(ConnectionError::Refused { code, message });
            }
            return Err(err);
        }
        receive_reply(
            conn,
            expected,
            Some(&self.shape),
            &mut self.wire_in,
            &deadline,
        )
    }

    fn check_usable(&self) -> Result<(), BatchError> {
        match &self.state {
            Ok(_) => Ok(()),
            Err(err) => Err(BatchError::Connection(err.clone())),
        }
    }
}

impl Batch for RemoteBatch {
    fn env_count(&self) -> usize {
        self.shape.env_count()
    }

    fn observation_space(&self) -> &ObservationSpace {
        &self.observation_space
    }

    fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }

    fn env(&self) -> Option<&EnvDescription> {
        Some(&self.env)
    }

    fn reset(&mut self, seed: Option<u64>) -> Result<Observations<'_>, BatchError> {
        self.check_usable()?;
        encode_reset(seed, &mut self.wire_out);
        let result = self.exchange(MessageKind::Observations).and_then(|()| {
            Ok(decode_observations(
                &self.wire_in,
                &self.shape,
                &mut self.observations,
            )?)
        });
        self.end_on_error(result)?;
        Ok(Observations::new(
            &self.observation_space,
            &self.observations,
        ))
    }

    fn step(&mut self, actions: Actions<'_>) -> Result<BatchStep<'_>, BatchError> {
        self.check_usable()?;
        validate_actions(actions, self.shape.env_count(), &self.action_space)?;
        encode_step(actions, &mut self.wire_out);
        let result = self.exchange(MessageKind::Stepped).and_then(|()| {
            Ok(decode_stepped(
                &self.wire_in,
                &self.shape,
                &mut self.step_buffers,
            )?)
        });
        self.end_on_error(result)?;
        Ok(self.step_buffers.as_step(&self.observation_space))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        io::{Read, Write},
        net::{IpAddr, Ipv4Addr, Ipv6Addr, TcpListener},
        sync::{
            atomic::{AtomicU64, Ordering},
            mpsc,
        },
        thread,
        time::{Duration, Instant},
    };

    use super::*;
    use crate::core::{batch::RefusalCode, environment::Environment, spaces::Space};
    use crate::envs::{
        cartpole::{CartPole, CartPoleConfig},
        setting::{Settings, Value},
        spec::BatchSpec,
    };
    use crate::open::{Location, OpenError};
    use crate::remote::protocol::{
        ANY_KIND, HEADER_LEN, MAX_TEXT_LEN, OpenedReply, Refusal, decode_list, decode_login,
        decode_open, encode_failed, encode_listing, encode_logged_in, encode_observations,
        encode_opened, encode_stepped,
    };

    fn spawn_fake_server<F>(handler: F) -> (SocketAddr, thread::JoinHandle<()>)
    where
        F: FnOnce(TcpStream) + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            handler(stream);
        });
        (addr, handle)
    }

    fn connect_cartpole(
        addr: SocketAddr,
        count: usize,
        timeout: Duration,
    ) -> Result<RemoteBatch, ConnectionError> {
        let spec = BatchSpec::new(CartPoleConfig::default(), count);
        let remote_spec = spec.prepare_remote().unwrap();
        let config = RemoteConfig {
            timeout,
            ..RemoteConfig::new(addr.to_string())
        };
        RemoteBatch::connect(&remote_spec, spec.count, spec.autoreset, &config)
    }

    fn cartpole_space() -> ObservationSpace {
        CartPole::default().observation_space()
    }

    fn cartpole_opened_reply() -> OpenedReply {
        let env = CartPole::default();
        OpenedReply {
            env_version: 1,
            observation_space: env.observation_space(),
            action_space: env.action_space(),
            settings: CartPoleConfig::default()
                .list()
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
        }
    }

    fn handshake_opened(conn: &mut Connection, count: usize) -> BatchShape {
        let mut body = Vec::new();
        let mut out = Vec::new();
        assert_eq!(
            conn.receive(ANY_KIND, None, &mut body).unwrap(),
            MessageKind::Open
        );
        let req = decode_open(&body).unwrap();
        assert_eq!(req.count, count);
        let reply = cartpole_opened_reply();
        let shape =
            BatchShape::for_spaces(count, &reply.observation_space, &reply.action_space).unwrap();
        encode_opened(&reply, &mut out).unwrap();
        conn.send(&out).unwrap();
        shape
    }

    #[test]
    fn test_lost_connection_ends_the_batch() {
        let (addr, server) = spawn_fake_server(|stream| {
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let shape = handshake_opened(&mut conn, 2);
            let mut body = Vec::new();
            assert_eq!(
                conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
                MessageKind::Step
            );
            // Closing immediately after reading Step simulates a lost server.
        });

        let mut batch = connect_cartpole(addr, 2, Duration::from_secs(5)).unwrap();
        let err = batch.step(Actions::Discrete(&[0, 1])).unwrap_err();
        assert!(matches!(
            err,
            BatchError::Connection(ConnectionError::Lost(_))
        ));

        assert_eq!(batch.step(Actions::Discrete(&[0, 1])), Err(err.clone()));
        assert_eq!(batch.reset(Some(1)), Err(err.clone()));
        assert_eq!(batch.step(Actions::Discrete(&[0])), Err(err));

        server.join().unwrap();
    }

    #[test]
    fn test_late_reply_is_never_used() {
        let (timed_out_tx, timed_out_rx) = mpsc::channel();
        let (sent_tx, sent_rx) = mpsc::channel();

        let (addr, server) = spawn_fake_server(move |stream| {
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let shape = handshake_opened(&mut conn, 2);
            let mut body = Vec::new();
            assert_eq!(
                conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
                MessageKind::Reset
            );

            timed_out_rx.recv().unwrap();
            let space = cartpole_space();
            let store = vec![1.0f32; 8];
            let mut out = Vec::new();
            encode_observations(Observations::new(&space, &store), &mut out);
            let _ = conn.send(&out);
            let _ = sent_tx.send(());
        });

        let mut batch = connect_cartpole(addr, 2, Duration::from_millis(500)).unwrap();
        assert_eq!(
            batch.reset(Some(1)),
            Err(BatchError::Connection(ConnectionError::TimedOut))
        );

        timed_out_tx.send(()).unwrap();
        sent_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        assert_eq!(
            batch.reset(Some(1)),
            Err(BatchError::Connection(ConnectionError::TimedOut))
        );
        assert_eq!(
            batch.step(Actions::Discrete(&[0, 1])),
            Err(BatchError::Connection(ConnectionError::TimedOut))
        );

        server.join().unwrap();
    }

    #[test]
    fn test_trickled_reply_times_out() {
        const COUNT: usize = 10;

        let (addr, server) = spawn_fake_server(move |stream| {
            let mut raw = stream.try_clone().unwrap();
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let shape = handshake_opened(&mut conn, COUNT);
            let mut body = Vec::new();
            assert_eq!(
                conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
                MessageKind::Reset
            );

            let space = cartpole_space();
            let store = vec![0.5f32; COUNT * 4];
            let mut out = Vec::new();
            encode_observations(Observations::new(&space, &store), &mut out);
            for &byte in &out {
                if raw.write_all(&[byte]).is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(15));
            }
        });

        let mut batch = connect_cartpole(addr, COUNT, Duration::from_millis(500)).unwrap();
        let start = Instant::now();
        let res = batch.reset(None);
        let elapsed = start.elapsed();

        assert_eq!(res, Err(BatchError::Connection(ConnectionError::TimedOut)));
        assert!(
            elapsed < Duration::from_millis(2000),
            "trickled reply took too long: {elapsed:?}"
        );

        drop(batch);
        server.join().unwrap();
    }

    #[test]
    fn test_refusals_are_reported() {
        let open_refusal = Refusal {
            code: RefusalCode::ServerFull,
            message: "server is full; try again later".to_string(),
        };
        let open_refusal_reply = open_refusal.clone();
        let (addr_open, server_open) = spawn_fake_server(move |stream| {
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let mut body = Vec::new();
            assert_eq!(
                conn.receive(ANY_KIND, None, &mut body).unwrap(),
                MessageKind::Open
            );
            let mut out = Vec::new();
            encode_failed(&open_refusal_reply, &mut out);
            conn.send(&out).unwrap();
        });

        assert_eq!(
            connect_cartpole(addr_open, 2, Duration::from_secs(5)).err(),
            Some(ConnectionError::Refused {
                code: open_refusal.code,
                message: open_refusal.message,
            })
        );
        server_open.join().unwrap();

        let step_refusal = Refusal {
            code: RefusalCode::InvalidRequest,
            message: "bad step; check the request".to_string(),
        };
        let step_refusal_reply = step_refusal.clone();
        let (addr_step, server_step) = spawn_fake_server(move |stream| {
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let shape = handshake_opened(&mut conn, 2);
            let mut body = Vec::new();
            assert_eq!(
                conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
                MessageKind::Step
            );
            let mut out = Vec::new();
            encode_failed(&step_refusal_reply, &mut out);
            conn.send(&out).unwrap();
        });

        let mut batch = connect_cartpole(addr_step, 2, Duration::from_secs(5)).unwrap();
        let expected = BatchError::Connection(ConnectionError::Refused {
            code: step_refusal.code,
            message: step_refusal.message,
        });
        assert_eq!(
            batch.step(Actions::Discrete(&[0, 1])),
            Err(expected.clone())
        );
        assert_eq!(batch.reset(None), Err(expected));
        server_step.join().unwrap();
    }

    #[test]
    fn test_wrong_replies_are_rejected() {
        // Opened with another observation space for a typed spec.
        let (addr, server) = spawn_fake_server(|stream| {
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let mut body = Vec::new();
            assert_eq!(
                conn.receive(ANY_KIND, None, &mut body).unwrap(),
                MessageKind::Open
            );
            let wrong_reply = OpenedReply {
                env_version: 1,
                observation_space: ObservationSpace::single(
                    "state",
                    Space::Real {
                        shape: vec![5],
                        low: vec![-1.0],
                        high: vec![1.0],
                        labels: vec![],
                    },
                ),
                action_space: ActionSpace::Discrete(2),
                settings: vec![],
            };
            let mut out = Vec::new();
            encode_opened(&wrong_reply, &mut out).unwrap();
            conn.send(&out).unwrap();
        });
        assert_eq!(
            connect_cartpole(addr, 2, Duration::from_secs(5)).err(),
            Some(ConnectionError::InvalidReply)
        );
        server.join().unwrap();

        // Opened with a different env_version for a typed spec.
        let (addr, server) = spawn_fake_server(|stream| {
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let mut body = Vec::new();
            assert_eq!(
                conn.receive(ANY_KIND, None, &mut body).unwrap(),
                MessageKind::Open
            );
            let mut wrong_reply = cartpole_opened_reply();
            wrong_reply.env_version = 2;
            let mut out = Vec::new();
            encode_opened(&wrong_reply, &mut out).unwrap();
            conn.send(&out).unwrap();
        });
        assert_eq!(
            connect_cartpole(addr, 2, Duration::from_secs(5)).err(),
            Some(ConnectionError::InvalidReply)
        );
        server.join().unwrap();

        // Opened with a different action space for a typed spec.
        let (addr, server) = spawn_fake_server(|stream| {
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let mut body = Vec::new();
            conn.receive(ANY_KIND, None, &mut body).unwrap();
            let mut wrong_reply = cartpole_opened_reply();
            wrong_reply.action_space = ActionSpace::Discrete(3);
            let mut out = Vec::new();
            encode_opened(&wrong_reply, &mut out).unwrap();
            conn.send(&out).unwrap();
        });
        assert_eq!(
            connect_cartpole(addr, 2, Duration::from_secs(5)).err(),
            Some(ConnectionError::InvalidReply)
        );
        server.join().unwrap();

        // Unexpected message kind in reply to Step.
        let (addr, server) = spawn_fake_server(|stream| {
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let shape = handshake_opened(&mut conn, 2);
            let mut body = Vec::new();
            assert_eq!(
                conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
                MessageKind::Step
            );
            let space = cartpole_space();
            let store = vec![0.0f32; 8];
            let mut out = Vec::new();
            encode_observations(Observations::new(&space, &store), &mut out);
            conn.send(&out).unwrap();
        });
        let mut batch = connect_cartpole(addr, 2, Duration::from_secs(5)).unwrap();
        assert_eq!(
            batch.step(Actions::Discrete(&[0, 1])),
            Err(BatchError::Connection(ConnectionError::InvalidReply))
        );
        server.join().unwrap();

        // Stepped whose flags do not match its finished indices.
        let (addr, server) = spawn_fake_server(|stream| {
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let shape = handshake_opened(&mut conn, 2);
            let mut body = Vec::new();
            assert_eq!(
                conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
                MessageKind::Step
            );
            let space = cartpole_space();
            let obs_store = vec![0.0f32; 8];
            let empty_finals: Vec<f32> = vec![];
            let step = BatchStep {
                observations: Observations::new(&space, &obs_store),
                rewards: &[1.0, 1.0],
                terminated: &[false, false],
                truncated: &[false, false],
                final_indices: &[],
                final_observations: Observations::new(&space, &empty_finals),
                final_returns: &[],
                final_lengths: &[],
            };
            let mut out = Vec::new();
            encode_stepped(&step, &mut out);
            let terminated_offset = HEADER_LEN + 8 * 4 + 2 * 4;
            out[terminated_offset] = 1;
            conn.send(&out).unwrap();
        });
        let mut batch = connect_cartpole(addr, 2, Duration::from_secs(5)).unwrap();
        assert_eq!(
            batch.step(Actions::Discrete(&[0, 1])),
            Err(BatchError::Connection(ConnectionError::InvalidReply))
        );
        server.join().unwrap();

        // Header with an impossible length for Stepped.
        let (addr, server) = spawn_fake_server(|stream| {
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let shape = handshake_opened(&mut conn, 2);
            let mut body = Vec::new();
            assert_eq!(
                conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
                MessageKind::Step
            );
            let impossible_header = [0, 0, 0, 0, MessageKind::Stepped as u8];
            conn.send(&impossible_header).unwrap();
        });
        let mut batch = connect_cartpole(addr, 2, Duration::from_secs(5)).unwrap();
        assert_eq!(
            batch.step(Actions::Discrete(&[0, 1])),
            Err(BatchError::Connection(ConnectionError::InvalidReply))
        );
        server.join().unwrap();
    }

    #[test]
    fn test_oversized_open_is_refused_before_connecting() {
        let named = RemoteSpec::Named {
            name: "CartPole".to_string(),
            settings: vec![("t".to_string(), Value::Text("x".repeat(MAX_TEXT_LEN + 1)))],
        };
        // Address has no port so connecting would fail with Lost(InvalidInput) if attempted.
        let cfg = RemoteConfig::new("127.0.0.1");
        assert!(matches!(
            RemoteBatch::connect(&named, 1, Autoreset::SameStep, &cfg).err(),
            Some(ConnectionError::Refused {
                code: RefusalCode::InvalidRequest,
                ..
            })
        ));
    }

    #[test]
    fn test_zero_timeout_fails_at_once() {
        let (addr, server) = spawn_fake_server(|stream| {
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let shape = handshake_opened(&mut conn, 2);
            let mut body = Vec::new();
            assert_eq!(
                conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
                MessageKind::Reset
            );
            let space = cartpole_space();
            let store = vec![0.25f32; 8];
            let mut out = Vec::new();
            encode_observations(Observations::new(&space, &store), &mut out);
            conn.send(&out).unwrap();
        });

        let start = Instant::now();
        assert_eq!(
            connect_cartpole(addr, 2, Duration::ZERO).err(),
            Some(ConnectionError::TimedOut)
        );
        assert!(start.elapsed() < Duration::from_millis(500));

        let mut batch = connect_cartpole(addr, 2, Duration::MAX).unwrap();
        assert_eq!(batch.reset(None).unwrap().f32("state"), &[0.25; 8]);
        server.join().unwrap();
    }

    // Describes an environment whose actions are wide enough for a request of several MiB.
    fn handshake_wide(conn: &mut Connection, action_width: usize) {
        let mut body = Vec::new();
        assert_eq!(
            conn.receive(ANY_KIND, None, &mut body).unwrap(),
            MessageKind::Open
        );
        let reply = OpenedReply {
            env_version: 1,
            observation_space: ObservationSpace::single("state", Space::Discrete(2)),
            action_space: ActionSpace::Continuous {
                low: vec![-1.0; action_width],
                high: vec![1.0; action_width],
                labels: vec![],
            },
            settings: vec![],
        };
        let mut out = Vec::new();
        encode_opened(&reply, &mut out).unwrap();
        conn.send(&out).unwrap();
    }

    #[test]
    fn test_step_timeout_covers_send_and_receive_together() {
        const COUNT: usize = 512;
        const ACTION_WIDTH: usize = 16_000;
        const TIMEOUT: Duration = Duration::from_millis(600);

        let (addr, server) = spawn_fake_server(|stream| {
            let mut raw = stream.try_clone().unwrap();
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            handshake_wide(&mut conn, ACTION_WIDTH);

            // Read the 32 MiB Step slowly (~384 ms), then wait ~350 ms before replying.
            // Each half fits inside the 600 ms limit on its own, but together they exceed it.
            let mut remaining = HEADER_LEN + COUNT * ACTION_WIDTH * 4;
            let mut chunk = vec![0u8; 1024 * 1024];
            while remaining > 0 {
                // Whole pieces, because the system may hand over many small ones and each one waits.
                let len = remaining.min(chunk.len());
                if raw.read_exact(&mut chunk[..len]).is_err() {
                    return;
                }
                remaining -= len;
                thread::sleep(Duration::from_millis(12));
            }
            thread::sleep(Duration::from_millis(350));

            let obs_space = ObservationSpace::single("state", Space::Discrete(2));
            let obs_store = vec![0u32; COUNT];
            let empty_finals: Vec<u32> = vec![];
            let stepped = BatchStep {
                observations: Observations::new(&obs_space, &obs_store),
                rewards: &[0.0; COUNT],
                terminated: &[false; COUNT],
                truncated: &[false; COUNT],
                final_indices: &[],
                final_observations: Observations::new(&obs_space, &empty_finals),
                final_returns: &[],
                final_lengths: &[],
            };
            let mut out = Vec::new();
            encode_stepped(&stepped, &mut out);
            let _ = conn.send(&out);
        });

        let named = RemoteSpec::Named {
            name: "Wide".to_string(),
            settings: vec![],
        };
        let cfg = RemoteConfig {
            timeout: TIMEOUT,
            ..RemoteConfig::new(addr.to_string())
        };
        let mut batch = RemoteBatch::connect(&named, COUNT, Autoreset::SameStep, &cfg).unwrap();
        let actions = vec![0.0f32; COUNT * ACTION_WIDTH];

        // With a limit for each half, the reply would arrive in time and the step would succeed.
        assert_eq!(
            batch.step(Actions::Continuous(&actions)),
            Err(BatchError::Connection(ConnectionError::TimedOut))
        );

        drop(batch);
        server.join().unwrap();
    }

    #[test]
    fn test_client_max_message_len_is_enforced() {
        const COUNT: usize = 4;
        let reply = cartpole_opened_reply();
        let shape =
            BatchShape::for_spaces(COUNT, &reply.observation_space, &reply.action_space).unwrap();
        let needed = shape.largest_message();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            for _ in 0..2 {
                let (stream, _) = listener.accept().unwrap();
                let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
                handshake_opened(&mut conn, COUNT);
            }
        });

        let spec = BatchSpec::new(CartPoleConfig::default(), COUNT);
        let remote_spec = spec.prepare_remote().unwrap();

        let too_small = RemoteConfig {
            timeout: Duration::from_secs(5),
            max_message_len: needed - 1,
            ..RemoteConfig::new(addr.to_string())
        };
        match RemoteBatch::connect(&remote_spec, spec.count, spec.autoreset, &too_small) {
            Err(ConnectionError::Refused {
                code: RefusalCode::BatchTooLarge,
                message,
            }) => {
                assert!(message.contains(&(needed - 1).to_string()), "{message}");
                assert!(message.contains("max_message_len"), "{message}");
            }
            Err(other) => panic!("expected BatchTooLarge refusal, got {other:?}"),
            Ok(_) => panic!("expected refusal for batch over max_message_len"),
        }

        let large_enough = RemoteConfig {
            timeout: Duration::from_secs(5),
            max_message_len: needed,
            ..RemoteConfig::new(addr.to_string())
        };
        let batch =
            RemoteBatch::connect(&remote_spec, spec.count, spec.autoreset, &large_enough).unwrap();
        assert_eq!(batch.env_count(), COUNT);

        server.join().unwrap();
    }

    fn assert_idle_refusal(err: &BatchError, expected: &BatchError) {
        if cfg!(windows) {
            assert!(
                err == expected || matches!(err, BatchError::Connection(ConnectionError::Lost(_))),
                "expected Idle refusal or Lost on Windows, got {err:?}"
            );
        } else {
            assert_eq!(err, expected);
        }
    }

    #[test]
    fn test_refusal_sent_before_next_request_is_reported() {
        let refusal = Refusal {
            code: RefusalCode::Idle,
            message: "batch waited 200ms without a request; open a new batch".to_string(),
        };
        let expected = BatchError::Connection(ConnectionError::Refused {
            code: refusal.code,
            message: refusal.message.clone(),
        });

        // Small request whose send can succeed after the server has sent Failed and closed.
        {
            let server_refusal = refusal.clone();
            let (closed_tx, closed_rx) = mpsc::channel();
            let (addr, server) = spawn_fake_server(move |stream| {
                let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
                let _shape = handshake_opened(&mut conn, 2);
                let mut out = Vec::new();
                encode_failed(&server_refusal, &mut out);
                conn.send(&out).unwrap();
                drop(conn);
                let _ = closed_tx.send(());
            });

            let mut batch = connect_cartpole(addr, 2, Duration::from_secs(5)).unwrap();
            closed_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            thread::sleep(Duration::from_millis(20));

            let err = batch.step(Actions::Discrete(&[0, 1])).unwrap_err();
            assert_idle_refusal(&err, &expected);
            assert_eq!(batch.step(Actions::Discrete(&[0, 1])), Err(err.clone()));
            assert_eq!(batch.reset(None), Err(err));
            server.join().unwrap();
        }

        // Large request of several MiB whose send fails with Lost while Failed is waiting.
        {
            const COUNT: usize = 256;
            const ACTION_WIDTH: usize = 8_000;
            let server_refusal = refusal.clone();
            let (closed_tx, closed_rx) = mpsc::channel();
            let (addr, server) = spawn_fake_server(move |stream| {
                let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
                handshake_wide(&mut conn, ACTION_WIDTH);
                let mut out = Vec::new();
                encode_failed(&server_refusal, &mut out);
                conn.send(&out).unwrap();
                drop(conn);
                let _ = closed_tx.send(());
            });

            let named = RemoteSpec::Named {
                name: "Wide".to_string(),
                settings: vec![],
            };
            let cfg = RemoteConfig {
                timeout: Duration::from_secs(5),
                ..RemoteConfig::new(addr.to_string())
            };
            let mut batch = RemoteBatch::connect(&named, COUNT, Autoreset::SameStep, &cfg).unwrap();
            closed_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            thread::sleep(Duration::from_millis(20));

            let actions = vec![0.0f32; COUNT * ACTION_WIDTH];
            let err = batch.step(Actions::Continuous(&actions)).unwrap_err();
            assert_idle_refusal(&err, &expected);
            assert_eq!(batch.step(Actions::Continuous(&actions)), Err(err.clone()));
            assert_eq!(batch.reset(None), Err(err));
            server.join().unwrap();
        }

        // Large request when the server closed without sending Failed still reports Lost.
        {
            const COUNT: usize = 256;
            const ACTION_WIDTH: usize = 8_000;
            let (closed_tx, closed_rx) = mpsc::channel();
            let (addr, server) = spawn_fake_server(move |stream| {
                let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
                handshake_wide(&mut conn, ACTION_WIDTH);
                drop(conn);
                let _ = closed_tx.send(());
            });

            let named = RemoteSpec::Named {
                name: "Wide".to_string(),
                settings: vec![],
            };
            let cfg = RemoteConfig {
                timeout: Duration::from_secs(5),
                ..RemoteConfig::new(addr.to_string())
            };
            let mut batch = RemoteBatch::connect(&named, COUNT, Autoreset::SameStep, &cfg).unwrap();
            closed_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            thread::sleep(Duration::from_millis(20));

            let actions = vec![0.0f32; COUNT * ACTION_WIDTH];
            let err = batch.step(Actions::Continuous(&actions)).unwrap_err();
            assert!(matches!(
                err,
                BatchError::Connection(ConnectionError::Lost(_))
            ));
            assert_eq!(batch.reset(None), Err(err));
            server.join().unwrap();
        }
    }

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new(bytes: &[u8]) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "rusty-gym-token-test-{}-{id}.txt",
                std::process::id()
            ));
            fs::write(&path, bytes).unwrap();
            TempFile { path }
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    #[test]
    fn test_token_validation_and_sources() {
        // Valid edge lengths and surrounding white space trimming.
        let one = Token::new("a").unwrap();
        assert_eq!(one.as_str(), "a");
        let max = Token::new(&"x".repeat(MAX_TOKEN_LEN)).unwrap();
        assert_eq!(max.as_str().len(), MAX_TOKEN_LEN);
        let trimmed = Token::new(" \t\r\n!~AZ09_-.\r\n ").unwrap();
        assert_eq!(trimmed.as_str(), "!~AZ09_-.");
        assert_eq!(format!("{trimmed:?}"), "Token(hidden)");

        // Invalid strings.
        assert_eq!(Token::new(""), Err(TokenError::Empty));
        assert_eq!(Token::new("   \t\r\n  "), Err(TokenError::Empty));
        assert_eq!(
            Token::new(&"x".repeat(MAX_TOKEN_LEN + 1)),
            Err(TokenError::TooLong)
        );
        for bad in [
            "a b", "a\tb", "a\nb", "a\rb", "a\x00b", "a\x1fb", "a\x7fb", "café",
        ] {
            assert_eq!(Token::new(bad), Err(TokenError::NotPrintable), "{bad:?}");
        }

        // Environment variable lookup.
        assert_eq!(
            Token::from_env("RUSTY_GYM_TEST_UNSET_TOKEN_VAR_98765"),
            Err(TokenError::Variable {
                name: "RUSTY_GYM_TEST_UNSET_TOKEN_VAR_98765".to_string(),
            })
        );
        assert_eq!(
            Token::from_env("CARGO_PKG_NAME").unwrap().as_str(),
            env!("CARGO_PKG_NAME")
        );
        assert_eq!(
            Token::from_env_with("X", |_| Some(OsString::from("  tok_123 \n")))
                .unwrap()
                .as_str(),
            "tok_123"
        );
        assert_eq!(
            Token::from_env_with("X", |_| Some(OsString::from("   "))),
            Err(TokenError::Empty)
        );
        assert_eq!(
            Token::from_env_with("X", |_| Some(OsString::from("a b"))),
            Err(TokenError::NotPrintable)
        );
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            assert_eq!(
                Token::from_env_with("X", |_| Some(OsString::from_vec(vec![0xff, b'a']))),
                Err(TokenError::NotPrintable)
            );
        }

        // File lookup.
        let valid_file = TempFile::new(b"  rgym_abc123 \n");
        assert_eq!(
            Token::from_file(&valid_file.path).unwrap().as_str(),
            "rgym_abc123"
        );

        let empty_file = TempFile::new(b" \n\t ");
        assert_eq!(Token::from_file(&empty_file.path), Err(TokenError::Empty));

        let long_file = TempFile::new(&vec![b'a'; MAX_TOKEN_LEN + 1]);
        assert_eq!(Token::from_file(&long_file.path), Err(TokenError::TooLong));

        let huge_file = TempFile::new(&vec![b'a'; MAX_TOKEN_FILE_LEN as usize + 1]);
        assert_eq!(Token::from_file(&huge_file.path), Err(TokenError::TooLong));

        let space_file = TempFile::new(b"tok 123\n");
        assert_eq!(
            Token::from_file(&space_file.path),
            Err(TokenError::NotPrintable)
        );

        let binary_file = TempFile::new(&[0xff, 0xfe, b'\n']);
        assert_eq!(
            Token::from_file(&binary_file.path),
            Err(TokenError::NotPrintable)
        );

        let missing = std::env::temp_dir().join("rusty-gym-missing-token-file-98765.txt");
        assert_eq!(
            Token::from_file(&missing),
            Err(TokenError::File {
                path: missing,
                kind: io::ErrorKind::NotFound,
            })
        );
    }

    #[test]
    fn test_is_loopback_handles_ipv4_ipv6_and_mapped() {
        for loopback in [
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V4(Ipv4Addr::new(127, 42, 0, 1)),
            IpAddr::V6(Ipv6Addr::LOCALHOST),
            IpAddr::V6(Ipv4Addr::LOCALHOST.to_ipv6_mapped()),
            IpAddr::V6(Ipv4Addr::new(127, 0, 0, 2).to_ipv6_mapped()),
        ] {
            assert!(is_loopback(loopback), "expected loopback for {loopback}");
        }
        for remote in [
            IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)),
            IpAddr::V6(Ipv6Addr::UNSPECIFIED),
            IpAddr::V6("2001:db8::1".parse().unwrap()),
            IpAddr::V6(Ipv4Addr::new(192, 0, 2, 1).to_ipv6_mapped()),
            IpAddr::V6(Ipv4Addr::UNSPECIFIED.to_ipv6_mapped()),
        ] {
            assert!(!is_loopback(remote), "expected non-loopback for {remote}");
        }
    }

    #[test]
    fn test_token_is_refused_for_non_loopback_without_connecting() {
        let listener = TcpListener::bind("0.0.0.0:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();

        let token = Token::new("secret-token").unwrap();
        let spec = BatchSpec::new(CartPoleConfig::default(), 2);
        let remote_spec = spec.prepare_remote().unwrap();

        for address in [
            format!("0.0.0.0:{port}"),
            "192.0.2.1:7450".to_string(),
            "[2001:db8::1]:7450".to_string(),
            "[::ffff:192.0.2.1]:7450".to_string(),
        ] {
            let cfg = RemoteConfig {
                token: Some(token.clone()),
                ..RemoteConfig::new(address.clone())
            };
            let start = Instant::now();
            let open_err = RemoteBatch::connect(&remote_spec, spec.count, spec.autoreset, &cfg)
                .err()
                .unwrap();
            assert!(
                matches!(open_err, ConnectionError::Insecure { .. }),
                "address {address}: got {open_err:?}"
            );
            let list_err = list_environments(&cfg).unwrap_err();
            assert!(
                matches!(list_err, ConnectionError::Insecure { .. }),
                "address {address}: got {list_err:?}"
            );
            assert!(
                start.elapsed() < Duration::from_millis(500),
                "non-loopback check took too long for {address}: {:?}",
                start.elapsed()
            );
        }

        // Confirm nothing connected to the 0.0.0.0 listener.
        let accept = listener.accept();
        assert!(
            matches!(accept, Err(ref err) if err.kind() == io::ErrorKind::WouldBlock),
            "expected no connection to listener, got {accept:?}"
        );
    }

    #[test]
    fn test_login_runs_before_list_and_open_within_one_deadline() {
        let token = Token::new("rgym_client_test_token").unwrap();

        // List with Login.
        {
            let expected = token.as_str().to_string();
            let (addr, server) = spawn_fake_server(move |stream| {
                let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
                let mut body = Vec::new();
                let mut out = Vec::new();
                assert_eq!(
                    conn.receive(ANY_KIND, None, &mut body).unwrap(),
                    MessageKind::Login
                );
                assert_eq!(decode_login(&body).unwrap(), expected);
                encode_logged_in(&mut out);
                conn.send(&out).unwrap();
                assert_eq!(
                    conn.receive(ANY_KIND, None, &mut body).unwrap(),
                    MessageKind::List
                );
                decode_list(&body).unwrap();
                encode_listing(&[], &mut out).unwrap();
                conn.send(&out).unwrap();
            });
            let cfg = RemoteConfig {
                timeout: Duration::from_secs(5),
                token: Some(token.clone()),
                ..RemoteConfig::new(addr.to_string())
            };
            assert_eq!(list_environments(&cfg).unwrap(), vec![]);
            server.join().unwrap();
        }

        // Open with Login sharing a single call deadline across both exchanges.
        {
            let expected = token.as_str().to_string();
            let (addr, server) = spawn_fake_server(move |stream| {
                let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
                let mut body = Vec::new();
                let mut out = Vec::new();
                assert_eq!(
                    conn.receive(ANY_KIND, None, &mut body).unwrap(),
                    MessageKind::Login
                );
                assert_eq!(decode_login(&body).unwrap(), expected);
                thread::sleep(Duration::from_millis(260));
                encode_logged_in(&mut out);
                if conn.send(&out).is_err() {
                    return;
                }
                if conn.receive(ANY_KIND, None, &mut body).is_err() {
                    return;
                }
                thread::sleep(Duration::from_millis(260));
                encode_opened(&cartpole_opened_reply(), &mut out).unwrap();
                let _ = conn.send(&out);
            });
            let spec = BatchSpec::new(CartPoleConfig::default(), 2);
            let remote_spec = spec.prepare_remote().unwrap();
            let cfg = RemoteConfig {
                timeout: Duration::from_millis(400),
                token: Some(token),
                ..RemoteConfig::new(addr.to_string())
            };
            assert_eq!(
                RemoteBatch::connect(&remote_spec, spec.count, spec.autoreset, &cfg).err(),
                Some(ConnectionError::TimedOut)
            );
            server.join().unwrap();
        }
    }

    #[test]
    fn test_unknown_refusal_code_keeps_its_message() {
        let refusal = Refusal {
            code: RefusalCode::Unknown(99),
            message: "account suspended by a newer server; contact the owner".to_string(),
        };
        let reply = refusal.clone();
        let (addr, server) = spawn_fake_server(move |stream| {
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let mut body = Vec::new();
            let mut out = Vec::new();
            assert_eq!(
                conn.receive(ANY_KIND, None, &mut body).unwrap(),
                MessageKind::Open
            );
            encode_failed(&reply, &mut out);
            conn.send(&out).unwrap();
        });

        let err = connect_cartpole(addr, 2, Duration::from_secs(5))
            .err()
            .unwrap();
        assert_eq!(
            err,
            ConnectionError::Refused {
                code: RefusalCode::Unknown(99),
                message: refusal.message.clone(),
            }
        );
        assert!(err.to_string().contains(&refusal.message), "{err}");
        server.join().unwrap();
    }

    #[test]
    fn test_distinctive_token_never_leaks_in_debug_or_errors() {
        const CANARY: &str = "CANARY_SECRET_9f8e7d6c";
        let pieces = ["CANARY", "SECRET", "9f8e7d6c", CANARY];
        let check_hidden = |label: &str, text: &str| {
            for piece in pieces {
                assert!(
                    !text.contains(piece),
                    "token fragment {piece:?} leaked in {label}: {text}"
                );
            }
        };

        let valid = Token::new(CANARY).unwrap();
        check_hidden("Token Debug", &format!("{valid:?}"));

        let cfg = RemoteConfig {
            token: Some(valid.clone()),
            ..RemoteConfig::new("192.0.2.1:7450")
        };
        check_hidden("RemoteConfig Debug", &format!("{cfg:?}"));
        let loc = Location::Remote(cfg.clone());
        check_hidden("Location Debug", &format!("{loc:?}"));

        // Token::new errors
        let too_long = format!("{CANARY}{}", "x".repeat(MAX_TOKEN_LEN));
        let with_space = format!("{CANARY} extra");
        let with_non_ascii = format!("{CANARY}é");
        for bad in [&too_long, &with_space, &with_non_ascii] {
            let err = Token::new(bad).unwrap_err();
            check_hidden("Token::new Display", &err.to_string());
            check_hidden("Token::new Debug", &format!("{err:?}"));
        }

        // Token::from_env errors
        for bad in [&too_long, &with_space] {
            let err = Token::from_env_with("MY_TOKEN", |_| Some(OsString::from(bad))).unwrap_err();
            check_hidden("Token::from_env Display", &err.to_string());
            check_hidden("Token::from_env Debug", &format!("{err:?}"));
        }

        // Token::from_file errors
        for bytes in [too_long.as_bytes(), with_space.as_bytes()] {
            let file = TempFile::new(bytes);
            let err = Token::from_file(&file.path).unwrap_err();
            check_hidden("Token::from_file Display", &err.to_string());
            check_hidden("Token::from_file Debug", &format!("{err:?}"));
        }

        // ConnectionError::Insecure and OpenError
        let insecure = list_environments(&cfg).unwrap_err();
        check_hidden("Insecure Display", &insecure.to_string());
        check_hidden("Insecure Debug", &format!("{insecure:?}"));
        let open_err = OpenError::Connection(insecure);
        check_hidden("OpenError Display", &open_err.to_string());
        check_hidden("OpenError Debug", &format!("{open_err:?}"));
    }

    #[test]
    fn test_host_from_address() {
        assert_eq!(host_from_address("127.0.0.1:7450"), Some("127.0.0.1"));
        assert_eq!(host_from_address("localhost:7450"), Some("localhost"));
        assert_eq!(
            host_from_address("gym.example.org:7450"),
            Some("gym.example.org")
        );
        assert_eq!(host_from_address("[::1]:7450"), Some("::1"));
        assert_eq!(host_from_address("[2001:db8::1]:7450"), Some("2001:db8::1"));
        assert_eq!(host_from_address("127.0.0.1"), None);
        assert_eq!(host_from_address(":7450"), None);
        assert_eq!(host_from_address("[::1]"), None);
        assert_eq!(host_from_address("::1:7450"), None);
        assert_eq!(host_from_address("[]:7450"), None);
    }

    #[cfg(not(feature = "tls"))]
    #[test]
    fn test_tls_config_requires_tls_feature() {
        for tls in [
            Tls::PublicAuthorities,
            Tls::Certificate(b"ignored".to_vec()),
        ] {
            let cfg = RemoteConfig {
                tls,
                ..RemoteConfig::new("127.0.0.1:1")
            };
            let err = list_environments(&cfg).unwrap_err();
            match &err {
                ConnectionError::Insecure { message } => {
                    assert!(message.contains("--features tls"), "{message}");
                }
                other => panic!("expected Insecure, got {other:?}"),
            }
        }
    }

    #[cfg(feature = "tls")]
    mod tls_tests {
        use std::sync::Arc;

        use super::*;
        use crate::remote::tls::ServerTls;

        fn fixture(name: &str) -> PathBuf {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/data/tls")
                .join(name)
        }

        fn spawn_tls_fake_server(
            chain: &str,
            key: &str,
            handler: impl FnOnce(TcpStream, Arc<ServerTls>) + Send + 'static,
        ) -> (SocketAddr, thread::JoinHandle<()>) {
            let tls = Arc::new(ServerTls::load(fixture(chain), fixture(key)).unwrap());
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let handle = thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                handler(stream, tls);
            });
            (addr, handle)
        }

        fn accept_and_handshake(stream: TcpStream, tls: Arc<ServerTls>) {
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let deadline = conn.deadline();
            let session = tls.new_session().unwrap();
            let _ = conn.handshake_by(session, &deadline);
        }

        #[test]
        fn test_tls_bad_certificates_and_empty_pem_report_distinct_insecure_errors() {
            // PEM without a certificate fails before connecting.
            let empty_err = list_environments(&RemoteConfig {
                tls: Tls::Certificate(b"no certificate here".to_vec()),
                ..RemoteConfig::new("127.0.0.1:1")
            })
            .unwrap_err();
            match &empty_err {
                ConnectionError::Insecure { message } => {
                    assert!(message.contains("no certificate"), "{message}");
                }
                other => panic!("expected Insecure for empty PEM, got {other:?}"),
            }

            // Untrusted self-signed cert with PublicAuthorities.
            let (addr, server) =
                spawn_tls_fake_server("server.pem", "server.key", accept_and_handshake);
            let err = list_environments(&RemoteConfig {
                timeout: Duration::from_secs(5),
                tls: Tls::PublicAuthorities,
                ..RemoteConfig::new(addr.to_string())
            })
            .unwrap_err();
            match &err {
                ConnectionError::Insecure { message } => {
                    assert!(message.contains("not trusted"), "{message}");
                }
                other => panic!("expected untrusted Insecure, got {other:?}"),
            }
            server.join().unwrap();

            // Untrusted cert when client trusts a different certificate.
            let (addr, server) =
                spawn_tls_fake_server("server.pem", "server.key", accept_and_handshake);
            let err = list_environments(&RemoteConfig {
                timeout: Duration::from_secs(5),
                tls: Tls::Certificate(fs::read(fixture("renewed.pem")).unwrap()),
                ..RemoteConfig::new(addr.to_string())
            })
            .unwrap_err();
            match &err {
                ConnectionError::Insecure { message } => {
                    assert!(message.contains("not trusted"), "{message}");
                }
                other => panic!("expected untrusted Insecure, got {other:?}"),
            }
            server.join().unwrap();

            // Certificate for another name (gym.example.org vs 127.0.0.1).
            let (addr, server) =
                spawn_tls_fake_server("other_name.pem", "other_name.key", accept_and_handshake);
            let err = list_environments(&RemoteConfig {
                timeout: Duration::from_secs(5),
                tls: Tls::Certificate(fs::read(fixture("other_name.pem")).unwrap()),
                ..RemoteConfig::new(addr.to_string())
            })
            .unwrap_err();
            match &err {
                ConnectionError::Insecure { message } => {
                    assert!(message.contains("not valid for this address"), "{message}");
                }
                other => panic!("expected wrong-name Insecure, got {other:?}"),
            }
            server.join().unwrap();

            // Expired certificate.
            let (addr, server) =
                spawn_tls_fake_server("expired.pem", "expired.key", accept_and_handshake);
            let err = list_environments(&RemoteConfig {
                timeout: Duration::from_secs(5),
                tls: Tls::Certificate(fs::read(fixture("expired.pem")).unwrap()),
                ..RemoteConfig::new(addr.to_string())
            })
            .unwrap_err();
            match &err {
                ConnectionError::Insecure { message } => {
                    assert!(message.contains("expired"), "{message}");
                }
                other => panic!("expected expired Insecure, got {other:?}"),
            }
            server.join().unwrap();
        }

        #[test]
        fn test_token_is_never_sent_before_certificate_is_verified() {
            const CANARY: &str = "CANARY_TOKEN_MUST_NOT_TRAVEL_42";

            // Spy TLS server: records every wire byte and attempts to decrypt any application
            // data from the client for untrusted, wrong-name and expired certificates.
            for (server_cert, server_key, client_cert) in [
                ("server.pem", "server.key", "renewed.pem"),
                ("other_name.pem", "other_name.key", "other_name.pem"),
                ("expired.pem", "expired.key", "expired.pem"),
            ] {
                let (addr, server) =
                    spawn_tls_fake_server(server_cert, server_key, move |mut stream, tls| {
                        stream
                            .set_read_timeout(Some(Duration::from_secs(2)))
                            .unwrap();
                        let mut session = tls.new_session().unwrap();
                        let mut raw_seen = Vec::new();
                        let mut decrypted = Vec::new();
                        let mut buf = [0u8; 4096];
                        loop {
                            while session.wants_write() {
                                if session.write_tls(&mut stream).is_err() {
                                    break;
                                }
                            }
                            match stream.read(&mut buf) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    raw_seen.extend_from_slice(&buf[..n]);
                                    let mut slice = &buf[..n];
                                    while !slice.is_empty() {
                                        if session.read_tls(&mut slice).is_err() {
                                            break;
                                        }
                                    }
                                    let _ = session.process_new_packets();
                                    let mut plain = [0u8; 256];
                                    while let Ok(k) = session.read_plaintext(&mut plain) {
                                        if k == 0 {
                                            break;
                                        }
                                        decrypted.extend_from_slice(&plain[..k]);
                                    }
                                }
                            }
                        }
                        assert!(
                            decrypted.is_empty(),
                            "client sent decrypted bytes before verifying {server_cert}"
                        );
                        assert!(
                            !raw_seen.windows(6).any(|w| w == b"CANARY"),
                            "token appeared on wire for {server_cert}"
                        );
                    });

                let cfg = RemoteConfig {
                    timeout: Duration::from_secs(5),
                    tls: Tls::Certificate(fs::read(fixture(client_cert)).unwrap()),
                    token: Some(Token::new(CANARY).unwrap()),
                    ..RemoteConfig::new(addr.to_string())
                };
                let err = list_environments(&cfg).unwrap_err();
                match &err {
                    ConnectionError::Insecure { message } => {
                        assert!(!message.contains("CANARY"), "{message}");
                    }
                    other => panic!("expected Insecure for {server_cert}, got {other:?}"),
                }
                server.join().unwrap();
            }

            // Plain server sending Failed: client never sends token and never falls back to plain.
            let (addr, server) = spawn_fake_server(|mut stream| {
                stream
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut seen = Vec::new();
                let mut buf = [0u8; 1024];
                let n = stream.read(&mut buf).unwrap();
                seen.extend_from_slice(&buf[..n]);

                let mut out = Vec::new();
                encode_failed(
                    &Refusal {
                        code: RefusalCode::InvalidRequest,
                        message: "bad header".to_string(),
                    },
                    &mut out,
                );
                let _ = stream.write_all(&out);
                let _ = stream.shutdown(std::net::Shutdown::Write);
                while let Ok(k) = stream.read(&mut buf) {
                    if k == 0 {
                        break;
                    }
                    seen.extend_from_slice(&buf[..k]);
                }
                assert!(
                    !seen.windows(6).any(|w| w == b"CANARY"),
                    "token appeared on wire against plain server"
                );
            });

            let cfg = RemoteConfig {
                timeout: Duration::from_secs(5),
                tls: Tls::Certificate(fs::read(fixture("server.pem")).unwrap()),
                token: Some(Token::new(CANARY).unwrap()),
                ..RemoteConfig::new(addr.to_string())
            };
            let err = list_environments(&cfg).unwrap_err();
            match &err {
                ConnectionError::Insecure { message } => {
                    assert!(message.contains("does not encrypt"), "{message}");
                    assert!(!message.contains("CANARY"), "{message}");
                }
                other => panic!("expected Insecure against plain server, got {other:?}"),
            }
            server.join().unwrap();
        }

        #[test]
        fn test_token_with_tls_is_not_blocked_by_loopback_rule() {
            let tls =
                Arc::new(ServerTls::load(fixture("server.pem"), fixture("server.key")).unwrap());
            let listener = TcpListener::bind("0.0.0.0:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let server = thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                accept_and_handshake(stream, tls);
            });

            // 0.0.0.0 is not loopback, so Tls::Off would block it before connecting. With TLS on,
            // it connects and runs certificate name verification instead.
            let cfg = RemoteConfig {
                timeout: Duration::from_secs(5),
                tls: Tls::Certificate(fs::read(fixture("server.pem")).unwrap()),
                token: Some(Token::new("rgym_test_token").unwrap()),
                ..RemoteConfig::new(format!("0.0.0.0:{port}"))
            };
            let err = list_environments(&cfg).unwrap_err();
            match &err {
                ConnectionError::Insecure { message } => {
                    assert!(message.contains("not valid for this address"), "{message}");
                }
                other => panic!("expected name-mismatch Insecure, got {other:?}"),
            }
            server.join().unwrap();
        }

        #[test]
        fn test_tls_slow_server_handshake_and_mid_record_reply_time_out() {
            let pem = fs::read(fixture("server.pem")).unwrap();

            // 1. Server sends TLS handshake one byte at a time, faster than any single read limit.
            {
                let (addr, server) =
                    spawn_tls_fake_server("server.pem", "server.key", |mut stream, tls| {
                        let mut session = tls.new_session().unwrap();
                        stream
                            .set_read_timeout(Some(Duration::from_secs(2)))
                            .unwrap();
                        while !session.wants_write() {
                            if session.read_tls(&mut stream).unwrap() == 0 {
                                return;
                            }
                            session.process_new_packets().unwrap();
                        }
                        let mut flight = Vec::new();
                        while session.wants_write() {
                            session.write_tls(&mut flight).unwrap();
                        }
                        assert!(flight.len() > 200);
                        for &byte in &flight {
                            if stream.write_all(&[byte]).is_err() {
                                break;
                            }
                            thread::sleep(Duration::from_millis(15));
                        }
                    });

                let start = Instant::now();
                let err = list_environments(&RemoteConfig {
                    timeout: Duration::from_millis(300),
                    tls: Tls::Certificate(pem.clone()),
                    ..RemoteConfig::new(addr.to_string())
                })
                .unwrap_err();
                assert_eq!(err, ConnectionError::TimedOut);
                assert!(
                    start.elapsed() < Duration::from_millis(1500),
                    "slow handshake took too long: {:?}",
                    start.elapsed()
                );
                server.join().unwrap();
            }

            // 2. Server trickles encrypted reply record one byte at a time.
            {
                const COUNT: usize = 32;
                let (addr, server) =
                    spawn_tls_fake_server("server.pem", "server.key", move |stream, tls| {
                        let mut raw = stream.try_clone().unwrap();
                        let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
                        let deadline = conn.deadline();
                        conn.handshake_by(tls.new_session().unwrap(), &deadline)
                            .unwrap();
                        let shape = handshake_opened(&mut conn, COUNT);
                        let mut body = Vec::new();
                        assert_eq!(
                            conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
                            MessageKind::Reset
                        );

                        let space = cartpole_space();
                        let store = vec![0.5f32; COUNT * 4];
                        let mut plain = Vec::new();
                        encode_observations(Observations::new(&space, &store), &mut plain);

                        // Encrypt into a buffer using the server's TLS session, then trickle it.
                        let mut session = conn.take_tls_for_test().unwrap();
                        let mut written = 0;
                        while written < plain.len() {
                            written += session.write_plaintext(&plain[written..]).unwrap();
                        }
                        let mut record = Vec::new();
                        while session.wants_write() {
                            session.write_tls(&mut record).unwrap();
                        }
                        assert!(record.len() > 200);
                        for &byte in &record {
                            if raw.write_all(&[byte]).is_err() {
                                break;
                            }
                            thread::sleep(Duration::from_millis(15));
                        }
                    });

                let spec = BatchSpec::new(CartPoleConfig::default(), COUNT);
                let remote_spec = spec.prepare_remote().unwrap();
                let cfg = RemoteConfig {
                    timeout: Duration::from_millis(350),
                    tls: Tls::Certificate(pem.clone()),
                    ..RemoteConfig::new(addr.to_string())
                };
                let mut batch =
                    RemoteBatch::connect(&remote_spec, spec.count, spec.autoreset, &cfg).unwrap();

                let start = Instant::now();
                let res = batch.reset(None);
                assert_eq!(res, Err(BatchError::Connection(ConnectionError::TimedOut)));
                assert!(
                    start.elapsed() < Duration::from_millis(1500),
                    "trickled TLS reply took too long: {:?}",
                    start.elapsed()
                );
                assert_eq!(
                    batch.reset(None),
                    Err(BatchError::Connection(ConnectionError::TimedOut))
                );
                drop(batch);
                server.join().unwrap();
            }

            // 3. Server stops halfway through an encrypted reply record.
            {
                const COUNT: usize = 32;
                let (done_tx, done_rx) = mpsc::channel();
                let (addr, server) =
                    spawn_tls_fake_server("server.pem", "server.key", move |stream, tls| {
                        let mut raw = stream.try_clone().unwrap();
                        let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
                        let deadline = conn.deadline();
                        conn.handshake_by(tls.new_session().unwrap(), &deadline)
                            .unwrap();
                        let shape = handshake_opened(&mut conn, COUNT);
                        let mut body = Vec::new();
                        assert_eq!(
                            conn.receive(ANY_KIND, Some(&shape), &mut body).unwrap(),
                            MessageKind::Reset
                        );

                        let space = cartpole_space();
                        let store = vec![0.5f32; COUNT * 4];
                        let mut plain = Vec::new();
                        encode_observations(Observations::new(&space, &store), &mut plain);

                        let mut session = conn.take_tls_for_test().unwrap();
                        let mut written = 0;
                        while written < plain.len() {
                            written += session.write_plaintext(&plain[written..]).unwrap();
                        }
                        let mut record = Vec::new();
                        while session.wants_write() {
                            session.write_tls(&mut record).unwrap();
                        }
                        raw.write_all(&record[..record.len() / 2]).unwrap();
                        let _ = done_rx.recv();
                    });

                let spec = BatchSpec::new(CartPoleConfig::default(), COUNT);
                let remote_spec = spec.prepare_remote().unwrap();
                let cfg = RemoteConfig {
                    timeout: Duration::from_millis(300),
                    tls: Tls::Certificate(pem),
                    ..RemoteConfig::new(addr.to_string())
                };
                let mut batch =
                    RemoteBatch::connect(&remote_spec, spec.count, spec.autoreset, &cfg).unwrap();

                let start = Instant::now();
                assert_eq!(
                    batch.reset(None),
                    Err(BatchError::Connection(ConnectionError::TimedOut))
                );
                assert!(start.elapsed() < Duration::from_millis(1500));
                let _ = done_tx.send(());
                drop(batch);
                server.join().unwrap();
            }
        }
    }
}
