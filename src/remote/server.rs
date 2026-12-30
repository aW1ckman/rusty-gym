use std::{
    convert::Infallible,
    io,
    net::{SocketAddr, TcpListener, TcpStream},
    path::PathBuf,
    sync::Arc,
    thread,
    time::Duration,
};

use socket2::{SockRef, TcpKeepalive};

use crate::core::batch::{
    Batch, BatchCreateError, BatchError, ConnectionError, EnvDescription, RefusalCode,
};
use crate::envs::{
    registry::Registry,
    setting::SettingError,
    spec::{BatchSpecError, PreparedBatch},
};
use crate::remote::{
    connection::{Connection, Deadline, ReceiveError},
    is_loopback,
    limits::{Budget, BudgetGuard, Lobby, LobbyGuard},
    log::{ConnectionLog, Log, Reason},
    protocol::{
        ActionBuffer, BatchShape, HEADER_LEN, MessageError, MessageKind, OpenRequest, OpenedReply,
        Refusal, check_version, decode_list, decode_login, decode_open, decode_reset, decode_step,
        encode_failed, encode_listing, encode_logged_in, encode_observations, encode_opened,
        encode_stepped,
    },
    tls::ServerTls,
    users::{User, Users},
};

// Strangers may hold a connection for this long, so it is shorter than the usual time limit.
const LOGIN_TIMEOUT: Duration = Duration::from_secs(10);
const REFRESH_INTERVAL: Duration = Duration::from_secs(5);

/// Paths to a server's PEM certificate chain and matching private key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CertificateFiles {
    pub chain: PathBuf,
    pub key: PathBuf,
}

/// Where a [`Server`] writes its log.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub enum LogTarget {
    /// Writes to stderr when the server has a list of users, and records nothing otherwise.
    #[default]
    Auto,
    /// Records nothing. Refused users files and certificates still warn on stderr.
    Off,
    /// Writes every record to stderr.
    Stderr,
    /// Writes one file per UTC day in `path`, deleting files older than `days` days.
    Directory { path: PathBuf, days: u32 },
}

/// Settings for the log of a [`Server`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogConfig {
    pub target: LogTarget,
    pub addresses: bool,
}

impl Default for LogConfig {
    fn default() -> Self {
        LogConfig {
            target: LogTarget::Auto,
            addresses: true,
        }
    }
}

/// Settings and resource limits for a [`Server`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerConfig {
    pub address: String,
    pub max_batches: usize,
    pub max_connections: usize,
    pub max_envs_per_batch: usize,
    pub max_message_len: usize,
    pub max_memory: u64,
    pub timeout: Duration,
    pub idle_timeout: Option<Duration>,
    pub users: Option<PathBuf>,
    pub certificate: Option<CertificateFiles>,
    pub log: LogConfig,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            address: "127.0.0.1:7450".to_string(),
            max_batches: 64,
            max_connections: 128,
            max_envs_per_batch: 65_536,
            max_message_len: 64 * 1024 * 1024,
            max_memory: 4 * 1024 * 1024 * 1024,
            timeout: Duration::from_secs(30),
            idle_timeout: Some(Duration::from_secs(3600)),
            users: None,
            certificate: None,
            log: LogConfig::default(),
        }
    }
}

/// Whole-server budgets shared by every connection.
#[derive(Clone)]
struct ServerBudgets {
    connections: Arc<Budget>,
    batches: Arc<Budget>,
    memory: Arc<Budget>,
}

/// Slot held by a connection across its lifetime, shifting from the lobby to connection budgets
/// after login.
enum Entry {
    Lobby {
        _guard: LobbyGuard,
    },
    Anonymous {
        _server_conn: BudgetGuard,
    },
    Authenticated {
        _user_conn: BudgetGuard,
        _server_conn: BudgetGuard,
    },
}

/// Guards holding the batch and memory claims of one open batch.
struct BatchGuards {
    _user_batch: Option<BudgetGuard>,
    _user_memory: Option<BudgetGuard>,
    _server_batch: BudgetGuard,
    _server_memory: BudgetGuard,
}

/// Who may use the server and how connections are encrypted. Without a list of users, everyone
/// who can reach it may.
#[derive(Clone)]
struct Access {
    users: Option<Arc<Users>>,
    tls: Option<Arc<ServerTls>>,
    login_timeout: Duration,
    /// How often the users list and certificate are read again, and an idle connection looks
    /// whether its user is gone.
    refresh_interval: Duration,
}

/// TCP server that runs one batch per client connection from a [`Registry`].
pub struct Server {
    listener: TcpListener,
    config: Arc<ServerConfig>,
    registry: Arc<Registry>,
    lobby: Arc<Lobby>,
    budgets: ServerBudgets,
    access: Access,
    log: Log,
}

impl Server {
    /// Binds a server to `config.address` serving the environments in `registry`, without
    /// starting to accept connections.
    /// Fails with [`io::ErrorKind::InvalidInput`] if `config.timeout` is zero,
    /// `config.idle_timeout` is `Some` of zero, the users or certificate files are invalid,
    /// `config.users` is set on a non-loopback address without `config.certificate`, or the
    /// directory for the log does not exist or keeps its files for zero days. Fails with
    /// [`io::ErrorKind::Unsupported`] if `config.users` or `config.certificate` is set without the
    /// `tls` feature, or with any I/O error from reading those files, writing the log or binding
    /// the TCP listener.
    pub fn bind(config: ServerConfig, registry: Registry) -> io::Result<Self> {
        if config.timeout.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "server timeout must be greater than zero; pass a positive duration",
            ));
        }
        if config.idle_timeout.is_some_and(|limit| limit.is_zero()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "server idle_timeout must be greater than zero; pass a positive duration or None for no limit",
            ));
        }

        let users = match &config.users {
            Some(path) => {
                let users = Users::load(path.clone())
                    .map_err(|err| io::Error::new(err.io_kind(), err.to_string()))?;
                Some(Arc::new(users))
            }
            None => None,
        };

        let tls = match &config.certificate {
            Some(files) => {
                let tls = ServerTls::load(files.chain.clone(), files.key.clone())
                    .map_err(|err| io::Error::new(err.io_kind(), err.to_string()))?;
                Some(Arc::new(tls))
            }
            None => None,
        };

        let listener = TcpListener::bind(&config.address)?;

        if users.is_some() && tls.is_none() && !is_loopback(listener.local_addr()?.ip()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "tokens would travel unencrypted to a server that other machines can reach; add a certificate, or use an address such as 127.0.0.1:7450",
            ));
        }

        let log = Log::open(&config.log, users.is_some())?;
        let budgets = ServerBudgets {
            connections: Arc::new(Budget::new(config.max_connections as u64)),
            batches: Arc::new(Budget::new(config.max_batches as u64)),
            memory: Arc::new(Budget::new(config.max_memory)),
        };

        Ok(Server {
            listener,
            config: Arc::new(config),
            registry: Arc::new(registry),
            lobby: Arc::new(Lobby::default()),
            budgets,
            access: Access {
                users,
                tls,
                login_timeout: LOGIN_TIMEOUT,
                refresh_interval: REFRESH_INTERVAL,
            },
            log,
        })
    }

    /// Returns the local socket address the server is bound to.
    /// Fails if the operating system cannot report the listener address.
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Accepts connections indefinitely, serving one batch per connection on its own thread.
    /// Panics if there is a list of users or a certificate and the thread that watches them cannot
    /// start.
    pub fn run(self) -> ! {
        if self.access.users.is_some() || self.access.tls.is_some() {
            let users = self.access.users.clone();
            let tls = self.access.tls.clone();
            let interval = self.access.refresh_interval;
            let log = self.log.clone();
            // Without this thread, neither withdrawn access nor renewed certificates take effect.
            thread::Builder::new()
                .name("rusty-gym-refresh".to_string())
                .spawn(move || {
                    loop {
                        thread::sleep(interval);
                        if let Some(users) = &users {
                            users.refresh(&log);
                        }
                        if let Some(tls) = &tls {
                            tls.refresh(&log);
                        }
                    }
                })
                .expect("the system can start a thread to watch users and certificates");
        }

        if let Ok(address) = self.local_addr() {
            let users = self.access.users.as_ref().map(|users| users.count());
            self.log
                .server_started(address, users, self.access.tls.is_some());
        }

        loop {
            let (stream, peer) = match self.listener.accept() {
                Ok(pair) => pair,
                Err(err) => {
                    self.log.connection_failed(err.kind());
                    // Pause briefly so a persistent error such as running out of file descriptors
                    // neither stops the server nor spins a CPU core.
                    thread::sleep(Duration::from_millis(50));
                    continue;
                }
            };

            let log = self.log.connection(peer.ip());
            let entry = if self.access.users.is_some() {
                let Some(lobby_guard) = self.lobby.enter(peer.ip()) else {
                    drop(stream);
                    log.refused(Reason::NoPlace);
                    continue;
                };
                Entry::Lobby {
                    _guard: lobby_guard,
                }
            } else {
                let Some(conn_slot) = self.budgets.connections.try_claim(1) else {
                    drop(stream);
                    log.refused(Reason::ServerConnections);
                    continue;
                };
                Entry::Anonymous {
                    _server_conn: conn_slot,
                }
            };

            let config = Arc::clone(&self.config);
            let registry = Arc::clone(&self.registry);
            let budgets = self.budgets.clone();
            let access = self.access.clone();

            let started = thread::Builder::new()
                .name("rusty-gym-conn".to_string())
                .spawn(move || {
                    serve_connection(stream, &config, &registry, &budgets, &access, entry, log);
                });
            if let Err(err) = started {
                self.log.connection_failed(err.kind());
            }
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
    /// The client asked for something it cannot have, and is told so. The log gets the reason
    /// only, because the message can repeat text that the client sent.
    Refused(Refusal, Reason),
    /// The connection itself failed or was closed, so nothing more can be said.
    Disconnected(ConnectionError),
}

impl Ending {
    fn refused(code: RefusalCode, message: impl Into<String>) -> Self {
        Ending::refused_for(reason_for(code), code, message)
    }

    /// Refuses with a reason for the log that is more exact than `code`.
    fn refused_for(reason: Reason, code: RefusalCode, message: impl Into<String>) -> Self {
        let message = message.into();
        Ending::Refused(Refusal { code, message }, reason)
    }

    /// Says why an open batch ended.
    fn reason(&self) -> Reason {
        match self {
            Ending::Refused(_, reason) => *reason,
            Ending::Disconnected(ConnectionError::Lost(io::ErrorKind::UnexpectedEof)) => {
                Reason::Closed
            }
            Ending::Disconnected(ConnectionError::TimedOut) => Reason::TimedOut,
            Ending::Disconnected(_) => Reason::ConnectionLost,
        }
    }
}

/// Returns the usual reason for `code`. Limits on memory and connections, and withdrawn access,
/// share a code with something else, so they give their own.
fn reason_for(code: RefusalCode) -> Reason {
    match code {
        RefusalCode::WrongVersion => Reason::WrongVersion,
        RefusalCode::UnknownEnvironment => Reason::UnknownEnvironment,
        RefusalCode::InvalidSettings => Reason::InvalidSettings,
        RefusalCode::BatchTooLarge => Reason::BatchTooLarge,
        RefusalCode::ServerFull => Reason::ServerBatches,
        RefusalCode::InvalidRequest | RefusalCode::Unknown(_) => Reason::InvalidRequest,
        RefusalCode::UnknownSetting => Reason::UnknownSetting,
        RefusalCode::WrongSettingType => Reason::WrongSettingType,
        RefusalCode::WrongEnvironmentVersion => Reason::WrongEnvironmentVersion,
        RefusalCode::Idle => Reason::Idle,
        RefusalCode::LoginRequired => Reason::NoLogin,
        RefusalCode::LoginRefused => Reason::UnknownToken,
        RefusalCode::UserLimit => Reason::UserBatches,
    }
}

impl From<ConnectionError> for Ending {
    fn from(err: ConnectionError) -> Self {
        Ending::Disconnected(err)
    }
}

impl From<MessageError> for Ending {
    fn from(err: MessageError) -> Self {
        let refusal = Refusal::from(err);
        let reason = reason_for(refusal.code);
        Ending::Refused(refusal, reason)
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
        let code = match &err {
            BatchSpecError::UnknownEnvironment { .. } => RefusalCode::UnknownEnvironment,
            BatchSpecError::Environment(SettingError::Unknown { .. }) => {
                RefusalCode::UnknownSetting
            }
            BatchSpecError::Environment(SettingError::WrongType { .. }) => {
                RefusalCode::WrongSettingType
            }
            BatchSpecError::Environment(SettingError::Invalid { .. })
            | BatchSpecError::Batch(_) => RefusalCode::InvalidSettings,
            BatchSpecError::TooLarge { .. } => RefusalCode::InvalidRequest,
        };
        Ending::refused(code, err.to_string())
    }
}

fn serve_connection(
    stream: TcpStream,
    config: &ServerConfig,
    registry: &Registry,
    budgets: &ServerBudgets,
    access: &Access,
    mut entry: Entry,
    mut log: ConnectionLog,
) {
    if enable_keepalive(&stream).is_err() {
        return;
    }
    let Ok(mut conn) = Connection::new(stream, config.timeout) else {
        return;
    };
    let served = serve_batch(
        &mut conn, config, registry, budgets, access, &mut entry, &mut log,
    );
    if let Err(Ending::Refused(_, reason)) = &served {
        log.refused(*reason);
    }
    let (Ok(ending) | Err(ending)) = served;
    if let Ending::Refused(refusal, _) = ending {
        let mut wire_out = Vec::new();
        encode_failed(&refusal, &mut wire_out);
        // The connection closes next, whether or not the client gets this.
        let _ = conn.send(&wire_out);
        conn.finish_refusal();
    }
}

fn batch_memory_needed(prepared: &dyn PreparedBatch, shape: &BatchShape) -> u64 {
    let buffers = (shape.largest_request() as u64)
        .saturating_add(shape.action_buffer_bytes() as u64)
        .saturating_add((HEADER_LEN as u64).saturating_add(shape.largest_reply() as u64));
    prepared.memory(shape.env_count()).saturating_add(buffers)
}

/// Runs the TLS handshake and waits for a valid `Login` when configured, sharing one time limit.
/// After a valid login, claims connection places from the user and the server, sends `LoggedIn`,
/// and replaces `entry` so the connection leaves the lobby.
fn log_in(
    conn: &mut Connection,
    config: &ServerConfig,
    budgets: &ServerBudgets,
    access: &Access,
    entry: &mut Entry,
    log: &mut ConnectionLog,
) -> Result<Option<Arc<User>>, Ending> {
    if access.tls.is_none() && access.users.is_none() {
        return Ok(None);
    }
    let deadline = Deadline::from_timeout(config.timeout.min(access.login_timeout));
    if let Some(tls) = &access.tls {
        let session = tls
            .new_session()
            .map_err(|_| ConnectionError::Lost(io::ErrorKind::InvalidData))?;
        match conn.handshake_by(session, &deadline) {
            Ok(()) => {}
            Err(ConnectionError::Insecure { message }) => {
                return Err(Ending::refused_for(
                    Reason::NoEncryption,
                    RefusalCode::InvalidRequest,
                    message,
                ));
            }
            Err(err) => return Err(err.into()),
        }
    }
    let Some(users) = &access.users else {
        return Ok(None);
    };
    let allowed = [MessageKind::Login, MessageKind::List, MessageKind::Open];
    let mut body = Vec::new();
    if conn.receive_by(&allowed, None, &mut body, &deadline)? != MessageKind::Login {
        check_version(&body)?;
        return Err(Ending::refused(
            RefusalCode::LoginRequired,
            "login required; connect with a token",
        ));
    }
    let Some(user) = users.find(decode_login(&body)?) else {
        return Err(Ending::refused(
            RefusalCode::LoginRefused,
            "login refused; check your token",
        ));
    };
    log.set_user(user.name());
    let user_conn = user
        .budgets()
        .connections()
        .try_claim_or_limit(1)
        .map_err(|limit| {
            Ending::refused_for(
                Reason::UserConnections,
                RefusalCode::UserLimit,
                format!(
                    "you already hold your limit of {limit} connections; close another connection or batch and try again"
                ),
            )
        })?;
    let server_conn = budgets.connections.try_claim_or_limit(1).map_err(|limit| {
        Ending::refused_for(
            Reason::ServerConnections,
            RefusalCode::ServerFull,
            format!("server already holds its limit of {limit} connections; try again later"),
        )
    })?;
    let mut out = Vec::new();
    encode_logged_in(&mut out);
    conn.send_by(&out, &deadline)?;
    log.login();
    // Leave the lobby only after `LoggedIn` has been sent.
    *entry = Entry::Authenticated {
        _user_conn: user_conn,
        _server_conn: server_conn,
    };
    Ok(Some(user))
}

fn check_not_removed(user: Option<&User>) -> Result<(), Ending> {
    if user.is_some_and(User::is_removed) {
        return Err(Ending::refused_for(
            Reason::AccessWithdrawn,
            RefusalCode::LoginRefused,
            "access was withdrawn; ask the server owner for a new token",
        ));
    }
    Ok(())
}

/// Answers every `List` until an `Open` arrives, all within one time limit.
fn receive_open(
    conn: &mut Connection,
    registry: &Registry,
    access: &Access,
    user: Option<&User>,
) -> Result<OpenRequest, Ending> {
    let deadline = conn.deadline();
    let mut body = Vec::new();
    let mut out = Vec::new();
    let allowed = [MessageKind::List, MessageKind::Open, MessageKind::Login];
    loop {
        if !wait_for_request(conn, &deadline, access, user)? {
            return Err(ConnectionError::TimedOut.into());
        }
        let kind = conn.receive_by(&allowed, None, &mut body, &deadline)?;
        check_not_removed(user)?;
        match kind {
            MessageKind::List => {
                decode_list(&body)?;
                encode_listing(&registry.environments(), &mut out)?;
                conn.send_by(&out, &deadline)?;
            }
            MessageKind::Open => return Ok(decode_open(&body)?),
            MessageKind::Login => {
                check_version(&body)?;
                return Err(Ending::refused(
                    RefusalCode::InvalidRequest,
                    if user.is_some() {
                        "already logged in; send Login only once"
                    } else {
                        "this server has no list of users; connect without a token"
                    },
                ));
            }
            _ => unreachable!("receive only returns allowed kinds"),
        }
    }
}

/// Waits for the first byte of a request until `deadline`, and returns whether one came.
/// Fails as soon as `user` is found to be removed.
fn wait_for_request(
    conn: &mut Connection,
    deadline: &Deadline,
    access: &Access,
    user: Option<&User>,
) -> Result<bool, Ending> {
    loop {
        check_not_removed(user)?;
        let Ok(left) = deadline.remaining() else {
            return Ok(false);
        };
        // Only a user can be removed, so only then is there a reason to stop waiting early.
        let limit = match user {
            Some(_) => Some(left.map_or(access.refresh_interval, |left| {
                left.min(access.refresh_interval)
            })),
            None => left,
        };
        match conn.wait_for_message(limit) {
            Err(ConnectionError::TimedOut) => continue,
            result => {
                result?;
                return Ok(true);
            }
        }
    }
}

/// Waits for the next request of an open batch, and ends a batch that is idle for too long.
fn wait_for_next_request(
    conn: &mut Connection,
    idle_timeout: Option<Duration>,
    access: &Access,
    user: Option<&User>,
) -> Result<(), Ending> {
    let deadline = idle_timeout.map_or(Deadline::None, Deadline::from_timeout);
    if wait_for_request(conn, &deadline, access, user)? {
        return Ok(());
    }
    let waited = idle_timeout.unwrap_or_default();
    Err(Ending::refused(
        RefusalCode::Idle,
        format!(
            "batch waited {waited:?} without a request; open a new batch, or raise the idle limit of the server"
        ),
    ))
}

/// Validates `req` against the registry and the server's per-batch limits, building one
/// environment to find its spaces and memory footprint.
fn prepare_open(
    req: &OpenRequest,
    config: &ServerConfig,
    registry: &Registry,
) -> Result<(Box<dyn PreparedBatch>, BatchShape, u64), Ending> {
    let env_version = registry.version_of(&req.name)?;
    if let Some(expected) = req.env_version
        && expected != env_version
    {
        return Err(Ending::refused(
            RefusalCode::WrongEnvironmentVersion,
            format!(
                "environment {:?} has version {env_version}, expected version {expected}; use a matching client and server",
                req.name
            ),
        ));
    }

    if req.count == 0 {
        return Err(Ending::refused(
            RefusalCode::InvalidSettings,
            BatchCreateError::Empty.to_string(),
        ));
    }
    if req.count > config.max_envs_per_batch {
        return Err(Ending::refused(
            RefusalCode::BatchTooLarge,
            format!(
                "batch has {} environments; request at most {}, the limit of this server",
                req.count, config.max_envs_per_batch
            ),
        ));
    }

    let prepared = registry.prepare_named(&req.name, &req.settings)?;
    let shape = check_limits(&*prepared, req.count, config)?;
    let needed = batch_memory_needed(&*prepared, &shape);
    if needed > config.max_memory {
        return Err(Ending::refused(
            RefusalCode::BatchTooLarge,
            format!(
                "batch needs {needed} bytes, above the {} byte limit of this server; request fewer environments",
                config.max_memory
            ),
        ));
    }

    Ok((prepared, shape, needed))
}

/// Claims a batch slot and `needed` bytes of memory from the user first and the server second.
fn claim_batch_guards(
    user: Option<&User>,
    budgets: &ServerBudgets,
    config: &ServerConfig,
    needed: u64,
) -> Result<BatchGuards, Ending> {
    let user_batch = match user {
        Some(user) => Some(
            user.budgets()
                .batches()
                .try_claim_or_limit(1)
                .map_err(|limit| {
                    Ending::refused(
                        RefusalCode::UserLimit,
                        format!(
                            "you already hold your limit of {limit} open batches; close another batch and try again"
                        ),
                    )
                })?,
        ),
        None => None,
    };
    let user_memory = match user {
        Some(user) => Some(
            user.budgets()
                .memory()
                .try_claim_or_limit(needed)
                .map_err(|limit| {
                    let message = if needed > limit {
                        format!(
                            "batch needs {needed} bytes, above your memory limit of {limit} bytes; request fewer environments"
                        )
                    } else {
                        format!(
                            "batch needs {needed} bytes, which does not fit in your memory limit of {limit} bytes; close another batch or request fewer environments"
                        )
                    };
                    Ending::refused_for(Reason::UserMemory, RefusalCode::UserLimit, message)
                })?,
        ),
        None => None,
    };
    let Some(server_batch) = budgets.batches.try_claim(1) else {
        return Err(Ending::refused(
            RefusalCode::ServerFull,
            format!(
                "server already holds its limit of {} open batches; try again later",
                config.max_batches
            ),
        ));
    };
    let Some(server_memory) = budgets.memory.try_claim(needed) else {
        return Err(Ending::refused_for(
            Reason::ServerMemory,
            RefusalCode::ServerFull,
            format!(
                "batch needs {needed} bytes, which does not fit in the server's {} byte memory limit; try again later or request fewer environments",
                config.max_memory
            ),
        ));
    };
    Ok(BatchGuards {
        _user_batch: user_batch,
        _user_memory: user_memory,
        _server_batch: server_batch,
        _server_memory: server_memory,
    })
}

fn send_opened(
    conn: &mut Connection,
    desc: EnvDescription,
    batch: &dyn Batch,
) -> Result<(), Ending> {
    let opened = OpenedReply {
        env_version: desc.version,
        observation_space: batch.observation_space().clone(),
        action_space: batch.action_space().clone(),
        settings: desc.settings,
    };
    let mut opened_out = Vec::new();
    encode_opened(&opened, &mut opened_out)?;
    conn.send(&opened_out)?;
    Ok(())
}

/// Decodes one `Reset` or `Step`, runs it and packs the reply under the user's step gate.
/// Releases the gate before returning so sending never holds up another batch.
fn run_request(
    kind: MessageKind,
    wire_in: &[u8],
    shape: &BatchShape,
    actions: &mut ActionBuffer,
    batch: &mut dyn Batch,
    user: Option<&User>,
    wire_out: &mut Vec<u8>,
) -> Result<(), Ending> {
    if kind == MessageKind::Reset {
        let seed = decode_reset(wire_in)?;
        let _step_guard = user.map(|u| u.budgets().steps().acquire());
        encode_observations(batch.reset(seed)?, wire_out);
    } else {
        decode_step(wire_in, shape, actions)?;
        let _step_guard = user.map(|u| u.budgets().steps().acquire());
        encode_stepped(&batch.step(actions.as_actions())?, wire_out);
    }
    Ok(())
}

/// Serves a connection until it ends. Returns `Ok` if a batch was open, whose end is then in the
/// log, and `Err` if the connection ended before that.
fn serve_batch(
    conn: &mut Connection,
    config: &ServerConfig,
    registry: &Registry,
    budgets: &ServerBudgets,
    access: &Access,
    entry: &mut Entry,
    log: &mut ConnectionLog,
) -> Result<Ending, Ending> {
    let user = log_in(conn, config, budgets, access, entry, log).inspect_err(|ending| {
        // Port scanners leave by themselves, and that is not worth a record.
        match ending {
            Ending::Disconnected(ConnectionError::TimedOut) => log.refused(Reason::TimedOut),
            Ending::Disconnected(ConnectionError::Lost(io::ErrorKind::InvalidData)) => {
                log.refused(Reason::HandshakeFailed);
            }
            _ => {}
        }
    })?;
    let user = user.as_deref();
    let req = receive_open(conn, registry, access, user)?;
    let (prepared, shape, needed) = prepare_open(&req, config, registry)?;

    let _batch_guards = claim_batch_guards(user, budgets, config, needed)?;
    // Everything whose size depends on the batch is declared after `_batch_guards`, so that its
    // memory is freed before the memory and the place are given back, including while unwinding
    // from a panic.
    let desc = prepared.env_description().clone();
    let mut batch = {
        let _step_guard = user.map(|u| u.budgets().steps().acquire());
        prepared.build(req.count, req.autoreset)?
    };

    let name = desc.name.clone();
    send_opened(conn, desc, &*batch)?;

    let mut batch_log = log.batch_opened(&name, req.count, needed);
    let Err(ending) = serve_requests(conn, config, access, user, &shape, &mut *batch);
    batch_log.end(ending.reason());
    Ok(ending)
}

/// Answers every `Reset` and `Step` of an open batch until it ends.
fn serve_requests(
    conn: &mut Connection,
    config: &ServerConfig,
    access: &Access,
    user: Option<&User>,
    shape: &BatchShape,
    batch: &mut dyn Batch,
) -> Result<Infallible, Ending> {
    let mut wire_in = Vec::with_capacity(shape.largest_request());
    let mut wire_out = Vec::with_capacity(HEADER_LEN + shape.largest_reply());
    let mut actions = ActionBuffer::new(shape);
    loop {
        wait_for_next_request(conn, config.idle_timeout, access, user)?;
        let allowed = [MessageKind::Reset, MessageKind::Step];
        let kind = conn.receive(&allowed, Some(shape), &mut wire_in)?;
        run_request(
            kind,
            &wire_in,
            shape,
            &mut actions,
            batch,
            user,
            &mut wire_out,
        )?;
        conn.send(&wire_out)?;
    }
}

// Checks message size limits from one prepared environment before building the rest of the batch.
fn check_limits(
    prepared: &dyn PreparedBatch,
    count: usize,
    config: &ServerConfig,
) -> Result<BatchShape, Ending> {
    match BatchShape::for_spaces(count, prepared.observation_space(), prepared.action_space()) {
        Some(shape) if shape.largest_message() <= config.max_message_len => Ok(shape),
        _ => Err(Ending::refused(
            RefusalCode::BatchTooLarge,
            format!(
                "messages for this batch could exceed {} bytes, the limit of this server; request fewer environments",
                config.max_message_len
            ),
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        io::Write,
        sync::atomic::{AtomicBool, Ordering},
        time::{Duration, Instant},
    };

    use super::*;
    use crate::core::{
        batch::{Autoreset, Batch, BatchEnv},
        environment::{Environment, StepError, StepOutcome},
        layout::{Actions, Array, Continuous, Discrete, Observations},
        spaces::{ActionSpace, ObservationSpace, Space},
    };
    use crate::envs::{
        cartpole::CartPoleConfig,
        gridworld::GridWorldConfig,
        setting::{Settings, Value},
        spec::{BatchSpec, EnvConfig},
    };
    use crate::remote::{
        client::{RemoteBatch, RemoteConfig, Token, list_environments},
        protocol::{
            ANY_KIND, MAX_OPEN_MESSAGE, MAX_TOKEN_LEN, OpenRequest, StepBuffers, VERSION,
            decode_failed, decode_listing, decode_observations, decode_opened, decode_stepped,
            encode_list, encode_open, encode_reset, encode_step,
        },
    };
    use crate::settings;

    const TEST_TIMEOUT: Duration = Duration::from_secs(5);

    fn start_server(config: ServerConfig) -> SocketAddr {
        start_server_with(config, Registry::with_builtins())
    }

    /// Keeps the log of a server with users out of the output of the tests.
    fn without_log(mut config: ServerConfig) -> ServerConfig {
        config.log.target = LogTarget::Off;
        config
    }

    fn start_server_with(config: ServerConfig, registry: Registry) -> SocketAddr {
        let server = Server::bind(without_log(config), registry).unwrap();
        let addr = server.local_addr().unwrap();
        thread::spawn(move || server.run());
        addr
    }

    fn raw_connect(addr: SocketAddr) -> Connection {
        let stream = TcpStream::connect(addr).unwrap();
        Connection::new(stream, TEST_TIMEOUT).unwrap()
    }

    fn cartpole_open_req(count: usize) -> OpenRequest {
        OpenRequest {
            name: "CartPole".to_string(),
            env_version: Some(1),
            settings: CartPoleConfig::default()
                .list()
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
            count,
            autoreset: Autoreset::SameStep,
        }
    }

    fn open_raw_cartpole(addr: SocketAddr, count: usize) -> (Connection, BatchShape) {
        let mut conn = raw_connect(addr);
        let mut out = Vec::new();
        let mut body = Vec::new();
        encode_open(&cartpole_open_req(count), &mut out).unwrap();
        conn.send(&out).unwrap();
        assert_eq!(
            conn.receive(ANY_KIND, None, &mut body).unwrap(),
            MessageKind::Opened
        );
        let opened = decode_opened(&body).unwrap();
        let shape =
            BatchShape::for_spaces(count, &opened.observation_space, &opened.action_space).unwrap();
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
        let remote_spec = spec.prepare_remote().unwrap();
        let config = RemoteConfig {
            timeout: TEST_TIMEOUT,
            ..RemoteConfig::new(addr.to_string())
        };
        RemoteBatch::connect(&remote_spec, spec.count, spec.autoreset, &config)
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

        // Wrong protocol version on Open.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(&cartpole_open_req(2), &mut out).unwrap();
            let bad_version = VERSION + 1;
            out[9..13].copy_from_slice(&bad_version.to_le_bytes());
            conn.send(&out).unwrap();
            expect_refusal_and_close(&mut conn, None, RefusalCode::WrongVersion);
        }

        // Wrong protocol version on List.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_list(&mut out);
            let bad_version = VERSION + 1;
            out[9..13].copy_from_slice(&bad_version.to_le_bytes());
            conn.send(&out).unwrap();
            expect_refusal_and_close(&mut conn, None, RefusalCode::WrongVersion);
        }

        // Unknown environment.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(
                &OpenRequest {
                    name: "Mystery".to_string(),
                    env_version: None,
                    settings: vec![],
                    count: 1,
                    autoreset: Autoreset::SameStep,
                },
                &mut out,
            )
            .unwrap();
            conn.send(&out).unwrap();
            expect_refusal_and_close(&mut conn, None, RefusalCode::UnknownEnvironment);
        }

        // Wrong environment version.
        for version in [0, 2] {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(
                &OpenRequest {
                    name: "CartPole".to_string(),
                    env_version: Some(version),
                    settings: vec![],
                    count: 2,
                    autoreset: Autoreset::SameStep,
                },
                &mut out,
            )
            .unwrap();
            conn.send(&out).unwrap();
            expect_refusal_and_close(&mut conn, None, RefusalCode::WrongEnvironmentVersion);
        }

        // Unknown setting.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(
                &OpenRequest {
                    name: "CartPole".to_string(),
                    env_version: None,
                    settings: vec![("nonexistent".to_string(), Value::Whole(1))],
                    count: 2,
                    autoreset: Autoreset::SameStep,
                },
                &mut out,
            )
            .unwrap();
            conn.send(&out).unwrap();
            let refusal = expect_refusal_and_close(&mut conn, None, RefusalCode::UnknownSetting);
            assert!(refusal.message.contains("nonexistent"));
        }

        // Wrong setting type.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(
                &OpenRequest {
                    name: "CartPole".to_string(),
                    env_version: None,
                    settings: vec![("gravity".to_string(), Value::Flag(true))],
                    count: 2,
                    autoreset: Autoreset::SameStep,
                },
                &mut out,
            )
            .unwrap();
            conn.send(&out).unwrap();
            let refusal = expect_refusal_and_close(&mut conn, None, RefusalCode::WrongSettingType);
            assert!(refusal.message.contains("gravity"));
        }

        // Bad settings (each environment returns InvalidSettings with the SettingError text).
        let bad_requests = [
            (
                OpenRequest {
                    name: "GridWorld".to_string(),
                    env_version: Some(1),
                    settings: GridWorldConfig {
                        grid_size: (4, 4),
                        start_pos: (1, 1),
                        goal_pos: Some((1, 1)),
                        max_steps: 10,
                        ..Default::default()
                    }
                    .list()
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), v))
                    .collect(),
                    count: 2,
                    autoreset: Autoreset::SameStep,
                },
                "goal_pos must be different from start_pos",
            ),
            (
                OpenRequest {
                    name: "CartPole".to_string(),
                    env_version: Some(1),
                    settings: vec![("gravity".to_string(), Value::Real(f32::NAN))],
                    count: 2,
                    autoreset: Autoreset::SameStep,
                },
                "gravity must be between 0 and 100",
            ),
            (
                OpenRequest {
                    name: "Pong".to_string(),
                    env_version: Some(1),
                    settings: vec![("ball_size".to_string(), Value::Real(0.0))],
                    count: 2,
                    autoreset: Autoreset::SameStep,
                },
                "ball_size must be above 0 and below 0.5",
            ),
            (
                OpenRequest {
                    name: "CartPole".to_string(),
                    env_version: None,
                    settings: vec![],
                    count: 0,
                    autoreset: Autoreset::SameStep,
                },
                "batch has no environments; pass at least one environment",
            ),
        ];
        for (req, expected_message) in bad_requests {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(&req, &mut out).unwrap();
            conn.send(&out).unwrap();
            let refusal = expect_refusal_and_close(&mut conn, None, RefusalCode::InvalidSettings);
            assert_eq!(refusal.message, expected_message);
        }

        // Step before Open.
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
            encode_open(&cartpole_open_req(2), &mut out).unwrap();
            conn.send(&out[..HEADER_LEN]).unwrap();
            expect_refusal_and_close(&mut conn, Some(&shape), RefusalCode::InvalidRequest);
        }

        // List after Open is refused.
        {
            let (mut conn, shape) = open_raw_cartpole(addr, 2);
            let mut out = Vec::new();
            encode_list(&mut out);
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
            let too_long = (MAX_OPEN_MESSAGE as u32) + 1;
            let mut header = [0u8; 5];
            header[0..4].copy_from_slice(&too_long.to_le_bytes());
            header[4] = MessageKind::Open as u8;
            conn.send(&header).unwrap();
            expect_refusal_and_close(&mut conn, None, RefusalCode::InvalidRequest);
        }

        // A kind that only a server sends.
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
    fn test_list_followed_by_open_on_one_connection() {
        let addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            max_batches: 1,
            max_connections: 4,
            timeout: TEST_TIMEOUT,
            ..ServerConfig::default()
        });

        let expected = Registry::with_builtins().environments();

        // Fill the single batch slot to prove List takes no batch slot.
        let _occupied = connect_remote_cartpole(addr, 2).unwrap();
        let listed = list_environments(&RemoteConfig {
            timeout: TEST_TIMEOUT,
            ..RemoteConfig::new(addr.to_string())
        })
        .unwrap();
        assert_eq!(listed, expected);
        drop(_occupied);

        // Send List twice, then Open, Reset and Step on the same connection.
        let mut conn = retry_until(TEST_TIMEOUT, || {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            let mut body = Vec::new();
            for _ in 0..2 {
                encode_list(&mut out);
                conn.send(&out).map_err(|e| format!("{e:?}"))?;
                assert_eq!(
                    conn.receive(ANY_KIND, None, &mut body)
                        .map_err(|e| format!("{e:?}"))?,
                    MessageKind::Listing
                );
                assert_eq!(decode_listing(&body).unwrap(), expected);
            }
            encode_open(&cartpole_open_req(2), &mut out).unwrap();
            conn.send(&out).map_err(|e| format!("{e:?}"))?;
            match conn.receive(ANY_KIND, None, &mut body) {
                Ok(MessageKind::Opened) => {
                    let opened = decode_opened(&body).unwrap();
                    let shape =
                        BatchShape::for_spaces(2, &opened.observation_space, &opened.action_space)
                            .unwrap();
                    Ok((conn, shape))
                }
                other => Err(format!("{other:?}")),
            }
        });

        let mut out = Vec::new();
        let mut body = Vec::new();
        encode_reset(Some(7), &mut out);
        conn.0.send(&out).unwrap();
        assert_eq!(
            conn.0.receive(ANY_KIND, Some(&conn.1), &mut body).unwrap(),
            MessageKind::Observations
        );
        encode_step(Actions::Discrete(&[0, 1]), &mut out);
        conn.0.send(&out).unwrap();
        assert_eq!(
            conn.0.receive(ANY_KIND, Some(&conn.1), &mut body).unwrap(),
            MessageKind::Stepped
        );
    }

    static PREPARE_CALLED: AtomicBool = AtomicBool::new(false);

    settings! {
        #[derive(Copy)]
        struct ProbeConfig {}
    }

    struct ProbeEnv;

    impl Environment for ProbeEnv {
        type Action = Discrete;
        type Observation = Array<f32>;

        fn action_space(&self) -> ActionSpace {
            ActionSpace::Discrete(2)
        }

        fn observation_space(&self) -> ObservationSpace {
            ObservationSpace::single(
                "state",
                Space::Real {
                    shape: vec![1],
                    low: vec![0.0],
                    high: vec![1.0],
                    labels: vec![],
                },
            )
        }

        fn reset_into(&mut self, _seed: Option<u64>, observation: &mut [f32]) {
            observation[0] = 0.0;
        }

        fn step_into(
            &mut self,
            _action: u32,
            observation: &mut [f32],
        ) -> Result<StepOutcome, StepError> {
            observation[0] = 0.0;
            Ok(StepOutcome {
                reward: 0.0,
                terminated: false,
                truncated: false,
            })
        }
    }

    impl EnvConfig for ProbeConfig {
        const NAME: &'static str = "Probe";
        const VERSION: u32 = 1;
        type Env = ProbeEnv;

        fn build(&self) -> Result<Self::Env, SettingError> {
            PREPARE_CALLED.store(true, Ordering::SeqCst);
            Ok(ProbeEnv)
        }
    }

    #[test]
    fn test_limits_are_enforced() {
        let mut registry = Registry::with_builtins();
        registry.add::<ProbeConfig>().unwrap();

        // CartPole has 1 Real part of 4 floats (16 bytes), so largest_reply = count * 50 + 4:
        // count = 2 -> 104 bytes (fits in 120), count = 3 -> 154 bytes (exceeds 120).
        let addr = start_server_with(
            ServerConfig {
                address: "127.0.0.1:0".to_string(),
                max_batches: 1,
                max_connections: 4,
                max_envs_per_batch: 4,
                max_message_len: 120,
                timeout: TEST_TIMEOUT,
                ..ServerConfig::default()
            },
            registry,
        );

        // Count beyond max_envs_per_batch is refused BEFORE prepare runs.
        PREPARE_CALLED.store(false, Ordering::SeqCst);
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(
                &OpenRequest {
                    name: "Probe".to_string(),
                    env_version: None,
                    settings: vec![],
                    count: 5,
                    autoreset: Autoreset::SameStep,
                },
                &mut out,
            )
            .unwrap();
            conn.send(&out).unwrap();
            let refusal = expect_refusal_and_close(&mut conn, None, RefusalCode::BatchTooLarge);
            assert!(refusal.message.contains('4'));
            assert!(!PREPARE_CALLED.load(Ordering::SeqCst));
        }

        // Reply above max_message_len.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(&cartpole_open_req(3), &mut out).unwrap();
            conn.send(&out).unwrap();
            let refusal = expect_refusal_and_close(&mut conn, None, RefusalCode::BatchTooLarge);
            assert!(refusal.message.contains("120"));
        }

        // Fill the single batch slot, then verify a second batch is refused with ServerFull.
        let mut first = connect_remote_cartpole(addr, 2).unwrap();
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            encode_open(&cartpole_open_req(2), &mut out).unwrap();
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

        let mut idle = connect_remote_cartpole(addr, 2).unwrap();
        idle.reset(Some(10)).unwrap();
        let idle_since = Instant::now();

        // Client that sends half an Open.
        {
            let mut stream = TcpStream::connect(addr).unwrap();
            let mut open_msg = Vec::new();
            encode_open(&cartpole_open_req(2), &mut open_msg).unwrap();
            stream.write_all(&open_msg[..open_msg.len() / 2]).unwrap();
            let mut conn = Connection::new(stream, TEST_TIMEOUT).unwrap();
            let mut body = Vec::new();
            assert!(matches!(
                conn.receive(ANY_KIND, None, &mut body),
                Err(ReceiveError::Connection(ConnectionError::Lost(_)))
            ));
        }

        // Client that sends half a Step.
        {
            let (mut conn, shape) = retry_until(TEST_TIMEOUT, || {
                let stream = TcpStream::connect(addr).map_err(|e| e.to_string())?;
                let mut conn = Connection::new(stream, TEST_TIMEOUT).map_err(|e| e.to_string())?;
                let mut open_msg = Vec::new();
                encode_open(&cartpole_open_req(2), &mut open_msg).unwrap();
                conn.send(&open_msg).map_err(|e| format!("{e:?}"))?;
                let mut body = Vec::new();
                match conn.receive(ANY_KIND, None, &mut body) {
                    Ok(MessageKind::Opened) => {
                        let opened = decode_opened(&body).unwrap();
                        let shape = BatchShape::for_spaces(
                            2,
                            &opened.observation_space,
                            &opened.action_space,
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
                encode_open(&cartpole_open_req(TRICKLE_COUNT), &mut open_msg).unwrap();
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

    settings! {
        #[derive(Copy)]
        struct PanickingConfig {}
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

    impl EnvConfig for PanickingConfig {
        const NAME: &'static str = "Panicking";
        const VERSION: u32 = 1;
        type Env = PanickingEnv;

        fn build(&self) -> Result<Self::Env, SettingError> {
            Ok(PanickingEnv)
        }
    }

    #[test]
    fn test_panic_ends_only_its_own_batch() {
        let mut registry = Registry::with_builtins();
        registry.add::<PanickingConfig>().unwrap();

        let cartpole_prepared = registry.prepare_named("CartPole", &[]).unwrap();
        let cartpole_shape = BatchShape::for_spaces(
            2,
            cartpole_prepared.observation_space(),
            cartpole_prepared.action_space(),
        )
        .unwrap();
        let cartpole_needed = batch_memory_needed(&*cartpole_prepared, &cartpole_shape);

        let panicking_prepared = registry.prepare_named("Panicking", &[]).unwrap();
        let panicking_shape = BatchShape::for_spaces(
            1,
            panicking_prepared.observation_space(),
            panicking_prepared.action_space(),
        )
        .unwrap();
        let panicking_needed = batch_memory_needed(&*panicking_prepared, &panicking_shape);
        assert!(panicking_needed > 0 && cartpole_needed >= panicking_needed);

        let addr = start_server_with(
            ServerConfig {
                address: "127.0.0.1:0".to_string(),
                max_batches: 2,
                max_connections: 2,
                max_memory: cartpole_needed * 2,
                timeout: TEST_TIMEOUT,
                ..ServerConfig::default()
            },
            registry,
        );

        let mut survivor = connect_remote_cartpole(addr, 2).unwrap();
        survivor.reset(Some(7)).unwrap();

        let doom_spec = BatchSpec::new(PanickingConfig::default(), 1);
        let doom_remote = doom_spec.prepare_remote().unwrap();
        let mut doomed = RemoteBatch::connect(
            &doom_remote,
            1,
            Autoreset::SameStep,
            &RemoteConfig {
                timeout: TEST_TIMEOUT,
                ..RemoteConfig::new(addr.to_string())
            },
        )
        .unwrap();
        let err = doomed.step(Actions::Discrete(&[0])).unwrap_err();
        assert!(matches!(
            err,
            BatchError::Connection(ConnectionError::Lost(_))
        ));

        assert!(survivor.step(Actions::Discrete(&[0, 1])).is_ok());

        let mut replacement = retry_until(TEST_TIMEOUT, || connect_remote_cartpole(addr, 2));
        assert!(replacement.reset(Some(8)).is_ok());
    }

    settings! {
        #[derive(Copy)]
        struct MixedStubConfig {
            pub base_limit: u32 = 2,
        }
    }

    struct MixedStubEnv {
        base_limit: u32,
        limit: u32,
        step: u32,
        tag: u8,
        done: bool,
    }

    impl MixedStubEnv {
        fn new(base_limit: u32) -> Self {
            MixedStubEnv {
                base_limit,
                limit: base_limit,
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
                self.limit = self.base_limit + (seed % 3) as u32;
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

    impl EnvConfig for MixedStubConfig {
        const NAME: &'static str = "MixedStub";
        const VERSION: u32 = 1;
        type Env = MixedStubEnv;

        fn build(&self) -> Result<Self::Env, SettingError> {
            Ok(MixedStubEnv::new(self.base_limit))
        }
    }

    settings! {
        #[derive(Copy)]
        struct ContinuousStubConfig {
            pub base_limit: u32 = 2,
        }
    }

    struct ContinuousStubEnv {
        base_limit: u32,
        limit: u32,
        step: u32,
        x: f32,
        y: f32,
        done: bool,
    }

    impl ContinuousStubEnv {
        fn new(base_limit: u32) -> Self {
            ContinuousStubEnv {
                base_limit,
                limit: base_limit,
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
            if let Some(seed) = seed {
                self.x = (seed % 11) as f32;
                self.limit = self.base_limit + (seed % 2) as u32;
            } else {
                self.x = 0.0;
            }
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

    impl EnvConfig for ContinuousStubConfig {
        const NAME: &'static str = "ContinuousStub";
        const VERSION: u32 = 1;
        type Env = ContinuousStubEnv;

        fn build(&self) -> Result<Self::Env, SettingError> {
            Ok(ContinuousStubEnv::new(self.base_limit))
        }
    }

    settings! {
        struct WideActionConfig {
            pub width: usize = 5000,
        }
    }

    struct WideActionEnv(usize);

    impl Environment for WideActionEnv {
        type Action = Continuous;
        type Observation = Discrete;

        fn action_space(&self) -> ActionSpace {
            ActionSpace::Continuous {
                low: vec![-1.0; self.0],
                high: vec![1.0; self.0],
                labels: vec![],
            }
        }

        fn observation_space(&self) -> ObservationSpace {
            ObservationSpace::single("state", Space::Discrete(2))
        }

        fn reset_into(&mut self, _seed: Option<u64>, state: &mut u32) {
            *state = 0;
        }

        fn step_into(&mut self, _: &[f32], state: &mut u32) -> Result<StepOutcome, StepError> {
            *state = 1;
            Ok(StepOutcome {
                reward: 0.0,
                terminated: false,
                truncated: false,
            })
        }
    }

    impl EnvConfig for WideActionConfig {
        const NAME: &'static str = "WideAction";
        const VERSION: u32 = 1;
        type Env = WideActionEnv;

        fn build(&self) -> Result<Self::Env, SettingError> {
            Ok(WideActionEnv(self.width))
        }
    }

    // Replies stay small here, so only the size of a request can pass the limit.
    #[test]
    fn test_wide_actions_count_towards_the_message_limit() {
        let mut registry = Registry::new();
        registry.add::<WideActionConfig>().unwrap();
        let config = ServerConfig {
            address: "127.0.0.1:0".to_string(),
            timeout: TEST_TIMEOUT,
            max_message_len: 100_000,
            ..ServerConfig::default()
        };
        let addr = start_server_with(config, registry);
        let remote = RemoteConfig {
            timeout: TEST_TIMEOUT,
            ..RemoteConfig::new(addr.to_string())
        };
        let connect = |count| {
            let spec = BatchSpec::named("WideAction", count);
            let prepared = spec.prepare_remote().unwrap();
            RemoteBatch::connect(&prepared, count, spec.autoreset, &remote)
        };
        assert!(connect(5).is_ok());
        assert!(matches!(
            connect(6).err(),
            Some(ConnectionError::Refused {
                code: RefusalCode::BatchTooLarge,
                ..
            })
        ));
    }

    #[test]
    fn test_mixed_parts_over_real_server() {
        let mut registry = Registry::new();
        registry.add::<MixedStubConfig>().unwrap();
        let addr = start_server_with(
            ServerConfig {
                address: "127.0.0.1:0".to_string(),
                timeout: TEST_TIMEOUT,
                ..ServerConfig::default()
            },
            registry,
        );

        for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
            let mut spec = BatchSpec::new(MixedStubConfig::default(), 3);
            spec.autoreset = autoreset;
            let mut local = BatchEnv::new(
                vec![
                    MixedStubEnv::new(2),
                    MixedStubEnv::new(2),
                    MixedStubEnv::new(2),
                ],
                autoreset,
            )
            .unwrap();
            let remote_spec = spec.prepare_remote().unwrap();
            let mut remote = RemoteBatch::connect(
                &remote_spec,
                spec.count,
                spec.autoreset,
                &RemoteConfig {
                    timeout: TEST_TIMEOUT,
                    ..RemoteConfig::new(addr.to_string())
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
        let mut registry = Registry::new();
        registry.add::<ContinuousStubConfig>().unwrap();
        let addr = start_server_with(
            ServerConfig {
                address: "127.0.0.1:0".to_string(),
                timeout: TEST_TIMEOUT,
                ..ServerConfig::default()
            },
            registry,
        );

        let sample = ContinuousStubEnv::new(2);
        let obs_space = sample.observation_space();
        let action_space = sample.action_space();

        for autoreset in [Autoreset::SameStep, Autoreset::NextStep] {
            let mut spec = BatchSpec::new(ContinuousStubConfig::default(), 2);
            spec.autoreset = autoreset;
            let mut local = BatchEnv::new(
                vec![ContinuousStubEnv::new(2), ContinuousStubEnv::new(2)],
                autoreset,
            )
            .unwrap();
            let remote_spec = spec.prepare_remote().unwrap();
            let mut remote = RemoteBatch::connect(
                &remote_spec,
                spec.count,
                spec.autoreset,
                &RemoteConfig {
                    timeout: TEST_TIMEOUT,
                    ..RemoteConfig::new(addr.to_string())
                },
            )
            .unwrap();

            assert_eq!(
                local.reset(Some(9)).unwrap(),
                remote.reset(Some(9)).unwrap()
            );

            let bad = Actions::Continuous(&[0.5, 0.5, f32::NAN, 0.0]);
            assert_eq!(
                local.step(bad),
                Err(BatchError::NonFiniteAction { index: 1 })
            );
            assert_eq!(
                remote.step(bad),
                Err(BatchError::NonFiniteAction { index: 1 })
            );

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
        let mut out = Vec::new();
        let mut body = Vec::new();
        encode_open(
            &OpenRequest {
                name: "ContinuousStub".to_string(),
                env_version: Some(1),
                settings: vec![],
                count: 2,
                autoreset: Autoreset::SameStep,
            },
            &mut out,
        )
        .unwrap();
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
        let mut obs = shape.part_store();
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
        let err = Server::bind(
            ServerConfig {
                address: "127.0.0.1:0".to_string(),
                timeout: Duration::ZERO,
                ..ServerConfig::default()
            },
            Registry::with_builtins(),
        )
        .err()
        .unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    // The help text of the server program and the documents name these limits.
    #[test]
    fn test_default_limits_are_fixed() {
        let config = ServerConfig::default();
        assert_eq!(config.max_memory, 4 * 1024 * 1024 * 1024);
        assert_eq!(config.idle_timeout, Some(Duration::from_secs(60 * 60)));
        assert_eq!(
            RemoteConfig::new("").max_message_len,
            config.max_message_len
        );
    }

    #[test]
    fn test_zero_idle_timeout_is_rejected() {
        let err = Server::bind(
            ServerConfig {
                address: "127.0.0.1:0".to_string(),
                idle_timeout: Some(Duration::ZERO),
                ..ServerConfig::default()
            },
            Registry::with_builtins(),
        )
        .err()
        .unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("None"), "{err}");

        assert!(
            Server::bind(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    idle_timeout: None,
                    ..ServerConfig::default()
                },
                Registry::with_builtins(),
            )
            .is_ok()
        );
    }

    #[test]
    fn test_idle_batch_receives_refusal_and_closes() {
        const IDLE_LIMIT: Duration = Duration::from_millis(200);
        let addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            timeout: TEST_TIMEOUT,
            idle_timeout: Some(IDLE_LIMIT),
            ..ServerConfig::default()
        });

        let (mut conn, shape) = open_raw_cartpole(addr, 2);
        let refusal = expect_refusal_and_close(&mut conn, Some(&shape), RefusalCode::Idle);
        assert!(refusal.message.contains("200ms"), "{}", refusal.message);
        assert!(
            refusal.message.contains("idle limit"),
            "{}",
            refusal.message
        );
    }

    #[test]
    fn test_idle_batch_gives_back_its_place_and_memory_while_connected() {
        const IDLE_LIMIT: Duration = Duration::from_secs(1);
        let prepared = Registry::with_builtins()
            .prepare_named("CartPole", &[])
            .unwrap();
        let shape =
            BatchShape::for_spaces(2, prepared.observation_space(), prepared.action_space())
                .unwrap();
        let needed = batch_memory_needed(&*prepared, &shape);

        // Room for one batch, first by the number of batches and then by their memory.
        for (max_batches, max_memory) in [(1, needed * 2), (2, needed)] {
            let addr = start_server(ServerConfig {
                address: "127.0.0.1:0".to_string(),
                max_batches,
                max_memory,
                max_connections: 4,
                timeout: TEST_TIMEOUT,
                idle_timeout: Some(IDLE_LIMIT),
                ..ServerConfig::default()
            });
            let first = connect_remote_cartpole(addr, 2).unwrap();
            assert!(connect_remote_cartpole(addr, 2).is_err());
            let mut second = retry_until(TEST_TIMEOUT, || connect_remote_cartpole(addr, 2));
            assert!(second.reset(Some(1)).is_ok());
            drop(first);
        }
    }

    #[test]
    fn test_active_batch_survives_past_idle_timeout() {
        const IDLE_LIMIT: Duration = Duration::from_secs(1);
        let addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            timeout: TEST_TIMEOUT,
            idle_timeout: Some(IDLE_LIMIT),
            ..ServerConfig::default()
        });

        let mut batch = connect_remote_cartpole(addr, 2).unwrap();
        batch.reset(Some(1)).unwrap();
        let start = Instant::now();
        let mut steps = 0usize;
        while start.elapsed() < Duration::from_millis(1500) {
            thread::sleep(Duration::from_millis(50));
            batch.step(Actions::Discrete(&[0, 1])).unwrap();
            steps += 1;
        }
        assert!(steps >= 5);
    }

    #[test]
    fn test_repeated_list_closes_at_open_deadline() {
        const TIMEOUT: Duration = Duration::from_secs(1);
        let addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            timeout: TIMEOUT,
            ..ServerConfig::default()
        });

        // List followed at once by Open succeeds.
        {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            let mut body = Vec::new();
            encode_list(&mut out);
            conn.send(&out).unwrap();
            assert_eq!(
                conn.receive(ANY_KIND, None, &mut body).unwrap(),
                MessageKind::Listing
            );
            encode_open(&cartpole_open_req(2), &mut out).unwrap();
            conn.send(&out).unwrap();
            assert_eq!(
                conn.receive(ANY_KIND, None, &mut body).unwrap(),
                MessageKind::Opened
            );
        }

        // Repeating List well inside the limit still hits the one deadline from connecting.
        let start = Instant::now();
        let mut conn = raw_connect(addr);
        let mut out = Vec::new();
        let mut body = Vec::new();
        encode_list(&mut out);
        let mut listings = 0usize;
        loop {
            if conn.send(&out).is_err() {
                break;
            }
            match conn.receive(ANY_KIND, None, &mut body) {
                Ok(MessageKind::Listing) => {
                    listings += 1;
                    thread::sleep(Duration::from_millis(50));
                }
                Err(ReceiveError::Connection(ConnectionError::Lost(_))) => break,
                other => panic!("expected Listing or closed connection, got {other:?}"),
            }
            assert!(
                start.elapsed() < Duration::from_secs(4),
                "server never closed a connection repeating List"
            );
        }
        assert!(listings >= 1, "expected at least one Listing before close");
        assert!(
            start.elapsed() < Duration::from_secs(4),
            "connection stayed open too long: {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn test_memory_limit_is_enforced() {
        const COUNT: usize = 4;

        let registry = Registry::with_builtins();
        let prepared = registry.prepare_named("CartPole", &[]).unwrap();
        let shape =
            BatchShape::for_spaces(COUNT, prepared.observation_space(), prepared.action_space())
                .unwrap();
        let needed = batch_memory_needed(&*prepared, &shape);
        assert!(needed > 0);

        // Exact limit opens the batch.
        let exact_addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            max_memory: needed,
            timeout: TEST_TIMEOUT,
            ..ServerConfig::default()
        });
        let mut exact = connect_remote_cartpole(exact_addr, COUNT).unwrap();
        assert!(exact.reset(Some(1)).is_ok());
        drop(exact);

        // One byte less is refused with BatchTooLarge naming both numbers.
        let tight_addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            max_memory: needed - 1,
            timeout: TEST_TIMEOUT,
            ..ServerConfig::default()
        });
        let err = connect_remote_cartpole(tight_addr, COUNT).err().unwrap();
        match err {
            ConnectionError::Refused { code, message } => {
                assert_eq!(code, RefusalCode::BatchTooLarge);
                assert!(message.contains(&needed.to_string()), "{message}");
                assert!(message.contains(&(needed - 1).to_string()), "{message}");
            }
            other => panic!("expected BatchTooLarge refusal, got {other:?}"),
        }

        // Room for one batch plus almost a second: second is refused with ServerFull while the
        // first still steps, then opens once the first closes.
        let shared_addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            max_batches: 4,
            max_connections: 4,
            max_memory: 2 * needed - 1,
            timeout: TEST_TIMEOUT,
            ..ServerConfig::default()
        });
        let mut first = connect_remote_cartpole(shared_addr, COUNT).unwrap();
        assert!(first.reset(Some(2)).is_ok());

        let second_err = connect_remote_cartpole(shared_addr, COUNT).err().unwrap();
        assert!(matches!(
            second_err,
            ConnectionError::Refused {
                code: RefusalCode::ServerFull,
                ..
            }
        ));
        assert!(first.step(Actions::Discrete(&[0; COUNT])).is_ok());

        drop(first);
        let mut replacement =
            retry_until(TEST_TIMEOUT, || connect_remote_cartpole(shared_addr, COUNT));
        assert!(replacement.reset(Some(3)).is_ok());
    }

    #[test]
    fn test_message_buffers_are_claimed_and_do_not_grow() {
        const COUNT: usize = 1;

        let spec = BatchSpec::new(
            GridWorldConfig {
                grid_size: (2, 2),
                start_pos: (0, 0),
                goal_pos: Some((1, 0)),
                max_steps: 2,
                ..Default::default()
            },
            COUNT,
        );
        let prepared = spec.prepare_in_process(None).unwrap();
        let mut batch = spec.build().unwrap();
        let shape =
            BatchShape::for_spaces(COUNT, batch.observation_space(), batch.action_space()).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client_stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server_stream, _) = listener.accept().unwrap();
        let mut client = Connection::new(client_stream, TEST_TIMEOUT).unwrap();
        let mut server = Connection::new(server_stream, TEST_TIMEOUT).unwrap();

        let mut wire_in = Vec::with_capacity(shape.largest_request());
        let mut wire_out = Vec::with_capacity(HEADER_LEN + shape.largest_reply());
        let mut actions = ActionBuffer::new(&shape);
        let in_cap = wire_in.capacity();
        let out_cap = wire_out.capacity();
        // One discrete action is a `u32`.
        assert_eq!(
            batch_memory_needed(&*prepared, &shape),
            prepared.memory(COUNT) + (in_cap + out_cap + COUNT * size_of::<u32>()) as u64
        );

        let mut req = Vec::new();
        encode_reset(Some(7), &mut req);
        client.send(&req).unwrap();
        assert_eq!(
            server
                .receive(
                    &[MessageKind::Reset, MessageKind::Step],
                    Some(&shape),
                    &mut wire_in
                )
                .unwrap(),
            MessageKind::Reset
        );
        let seed = decode_reset(&wire_in).unwrap();
        encode_observations(batch.reset(seed).unwrap(), &mut wire_out);
        assert_eq!(wire_in.capacity(), in_cap);
        assert_eq!(wire_out.capacity(), out_cap);

        // Step straight onto the goal so every environment finishes and produces a full-size reply.
        encode_step(Actions::Discrete(&[3]), &mut req);
        client.send(&req).unwrap();
        assert_eq!(
            server
                .receive(
                    &[MessageKind::Reset, MessageKind::Step],
                    Some(&shape),
                    &mut wire_in
                )
                .unwrap(),
            MessageKind::Step
        );
        decode_step(&wire_in, &shape, &mut actions).unwrap();
        let stepped = batch.step(actions.as_actions()).unwrap();
        assert_eq!(stepped.final_indices.len(), COUNT);
        encode_stepped(&stepped, &mut wire_out);
        assert_eq!(wire_in.capacity(), in_cap);
        assert_eq!(wire_out.capacity(), out_cap);
    }

    #[test]
    fn test_login_to_server_without_users_is_refused() {
        let addr = start_server(ServerConfig {
            address: "127.0.0.1:0".to_string(),
            timeout: TEST_TIMEOUT,
            ..ServerConfig::default()
        });

        // Client with a token gets InvalidRequest explaining there is no list of users.
        let canary = "CANARY_NO_USERS_TOKEN_42";
        let cfg = RemoteConfig {
            timeout: TEST_TIMEOUT,
            token: Some(Token::new(canary).unwrap()),
            ..RemoteConfig::new(addr.to_string())
        };
        let err = list_environments(&cfg).unwrap_err();
        match &err {
            ConnectionError::Refused { code, message } => {
                assert_eq!(*code, RefusalCode::InvalidRequest);
                assert!(message.contains("no list of users"), "{message}");
                assert!(message.contains("without a token"), "{message}");
                assert!(!message.contains("CANARY"), "{message}");
            }
            other => panic!("expected InvalidRequest refusal, got {other:?}"),
        }

        // Hand-written Login exceeding MAX_TOKEN_LEN is refused before making room.
        let mut conn = raw_connect(addr);
        let too_long = (8 + MAX_TOKEN_LEN + 1) as u32;
        let mut header = [0u8; HEADER_LEN];
        header[0..4].copy_from_slice(&too_long.to_le_bytes());
        header[4] = MessageKind::Login as u8;
        conn.send(&header).unwrap();
        expect_refusal_and_close(&mut conn, None, RefusalCode::InvalidRequest);
    }

    #[cfg(not(feature = "tls"))]
    #[test]
    fn test_users_config_requires_tls_feature() {
        let err = Server::bind(
            ServerConfig {
                address: "127.0.0.1:0".to_string(),
                users: Some(PathBuf::from("users.txt")),
                ..without_log(ServerConfig::default())
            },
            Registry::with_builtins(),
        )
        .err()
        .unwrap();
        assert_eq!(err.kind(), io::ErrorKind::Unsupported);
        assert!(err.to_string().contains("--features tls"), "{err}");
    }

    #[cfg(not(feature = "tls"))]
    #[test]
    fn test_certificate_config_requires_tls_feature() {
        let err = Server::bind(
            ServerConfig {
                address: "127.0.0.1:0".to_string(),
                certificate: Some(CertificateFiles {
                    chain: PathBuf::from("server.pem"),
                    key: PathBuf::from("server.key"),
                }),
                ..ServerConfig::default()
            },
            Registry::with_builtins(),
        )
        .err()
        .unwrap();
        assert_eq!(err.kind(), io::ErrorKind::Unsupported);
        assert!(err.to_string().contains("--features tls"), "{err}");
    }

    #[cfg(feature = "tls")]
    mod login_tests {
        use std::{
            fs,
            path::Path,
            sync::atomic::{AtomicU64, Ordering},
        };

        use super::*;
        use crate::remote::{
            protocol::encode_login,
            users::{add_users, remove_user},
        };

        struct TempDir {
            path: PathBuf,
        }

        impl TempDir {
            fn new() -> Self {
                static COUNTER: AtomicU64 = AtomicU64::new(0);
                let id = COUNTER.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir().join(format!(
                    "rusty-gym-server-login-test-{}-{id}",
                    std::process::id()
                ));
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

        fn start_login_server(
            config: ServerConfig,
            login_timeout: Duration,
            refresh_interval: Duration,
        ) -> SocketAddr {
            let mut server = Server::bind(without_log(config), Registry::with_builtins()).unwrap();
            server.access.login_timeout = login_timeout;
            server.access.refresh_interval = refresh_interval;
            let addr = server.local_addr().unwrap();
            thread::spawn(move || server.run());
            addr
        }

        fn connect_with_token(
            addr: SocketAddr,
            count: usize,
            token: &str,
        ) -> Result<RemoteBatch, ConnectionError> {
            let spec = BatchSpec::new(CartPoleConfig::default(), count);
            let remote_spec = spec.prepare_remote().unwrap();
            let cfg = RemoteConfig {
                timeout: TEST_TIMEOUT,
                token: Some(Token::new(token).unwrap()),
                ..RemoteConfig::new(addr.to_string())
            };
            RemoteBatch::connect(&remote_spec, spec.count, spec.autoreset, &cfg)
        }

        fn raw_login(addr: SocketAddr, token: &str) -> Connection {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            let mut body = Vec::new();
            encode_login(token, &mut out);
            conn.send(&out).unwrap();
            assert_eq!(
                conn.receive(ANY_KIND, None, &mut body).unwrap(),
                MessageKind::LoggedIn
            );
            assert!(body.is_empty());
            conn
        }

        #[test]
        fn test_bind_rejects_bad_users_file_and_non_loopback_address() {
            let dir = TempDir::new();
            let bad_file = dir.file("bad.txt");
            fs::write(&bad_file, "alice not_a_hash\n").unwrap();

            let err = Server::bind(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    users: Some(bad_file),
                    ..without_log(ServerConfig::default())
                },
                Registry::with_builtins(),
            )
            .err()
            .unwrap();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

            let good_file = dir.file("users.txt");
            add_users(&good_file, &["alice".to_string()]).unwrap();
            let err = Server::bind(
                ServerConfig {
                    address: "0.0.0.0:0".to_string(),
                    users: Some(good_file),
                    ..without_log(ServerConfig::default())
                },
                Registry::with_builtins(),
            )
            .err()
            .unwrap();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        }

        #[test]
        fn test_login_protocol_rules_and_version_priority() {
            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            let created = add_users(&users_path, &["alice".to_string()]).unwrap();
            let alice_token = created[0].1.clone();

            let addr = start_login_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    timeout: TEST_TIMEOUT,
                    users: Some(users_path),
                    ..without_log(ServerConfig::default())
                },
                LOGIN_TIMEOUT,
                REFRESH_INTERVAL,
            );

            // List before Login -> LoginRequired.
            {
                let mut conn = raw_connect(addr);
                let mut out = Vec::new();
                encode_list(&mut out);
                conn.send(&out).unwrap();
                expect_refusal_and_close(&mut conn, None, RefusalCode::LoginRequired);
            }

            // Open before Login -> LoginRequired.
            {
                let mut conn = raw_connect(addr);
                let mut out = Vec::new();
                encode_open(&cartpole_open_req(2), &mut out).unwrap();
                conn.send(&out).unwrap();
                expect_refusal_and_close(&mut conn, None, RefusalCode::LoginRequired);
            }

            // List and Open with wrong version before Login -> WrongVersion first.
            for build in [
                |out: &mut Vec<u8>| encode_list(out),
                |out: &mut Vec<u8>| encode_open(&cartpole_open_req(2), out).unwrap(),
            ] {
                let mut conn = raw_connect(addr);
                let mut out = Vec::new();
                build(&mut out);
                let bad_version = VERSION + 1;
                out[9..13].copy_from_slice(&bad_version.to_le_bytes());
                conn.send(&out).unwrap();
                expect_refusal_and_close(&mut conn, None, RefusalCode::WrongVersion);
            }

            // Hand-written Login exceeding MAX_TOKEN_LEN -> InvalidRequest before making room.
            {
                let mut conn = raw_connect(addr);
                let too_long = (8 + MAX_TOKEN_LEN + 1) as u32;
                let mut header = [0u8; HEADER_LEN];
                header[0..4].copy_from_slice(&too_long.to_le_bytes());
                header[4] = MessageKind::Login as u8;
                conn.send(&header).unwrap();
                expect_refusal_and_close(&mut conn, None, RefusalCode::InvalidRequest);
            }

            // Unknown token -> LoginRefused, and token does not leak in message.
            let canary = "CANARY_WRONG_TOKEN_777";
            let bad_cfg = RemoteConfig {
                timeout: TEST_TIMEOUT,
                token: Some(Token::new(canary).unwrap()),
                ..RemoteConfig::new(addr.to_string())
            };
            let err = list_environments(&bad_cfg).unwrap_err();
            match &err {
                ConnectionError::Refused { code, message } => {
                    assert_eq!(*code, RefusalCode::LoginRefused);
                    assert!(!message.contains("CANARY"), "{message}");
                }
                other => panic!("expected LoginRefused, got {other:?}"),
            }

            // Second Login before Open -> InvalidRequest.
            {
                let mut conn = raw_login(addr, &alice_token);
                let mut out = Vec::new();
                encode_login(&alice_token, &mut out);
                conn.send(&out).unwrap();
                let refusal =
                    expect_refusal_and_close(&mut conn, None, RefusalCode::InvalidRequest);
                assert!(refusal.message.contains("already logged in"), "{refusal:?}");
            }

            // Second Login after Open -> InvalidRequest.
            {
                let mut conn = raw_login(addr, &alice_token);
                let mut out = Vec::new();
                let mut body = Vec::new();
                encode_open(&cartpole_open_req(2), &mut out).unwrap();
                conn.send(&out).unwrap();
                assert_eq!(
                    conn.receive(ANY_KIND, None, &mut body).unwrap(),
                    MessageKind::Opened
                );
                let opened = decode_opened(&body).unwrap();
                let shape =
                    BatchShape::for_spaces(2, &opened.observation_space, &opened.action_space)
                        .unwrap();
                encode_login(&alice_token, &mut out);
                conn.send(&out[..HEADER_LEN]).unwrap();
                expect_refusal_and_close(&mut conn, Some(&shape), RefusalCode::InvalidRequest);
            }

            // Valid Login works for List and Open + step.
            let good_cfg = RemoteConfig {
                timeout: TEST_TIMEOUT,
                token: Some(Token::new(&alice_token).unwrap()),
                ..RemoteConfig::new(addr.to_string())
            };
            assert_eq!(
                list_environments(&good_cfg).unwrap(),
                Registry::with_builtins().environments()
            );
            let mut batch = connect_with_token(addr, 2, &alice_token).unwrap();
            batch.reset(Some(1)).unwrap();
            batch.step(Actions::Discrete(&[0, 1])).unwrap();
        }

        #[test]
        fn test_stalled_client_before_login_and_separate_open_deadline() {
            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            let alice_token = add_users(&users_path, &["alice".to_string()]).unwrap()[0]
                .1
                .clone();

            // The client below gives up after TEST_TIMEOUT, long before the time limit for Open.
            let addr = start_login_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    timeout: Duration::from_secs(30),
                    users: Some(users_path.clone()),
                    ..without_log(ServerConfig::default())
                },
                Duration::from_millis(250),
                REFRESH_INTERVAL,
            );

            // Stalling before Login ends the connection.
            {
                let mut conn = raw_connect(addr);
                let mut body = Vec::new();
                assert!(matches!(
                    conn.receive(ANY_KIND, None, &mut body),
                    Err(ReceiveError::Connection(ConnectionError::Lost(_)))
                ));
            }

            // The time limit for Open starts after login, so a wait longer than the one for login
            // is fine.
            {
                let mut conn = raw_connect(addr);
                let mut out = Vec::new();
                let mut body = Vec::new();
                encode_login(&alice_token, &mut out);
                conn.send(&out).unwrap();
                assert_eq!(
                    conn.receive(ANY_KIND, None, &mut body).unwrap(),
                    MessageKind::LoggedIn
                );
                thread::sleep(Duration::from_millis(350));
                encode_open(&cartpole_open_req(2), &mut out).unwrap();
                conn.send(&out).unwrap();
                assert_eq!(
                    conn.receive(ANY_KIND, None, &mut body).unwrap(),
                    MessageKind::Opened
                );
            }

            // When server timeout is shorter than login_timeout, server timeout governs login.
            let short_addr = start_login_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    timeout: Duration::from_millis(200),
                    users: Some(users_path),
                    ..without_log(ServerConfig::default())
                },
                Duration::from_secs(10),
                REFRESH_INTERVAL,
            );
            let start = Instant::now();
            let mut conn = raw_connect(short_addr);
            let mut body = Vec::new();
            assert!(matches!(
                conn.receive(ANY_KIND, None, &mut body),
                Err(ReceiveError::Connection(ConnectionError::Lost(_)))
            ));
            assert!(
                start.elapsed() < Duration::from_millis(1200),
                "shorter timeout did not govern login: {:?}",
                start.elapsed()
            );
        }

        // The batch is stepping when its user is removed. Windows loses the reason if it arrives
        // just as the client sends its next step.
        fn assert_withdrawn(err: &BatchError) {
            match err {
                BatchError::Connection(ConnectionError::Lost(_)) if cfg!(windows) => {}
                BatchError::Connection(ConnectionError::Refused { code, message }) => {
                    assert_eq!(*code, RefusalCode::LoginRefused);
                    assert!(message.contains("withdrawn"), "{message}");
                }
                other => panic!("expected LoginRefused withdrawal, got {other:?}"),
            }
        }

        #[test]
        fn test_removed_user_ends_stepping_idle_and_pre_open_and_frees_resources() {
            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            let created =
                add_users(&users_path, &["alice".to_string(), "bob".to_string()]).unwrap();
            let alice_token = created[0].1.clone();
            let bob_token = created[1].1.clone();

            let prepared = Registry::with_builtins()
                .prepare_named("CartPole", &[])
                .unwrap();
            let shape =
                BatchShape::for_spaces(2, prepared.observation_space(), prepared.action_space())
                    .unwrap();
            let needed = batch_memory_needed(&*prepared, &shape);

            // 1. Removed while stepping, and place + memory come back for bob.
            {
                let addr = start_login_server(
                    ServerConfig {
                        address: "127.0.0.1:0".to_string(),
                        max_batches: 1,
                        max_memory: needed,
                        max_connections: 8,
                        timeout: TEST_TIMEOUT,
                        users: Some(users_path.clone()),
                        ..without_log(ServerConfig::default())
                    },
                    LOGIN_TIMEOUT,
                    Duration::from_millis(30),
                );

                let mut alice = connect_with_token(addr, 2, &alice_token).unwrap();
                alice.reset(Some(1)).unwrap();

                // Bob is refused while alice holds the single batch and memory slot.
                assert!(matches!(
                    connect_with_token(addr, 2, &bob_token).err(),
                    Some(ConnectionError::Refused {
                        code: RefusalCode::ServerFull,
                        ..
                    })
                ));

                // Also open a pre-open connection for alice that has logged in but not sent Open.
                let mut pre_open = raw_login(addr, &alice_token);

                // Remove alice while she keeps stepping.
                remove_user(&users_path, "alice").unwrap();
                let deadline = Instant::now() + TEST_TIMEOUT;
                let err = loop {
                    match alice.step(Actions::Discrete(&[0, 1])) {
                        Ok(_) => {
                            assert!(
                                Instant::now() < deadline,
                                "stepping batch was not ended after user removal"
                            );
                            thread::sleep(Duration::from_millis(15));
                        }
                        Err(err) => break err,
                    }
                };
                assert_withdrawn(&err);

                // A connection that has not sent Open yet is told without sending anything.
                let refusal =
                    expect_refusal_and_close(&mut pre_open, None, RefusalCode::LoginRefused);
                assert!(refusal.message.contains("withdrawn"), "{}", refusal.message);

                // Alice's place and memory came back even while `alice` has not been dropped yet.
                let mut bob = retry_until(TEST_TIMEOUT, || connect_with_token(addr, 2, &bob_token));
                bob.reset(Some(2)).unwrap();
                bob.step(Actions::Discrete(&[0, 1])).unwrap();
                drop(alice);
            }

            // 2. Removed while idle, while a non-removed user still hits idle_timeout at the limit.
            {
                let idle_path = dir.file("idle_users.txt");
                let created =
                    add_users(&idle_path, &["alice".to_string(), "bob".to_string()]).unwrap();
                let alice_token = created[0].1.clone();
                let bob_token = created[1].1.clone();

                let addr = start_login_server(
                    ServerConfig {
                        address: "127.0.0.1:0".to_string(),
                        timeout: TEST_TIMEOUT,
                        idle_timeout: Some(Duration::from_millis(600)),
                        users: Some(idle_path.clone()),
                        ..without_log(ServerConfig::default())
                    },
                    LOGIN_TIMEOUT,
                    Duration::from_millis(30),
                );

                // Alice is removed while idle (well before the 600ms idle_timeout).
                let mut alice_conn = raw_login(addr, &alice_token);
                let mut out = Vec::new();
                let mut body = Vec::new();
                encode_open(&cartpole_open_req(2), &mut out).unwrap();
                alice_conn.send(&out).unwrap();
                assert_eq!(
                    alice_conn.receive(ANY_KIND, None, &mut body).unwrap(),
                    MessageKind::Opened
                );

                // Bob stays valid and sits idle until idle_timeout.
                let mut bob_conn = raw_login(addr, &bob_token);
                bob_conn.send(&out).unwrap();
                assert_eq!(
                    bob_conn.receive(ANY_KIND, None, &mut body).unwrap(),
                    MessageKind::Opened
                );

                let start = Instant::now();
                remove_user(&idle_path, "alice").unwrap();
                let alice_refusal =
                    expect_refusal_and_close(&mut alice_conn, None, RefusalCode::LoginRefused);
                assert!(
                    alice_refusal.message.contains("withdrawn"),
                    "{}",
                    alice_refusal.message
                );
                assert!(
                    start.elapsed() < Duration::from_millis(450),
                    "idle removed user waited too long: {:?}",
                    start.elapsed()
                );

                let bob_refusal = expect_refusal_and_close(&mut bob_conn, None, RefusalCode::Idle);
                assert!(
                    bob_refusal.message.contains("idle limit"),
                    "{}",
                    bob_refusal.message
                );
            }
        }

        fn replace_user_line(path: &Path, user_name: &str, replacement_line: &str) {
            let content = fs::read_to_string(path).unwrap();
            let mut out = String::new();
            for line in content.lines() {
                if line.split_whitespace().next() == Some(user_name) {
                    out.push_str(replacement_line.trim_end());
                    out.push('\n');
                } else {
                    out.push_str(line);
                    out.push('\n');
                }
            }
            fs::write(path, out).unwrap();
        }

        #[test]
        fn test_half_written_and_broken_users_file_remove_nobody() {
            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            let alice_token = add_users(&users_path, &["alice".to_string()]).unwrap()[0]
                .1
                .clone();

            // Drive refresh directly so the test does not depend on timer races.
            let mut server = Server::bind(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    timeout: TEST_TIMEOUT,
                    users: Some(users_path.clone()),
                    ..without_log(ServerConfig::default())
                },
                Registry::with_builtins(),
            )
            .unwrap();
            server.access.refresh_interval = Duration::from_secs(60);
            let users = Arc::clone(server.access.users.as_ref().unwrap());
            let addr = server.local_addr().unwrap();
            thread::spawn(move || server.run());

            let mut alice = connect_with_token(addr, 2, &alice_token).unwrap();
            alice.reset(Some(1)).unwrap();

            // 1. Half-written file: empty for one reading, then restored before the second.
            let original = fs::read(&users_path).unwrap();
            fs::write(&users_path, "").unwrap();
            users.refresh(&Log::OFF);
            fs::write(&users_path, &original).unwrap();
            users.refresh(&Log::OFF);
            users.refresh(&Log::OFF);
            alice.step(Actions::Discrete(&[0, 1])).unwrap();

            // 2. Mistake in the file for two readings removes nobody.
            fs::write(&users_path, "alice bad_hash\n").unwrap();
            users.refresh(&Log::OFF);
            users.refresh(&Log::OFF);
            alice.step(Actions::Discrete(&[0, 1])).unwrap();
        }

        #[test]
        fn test_live_added_user_and_changed_hash() {
            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            let alice_token = add_users(&users_path, &["alice".to_string()]).unwrap()[0]
                .1
                .clone();

            let addr = start_login_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    timeout: TEST_TIMEOUT,
                    users: Some(users_path.clone()),
                    ..without_log(ServerConfig::default())
                },
                LOGIN_TIMEOUT,
                Duration::from_millis(30),
            );

            let mut alice = connect_with_token(addr, 2, &alice_token).unwrap();
            alice.reset(Some(1)).unwrap();

            // 1. Add bob while the server runs -> bob can log in and step.
            let bob_token = add_users(&users_path, &["bob".to_string()]).unwrap()[0]
                .1
                .clone();
            let mut bob = retry_until(TEST_TIMEOUT, || connect_with_token(addr, 2, &bob_token));
            bob.reset(Some(2)).unwrap();
            bob.step(Actions::Discrete(&[0, 1])).unwrap();
            alice.step(Actions::Discrete(&[0, 1])).unwrap();

            // 2. Replace alice's hash using a fresh entry from add_users -> old batch ends, new
            // token logs in, and bob keeps stepping.
            let rotated_file = dir.file("rotated.txt");
            let new_alice_token = add_users(&rotated_file, &["alice".to_string()]).unwrap()[0]
                .1
                .clone();
            let new_alice_line = fs::read_to_string(&rotated_file).unwrap();
            replace_user_line(&users_path, "alice", &new_alice_line);

            let deadline = Instant::now() + TEST_TIMEOUT;
            let err = loop {
                match alice.step(Actions::Discrete(&[0, 1])) {
                    Ok(_) => {
                        assert!(
                            Instant::now() < deadline,
                            "old token batch was not ended after hash change"
                        );
                        thread::sleep(Duration::from_millis(15));
                    }
                    Err(err) => break err,
                }
            };
            assert_withdrawn(&err);

            let mut alice_new = retry_until(TEST_TIMEOUT, || {
                connect_with_token(addr, 2, &new_alice_token)
            });
            alice_new.reset(Some(3)).unwrap();
            alice_new.step(Actions::Discrete(&[0, 1])).unwrap();
            bob.step(Actions::Discrete(&[0, 1])).unwrap();
        }
    }

    #[cfg(feature = "tls")]
    mod tls_tests {
        use std::{
            fs,
            io::Read,
            sync::atomic::{AtomicU64, Ordering},
        };

        use super::*;
        use crate::remote::{
            client::Tls, protocol::encode_login, tls::ClientTls, users::add_users,
        };

        struct TempDir {
            path: PathBuf,
        }

        impl TempDir {
            fn new() -> Self {
                static COUNTER: AtomicU64 = AtomicU64::new(0);
                let id = COUNTER.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir().join(format!(
                    "rusty-gym-server-tls-test-{}-{id}",
                    std::process::id()
                ));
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

        fn fixture(name: &str) -> PathBuf {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/data/tls")
                .join(name)
        }

        fn cert_files(chain: &str, key: &str) -> CertificateFiles {
            CertificateFiles {
                chain: fixture(chain),
                key: fixture(key),
            }
        }

        fn start_tls_server(
            config: ServerConfig,
            registry: Registry,
            login_timeout: Duration,
            refresh_interval: Duration,
        ) -> SocketAddr {
            let mut server = Server::bind(without_log(config), registry).unwrap();
            server.access.login_timeout = login_timeout;
            server.access.refresh_interval = refresh_interval;
            let addr = server.local_addr().unwrap();
            thread::spawn(move || server.run());
            addr
        }

        fn connect_tls_cartpole(
            address: String,
            count: usize,
            pem: Vec<u8>,
            token: Option<Token>,
        ) -> Result<RemoteBatch, ConnectionError> {
            let spec = BatchSpec::new(CartPoleConfig::default(), count);
            let remote_spec = spec.prepare_remote().unwrap();
            let cfg = RemoteConfig {
                timeout: TEST_TIMEOUT,
                tls: Tls::Certificate(pem),
                token,
                ..RemoteConfig::new(address)
            };
            RemoteBatch::connect(&remote_spec, spec.count, spec.autoreset, &cfg)
        }

        fn raw_tls_connect(addr: SocketAddr, pem: &[u8]) -> Connection {
            let stream = TcpStream::connect(addr).unwrap();
            let mut conn = Connection::new(stream, TEST_TIMEOUT).unwrap();
            let client_tls = ClientTls::new(&Tls::Certificate(pem.to_vec())).unwrap();
            let session = client_tls.new_session(&addr.ip().to_string()).unwrap();
            let deadline = conn.deadline();
            conn.handshake_by(session, &deadline).unwrap();
            conn
        }

        // Environment with wide continuous actions and large byte observations so both Step and
        // Stepped/Observations exceed several MiB in one call.
        settings! {
            struct LargeIoConfig {}
        }

        struct LargeIoEnv {
            step: u32,
        }

        impl LargeIoEnv {
            const OBS_LEN: usize = 256;
            const ACTION_DIM: usize = 64;
        }

        impl EnvConfig for LargeIoConfig {
            type Env = LargeIoEnv;
            const NAME: &'static str = "LargeIo";
            const VERSION: u32 = 1;

            fn build(&self) -> Result<Self::Env, SettingError> {
                Ok(LargeIoEnv { step: 0 })
            }
        }

        impl Environment for LargeIoEnv {
            type Action = Continuous;
            type Observation = Array<u8>;

            fn action_space(&self) -> ActionSpace {
                ActionSpace::Continuous {
                    low: vec![-1.0; Self::ACTION_DIM],
                    high: vec![1.0; Self::ACTION_DIM],
                    labels: vec![],
                }
            }

            fn observation_space(&self) -> ObservationSpace {
                ObservationSpace::single(
                    "pixels",
                    Space::Byte {
                        shape: vec![Self::OBS_LEN],
                        low: vec![0],
                        high: vec![255],
                    },
                )
            }

            fn reset_into(&mut self, seed: Option<u64>, obs: &mut [u8]) {
                self.step = 0;
                let tag = seed.unwrap_or(0) as u8;
                for (i, slot) in obs.iter_mut().enumerate() {
                    *slot = tag.wrapping_add(i as u8);
                }
            }

            fn step_into(
                &mut self,
                action: &[f32],
                obs: &mut [u8],
            ) -> Result<StepOutcome, StepError> {
                self.step += 1;
                let sum: f32 = action.iter().sum();
                let base = (sum.abs() as u32).wrapping_add(self.step) as u8;
                for (i, slot) in obs.iter_mut().enumerate() {
                    *slot = base.wrapping_add(i as u8);
                }
                Ok(StepOutcome {
                    reward: sum * 0.01,
                    terminated: self.step >= 3,
                    truncated: false,
                })
            }
        }

        #[test]
        fn test_bind_certificate_validation_and_non_loopback_with_users() {
            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            add_users(&users_path, &["alice".to_string()]).unwrap();

            // Mismatched certificate and key -> InvalidInput.
            let err = Server::bind(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    certificate: Some(cert_files("server.pem", "renewed.key")),
                    ..ServerConfig::default()
                },
                Registry::with_builtins(),
            )
            .err()
            .unwrap();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

            // Missing certificate file -> NotFound.
            let err = Server::bind(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    certificate: Some(CertificateFiles {
                        chain: dir.file("missing.pem"),
                        key: fixture("server.key"),
                    }),
                    ..ServerConfig::default()
                },
                Registry::with_builtins(),
            )
            .err()
            .unwrap();
            assert_eq!(err.kind(), io::ErrorKind::NotFound);

            // Users on non-loopback without certificate -> InvalidInput naming certificate.
            let err = Server::bind(
                ServerConfig {
                    address: "0.0.0.0:0".to_string(),
                    users: Some(users_path.clone()),
                    ..without_log(ServerConfig::default())
                },
                Registry::with_builtins(),
            )
            .err()
            .unwrap();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            assert!(err.to_string().contains("certificate"), "{err}");

            // Users on non-loopback WITH certificate -> allowed.
            let server = Server::bind(
                ServerConfig {
                    address: "0.0.0.0:0".to_string(),
                    users: Some(users_path),
                    certificate: Some(cert_files("server.pem", "server.key")),
                    ..without_log(ServerConfig::default())
                },
                Registry::with_builtins(),
            )
            .unwrap();
            assert!(!is_loopback(server.local_addr().unwrap().ip()));
        }

        #[test]
        fn test_tls_list_login_and_address_forms() {
            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            let token_text = add_users(&users_path, &["alice".to_string()]).unwrap()[0]
                .1
                .clone();
            let token = Token::new(&token_text).unwrap();
            let pem = fs::read(fixture("server.pem")).unwrap();

            let addr = start_tls_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    timeout: TEST_TIMEOUT,
                    users: Some(users_path.clone()),
                    certificate: Some(cert_files("server.pem", "server.key")),
                    ..without_log(ServerConfig::default())
                },
                Registry::with_builtins(),
                LOGIN_TIMEOUT,
                REFRESH_INTERVAL,
            );

            // IPv4 and DNS name (`localhost`) both match `server.pem`.
            for target in [addr.to_string(), format!("localhost:{}", addr.port())] {
                let cfg = RemoteConfig {
                    timeout: TEST_TIMEOUT,
                    tls: Tls::Certificate(pem.clone()),
                    token: Some(token.clone()),
                    ..RemoteConfig::new(target.clone())
                };
                assert_eq!(
                    list_environments(&cfg).unwrap(),
                    Registry::with_builtins().environments()
                );
                let mut batch =
                    connect_tls_cartpole(target, 2, pem.clone(), Some(token.clone())).unwrap();
                batch.reset(Some(7)).unwrap();
                batch.step(Actions::Discrete(&[0, 1])).unwrap();
            }

            // Missing token over TLS still gets LoginRequired.
            let no_token_err = list_environments(&RemoteConfig {
                timeout: TEST_TIMEOUT,
                tls: Tls::Certificate(pem.clone()),
                ..RemoteConfig::new(addr.to_string())
            })
            .unwrap_err();
            assert!(matches!(
                no_token_err,
                ConnectionError::Refused {
                    code: RefusalCode::LoginRequired,
                    ..
                }
            ));

            // IPv6 loopback in brackets, when IPv6 loopback is available on this machine.
            if let Ok(v6_server) = Server::bind(
                ServerConfig {
                    address: "[::1]:0".to_string(),
                    timeout: TEST_TIMEOUT,
                    users: Some(users_path),
                    certificate: Some(cert_files("server.pem", "server.key")),
                    ..without_log(ServerConfig::default())
                },
                Registry::with_builtins(),
            ) {
                let v6_addr = v6_server.local_addr().unwrap();
                thread::spawn(move || v6_server.run());
                let bracketed = format!("[::1]:{}", v6_addr.port());
                let cfg = RemoteConfig {
                    timeout: TEST_TIMEOUT,
                    tls: Tls::Certificate(pem),
                    token: Some(token),
                    ..RemoteConfig::new(bracketed)
                };
                assert_eq!(
                    list_environments(&cfg).unwrap(),
                    Registry::with_builtins().environments()
                );
            }
        }

        #[test]
        fn test_tls_multi_mib_batch_matches_in_process() {
            // 16_384 * 64 * 4 = 4 MiB Step requests, 16_384 * 256 = 4 MiB Observations/Stepped.
            const COUNT: usize = 16_384;

            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            let token_text = add_users(&users_path, &["alice".to_string()]).unwrap()[0]
                .1
                .clone();
            let pem = fs::read(fixture("server.pem")).unwrap();

            let mut registry = Registry::new();
            registry.add::<LargeIoConfig>().unwrap();

            let addr = start_tls_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    timeout: TEST_TIMEOUT,
                    users: Some(users_path),
                    certificate: Some(cert_files("server.pem", "server.key")),
                    ..without_log(ServerConfig::default())
                },
                registry,
                LOGIN_TIMEOUT,
                REFRESH_INTERVAL,
            );

            let spec = BatchSpec::new(LargeIoConfig {}, COUNT);
            let mut local = spec.build().unwrap();
            let remote_spec = spec.prepare_remote().unwrap();
            let cfg = RemoteConfig {
                timeout: TEST_TIMEOUT,
                tls: Tls::Certificate(pem),
                token: Some(Token::new(&token_text).unwrap()),
                ..RemoteConfig::new(addr.to_string())
            };
            let mut remote =
                RemoteBatch::connect(&remote_spec, spec.count, spec.autoreset, &cfg).unwrap();

            assert_eq!(
                local.reset(Some(42)).unwrap(),
                remote.reset(Some(42)).unwrap()
            );

            let actions: Vec<f32> = (0..COUNT * LargeIoEnv::ACTION_DIM)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
                .collect();
            for _ in 0..3 {
                assert_eq!(
                    local.step(Actions::Continuous(&actions)).unwrap(),
                    remote.step(Actions::Continuous(&actions)).unwrap()
                );
            }
        }

        #[test]
        fn test_tls_certificate_renewal_and_half_finished_renewal() {
            let dir = TempDir::new();
            let chain_path = dir.file("server.pem");
            let key_path = dir.file("server.key");
            fs::copy(fixture("server.pem"), &chain_path).unwrap();
            fs::copy(fixture("server.key"), &key_path).unwrap();

            let old_pem = fs::read(fixture("server.pem")).unwrap();
            let new_pem = fs::read(fixture("renewed.pem")).unwrap();

            let addr = start_tls_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    timeout: TEST_TIMEOUT,
                    certificate: Some(CertificateFiles {
                        chain: chain_path.clone(),
                        key: key_path.clone(),
                    }),
                    ..ServerConfig::default()
                },
                Registry::with_builtins(),
                LOGIN_TIMEOUT,
                Duration::from_millis(25),
            );

            // Open a batch with the initial certificate.
            let mut open_batch =
                connect_tls_cartpole(addr.to_string(), 2, old_pem.clone(), None).unwrap();
            open_batch.reset(Some(1)).unwrap();

            // Half-finished renewal: replace only the chain, leaving the old key.
            fs::copy(fixture("renewed.pem"), &chain_path).unwrap();
            thread::sleep(Duration::from_millis(120));

            // Nothing changed: open batch keeps stepping, old cert still connects, new cert fails.
            open_batch.step(Actions::Discrete(&[0, 1])).unwrap();
            assert!(
                connect_tls_cartpole(addr.to_string(), 2, old_pem.clone(), None).is_ok(),
                "half-finished renewal broke existing certificate"
            );
            assert!(matches!(
                connect_tls_cartpole(addr.to_string(), 2, new_pem.clone(), None).err(),
                Some(ConnectionError::Insecure { .. })
            ));

            // Complete the renewal by updating the private key.
            fs::copy(fixture("renewed.key"), &key_path).unwrap();

            // New connections switch to the renewed certificate.
            let mut renewed_batch = retry_until(TEST_TIMEOUT, || {
                connect_tls_cartpole(addr.to_string(), 2, new_pem.clone(), None)
            });
            renewed_batch.reset(Some(2)).unwrap();
            renewed_batch.step(Actions::Discrete(&[0, 1])).unwrap();

            // The batch opened before renewal carries on without interruption.
            open_batch.step(Actions::Discrete(&[1, 0])).unwrap();

            // New connections trusting only the old certificate are now rejected.
            assert!(matches!(
                connect_tls_cartpole(addr.to_string(), 2, old_pem, None).err(),
                Some(ConnectionError::Insecure { .. })
            ));
        }

        #[test]
        fn test_mixed_up_plain_and_tls_connections() {
            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            let token_text = add_users(&users_path, &["alice".to_string()]).unwrap()[0]
                .1
                .clone();
            let token = Token::new(&token_text).unwrap();
            let pem = fs::read(fixture("server.pem")).unwrap();

            // 1. Plain client reaching a TLS server gets plain Failed(InvalidRequest) mentioning
            // encryption and tls.
            let tls_addr = start_tls_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    timeout: TEST_TIMEOUT,
                    certificate: Some(cert_files("server.pem", "server.key")),
                    ..ServerConfig::default()
                },
                Registry::with_builtins(),
                LOGIN_TIMEOUT,
                REFRESH_INTERVAL,
            );

            for _ in 0..3 {
                let list_err = list_environments(&RemoteConfig {
                    timeout: TEST_TIMEOUT,
                    ..RemoteConfig::new(tls_addr.to_string())
                })
                .unwrap_err();
                match &list_err {
                    ConnectionError::Refused { code, message } => {
                        assert_eq!(*code, RefusalCode::InvalidRequest);
                        assert!(message.contains("encrypts"), "{message}");
                        assert!(message.contains("tls"), "{message}");
                    }
                    other => panic!("expected InvalidRequest refusal, got {other:?}"),
                }

                let open_err = connect_remote_cartpole(tls_addr, 2).err().unwrap();
                match &open_err {
                    ConnectionError::Refused { code, message } => {
                        assert_eq!(*code, RefusalCode::InvalidRequest);
                        assert!(message.contains("encrypts"), "{message}");
                        assert!(message.contains("tls"), "{message}");
                    }
                    other => panic!("expected InvalidRequest refusal, got {other:?}"),
                }
            }

            // 2. TLS client reaching a plain server (without and with users) gets Insecure saying
            // the server does not encrypt connections.
            let plain_addr = start_server(ServerConfig {
                address: "127.0.0.1:0".to_string(),
                timeout: TEST_TIMEOUT,
                ..ServerConfig::default()
            });
            let plain_users_addr = start_server(ServerConfig {
                address: "127.0.0.1:0".to_string(),
                timeout: TEST_TIMEOUT,
                users: Some(users_path),
                ..without_log(ServerConfig::default())
            });

            for (addr, maybe_token) in [(plain_addr, None), (plain_users_addr, Some(token))] {
                for _ in 0..3 {
                    let list_err = list_environments(&RemoteConfig {
                        timeout: TEST_TIMEOUT,
                        tls: Tls::Certificate(pem.clone()),
                        token: maybe_token.clone(),
                        ..RemoteConfig::new(addr.to_string())
                    })
                    .unwrap_err();
                    match &list_err {
                        ConnectionError::Insecure { message } => {
                            assert!(message.contains("does not encrypt"), "{message}");
                            assert!(message.contains("check the address"), "{message}");
                        }
                        other => panic!("expected Insecure, got {other:?}"),
                    }

                    let open_err =
                        connect_tls_cartpole(addr.to_string(), 2, pem.clone(), maybe_token.clone())
                            .err()
                            .unwrap();
                    match &open_err {
                        ConnectionError::Insecure { message } => {
                            assert!(message.contains("does not encrypt"), "{message}");
                        }
                        other => panic!("expected Insecure, got {other:?}"),
                    }
                }
            }
        }

        #[test]
        fn test_tls_slow_client_handshake_and_mid_record_request_and_shared_deadline() {
            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            let token_text = add_users(&users_path, &["alice".to_string()]).unwrap()[0]
                .1
                .clone();
            let pem = fs::read(fixture("server.pem")).unwrap();

            // 1. Client sends handshake one byte at a time (faster than any single read limit).
            {
                let addr = start_tls_server(
                    ServerConfig {
                        address: "127.0.0.1:0".to_string(),
                        timeout: Duration::from_secs(5),
                        certificate: Some(cert_files("server.pem", "server.key")),
                        ..ServerConfig::default()
                    },
                    Registry::with_builtins(),
                    Duration::from_millis(300),
                    REFRESH_INTERVAL,
                );

                let client_tls = ClientTls::new(&Tls::Certificate(pem.clone())).unwrap();
                let mut session = client_tls.new_session("127.0.0.1").unwrap();
                let mut hello = Vec::new();
                while session.wants_write() {
                    session.write_tls(&mut hello).unwrap();
                }
                assert!(hello.len() > 100);

                let mut stream = TcpStream::connect(addr).unwrap();
                stream.set_nodelay(true).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let start = Instant::now();
                let mut closed_during_write = false;
                for &byte in &hello {
                    if stream.write_all(&[byte]).is_err() {
                        closed_during_write = true;
                        break;
                    }
                    // Stop once the server closes the connection.
                    stream.set_nonblocking(true).unwrap();
                    let mut peek = [0u8; 1];
                    let closed = match stream.read(&mut peek) {
                        Ok(0) => true,
                        Err(err) if err.kind() != io::ErrorKind::WouldBlock => true,
                        _ => false,
                    };
                    stream.set_nonblocking(false).unwrap();
                    if closed {
                        closed_during_write = true;
                        break;
                    }
                    thread::sleep(Duration::from_millis(15));
                }
                assert!(
                    closed_during_write,
                    "server did not close slow handshake before ClientHello finished"
                );
                assert!(
                    start.elapsed() < Duration::from_millis(1500),
                    "slow handshake took too long: {:?}",
                    start.elapsed()
                );
            }

            // 2. Client trickles and stops in the middle of a TLS record of a request, and the
            // server frees its batch slot when it times out.
            {
                let addr = start_tls_server(
                    ServerConfig {
                        address: "127.0.0.1:0".to_string(),
                        max_batches: 1,
                        timeout: Duration::from_millis(300),
                        idle_timeout: Some(Duration::from_secs(5)),
                        certificate: Some(cert_files("server.pem", "server.key")),
                        ..ServerConfig::default()
                    },
                    Registry::with_builtins(),
                    Duration::from_secs(5),
                    REFRESH_INTERVAL,
                );

                // 2a. Pre-Open: trickle an encrypted Open record one byte every 15 ms.
                {
                    let mut conn = raw_tls_connect(addr, &pem);
                    let mut plain = Vec::new();
                    encode_open(&cartpole_open_req(2), &mut plain).unwrap();
                    let mut session = conn.take_tls_for_test().unwrap();
                    let mut written = 0;
                    while written < plain.len() {
                        written += session.write_plaintext(&plain[written..]).unwrap();
                    }
                    let mut record = Vec::new();
                    while session.wants_write() {
                        session.write_tls(&mut record).unwrap();
                    }
                    assert!(record.len() > 60);

                    let start = Instant::now();
                    let mut closed = false;
                    // Write at most half the record slowly so the record never completes.
                    let half = &record[..record.len() / 2];
                    for &byte in half {
                        if conn.send(&[byte]).is_err() {
                            closed = true;
                            break;
                        }
                        thread::sleep(Duration::from_millis(15));
                    }
                    if !closed {
                        let mut body = Vec::new();
                        let res = conn.receive(ANY_KIND, None, &mut body);
                        assert!(matches!(
                            res,
                            Err(ReceiveError::Connection(ConnectionError::Lost(_)))
                        ));
                    }
                    assert!(
                        start.elapsed() < Duration::from_millis(1500),
                        "mid-record Open took too long: {:?}",
                        start.elapsed()
                    );
                }

                // 2b. Post-Open: send first decrypted byte to wake wait_for_message, then trickle
                // the middle of the next TLS record of a Step request faster than any read limit.
                {
                    const COUNT: usize = 32;
                    let mut conn = raw_tls_connect(addr, &pem);
                    let mut out = Vec::new();
                    let mut body = Vec::new();
                    encode_open(&cartpole_open_req(COUNT), &mut out).unwrap();
                    conn.send(&out).unwrap();
                    assert_eq!(
                        conn.receive(ANY_KIND, None, &mut body).unwrap(),
                        MessageKind::Opened
                    );

                    encode_step(Actions::Discrete(&[0; COUNT]), &mut out);
                    // Record 1: first byte of Step, so server leaves wait_for_message.
                    conn.send(&out[..1]).unwrap();
                    // Record 2: remaining bytes of Step, trickled slowly without finishing.
                    let mut session = conn.take_tls_for_test().unwrap();
                    session.write_plaintext(&out[1..]).unwrap();
                    let mut record = Vec::new();
                    while session.wants_write() {
                        session.write_tls(&mut record).unwrap();
                    }
                    assert!(record.len() > 100);
                    let start = Instant::now();
                    for &byte in &record[..record.len() / 2] {
                        if conn.send(&[byte]).is_err() {
                            break;
                        }
                        thread::sleep(Duration::from_millis(15));
                    }
                    let mut scratch = Vec::new();
                    assert!(matches!(
                        conn.receive(ANY_KIND, None, &mut scratch),
                        Err(ReceiveError::Connection(ConnectionError::Lost(_)))
                    ));
                    assert!(
                        start.elapsed() < Duration::from_millis(1500),
                        "mid-record Step took too long: {:?}",
                        start.elapsed()
                    );

                    // The single batch slot came back even while `conn` is still alive.
                    let mut healthy = retry_until(TEST_TIMEOUT, || {
                        connect_tls_cartpole(addr.to_string(), 2, pem.clone(), None)
                    });
                    healthy.reset(Some(2)).unwrap();
                    drop(conn);
                }
            }

            // 3. Handshake and Login share login_timeout, and Open gets a fresh timeout afterwards.
            {
                let addr = start_tls_server(
                    ServerConfig {
                        address: "127.0.0.1:0".to_string(),
                        timeout: Duration::from_secs(5),
                        users: Some(users_path),
                        certificate: Some(cert_files("server.pem", "server.key")),
                        ..without_log(ServerConfig::default())
                    },
                    Registry::with_builtins(),
                    Duration::from_millis(250),
                    REFRESH_INTERVAL,
                );

                // Waiting past login_timeout after handshake (before Login) closes the connection.
                let mut late_login = raw_tls_connect(addr, &pem);
                thread::sleep(Duration::from_millis(320));
                let mut out = Vec::new();
                encode_login(&token_text, &mut out);
                let _ = late_login.send(&out);
                let mut body = Vec::new();
                assert!(matches!(
                    late_login.receive(ANY_KIND, None, &mut body),
                    Err(ReceiveError::Connection(ConnectionError::Lost(_)))
                ));

                // Waiting past login_timeout AFTER Login (before Open) succeeds because Open has
                // its own timeout.
                let mut conn = raw_tls_connect(addr, &pem);
                encode_login(&token_text, &mut out);
                conn.send(&out).unwrap();
                assert_eq!(
                    conn.receive(ANY_KIND, None, &mut body).unwrap(),
                    MessageKind::LoggedIn
                );
                thread::sleep(Duration::from_millis(320));
                encode_open(&cartpole_open_req(2), &mut out).unwrap();
                conn.send(&out).unwrap();
                assert_eq!(
                    conn.receive(ANY_KIND, None, &mut body).unwrap(),
                    MessageKind::Opened
                );
            }
        }

        #[test]
        fn test_tls_idle_batch_ends_at_limit_and_reports_reason() {
            let pem = fs::read(fixture("server.pem")).unwrap();
            let addr = start_tls_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    max_batches: 1,
                    timeout: TEST_TIMEOUT,
                    idle_timeout: Some(Duration::from_millis(250)),
                    certificate: Some(cert_files("server.pem", "server.key")),
                    ..ServerConfig::default()
                },
                Registry::with_builtins(),
                LOGIN_TIMEOUT,
                REFRESH_INTERVAL,
            );

            let mut batch = connect_tls_cartpole(addr.to_string(), 2, pem.clone(), None).unwrap();
            batch.reset(Some(1)).unwrap();

            // Wait past the idle limit; the server frees its single batch slot even while the
            // client still holds the connection open.
            thread::sleep(Duration::from_millis(400));
            let mut replacement = retry_until(TEST_TIMEOUT, || {
                connect_tls_cartpole(addr.to_string(), 2, pem.clone(), None)
            });
            replacement.reset(Some(2)).unwrap();
            drop(replacement);

            // The idle batch learns why it was ended when it next tries to step.
            let err = batch.step(Actions::Discrete(&[0, 1])).unwrap_err();
            match &err {
                BatchError::Connection(ConnectionError::Refused { code, message }) => {
                    assert_eq!(*code, RefusalCode::Idle);
                    assert!(message.contains("idle limit"), "{message}");
                }
                other => panic!("expected Idle refusal over TLS, got {other:?}"),
            }
            assert_eq!(batch.reset(None), Err(err));

            // A large Step sent after idle timeout still recovers the waiting TLS Failed reply
            // even if writing the large Step fails with a broken socket.
            let mut registry = Registry::new();
            registry.add::<LargeIoConfig>().unwrap();
            let large_addr = start_tls_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    timeout: TEST_TIMEOUT,
                    idle_timeout: Some(Duration::from_millis(200)),
                    certificate: Some(cert_files("server.pem", "server.key")),
                    ..ServerConfig::default()
                },
                registry,
                LOGIN_TIMEOUT,
                REFRESH_INTERVAL,
            );
            const LARGE_COUNT: usize = 8_192;
            let spec = BatchSpec::new(LargeIoConfig {}, LARGE_COUNT);
            let remote_spec = spec.prepare_remote().unwrap();
            let cfg = RemoteConfig {
                timeout: TEST_TIMEOUT,
                tls: Tls::Certificate(pem),
                ..RemoteConfig::new(large_addr.to_string())
            };
            let mut large_batch =
                RemoteBatch::connect(&remote_spec, spec.count, spec.autoreset, &cfg).unwrap();
            large_batch.reset(Some(1)).unwrap();
            thread::sleep(Duration::from_millis(320));
            let large_actions = vec![0.0f32; LARGE_COUNT * LargeIoEnv::ACTION_DIM];
            let large_err = large_batch
                .step(Actions::Continuous(&large_actions))
                .unwrap_err();
            match &large_err {
                BatchError::Connection(ConnectionError::Refused { code, message }) => {
                    assert_eq!(*code, RefusalCode::Idle);
                    assert!(message.contains("idle limit"), "{message}");
                }
                other => panic!("expected Idle refusal on large TLS step, got {other:?}"),
            }
        }
    }

    #[cfg(feature = "tls")]
    mod user_limits_tests {
        use std::{
            fs,
            sync::{
                Condvar, Mutex,
                atomic::{AtomicU64, AtomicUsize, Ordering},
            },
        };

        use super::*;
        use crate::remote::{
            protocol::encode_login,
            users::{add_users, remove_user},
        };

        const MIB: u64 = 1024 * 1024;

        struct TempDir {
            path: PathBuf,
        }

        impl TempDir {
            fn new() -> Self {
                static COUNTER: AtomicU64 = AtomicU64::new(0);
                let id = COUNTER.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir().join(format!(
                    "rusty-gym-server-user-limits-test-{}-{id}",
                    std::process::id()
                ));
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

        fn start_users_server(
            config: ServerConfig,
            registry: Registry,
            login_timeout: Duration,
            refresh_interval: Duration,
        ) -> (SocketAddr, Arc<Users>, Arc<Lobby>) {
            let mut server = Server::bind(without_log(config), registry).unwrap();
            server.access.login_timeout = login_timeout;
            server.access.refresh_interval = refresh_interval;
            let addr = server.local_addr().unwrap();
            let users = Arc::clone(server.access.users.as_ref().unwrap());
            let lobby = Arc::clone(&server.lobby);
            thread::spawn(move || server.run());
            (addr, users, lobby)
        }

        fn connect_named_with_token(
            addr: SocketAddr,
            name: &str,
            count: usize,
            settings: Vec<(String, Value)>,
            token: &str,
        ) -> Result<RemoteBatch, ConnectionError> {
            let mut spec = BatchSpec::named(name, count);
            for (k, v) in settings {
                spec = spec.set(k, v);
            }
            let remote_spec = spec.prepare_remote().unwrap();
            let cfg = RemoteConfig {
                timeout: TEST_TIMEOUT,
                token: Some(Token::new(token).unwrap()),
                ..RemoteConfig::new(addr.to_string())
            };
            RemoteBatch::connect(&remote_spec, spec.count, spec.autoreset, &cfg)
        }

        fn connect_cartpole_with_token(
            addr: SocketAddr,
            count: usize,
            token: &str,
        ) -> Result<RemoteBatch, ConnectionError> {
            connect_named_with_token(addr, "CartPole", count, vec![], token)
        }

        fn raw_login(addr: SocketAddr, token: &str) -> Connection {
            let mut conn = raw_connect(addr);
            let mut out = Vec::new();
            let mut body = Vec::new();
            encode_login(token, &mut out);
            conn.send(&out).unwrap();
            assert_eq!(
                conn.receive(ANY_KIND, None, &mut body).unwrap(),
                MessageKind::LoggedIn
            );
            assert!(body.is_empty());
            conn
        }

        fn set_user_line_limits(path: &std::path::Path, user_name: &str, limits: &str) {
            let text = fs::read_to_string(path).unwrap();
            let mut out = String::new();
            for line in text.lines() {
                let mut parts = line.split_whitespace();
                if parts.next() == Some(user_name)
                    && let Some(hash) = parts.next()
                {
                    if limits.is_empty() {
                        out.push_str(&format!("{user_name} {hash}\n"));
                    } else {
                        out.push_str(&format!("{user_name} {hash} {limits}\n"));
                    }
                    continue;
                }
                out.push_str(line);
                out.push('\n');
            }
            fs::write(path, out).unwrap();
        }

        fn cartpole_memory_needed(count: usize) -> u64 {
            let prepared = Registry::with_builtins()
                .prepare_named("CartPole", &[])
                .unwrap();
            let shape = BatchShape::for_spaces(
                count,
                prepared.observation_space(),
                prepared.action_space(),
            )
            .unwrap();
            batch_memory_needed(&*prepared, &shape)
        }

        #[test]
        fn test_user_connection_batch_and_memory_limits_isolate_users() {
            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            let created =
                add_users(&users_path, &["alice".to_string(), "bob".to_string()]).unwrap();
            let alice_token = created[0].1.clone();
            let bob_token = created[1].1.clone();
            set_user_line_limits(&users_path, "alice", "batches=1 memory-mib=1");
            set_user_line_limits(&users_path, "bob", "batches=2 memory-mib=8");

            let (addr, users, _) = start_users_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    max_batches: 8,
                    max_connections: 16,
                    max_memory: 32 * MIB,
                    timeout: TEST_TIMEOUT,
                    users: Some(users_path.clone()),
                    ..without_log(ServerConfig::default())
                },
                Registry::with_builtins(),
                LOGIN_TIMEOUT,
                Duration::from_secs(60),
            );

            // 1. Alice's batch limit of 1 refuses her 2nd batch while bob opens 2 and steps both.
            let mut alice_batch = connect_cartpole_with_token(addr, 2, &alice_token).unwrap();
            alice_batch.reset(Some(1)).unwrap();
            match connect_cartpole_with_token(addr, 2, &alice_token)
                .err()
                .unwrap()
            {
                ConnectionError::Refused { code, message } => {
                    assert_eq!(code, RefusalCode::UserLimit);
                    assert!(message.contains("batches"), "{message}");
                    assert!(message.contains('1'), "{message}");
                }
                other => panic!("expected UserLimit for batches, got {other:?}"),
            }

            let mut bob_a = connect_cartpole_with_token(addr, 2, &bob_token).unwrap();
            let mut bob_b = connect_cartpole_with_token(addr, 2, &bob_token).unwrap();
            bob_a.reset(Some(2)).unwrap();
            bob_b.reset(Some(3)).unwrap();
            bob_a.step(Actions::Discrete(&[0, 1])).unwrap();
            bob_b.step(Actions::Discrete(&[1, 0])).unwrap();

            // 2. Alice's connection limit is batches + 4 = 5: 1 open batch + 4 extra connections
            // succeed, 6th gets UserLimit while bob still connects and lists.
            let mut alice_conns = Vec::new();
            for _ in 0..4 {
                alice_conns.push(raw_login(addr, &alice_token));
            }
            {
                let mut extra = raw_connect(addr);
                let mut out = Vec::new();
                encode_login(&alice_token, &mut out);
                extra.send(&out).unwrap();
                let refusal = expect_refusal_and_close(&mut extra, None, RefusalCode::UserLimit);
                assert!(
                    refusal.message.contains("connections"),
                    "{}",
                    refusal.message
                );
                assert!(refusal.message.contains('5'), "{}", refusal.message);
            }
            let bob_cfg = RemoteConfig {
                timeout: TEST_TIMEOUT,
                token: Some(Token::new(&bob_token).unwrap()),
                ..RemoteConfig::new(addr.to_string())
            };
            assert!(!list_environments(&bob_cfg).unwrap().is_empty());

            // Dropping one of alice's connections frees a connection place.
            alice_conns.pop();
            let _replacement = retry_until(TEST_TIMEOUT, || {
                let mut conn = raw_connect(addr);
                let mut out = Vec::new();
                let mut body = Vec::new();
                encode_login(&alice_token, &mut out);
                conn.send(&out).map_err(|e| format!("{e:?}"))?;
                match conn.receive(ANY_KIND, None, &mut body) {
                    Ok(MessageKind::LoggedIn) => Ok(conn),
                    other => Err(format!("{other:?}")),
                }
            });
            drop(_replacement);
            alice_conns.clear();
            drop(alice_batch);
            drop(bob_a);
            drop(bob_b);

            // 3. Batch that could never fit in alice's memory gets UserLimit naming memory, limit
            // and what the batch needs.
            let over_1mib_count = 6_000;
            let over_1mib_needed = cartpole_memory_needed(over_1mib_count);
            assert!(over_1mib_needed > MIB && over_1mib_needed < 32 * MIB);
            let (code, message) = retry_until(TEST_TIMEOUT, || {
                match connect_cartpole_with_token(addr, over_1mib_count, &alice_token) {
                    Err(ConnectionError::Refused { code, message })
                        if message.contains("memory") =>
                    {
                        Ok((code, message))
                    }
                    Ok(_) => Err("unexpectedly opened".to_string()),
                    Err(err) => Err(format!("{err:?}")),
                }
            });
            assert_eq!(code, RefusalCode::UserLimit);
            assert!(message.contains(&MIB.to_string()), "{message}");
            assert!(message.contains(&over_1mib_needed.to_string()), "{message}");

            // 4. Batch that fits once in alice's memory, and a second that does not fit now.
            set_user_line_limits(&users_path, "alice", "batches=2 memory-mib=1");
            users.refresh(&Log::OFF);
            users.refresh(&Log::OFF);

            let half_plus_count = 2_500;
            let half_plus_needed = cartpole_memory_needed(half_plus_count);
            assert!(half_plus_needed <= MIB && half_plus_needed * 2 > MIB);
            let mut alice_big =
                connect_cartpole_with_token(addr, half_plus_count, &alice_token).unwrap();
            alice_big.reset(Some(4)).unwrap();

            match connect_cartpole_with_token(addr, half_plus_count, &alice_token)
                .err()
                .unwrap()
            {
                ConnectionError::Refused { code, message } => {
                    assert_eq!(code, RefusalCode::UserLimit);
                    assert!(message.contains("memory"), "{message}");
                    assert!(message.contains(&MIB.to_string()), "{message}");
                    assert!(message.contains(&half_plus_needed.to_string()), "{message}");
                }
                other => panic!("expected UserLimit for memory, got {other:?}"),
            }
            // Bob still opens and steps the same size batch.
            let mut bob_big =
                connect_cartpole_with_token(addr, half_plus_count, &bob_token).unwrap();
            bob_big.reset(Some(5)).unwrap();
            drop(alice_big);
            drop(bob_big);

            // 5. BatchTooLarge for the server's own limits is checked before UserLimit, and the
            // server's own connection limit returns ServerFull after login.
            let small_server_path = dir.file("small_users.txt");
            let small_alice = add_users(&small_server_path, &["alice".to_string()]).unwrap()[0]
                .1
                .clone();
            set_user_line_limits(&small_server_path, "alice", "batches=2 memory-mib=1");
            let (small_addr, _, _) = start_users_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    max_connections: 2,
                    max_memory: 2 * MIB,
                    timeout: TEST_TIMEOUT,
                    users: Some(small_server_path),
                    ..without_log(ServerConfig::default())
                },
                Registry::with_builtins(),
                LOGIN_TIMEOUT,
                Duration::from_secs(60),
            );
            let over_server_count = 12_000;
            assert!(cartpole_memory_needed(over_server_count) > 2 * MIB);
            assert!(matches!(
                connect_cartpole_with_token(small_addr, over_server_count, &small_alice).err(),
                Some(ConnectionError::Refused {
                    code: RefusalCode::BatchTooLarge,
                    ..
                })
            ));

            let _c1 = raw_login(small_addr, &small_alice);
            let _c2 = raw_login(small_addr, &small_alice);
            let mut c3 = raw_connect(small_addr);
            let mut out = Vec::new();
            encode_login(&small_alice, &mut out);
            c3.send(&out).unwrap();
            let refusal = expect_refusal_and_close(&mut c3, None, RefusalCode::ServerFull);
            assert!(
                refusal.message.contains("connections"),
                "{}",
                refusal.message
            );
            assert!(refusal.message.contains('2'), "{}", refusal.message);
        }

        // Environment whose second `build()` call panics, exercising panic unwinding inside
        // `prepared.build` while the user's step gate, batch, memory and connection guards are
        // all held.
        static BUILD_PANIC_CALLS: AtomicUsize = AtomicUsize::new(0);

        settings! {
            #[derive(Copy)]
            struct BuildPanicConfig {}
        }

        struct BuildPanicEnv;

        impl BuildPanicEnv {
            const OBS_BYTES: usize = 90_000;
        }

        impl Environment for BuildPanicEnv {
            type Action = Discrete;
            type Observation = Array<u8>;

            fn action_space(&self) -> ActionSpace {
                ActionSpace::Discrete(2)
            }

            fn observation_space(&self) -> ObservationSpace {
                ObservationSpace::single(
                    "pixels",
                    Space::Byte {
                        shape: vec![Self::OBS_BYTES],
                        low: vec![0],
                        high: vec![255],
                    },
                )
            }

            fn reset_into(&mut self, _seed: Option<u64>, obs: &mut [u8]) {
                obs.fill(0);
            }

            fn step_into(
                &mut self,
                _action: u32,
                obs: &mut [u8],
            ) -> Result<StepOutcome, StepError> {
                obs.fill(0);
                Ok(StepOutcome {
                    reward: 0.0,
                    terminated: false,
                    truncated: false,
                })
            }
        }

        impl EnvConfig for BuildPanicConfig {
            const NAME: &'static str = "BuildPanic";
            const VERSION: u32 = 1;
            type Env = BuildPanicEnv;

            fn build(&self) -> Result<Self::Env, SettingError> {
                if BUILD_PANIC_CALLS.fetch_add(1, Ordering::SeqCst) >= 1 {
                    panic!("intentional panic while building batch");
                }
                Ok(BuildPanicEnv)
            }
        }

        settings! {
            #[derive(Copy)]
            struct HeavyStepPanicConfig {}
        }

        struct HeavyStepPanicEnv;

        impl HeavyStepPanicEnv {
            const OBS_BYTES: usize = 180_000;
        }

        impl Environment for HeavyStepPanicEnv {
            type Action = Discrete;
            type Observation = Array<u8>;

            fn action_space(&self) -> ActionSpace {
                ActionSpace::Discrete(2)
            }

            fn observation_space(&self) -> ObservationSpace {
                ObservationSpace::single(
                    "pixels",
                    Space::Byte {
                        shape: vec![Self::OBS_BYTES],
                        low: vec![0],
                        high: vec![255],
                    },
                )
            }

            fn reset_into(&mut self, _seed: Option<u64>, obs: &mut [u8]) {
                obs.fill(0);
            }

            fn step_into(
                &mut self,
                _action: u32,
                _obs: &mut [u8],
            ) -> Result<StepOutcome, StepError> {
                panic!("intentional panic while stepping batch");
            }
        }

        impl EnvConfig for HeavyStepPanicConfig {
            const NAME: &'static str = "HeavyStepPanic";
            const VERSION: u32 = 1;
            type Env = HeavyStepPanicEnv;

            fn build(&self) -> Result<Self::Env, SettingError> {
                Ok(HeavyStepPanicEnv)
            }
        }

        #[test]
        fn test_user_resources_return_on_close_panic_idle_and_withdrawal() {
            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            let created = add_users(&users_path, &["alice".to_string()]).unwrap();
            let alice_token = created[0].1.clone();
            set_user_line_limits(
                &users_path,
                "alice",
                "batches=1 memory-mib=1 steps-at-once=1",
            );

            let mut registry = Registry::with_builtins();
            registry.add::<BuildPanicConfig>().unwrap();
            registry.add::<HeavyStepPanicConfig>().unwrap();

            // CartPole count whose footprint takes more than half of 1 MiB, so any leaked byte
            // prevents opening a replacement.
            let heavy_count = 2_500;
            let heavy_needed = cartpole_memory_needed(heavy_count);
            assert!(heavy_needed <= MIB && heavy_needed * 2 > MIB);

            let (addr, users, _) = start_users_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    max_batches: 2,
                    max_connections: 10,
                    max_memory: 2 * MIB,
                    timeout: TEST_TIMEOUT,
                    idle_timeout: Some(Duration::from_millis(250)),
                    users: Some(users_path.clone()),
                    ..without_log(ServerConfig::default())
                },
                registry,
                LOGIN_TIMEOUT,
                Duration::from_secs(60),
            );
            let alice_user = users.find(&alice_token).unwrap();

            // Hold 4 extra connections so the 5th connection exercises alice's connection limit too.
            let _extra_conns: Vec<_> = (0..4).map(|_| raw_login(addr, &alice_token)).collect();

            // 1. Closing a batch returns connection, batch, memory and step pass.
            let mut batch = connect_cartpole_with_token(addr, heavy_count, &alice_token).unwrap();
            batch.reset(Some(1)).unwrap();
            batch
                .step(Actions::Discrete(&vec![0u32; heavy_count]))
                .unwrap();
            drop(batch);

            let mut after_close = retry_until(TEST_TIMEOUT, || {
                connect_cartpole_with_token(addr, heavy_count, &alice_token)
            });
            after_close.reset(Some(2)).unwrap();
            drop(after_close);

            // 2. Panicking while building a batch returns every place, byte and step pass.
            BUILD_PANIC_CALLS.store(0, Ordering::SeqCst);
            let build_err = retry_until(TEST_TIMEOUT, || {
                BUILD_PANIC_CALLS.store(0, Ordering::SeqCst);
                match connect_named_with_token(addr, "BuildPanic", 2, vec![], &alice_token) {
                    Err(ConnectionError::Lost(kind)) => Ok(kind),
                    Ok(_) => Err("unexpectedly opened".to_string()),
                    Err(err) => Err(format!("{err:?}")),
                }
            });
            assert_ne!(build_err, io::ErrorKind::Other);

            let mut after_build_panic = retry_until(TEST_TIMEOUT, || {
                connect_cartpole_with_token(addr, heavy_count, &alice_token)
            });
            after_build_panic.reset(Some(3)).unwrap();
            after_build_panic
                .step(Actions::Discrete(&vec![0u32; heavy_count]))
                .unwrap();
            drop(after_build_panic);

            // 3. Panicking while stepping returns every place, byte and step pass.
            let mut step_panic = retry_until(TEST_TIMEOUT, || {
                connect_named_with_token(addr, "HeavyStepPanic", 1, vec![], &alice_token)
            });
            assert!(matches!(
                step_panic.step(Actions::Discrete(&[0])).err(),
                Some(BatchError::Connection(ConnectionError::Lost(_)))
            ));
            drop(step_panic);

            let mut after_step_panic = retry_until(TEST_TIMEOUT, || {
                connect_cartpole_with_token(addr, heavy_count, &alice_token)
            });
            after_step_panic.reset(Some(4)).unwrap();
            after_step_panic
                .step(Actions::Discrete(&vec![0u32; heavy_count]))
                .unwrap();

            // 4. Idle timeout returns every place, byte and step pass while client is still open.
            let mut after_idle = retry_until(TEST_TIMEOUT, || {
                connect_cartpole_with_token(addr, heavy_count, &alice_token)
            });
            after_idle.reset(Some(5)).unwrap();
            after_idle
                .step(Actions::Discrete(&vec![0u32; heavy_count]))
                .unwrap();
            assert!(matches!(
                after_step_panic
                    .step(Actions::Discrete(&vec![0u32; heavy_count]))
                    .err(),
                Some(BatchError::Connection(ConnectionError::Refused {
                    code: RefusalCode::Idle,
                    ..
                }))
            ));
            drop(after_step_panic);
            drop(after_idle);
            drop(_extra_conns);

            // Confirm alice's budgets are completely back to zero before testing withdrawal.
            retry_until(TEST_TIMEOUT, || {
                if alice_user.budgets().connections().in_use() == 0
                    && alice_user.budgets().batches().in_use() == 0
                    && alice_user.budgets().memory().in_use() == 0
                    && alice_user.budgets().steps().active() == 0
                {
                    Ok(())
                } else {
                    Err("waiting for alice budgets to drain")
                }
            });

            // 5. Withdrawal returns both the user's and the server's places, bytes and step pass.
            let withdraw_path = dir.file("withdraw.txt");
            let created =
                add_users(&withdraw_path, &["alice".to_string(), "bob".to_string()]).unwrap();
            let w_alice = created[0].1.clone();
            let w_bob = created[1].1.clone();
            let (w_addr, w_users, _) = start_users_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    max_batches: 1,
                    max_connections: 1,
                    max_memory: heavy_needed,
                    timeout: TEST_TIMEOUT,
                    users: Some(withdraw_path.clone()),
                    ..without_log(ServerConfig::default())
                },
                Registry::with_builtins(),
                LOGIN_TIMEOUT,
                Duration::from_millis(25),
            );
            let old_alice = w_users.find(&w_alice).unwrap();
            let mut alice_w = connect_cartpole_with_token(w_addr, heavy_count, &w_alice).unwrap();
            alice_w.reset(Some(6)).unwrap();

            remove_user(&withdraw_path, "alice").unwrap();
            let mut bob_w = retry_until(TEST_TIMEOUT, || {
                connect_cartpole_with_token(w_addr, heavy_count, &w_bob)
            });
            bob_w.reset(Some(7)).unwrap();
            bob_w
                .step(Actions::Discrete(&vec![0u32; heavy_count]))
                .unwrap();

            assert_eq!(old_alice.budgets().connections().in_use(), 0);
            assert_eq!(old_alice.budgets().batches().in_use(), 0);
            assert_eq!(old_alice.budgets().memory().in_use(), 0);
            assert_eq!(old_alice.budgets().steps().active(), 0);
            assert!(matches!(
                alice_w
                    .step(Actions::Discrete(&vec![0u32; heavy_count]))
                    .err(),
                Some(BatchError::Connection(ConnectionError::Refused {
                    code: RefusalCode::LoginRefused,
                    ..
                }))
            ));
            drop(alice_w);
            drop(bob_w);
        }

        #[test]
        fn test_lobby_isolates_logged_in_users_and_reclaims_timed_out_strangers() {
            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            let created =
                add_users(&users_path, &["alice".to_string(), "bob".to_string()]).unwrap();
            let alice_token = created[0].1.clone();
            let bob_token = created[1].1.clone();

            let (addr, _, lobby) = start_users_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    timeout: TEST_TIMEOUT,
                    users: Some(users_path.clone()),
                    ..without_log(ServerConfig::default())
                },
                Registry::with_builtins(),
                LOGIN_TIMEOUT,
                Duration::from_secs(60),
            );

            // Alice already has an open batch and a logged-in connection before the lobby fills.
            let mut alice_open = connect_cartpole_with_token(addr, 2, &alice_token).unwrap();
            alice_open.reset(Some(1)).unwrap();
            let mut alice_logged_in = raw_login(addr, &alice_token);

            // 64 silent strangers from 127.0.0.1 fill the whole lobby (loopback is exempt from 8).
            let mut strangers: Vec<TcpStream> =
                (0..64).map(|_| TcpStream::connect(addr).unwrap()).collect();
            retry_until(TEST_TIMEOUT, || {
                if lobby.total() == 64 {
                    Ok(())
                } else {
                    Err(format!("lobby total = {}", lobby.total()))
                }
            });

            // A 65th connection is closed at once.
            {
                let mut overflow = raw_connect(addr);
                let mut body = Vec::new();
                assert!(matches!(
                    overflow.receive(ANY_KIND, None, &mut body),
                    Err(ReceiveError::Connection(ConnectionError::Lost(_)))
                ));
            }

            // While the lobby is full, alice keeps stepping AND opens a batch on her already
            // logged-in connection.
            alice_open.step(Actions::Discrete(&[0, 1])).unwrap();
            {
                let mut out = Vec::new();
                let mut body = Vec::new();
                encode_open(&cartpole_open_req(2), &mut out).unwrap();
                alice_logged_in.send(&out).unwrap();
                assert_eq!(
                    alice_logged_in.receive(ANY_KIND, None, &mut body).unwrap(),
                    MessageKind::Opened
                );
                let opened = decode_opened(&body).unwrap();
                let shape =
                    BatchShape::for_spaces(2, &opened.observation_space, &opened.action_space)
                        .unwrap();
                encode_reset(Some(2), &mut out);
                alice_logged_in.send(&out).unwrap();
                assert_eq!(
                    alice_logged_in
                        .receive(ANY_KIND, Some(&shape), &mut body)
                        .unwrap(),
                    MessageKind::Observations
                );
            }

            // Once a stranger leaves, bob can log in and step.
            strangers.pop();
            let mut bob = retry_until(TEST_TIMEOUT, || {
                connect_cartpole_with_token(addr, 2, &bob_token)
            });
            bob.reset(Some(3)).unwrap();
            bob.step(Actions::Discrete(&[1, 0])).unwrap();

            // Logging in on a lobby connection frees its lobby place immediately.
            let logging_in_stream = TcpStream::connect(addr).unwrap();
            retry_until(TEST_TIMEOUT, || {
                if lobby.total() == 64 {
                    Ok(())
                } else {
                    Err(format!("lobby total = {}", lobby.total()))
                }
            });
            let mut conn = Connection::new(logging_in_stream, TEST_TIMEOUT).unwrap();
            let mut out = Vec::new();
            let mut body = Vec::new();
            encode_login(&bob_token, &mut out);
            conn.send(&out).unwrap();
            assert_eq!(
                conn.receive(ANY_KIND, None, &mut body).unwrap(),
                MessageKind::LoggedIn
            );
            let _after_login = retry_until(TEST_TIMEOUT, || {
                connect_cartpole_with_token(addr, 2, &alice_token)
            });
            drop(strangers);

            // Slow strangers lose their lobby places when `login_timeout` runs out.
            let (timed_addr, _, timed_lobby) = start_users_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    timeout: TEST_TIMEOUT,
                    users: Some(users_path),
                    ..without_log(ServerConfig::default())
                },
                Registry::with_builtins(),
                Duration::from_millis(200),
                Duration::from_secs(60),
            );
            let _slow_strangers: Vec<TcpStream> = (0..64)
                .map(|_| TcpStream::connect(timed_addr).unwrap())
                .collect();
            retry_until(TEST_TIMEOUT, || {
                if timed_lobby.total() == 64 {
                    Ok(())
                } else {
                    Err(format!("timed lobby total = {}", timed_lobby.total()))
                }
            });
            let mut alice_after_timeout = retry_until(Duration::from_secs(2), || {
                connect_cartpole_with_token(timed_addr, 2, &alice_token)
            });
            alice_after_timeout.reset(Some(4)).unwrap();
        }

        #[test]
        fn test_live_limit_changes_raise_and_lower() {
            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            let alice_token = add_users(&users_path, &["alice".to_string()]).unwrap()[0]
                .1
                .clone();
            let alice_line = fs::read_to_string(&users_path).unwrap();
            fs::write(
                &users_path,
                format!("* batches=1 memory-mib=1 steps-at-once=1\n{alice_line}"),
            )
            .unwrap();

            let count = 2_500;
            let needed = cartpole_memory_needed(count);
            assert!(needed <= MIB && needed * 2 > MIB);

            let (addr, users, _) = start_users_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    timeout: TEST_TIMEOUT,
                    users: Some(users_path.clone()),
                    ..without_log(ServerConfig::default())
                },
                Registry::with_builtins(),
                LOGIN_TIMEOUT,
                Duration::from_secs(60),
            );

            let mut first = connect_cartpole_with_token(addr, count, &alice_token).unwrap();
            first.reset(Some(1)).unwrap();
            assert!(matches!(
                connect_cartpole_with_token(addr, count, &alice_token).err(),
                Some(ConnectionError::Refused {
                    code: RefusalCode::UserLimit,
                    ..
                })
            ));

            // Raise limits through `*` while the server runs.
            fs::write(
                &users_path,
                format!("* batches=2 memory-mib=2 steps-at-once=2\n{alice_line}"),
            )
            .unwrap();
            users.refresh(&Log::OFF);
            users.refresh(&Log::OFF);

            let mut second = connect_cartpole_with_token(addr, count, &alice_token).unwrap();
            second.reset(Some(2)).unwrap();

            // Lower limits below what is in use: both open batches carry on, new ones are refused.
            fs::write(
                &users_path,
                format!("* batches=1 memory-mib=1 steps-at-once=1\n{alice_line}"),
            )
            .unwrap();
            users.refresh(&Log::OFF);
            users.refresh(&Log::OFF);

            first.step(Actions::Discrete(&vec![0u32; count])).unwrap();
            second.step(Actions::Discrete(&vec![1u32; count])).unwrap();
            match connect_cartpole_with_token(addr, count, &alice_token)
                .err()
                .unwrap()
            {
                ConnectionError::Refused { code, message } => {
                    assert_eq!(code, RefusalCode::UserLimit);
                    assert!(message.contains("batches"), "{message}");
                    assert!(message.contains('1'), "{message}");
                }
                other => panic!("expected UserLimit after lowering, got {other:?}"),
            }

            // Dropping one batch still leaves 1 in use (at the limit of 1).
            drop(second);
            retry_until(TEST_TIMEOUT, || {
                if users
                    .find(&alice_token)
                    .unwrap()
                    .budgets()
                    .batches()
                    .in_use()
                    == 1
                {
                    Ok(())
                } else {
                    Err("waiting for second batch to close")
                }
            });
            assert!(matches!(
                connect_cartpole_with_token(addr, count, &alice_token).err(),
                Some(ConnectionError::Refused {
                    code: RefusalCode::UserLimit,
                    ..
                })
            ));

            // Dropping the remaining batch allows opening one again.
            drop(first);
            let mut replacement = retry_until(TEST_TIMEOUT, || {
                connect_cartpole_with_token(addr, count, &alice_token)
            });
            replacement.reset(Some(3)).unwrap();
        }

        // Shared probe used to test that two steps of one user never overlap when steps-at-once=1.
        struct StepProbe {
            in_step: AtomicUsize,
            peak: AtomicUsize,
            entered_total: AtomicUsize,
            gate: Mutex<(bool, bool)>,
            cond: Condvar,
        }

        static STEP_PROBE: std::sync::LazyLock<StepProbe> =
            std::sync::LazyLock::new(|| StepProbe {
                in_step: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
                entered_total: AtomicUsize::new(0),
                gate: Mutex::new((false, false)),
                cond: Condvar::new(),
            });

        settings! {
            #[derive(Copy)]
            struct TrackedStepConfig {
                pub hold: bool = false,
                pub track: bool = false,
            }
        }

        struct TrackedStepEnv {
            hold: bool,
            track: bool,
        }

        impl Environment for TrackedStepEnv {
            type Action = Discrete;
            type Observation = Discrete;

            fn action_space(&self) -> ActionSpace {
                ActionSpace::Discrete(2)
            }

            fn observation_space(&self) -> ObservationSpace {
                ObservationSpace::single("state", Space::Discrete(2))
            }

            fn reset_into(&mut self, _seed: Option<u64>, state: &mut u32) {
                *state = 0;
            }

            fn step_into(&mut self, _: u32, state: &mut u32) -> Result<StepOutcome, StepError> {
                if self.track {
                    let now = STEP_PROBE.in_step.fetch_add(1, Ordering::SeqCst) + 1;
                    STEP_PROBE.peak.fetch_max(now, Ordering::SeqCst);
                    STEP_PROBE.entered_total.fetch_add(1, Ordering::SeqCst);
                }
                if self.hold {
                    let mut state_guard = STEP_PROBE.gate.lock().unwrap();
                    state_guard.0 = true;
                    STEP_PROBE.cond.notify_all();
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while !state_guard.1 {
                        let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                            break;
                        };
                        let (guard, _) = STEP_PROBE.cond.wait_timeout(state_guard, left).unwrap();
                        state_guard = guard;
                    }
                }
                if self.track {
                    STEP_PROBE.in_step.fetch_sub(1, Ordering::SeqCst);
                }
                *state = 1;
                Ok(StepOutcome {
                    reward: 1.0,
                    terminated: false,
                    truncated: false,
                })
            }
        }

        impl EnvConfig for TrackedStepConfig {
            const NAME: &'static str = "TrackedStep";
            const VERSION: u32 = 1;
            type Env = TrackedStepEnv;

            fn build(&self) -> Result<Self::Env, SettingError> {
                Ok(TrackedStepEnv {
                    hold: self.hold,
                    track: self.track,
                })
            }
        }

        // Large-reply environment used to block a non-reading client in `conn.send`.
        static BIG_REPLY_STEPS: AtomicUsize = AtomicUsize::new(0);

        settings! {
            #[derive(Copy)]
            struct BigReplyConfig {}
        }

        struct BigReplyEnv;

        impl BigReplyEnv {
            const OBS_BYTES: usize = 512 * 1024;
        }

        impl Environment for BigReplyEnv {
            type Action = Discrete;
            type Observation = Array<u8>;

            fn action_space(&self) -> ActionSpace {
                ActionSpace::Discrete(2)
            }

            fn observation_space(&self) -> ObservationSpace {
                ObservationSpace::single(
                    "pixels",
                    Space::Byte {
                        shape: vec![Self::OBS_BYTES],
                        low: vec![0],
                        high: vec![255],
                    },
                )
            }

            fn reset_into(&mut self, _seed: Option<u64>, obs: &mut [u8]) {
                obs.fill(0);
            }

            fn step_into(
                &mut self,
                _action: u32,
                obs: &mut [u8],
            ) -> Result<StepOutcome, StepError> {
                BIG_REPLY_STEPS.fetch_add(1, Ordering::SeqCst);
                obs.fill(1);
                Ok(StepOutcome {
                    reward: 1.0,
                    terminated: true,
                    truncated: false,
                })
            }
        }

        impl EnvConfig for BigReplyConfig {
            const NAME: &'static str = "BigReply";
            const VERSION: u32 = 1;
            type Env = BigReplyEnv;

            fn build(&self) -> Result<Self::Env, SettingError> {
                Ok(BigReplyEnv)
            }
        }

        #[test]
        fn test_step_gate_serialises_one_user_and_releases_before_sending() {
            STEP_PROBE.in_step.store(0, Ordering::SeqCst);
            STEP_PROBE.peak.store(0, Ordering::SeqCst);
            STEP_PROBE.entered_total.store(0, Ordering::SeqCst);
            *STEP_PROBE.gate.lock().unwrap() = (false, false);
            BIG_REPLY_STEPS.store(0, Ordering::SeqCst);

            let dir = TempDir::new();
            let users_path = dir.file("users.txt");
            let created =
                add_users(&users_path, &["alice".to_string(), "bob".to_string()]).unwrap();
            let alice_token = created[0].1.clone();
            let bob_token = created[1].1.clone();
            set_user_line_limits(
                &users_path,
                "alice",
                "batches=3 memory-mib=16 steps-at-once=1",
            );
            set_user_line_limits(
                &users_path,
                "bob",
                "batches=2 memory-mib=16 steps-at-once=1",
            );

            let mut registry = Registry::with_builtins();
            registry.add::<TrackedStepConfig>().unwrap();
            registry.add::<BigReplyConfig>().unwrap();

            let (addr, _, _) = start_users_server(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    timeout: TEST_TIMEOUT,
                    users: Some(users_path),
                    ..without_log(ServerConfig::default())
                },
                registry,
                LOGIN_TIMEOUT,
                Duration::from_secs(60),
            );

            // Part 1: Two batches of alice never step at the same time, while bob steps freely.
            let mut alice_one = connect_named_with_token(
                addr,
                "TrackedStep",
                1,
                vec![
                    ("hold".to_string(), Value::Flag(true)),
                    ("track".to_string(), Value::Flag(true)),
                ],
                &alice_token,
            )
            .unwrap();
            let mut alice_two = connect_named_with_token(
                addr,
                "TrackedStep",
                1,
                vec![
                    ("hold".to_string(), Value::Flag(false)),
                    ("track".to_string(), Value::Flag(true)),
                ],
                &alice_token,
            )
            .unwrap();
            let mut bob_batch =
                connect_named_with_token(addr, "TrackedStep", 1, vec![], &bob_token).unwrap();
            alice_one.reset(Some(1)).unwrap();
            alice_two.reset(Some(2)).unwrap();
            bob_batch.reset(Some(3)).unwrap();

            let t1 = thread::spawn(move || {
                alice_one.step(Actions::Discrete(&[0])).unwrap();
            });
            {
                let mut guard = STEP_PROBE.gate.lock().unwrap();
                let deadline = Instant::now() + TEST_TIMEOUT;
                while !guard.0 {
                    let left = deadline.saturating_duration_since(Instant::now());
                    assert!(!left.is_zero(), "batch 1 never entered step_into");
                    let (g, _) = STEP_PROBE.cond.wait_timeout(guard, left).unwrap();
                    guard = g;
                }
            }

            let t2 = thread::spawn(move || {
                alice_two.step(Actions::Discrete(&[0])).unwrap();
            });

            // Building a batch needs a pass too.
            let token = alice_token.clone();
            let t3 = thread::spawn(move || {
                connect_cartpole_with_token(addr, 2, &token).unwrap();
            });

            // Bob is unaffected by alice's step gate.
            bob_batch.step(Actions::Discrete(&[0])).unwrap();
            // Give alice's second batch time to reach the gate and verify it stays blocked.
            thread::sleep(Duration::from_millis(50));
            assert_eq!(STEP_PROBE.entered_total.load(Ordering::SeqCst), 1);
            assert!(!t3.is_finished());

            {
                let mut guard = STEP_PROBE.gate.lock().unwrap();
                guard.1 = true;
                STEP_PROBE.cond.notify_all();
            }
            t1.join().unwrap();
            t2.join().unwrap();
            t3.join().unwrap();
            assert_eq!(STEP_PROBE.peak.load(Ordering::SeqCst), 1);
            assert_eq!(STEP_PROBE.entered_total.load(Ordering::SeqCst), 2);
            drop(bob_batch);

            // Part 2: A client that stops reading replies blocks in `conn.send` without holding
            // alice's step gate, so alice's other batch still steps immediately.
            let raw_stream = TcpStream::connect(addr).unwrap();
            let _ = SockRef::from(&raw_stream).set_recv_buffer_size(4096);
            let mut stalled_client = Connection::new(raw_stream, TEST_TIMEOUT).unwrap();
            let mut out = Vec::new();
            let mut body = Vec::new();
            encode_login(&alice_token, &mut out);
            stalled_client.send(&out).unwrap();
            assert_eq!(
                stalled_client.receive(ANY_KIND, None, &mut body).unwrap(),
                MessageKind::LoggedIn
            );
            encode_open(
                &OpenRequest {
                    name: "BigReply".to_string(),
                    env_version: Some(1),
                    settings: vec![],
                    count: 1,
                    autoreset: Autoreset::SameStep,
                },
                &mut out,
            )
            .unwrap();
            stalled_client.send(&out).unwrap();
            assert_eq!(
                stalled_client.receive(ANY_KIND, None, &mut body).unwrap(),
                MessageKind::Opened
            );

            // Pipeline 32 steps (~32 MiB of replies) and read nothing so the server blocks sending.
            let mut pipelined = Vec::new();
            let mut one_step = Vec::new();
            encode_step(Actions::Discrete(&[0]), &mut one_step);
            for _ in 0..32 {
                pipelined.extend_from_slice(&one_step);
            }
            stalled_client.send(&pipelined).unwrap();

            retry_until(TEST_TIMEOUT, || {
                if BIG_REPLY_STEPS.load(Ordering::SeqCst) >= 1 {
                    Ok(())
                } else {
                    Err("waiting for first BigReply step")
                }
            });
            assert!(
                BIG_REPLY_STEPS.load(Ordering::SeqCst) < 32,
                "stalled client drained all 32 MiB without blocking"
            );

            // Alice's second batch steps immediately even though the first is blocked sending.
            let mut other_batch = connect_cartpole_with_token(addr, 2, &alice_token).unwrap();
            let start = Instant::now();
            other_batch.reset(Some(9)).unwrap();
            for _ in 0..5 {
                other_batch.step(Actions::Discrete(&[0, 1])).unwrap();
            }
            assert!(
                start.elapsed() < Duration::from_secs(1),
                "other batch was held up by non-reading client: {:?}",
                start.elapsed()
            );
            assert!(
                BIG_REPLY_STEPS.load(Ordering::SeqCst) < 32,
                "stalled client should still be blocked in send"
            );
            drop(stalled_client);
            drop(other_batch);
        }
    }

    mod log_tests {
        use std::sync::mpsc::{Receiver, Sender, channel};

        use super::*;
        use crate::remote::{log::Sink, protocol::encode_login};

        /// Passes every line to the test, without its time.
        struct Lines(Sender<String>);

        impl Sink for Lines {
            fn write(&mut self, line: &str) -> io::Result<()> {
                let (_time, line) = line.trim_end_matches('\n').split_once(' ').unwrap();
                let _ = self.0.send(line.to_string());
                Ok(())
            }
        }

        struct Seen {
            lines: Receiver<String>,
            all: Vec<String>,
        }

        impl Seen {
            /// Waits for a line that contains `text`, and keeps every line on the way.
            fn wait_for(&mut self, text: &str) -> &str {
                loop {
                    let line = self.lines.recv_timeout(TEST_TIMEOUT);
                    let line =
                        line.unwrap_or_else(|_| panic!("no {text:?} in the log: {:#?}", self.all));
                    self.all.push(line);
                    if self.all.last().unwrap().contains(text) {
                        return self.all.last().unwrap();
                    }
                }
            }

            fn next(&mut self) -> &str {
                self.wait_for("")
            }
        }

        /// Starts a server whose log goes to the test, after `change` was applied to it.
        fn start(
            config: ServerConfig,
            registry: Registry,
            change: impl FnOnce(&mut Server),
        ) -> (SocketAddr, Seen) {
            let has_users = config.users.is_some();
            let mut server = Server::bind(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    ..without_log(config)
                },
                registry,
            )
            .unwrap();
            let (sender, lines) = channel();
            let hour = Duration::from_secs(3600);
            server.log = Log::start(Lines(sender), has_users, true, hour).unwrap();
            change(&mut server);
            let address = server.local_addr().unwrap();
            thread::spawn(move || server.run());
            let mut seen = Seen { lines, all: vec![] };
            seen.wait_for("server-started");
            (address, seen)
        }

        fn start_open(config: ServerConfig) -> (SocketAddr, Seen) {
            start(config, Registry::with_builtins(), |_| {})
        }

        fn send_open(conn: &mut Connection, change: impl FnOnce(&mut OpenRequest)) {
            let mut request = cartpole_open_req(2);
            change(&mut request);
            let mut out = Vec::new();
            encode_open(&request, &mut out).unwrap();
            conn.send(&out).unwrap();
        }

        #[test]
        fn test_a_batch_leaves_two_records_whatever_it_steps() {
            let (address, mut seen) = start_open(ServerConfig::default());
            let mut batch = connect_remote_cartpole(address, 2).unwrap();
            batch.reset(Some(1)).unwrap();
            for _ in 0..1_000 {
                batch.step(Actions::Discrete(&[0, 1])).unwrap();
            }
            drop(batch);
            seen.wait_for("batch-ended");
            let version = env!("CARGO_PKG_VERSION");
            assert_eq!(
                seen.all[..2],
                [
                    format!("server-started address={address} version={version} encrypted=no"),
                    "batch-opened connection=1 address=127.0.0.1 environment=CartPole count=2 memory-mib=1".to_string(),
                ]
            );
            let ended = "batch-ended connection=1 address=127.0.0.1 environment=CartPole reason=closed seconds=";
            assert!(seen.all[2].starts_with(ended), "{}", seen.all[2]);
            assert_eq!(seen.all.len(), 3);
        }

        #[test]
        fn test_refused_requests_are_recorded_without_text_from_the_client() {
            let (address, mut seen) = start_open(ServerConfig {
                max_envs_per_batch: 100,
                ..ServerConfig::default()
            });
            let forged = "Pong\n2026-12-30T00:00:00Z login user=alice \u{1b}[2J";
            type Change = Box<dyn FnOnce(&mut OpenRequest)>;
            let cases: Vec<(&str, Change)> = vec![
                (
                    "unknown-environment",
                    Box::new(move |open| open.name = forged.to_string()),
                ),
                (
                    "wrong-environment-version",
                    Box::new(|open| open.env_version = Some(99)),
                ),
                ("invalid-settings", Box::new(|open| open.count = 0)),
                ("batch-too-large", Box::new(|open| open.count = 101)),
                (
                    "unknown-setting",
                    Box::new(move |open| open.settings[0].0 = forged.to_string()),
                ),
                (
                    "wrong-setting-type",
                    Box::new(move |open| open.settings[0].1 = Value::Text(forged.to_string())),
                ),
            ];
            let mut number = 0;
            let mut expect = |seen: &mut Seen, reason: &str| {
                number += 1;
                assert_eq!(
                    seen.next(),
                    format!("refused connection={number} address=127.0.0.1 reason={reason}")
                );
            };
            for (reason, change) in cases {
                send_open(&mut raw_connect(address), change);
                expect(&mut seen, reason);
            }

            let mut out = Vec::new();
            encode_login("rgym_forged", &mut out);
            raw_connect(address).send(&out).unwrap();
            expect(&mut seen, "invalid-request");

            encode_list(&mut out);
            out[HEADER_LEN + 4] ^= 0x40; // the version follows a marker of four bytes
            raw_connect(address).send(&out).unwrap();
            expect(&mut seen, "wrong-version");
        }

        #[test]
        fn test_limits_of_the_server_are_told_apart() {
            let registry = Registry::with_builtins();
            let prepared = registry.prepare_named("CartPole", &[]).unwrap();
            let shape =
                BatchShape::for_spaces(2, prepared.observation_space(), prepared.action_space())
                    .unwrap();
            let needed = batch_memory_needed(&*prepared, &shape);
            for (reason, config) in [
                (
                    "server-connections",
                    ServerConfig {
                        max_connections: 1,
                        ..ServerConfig::default()
                    },
                ),
                (
                    "server-batches",
                    ServerConfig {
                        max_batches: 1,
                        ..ServerConfig::default()
                    },
                ),
                (
                    "server-memory",
                    ServerConfig {
                        max_memory: needed,
                        ..ServerConfig::default()
                    },
                ),
            ] {
                let (address, mut seen) = start_open(config);
                let _batch = connect_remote_cartpole(address, 2).unwrap();
                seen.wait_for("batch-opened");
                assert!(connect_remote_cartpole(address, 2).is_err());
                assert_eq!(
                    seen.next(),
                    format!("refused connection=2 address=127.0.0.1 reason={reason}")
                );
            }
        }

        #[test]
        fn test_the_end_of_a_batch_says_why() {
            let mut registry = Registry::with_builtins();
            registry.add::<PanickingConfig>().unwrap();
            let (address, mut seen) = start(
                ServerConfig {
                    timeout: Duration::from_millis(300),
                    idle_timeout: Some(Duration::from_millis(600)),
                    ..ServerConfig::default()
                },
                registry,
                |_| {},
            );
            let mut expect = |reason: &str| {
                let ended = seen.wait_for("batch-ended").to_string();
                assert!(ended.contains(&format!(" reason={reason} ")), "{ended}");
            };

            let (_idle, _) = open_raw_cartpole(address, 2);
            expect("idle");

            let (mut stalled, _) = open_raw_cartpole(address, 2);
            let mut step = Vec::new();
            encode_step(Actions::Discrete(&[0, 1]), &mut step);
            stalled.send(&step[..step.len() - 1]).unwrap();
            expect("timed-out");

            let (mut wrong, _) = open_raw_cartpole(address, 2);
            step[HEADER_LEN] = 9; // CartPole has the actions 0 and 1
            wrong.send(&step).unwrap();
            expect("invalid-request");

            // A connection that is reset instead of closed, as when a machine is switched off.
            let stream = TcpStream::connect(address).unwrap();
            let handle = stream.try_clone().unwrap();
            let mut reset = Connection::new(stream, TEST_TIMEOUT).unwrap();
            send_open(&mut reset, |_| {});
            let mut body = Vec::new();
            reset.receive(ANY_KIND, None, &mut body).unwrap();
            SockRef::from(&handle)
                .set_linger(Some(Duration::ZERO))
                .unwrap();
            drop((reset, handle));
            expect("connection-lost");

            let spec = BatchSpec::new(PanickingConfig::default(), 1);
            let mut doomed = RemoteBatch::connect(
                &spec.prepare_remote().unwrap(),
                1,
                Autoreset::SameStep,
                &RemoteConfig::new(address.to_string()),
            )
            .unwrap();
            assert!(doomed.step(Actions::Discrete(&[0])).is_err());
            expect("panicked");
        }

        #[test]
        fn test_a_server_without_users_has_no_log() {
            let server = Server::bind(
                ServerConfig {
                    address: "127.0.0.1:0".to_string(),
                    ..ServerConfig::default()
                },
                Registry::with_builtins(),
            )
            .unwrap();
            assert!(!server.log.is_on());
        }

        #[test]
        fn test_bind_explains_a_missing_log_directory() {
            let config = ServerConfig {
                address: "127.0.0.1:0".to_string(),
                log: LogConfig {
                    target: LogTarget::Directory {
                        path: PathBuf::from("no-such-log-directory"),
                        days: 14,
                    },
                    addresses: true,
                },
                ..ServerConfig::default()
            };
            let err = Server::bind(config, Registry::with_builtins())
                .err()
                .unwrap();
            assert!(err.to_string().contains("no-such-log-directory"), "{err}");
        }

        #[cfg(feature = "tls")]
        mod access {
            use std::{
                fs,
                path::Path,
                sync::{Mutex, atomic::AtomicU64},
            };

            use super::*;
            use crate::remote::{
                client::Tls,
                users::{add_users, remove_user},
            };

            const TICK: Duration = Duration::from_millis(20);

            struct TempDir(PathBuf);

            impl TempDir {
                fn new() -> Self {
                    static COUNTER: AtomicU64 = AtomicU64::new(0);
                    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
                    let path = std::env::temp_dir().join(format!(
                        "rusty-gym-server-log-test-{}-{id}",
                        std::process::id()
                    ));
                    fs::create_dir_all(&path).unwrap();
                    TempDir(path)
                }

                fn file(&self, name: &str) -> PathBuf {
                    self.0.join(name)
                }

                /// Makes a list of users and returns their tokens.
                fn users(&self, names: &[&str]) -> (PathBuf, Vec<String>) {
                    let path = self.file("users.txt");
                    let names: Vec<_> = names.iter().map(|name| name.to_string()).collect();
                    let users = add_users(&path, &names).unwrap();
                    (path, users.into_iter().map(|(_, token)| token).collect())
                }

                fn certificate(&self) -> CertificateFiles {
                    let files = CertificateFiles {
                        chain: self.file("cert.pem"),
                        key: self.file("key.pem"),
                    };
                    fs::copy(fixture("server.pem"), &files.chain).unwrap();
                    fs::copy(fixture("server.key"), &files.key).unwrap();
                    files
                }
            }

            impl Drop for TempDir {
                fn drop(&mut self) {
                    let _ = fs::remove_dir_all(&self.0);
                }
            }

            fn fixture(name: &str) -> PathBuf {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/data/tls")
                    .join(name)
            }

            fn start_access(config: ServerConfig) -> (SocketAddr, Seen) {
                start(config, Registry::with_builtins(), |server| {
                    server.access.refresh_interval = TICK;
                })
            }

            fn with_users(path: &Path) -> ServerConfig {
                ServerConfig {
                    users: Some(path.to_path_buf()),
                    ..ServerConfig::default()
                }
            }

            fn connect(
                address: SocketAddr,
                token: &str,
                count: usize,
            ) -> Result<RemoteBatch, ConnectionError> {
                let spec = BatchSpec::new(CartPoleConfig::default(), count);
                let config = RemoteConfig {
                    timeout: TEST_TIMEOUT,
                    token: Some(Token::new(token).unwrap()),
                    ..RemoteConfig::new(address.to_string())
                };
                RemoteBatch::connect(
                    &spec.prepare_remote().unwrap(),
                    count,
                    spec.autoreset,
                    &config,
                )
            }

            fn log_in(address: SocketAddr, token: &str) -> Connection {
                let mut conn = raw_connect(address);
                let mut out = Vec::new();
                encode_login(token, &mut out);
                conn.send(&out).unwrap();
                conn.receive(ANY_KIND, None, &mut Vec::new()).unwrap();
                conn
            }

            /// Changes the line of one user and leaves the rest of the file alone.
            fn change_line(path: &Path, name: &str, change: impl Fn(&str) -> String) {
                let text = fs::read_to_string(path).unwrap();
                let lines: Vec<_> = text
                    .lines()
                    .map(|line| match line.starts_with(name) {
                        true => change(line),
                        false => line.to_string(),
                    })
                    .collect();
                fs::write(path, lines.join("\n")).unwrap();
            }

            #[test]
            fn test_logins_and_limits_name_the_user() {
                let dir = TempDir::new();
                let (path, tokens) = dir.users(&["alice", "bob"]);
                change_line(&path, "alice", |line| format!("{line} batches=1"));
                change_line(&path, "bob", |line| format!("{line} memory-mib=1"));
                let (address, mut seen) = start_access(with_users(&path));
                assert!(seen.all[0].contains(" users=2 encrypted=no"));

                assert!(connect(address, "rgym_wrong", 2).is_err());
                assert_eq!(
                    seen.next(),
                    "login-refused connection=1 address=127.0.0.1 reason=unknown-token"
                );
                send_open(&mut raw_connect(address), |_| {});
                assert_eq!(
                    seen.next(),
                    "login-refused connection=2 address=127.0.0.1 reason=no-login"
                );

                let _alice = connect(address, &tokens[0], 2).unwrap();
                assert_eq!(
                    seen.next(),
                    "login connection=3 user=alice address=127.0.0.1"
                );
                assert_eq!(
                    seen.next(),
                    "batch-opened connection=3 user=alice address=127.0.0.1 environment=CartPole count=2 memory-mib=1"
                );
                assert!(connect(address, &tokens[0], 2).is_err());
                assert_eq!(
                    seen.wait_for("refused"),
                    "refused connection=4 user=alice address=127.0.0.1 reason=user-batches"
                );
                assert!(connect(address, &tokens[1], 20_000).is_err());
                assert_eq!(
                    seen.wait_for("refused"),
                    "refused connection=5 user=bob address=127.0.0.1 reason=user-memory"
                );
                // Alice has room for four connections besides the one with her batch.
                let _held: Vec<_> = (0..4).map(|_| log_in(address, &tokens[0])).collect();
                log_in(address, &tokens[0]);
                assert_eq!(
                    seen.wait_for("refused"),
                    "refused connection=10 user=alice address=127.0.0.1 reason=user-connections"
                );
            }

            #[test]
            fn test_a_full_server_is_recorded_for_a_user() {
                let dir = TempDir::new();
                let (path, tokens) = dir.users(&["alice", "bob"]);
                let (address, mut seen) = start_access(ServerConfig {
                    max_connections: 1,
                    ..with_users(&path)
                });
                let _alice = log_in(address, &tokens[0]);
                log_in(address, &tokens[1]);
                assert_eq!(
                    seen.wait_for("refused"),
                    "refused connection=2 user=bob address=127.0.0.1 reason=server-connections"
                );
            }

            #[test]
            fn test_withdrawn_access_is_recorded_for_that_user_only() {
                let dir = TempDir::new();
                let (path, tokens) = dir.users(&["alice", "bob"]);
                let (address, mut seen) = start_access(with_users(&path));
                let _alice = connect(address, &tokens[0], 2).unwrap();
                let mut bob = connect(address, &tokens[1], 2).unwrap();
                remove_user(&path, "alice").unwrap();
                assert_eq!(
                    seen.wait_for("access-withdrawn"),
                    "access-withdrawn user=alice reason=removed"
                );
                let ended = seen.wait_for("batch-ended");
                assert!(ended.contains("user=alice"), "{ended}");
                assert!(ended.contains("reason=access-withdrawn"), "{ended}");
                bob.reset(Some(1)).unwrap();

                add_users(&path, &["carol".to_string()]).unwrap();
                assert_eq!(seen.next(), "user-added user=carol");

                change_line(&path, "bob", |line| {
                    let last = if line.ends_with('0') { "1" } else { "0" };
                    format!("{}{last}", &line[..line.len() - 1])
                });
                // Bob's connection may notice before the change is recorded.
                seen.wait_for("user-added user=bob");
                seen.wait_for("batch-ended");
                assert!(
                    seen.all
                        .contains(&"access-withdrawn user=bob reason=new-token".to_string())
                );
                let ended: Vec<_> = seen.all.iter().filter(|l| l.contains("ended")).collect();
                assert_eq!(ended.len(), 2);

                fs::write(&path, "bob").unwrap();
                seen.wait_for("users-file-refused reason=");
            }

            #[test]
            fn test_failures_before_login_say_why() {
                let dir = TempDir::new();
                let (path, _) = dir.users(&["alice"]);
                let (address, mut seen) = start(
                    ServerConfig {
                        certificate: Some(dir.certificate()),
                        ..with_users(&path)
                    },
                    Registry::with_builtins(),
                    |server| {
                        server.access.refresh_interval = TICK;
                        server.access.login_timeout = Duration::from_millis(400);
                        server.lobby = Arc::new(Lobby::new(1, 1));
                    },
                );
                let refused = |number: u32, reason: &str| {
                    format!("login-refused connection={number} address=127.0.0.1 reason={reason}")
                };
                // Each one waits for its record, and then for the only place to come back.
                let send = |bytes: &[u8]| {
                    let mut stream = TcpStream::connect(address).unwrap();
                    stream.write_all(bytes).unwrap();
                    stream
                };
                let mut hello = Vec::new();
                encode_list(&mut hello);
                let _plain = send(&hello);
                assert_eq!(seen.next(), refused(1, "no-encryption"));

                let first = seen.all.len();
                retry_until(TEST_TIMEOUT, || {
                    let _alert = send(&[21, 3, 3, 0, 2, 2, 40]); // a fatal alert
                    match seen.next().split("reason=").nth(1) {
                        Some("handshake-failed") => Ok(()),
                        other => Err(format!("{other:?}")),
                    }
                });

                // Whoever leaves without a word is not recorded.
                let quiet = seen.all.len();
                retry_until(TEST_TIMEOUT, || {
                    let _silent = send(&[]);
                    let turned_away = send(&[]);
                    seen.wait_for("login-refused");
                    drop(turned_away);
                    match seen.all.last().unwrap().contains("no-place") {
                        true => Ok(()),
                        false => Err("the only place was free"),
                    }
                });
                assert!(
                    seen.all[first..quiet]
                        .iter()
                        .all(|line| line.contains("handshake-failed") || line.contains("no-place"))
                );
                retry_until(TEST_TIMEOUT, || {
                    let _stalled = send(&[]);
                    match seen.next().contains("timed-out") {
                        true => Ok(()),
                        false => Err("turned away"),
                    }
                });

                fs::copy(fixture("renewed.key"), dir.file("key.pem")).unwrap();
                seen.wait_for("certificate-refused reason=");
                fs::copy(fixture("renewed.pem"), dir.file("cert.pem")).unwrap();
                assert_eq!(seen.next(), "certificate-renewed");
            }

            #[test]
            fn test_no_token_hash_or_key_reaches_the_log() {
                let dir = TempDir::new();
                let (path, tokens) = dir.users(&["alice"]);
                let certificate = dir.certificate();
                let token = &tokens[0];
                let hash_of = |path: &Path| {
                    let text = fs::read_to_string(path).unwrap();
                    let line = text.lines().find(|line| line.starts_with("alice")).unwrap();
                    line.split_whitespace().nth(1).unwrap().to_string()
                };
                let hash = hash_of(&path);
                let logs = dir.file("logs");
                fs::create_dir(&logs).unwrap();
                let mut server = Server::bind(
                    ServerConfig {
                        address: "127.0.0.1:0".to_string(),
                        certificate: Some(certificate.clone()),
                        log: LogConfig {
                            target: LogTarget::Directory {
                                path: logs.clone(),
                                days: 14,
                            },
                            addresses: true,
                        },
                        ..with_users(&path)
                    },
                    Registry::with_builtins(),
                )
                .unwrap();
                server.access.refresh_interval = TICK;
                let address = server.local_addr().unwrap();
                thread::spawn(move || server.run());

                let read_log = || {
                    let files = fs::read_dir(&logs).unwrap();
                    files
                        .map(|file| fs::read_to_string(file.unwrap().path()).unwrap())
                        .collect::<String>()
                };
                let wait_for = |text: &str| {
                    retry_until(TEST_TIMEOUT, || {
                        let log = read_log();
                        match log.contains(text) {
                            true => Ok(()),
                            false => Err(log),
                        }
                    });
                };
                let config = |token: &str| RemoteConfig {
                    timeout: TEST_TIMEOUT,
                    tls: Tls::Certificate(fs::read(fixture("server.pem")).unwrap()),
                    token: Some(Token::new(token).unwrap()),
                    ..RemoteConfig::new(address.to_string())
                };
                let open = |spec: BatchSpec| {
                    crate::open::open(&spec, &crate::open::Location::Remote(config(token)))
                };

                let mut batch = open(BatchSpec::named("CartPole", 2)).unwrap();
                batch.reset(Some(1)).unwrap();
                wait_for("batch-opened");
                let mistyped = format!("{token}x");
                assert!(list_environments(&config(&mistyped)).is_err());
                wait_for("reason=unknown-token");
                assert!(open(BatchSpec::named(token.clone(), 2)).is_err());
                wait_for("reason=unknown-environment");
                let setting = BatchSpec::named("CartPole", 2).set(token.clone(), 1.0);
                assert!(open(setting).is_err());
                wait_for("reason=unknown-setting");

                // Files with a secret in the wrong place.
                for (line, text) in [
                    format!("{token} {hash}\n"),
                    format!("alice {token}\n"),
                    format!("{hash} alice\n"),
                    format!("alice {hash} {token}\n"),
                    format!("alice {hash} batches={token}\n"),
                ]
                .into_iter()
                .enumerate()
                {
                    let before = read_log().matches("users-file-refused").count();
                    // The server reports the same mistake in the same line only once.
                    fs::write(&path, "\n".repeat(line) + &text).unwrap();
                    retry_until(TEST_TIMEOUT, || {
                        match read_log().matches("users-file-refused").count() > before {
                            true => Ok(()),
                            false => Err(text.replace(token, "TOKEN").replace(&hash, "HASH")),
                        }
                    });
                }
                let key = fs::read_to_string(&certificate.key).unwrap();
                fs::write(&certificate.key, key.replace("-----END", "----END")).unwrap();
                wait_for("certificate-refused");

                let log = read_log();
                let secret_line = key.lines().nth(1).unwrap();
                for secret in [&token[5..], &hash, secret_line] {
                    assert!(secret.len() > 30);
                    assert!(!log.contains(secret), "a secret is in the log");
                }
                assert!(!log.contains("rgym_"), "{log}");
            }

            /// Writes nothing until the test lets go of the lock.
            struct Blocked(Arc<Mutex<()>>);

            impl Sink for Blocked {
                fn write(&mut self, _line: &str) -> io::Result<()> {
                    drop(self.0.lock());
                    Ok(())
                }
            }

            #[test]
            fn test_a_blocked_log_stops_nobody() {
                let dir = TempDir::new();
                let (path, tokens) = dir.users(&["alice", "bob"]);
                let gate = Arc::new(Mutex::new(()));
                let _blocked = gate.lock().unwrap();
                let hour = Duration::from_secs(3600);
                let log = Log::start(Blocked(Arc::clone(&gate)), true, true, hour).unwrap();
                let mut server = Server::bind(
                    ServerConfig {
                        address: "127.0.0.1:0".to_string(),
                        ..without_log(with_users(&path))
                    },
                    Registry::with_builtins(),
                )
                .unwrap();
                server.access.refresh_interval = TICK;
                // The queue is full from the start, so every record of this test is lost.
                for _ in 0..2_000 {
                    log.certificate_renewed();
                }
                server.log = log;
                let address = server.local_addr().unwrap();
                thread::spawn(move || server.run());

                let mut bob = connect(address, &tokens[1], 2).unwrap();
                for _ in 0..3 {
                    let mut alice = connect(address, &tokens[0], 2).unwrap();
                    alice.reset(Some(1)).unwrap();
                    alice.step(Actions::Discrete(&[0, 1])).unwrap();
                    bob.reset(Some(1)).unwrap();
                }
                remove_user(&path, "bob").unwrap();
                retry_until(TEST_TIMEOUT, || match bob.reset(Some(1)) {
                    Err(_) => Ok(()),
                    Ok(_) => Err("Bob is still there"),
                });
            }

            #[test]
            fn test_a_server_with_users_has_a_log() {
                let dir = TempDir::new();
                let (path, _) = dir.users(&["alice"]);
                let bind = |target| {
                    let config = ServerConfig {
                        address: "127.0.0.1:0".to_string(),
                        log: LogConfig {
                            target,
                            addresses: true,
                        },
                        ..with_users(&path)
                    };
                    Server::bind(config, Registry::with_builtins()).unwrap()
                };
                assert!(bind(LogTarget::Auto).log.is_on());
                assert!(!bind(LogTarget::Off).log.is_on());
            }
        }
    }
}
