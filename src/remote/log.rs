use std::{
    collections::HashMap,
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    net::{IpAddr, SocketAddr},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, SyncSender},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use crate::remote::{
    Network,
    server::{LogConfig, LogTarget},
};

const QUEUE_LEN: usize = 1024;
/// How often allowances start again and old files are looked for.
const TICK: Duration = Duration::from_secs(60);
const SECONDS_PER_DAY: u64 = 24 * 60 * 60;
const MIB: u64 = 1024 * 1024;

/// Records in a minute of one user, or of one address on a server without users.
const MAX_PER_CLIENT: u32 = 60;
/// Records in a minute of one address that has not logged in, and of all of them together.
const MAX_PER_STRANGER: u32 = 10;
const MAX_FROM_STRANGERS: u32 = 30;
const MAX_FROM_SYSTEM: u32 = 10;
/// Senders remembered in a minute, so that a flood from many addresses takes little memory.
const MAX_SENDERS: usize = 1024;

/// Writes a line to stderr. Unlike `eprintln!`, it does not panic if stderr is closed, which would
/// end the thread that withdraws access.
fn warn(message: &str) {
    let _ = writeln!(io::stderr(), "warning: {message}");
}

/// Every word that can follow `reason=` in the records of a connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Reason {
    AccessWithdrawn,
    BatchTooLarge,
    Closed,
    ConnectionLost,
    HandshakeFailed,
    Idle,
    InvalidRequest,
    InvalidSettings,
    NoEncryption,
    NoLogin,
    NoPlace,
    Panicked,
    ServerBatches,
    ServerConnections,
    ServerMemory,
    TimedOut,
    UnknownEnvironment,
    UnknownSetting,
    UnknownToken,
    UserBatches,
    UserConnections,
    UserMemory,
    WrongEnvironmentVersion,
    WrongSettingType,
    WrongVersion,
}

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Reason::AccessWithdrawn => "access-withdrawn",
            Reason::BatchTooLarge => "batch-too-large",
            Reason::Closed => "closed",
            Reason::ConnectionLost => "connection-lost",
            Reason::HandshakeFailed => "handshake-failed",
            Reason::Idle => "idle",
            Reason::InvalidRequest => "invalid-request",
            Reason::InvalidSettings => "invalid-settings",
            Reason::NoEncryption => "no-encryption",
            Reason::NoLogin => "no-login",
            Reason::NoPlace => "no-place",
            Reason::Panicked => "panicked",
            Reason::ServerBatches => "server-batches",
            Reason::ServerConnections => "server-connections",
            Reason::ServerMemory => "server-memory",
            Reason::TimedOut => "timed-out",
            Reason::UnknownEnvironment => "unknown-environment",
            Reason::UnknownSetting => "unknown-setting",
            Reason::UnknownToken => "unknown-token",
            Reason::UserBatches => "user-batches",
            Reason::UserConnections => "user-connections",
            Reason::UserMemory => "user-memory",
            Reason::WrongEnvironmentVersion => "wrong-environment-version",
            Reason::WrongSettingType => "wrong-setting-type",
            Reason::WrongVersion => "wrong-version",
        })
    }
}

/// Records what happens on a server. Cheap to clone, and does nothing when the log is off.
/// Recording never waits for the log to be written and never panics.
#[derive(Clone)]
pub(super) struct Log(Option<Arc<ActiveLog>>);

struct ActiveLog {
    queue: SyncSender<String>,
    shared: Arc<Shared>,
    connections: AtomicU64,
    has_users: bool,
    addresses: bool,
}

/// What recording and the log thread both use.
#[derive(Default)]
struct Shared {
    window: Mutex<Window>,
    lost: AtomicU64,
}

impl Shared {
    fn window(&self) -> MutexGuard<'_, Window> {
        self.window.lock().unwrap_or_else(|err| err.into_inner())
    }
}

impl Log {
    pub(super) const OFF: Log = Log(None);

    /// Checks the settings and starts the log thread, unless the log is off.
    /// Fails with [`io::ErrorKind::InvalidInput`] for zero days or a path that is not an existing
    /// directory, or with the system's error if today's file cannot be opened or the thread
    /// cannot start.
    pub(super) fn open(config: &LogConfig, has_users: bool) -> io::Result<Self> {
        match &config.target {
            LogTarget::Off => Ok(Log::OFF),
            LogTarget::Auto if !has_users => Ok(Log::OFF),
            LogTarget::Auto | LogTarget::Stderr => {
                Log::start(StderrSink, has_users, config.addresses, TICK)
            }
            LogTarget::Directory { path, days } => {
                let sink = DirectorySink::open(path, *days)?;
                Log::start(sink, has_users, config.addresses, TICK)
            }
        }
    }

    /// Starts the log thread, which writes to `sink` and looks at the clock every `tick`.
    pub(super) fn start(
        sink: impl Sink,
        has_users: bool,
        addresses: bool,
        tick: Duration,
    ) -> io::Result<Self> {
        let (queue, lines) = mpsc::sync_channel(QUEUE_LEN);
        let shared = Arc::new(Shared::default());
        let writer = Writer {
            sink,
            shared: Arc::clone(&shared),
            addresses,
            failing: false,
        };
        thread::Builder::new()
            .name("rusty-gym-log".to_string())
            .spawn(move || writer.run(&lines, tick))?;
        Ok(Log(Some(Arc::new(ActiveLog {
            queue,
            shared,
            connections: AtomicU64::new(0),
            has_users,
            addresses,
        }))))
    }

    #[cfg(test)]
    pub(super) fn is_on(&self) -> bool {
        self.0.is_some()
    }

    fn record(&self, event: &str, fields: fmt::Arguments<'_>) {
        if let Some(log) = &self.0
            && log.queue.try_send(line(event, fields)).is_err()
        {
            log.shared.lost.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn server_started(
        &self,
        address: SocketAddr,
        users: Option<usize>,
        encrypted: bool,
    ) {
        let version = env!("CARGO_PKG_VERSION");
        let encrypted = if encrypted { "yes" } else { "no" };
        match users {
            Some(users) => self.record(
                "server-started",
                format_args!(
                    " address={address} version={version} users={users} encrypted={encrypted}"
                ),
            ),
            None => self.record(
                "server-started",
                format_args!(" address={address} version={version} encrypted={encrypted}"),
            ),
        }
    }

    pub(super) fn user_added(&self, name: &str) {
        self.record("user-added", format_args!(" user={}", Text(name)));
    }

    /// `new_token` says that the user is still in the list, but with another token.
    pub(super) fn access_withdrawn(&self, name: &str, new_token: bool) {
        let reason = if new_token { "new-token" } else { "removed" };
        self.record(
            "access-withdrawn",
            format_args!(" user={} reason={reason}", Text(name)),
        );
    }

    /// Records why a changed users file was refused, or warns on stderr if the log is off.
    pub(super) fn users_file_refused(&self, reason: &str) {
        if self.0.is_none() {
            warn(&format!("users file not reloaded: {reason}"));
        }
        self.record(
            "users-file-refused",
            format_args!(" reason={}", Text(reason)),
        );
    }

    /// Records why a changed certificate was refused, or warns on stderr if the log is off.
    pub(super) fn certificate_refused(&self, reason: &str) {
        if self.0.is_none() {
            warn(&format!("TLS certificate not reloaded: {reason}"));
        }
        self.record(
            "certificate-refused",
            format_args!(" reason={}", Text(reason)),
        );
    }

    pub(super) fn certificate_renewed(&self) {
        self.record("certificate-renewed", format_args!(""));
    }

    /// Records that the system could not accept a connection or start a thread for it.
    pub(super) fn connection_failed(&self, kind: io::ErrorKind) {
        if let Some(log) = &self.0
            && log.shared.window().allow(&Sender::System)
        {
            self.record(
                "connection-failed",
                format_args!(" reason={}", Text(&kind.to_string())),
            );
        }
    }

    /// Gives a new connection its number.
    pub(super) fn connection(&self, address: IpAddr) -> ConnectionLog {
        let address = address.to_canonical();
        let network = Network::of(address);
        let (number, sender) = match &self.0 {
            Some(log) if log.has_users => (log.next_connection(), Sender::Stranger(network)),
            Some(log) => (log.next_connection(), Sender::Address(network)),
            None => (0, Sender::Address(network)),
        };
        ConnectionLog {
            log: self.clone(),
            number,
            address,
            sender,
        }
    }
}

impl ActiveLog {
    fn next_connection(&self) -> u64 {
        self.connections.fetch_add(1, Ordering::Relaxed) + 1
    }
}

/// Records what happens on one connection.
pub(super) struct ConnectionLog {
    log: Log,
    number: u64,
    address: IpAddr,
    sender: Sender,
}

impl ConnectionLog {
    /// Everything recorded afterwards belongs to this user.
    pub(super) fn set_user(&mut self, name: &str) {
        if self.log.0.is_some() {
            self.sender = Sender::User(name.into());
        }
    }

    pub(super) fn login(&self) {
        self.record_if_allowed("login", format_args!(""));
    }

    /// Recorded as `login-refused` for a connection that still has to log in.
    pub(super) fn refused(&self, reason: Reason) {
        let event = match self.sender {
            Sender::Stranger(_) => "login-refused",
            _ => "refused",
        };
        self.record_if_allowed(event, format_args!(" reason={reason}"));
    }

    /// Records a batch that is ready. Its end is recorded when the result is dropped, as
    /// `panicked` unless [`BatchLog::end`] gave another reason.
    /// `environment` must be a name from the server's registry and never the text of a client.
    pub(super) fn batch_opened(
        &self,
        environment: &str,
        count: usize,
        memory: u64,
    ) -> BatchLog<'_> {
        let recorded = self.record_if_allowed(
            "batch-opened",
            format_args!(
                " environment={} count={count} memory-mib={}",
                Text(environment),
                memory.div_ceil(MIB)
            ),
        );
        BatchLog {
            connection: self,
            opened: recorded.then(|| (environment.to_string(), Instant::now())),
            reason: Reason::Panicked,
        }
    }

    /// Returns whether the record was within its allowance. One that is not costs no formatting.
    fn record_if_allowed(&self, event: &str, fields: fmt::Arguments<'_>) -> bool {
        let Some(log) = &self.log.0 else {
            return false;
        };
        let allowed = log.shared.window().allow(&self.sender);
        if allowed {
            self.record(event, fields);
        }
        allowed
    }

    fn record(&self, event: &str, fields: fmt::Arguments<'_>) {
        self.log.record(event, format_args!("{self}{fields}"));
    }
}

impl fmt::Display for ConnectionLog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, " connection={}", self.number)?;
        if let Sender::User(name) = &self.sender {
            write!(f, " user={}", Text(name))?;
        }
        if self.log.0.as_ref().is_some_and(|log| log.addresses) {
            write!(f, " address={}", self.address)?;
        }
        Ok(())
    }
}

/// Records the end of one batch when dropped, including while unwinding.
pub(super) struct BatchLog<'a> {
    connection: &'a ConnectionLog,
    /// The environment and the time of opening, unless the opening was not recorded.
    opened: Option<(String, Instant)>,
    reason: Reason,
}

impl BatchLog<'_> {
    /// Says why the batch ends.
    pub(super) fn end(&mut self, reason: Reason) {
        self.reason = reason;
    }
}

impl Drop for BatchLog<'_> {
    fn drop(&mut self) {
        // An owner who sees a batch open should also see it end, so this needs no allowance.
        if let Some((environment, opened)) = &self.opened {
            self.connection.record(
                "batch-ended",
                format_args!(
                    " environment={} reason={} seconds={}",
                    Text(environment),
                    self.reason,
                    opened.elapsed().as_secs()
                ),
            );
        } else if let Some(log) = &self.connection.log.0 {
            log.shared.window().skip(&self.connection.sender);
        }
    }
}

/// Whose allowance a record uses.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Sender {
    User(Arc<str>),
    /// A client of a server without users.
    Address(Network),
    /// A client that still has to log in.
    Stranger(Network),
    System,
}

#[derive(Default)]
struct Count {
    recorded: u32,
    skipped: u64,
}

/// What was recorded and skipped since the log thread last looked. Only that thread starts it
/// again, so a log that cannot be written keeps one of these and no more.
#[derive(Default)]
struct Window {
    counts: HashMap<Sender, Count>,
    from_strangers: u32,
    /// Skipped records of strangers, and of senders beyond [`MAX_SENDERS`].
    others_skipped: u64,
}

impl Window {
    /// Takes one record from the allowance of `sender`, or counts it as skipped.
    fn allow(&mut self, sender: &Sender) -> bool {
        let is_stranger = matches!(sender, Sender::Stranger(_));
        let limit = match sender {
            Sender::User(_) | Sender::Address(_) => MAX_PER_CLIENT,
            Sender::Stranger(_) => MAX_PER_STRANGER,
            Sender::System => MAX_FROM_SYSTEM,
        };
        if (!is_stranger || self.from_strangers < MAX_FROM_STRANGERS)
            && let Some(count) = self.count(sender)
            && count.recorded < limit
        {
            count.recorded += 1;
            self.from_strangers += u32::from(is_stranger);
            return true;
        }
        self.skip(sender);
        false
    }

    fn skip(&mut self, sender: &Sender) {
        let is_stranger = matches!(sender, Sender::Stranger(_));
        // A stranger who is only skipped must take no memory.
        match (!is_stranger).then(|| self.count(sender)).flatten() {
            Some(count) => count.skipped += 1,
            None => self.others_skipped += 1,
        }
    }

    /// Returns the count of `sender`, or `None` for a new sender when there is no room.
    fn count(&mut self, sender: &Sender) -> Option<&mut Count> {
        if self.counts.len() >= MAX_SENDERS && !self.counts.contains_key(sender) {
            return None;
        }
        Some(self.counts.entry(sender.clone()).or_default())
    }
}

/// The log thread's own part.
struct Writer<S> {
    sink: S,
    shared: Arc<Shared>,
    addresses: bool,
    /// Whether the last write failed, so that a full disk causes one warning and not thousands.
    failing: bool,
}

impl<S: Sink> Writer<S> {
    /// Writes lines until every [`Log`] is gone.
    fn run(mut self, lines: &Receiver<String>, tick: Duration) {
        self.sink.delete_old(unix_seconds());
        let mut next_tick = Instant::now() + tick;
        loop {
            match lines.recv_timeout(next_tick.saturating_duration_since(Instant::now())) {
                Ok(line) => self.write(&line),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return,
            }
            if Instant::now() >= next_tick {
                self.tick(unix_seconds());
                next_tick = Instant::now() + tick;
            }
        }
    }

    /// Writes one line, and how many were lost before it if there were any.
    fn write(&mut self, line: &str) {
        match self.sink.write(line) {
            Ok(()) => {
                self.failing = false;
                self.write_lost();
            }
            Err(err) => self.fail(1, &err),
        }
    }

    /// Counts `lost` records, and reports the first failure of several.
    fn fail(&mut self, lost: u64, err: &io::Error) {
        self.shared.lost.fetch_add(lost, Ordering::Relaxed);
        if !self.failing {
            self.sink.report(err);
        }
        self.failing = true;
    }

    fn write_lost(&mut self) {
        let lost = self.shared.lost.swap(0, Ordering::Relaxed);
        if lost == 0 {
            return;
        }
        let line = line("records-lost", format_args!(" count={lost}"));
        match self.sink.write(&line) {
            Ok(()) => self.failing = false,
            Err(err) => self.fail(lost, &err),
        }
    }

    /// Starts the allowances again, writes what was skipped and deletes old files.
    fn tick(&mut self, now: u64) {
        let window = std::mem::take(&mut *self.shared.window());
        let mut others_skipped = window.others_skipped;
        for (sender, count) in window.counts {
            let skipped = count.skipped;
            match sender {
                _ if skipped == 0 => {}
                Sender::User(name) => self.write(&line(
                    "records-skipped",
                    format_args!(" count={skipped} user={}", Text(&name)),
                )),
                Sender::Address(network) if self.addresses => self.write(&line(
                    "records-skipped",
                    format_args!(" count={skipped} address={network}"),
                )),
                _ => others_skipped += skipped,
            }
        }
        if others_skipped > 0 {
            self.write(&line(
                "records-skipped",
                format_args!(" count={others_skipped}"),
            ));
        }
        self.write_lost();
        self.sink.delete_old(now);
    }
}

/// Where the log thread writes.
pub(super) trait Sink: Send + 'static {
    /// Writes one line, which begins with its date and ends with a line break.
    fn write(&mut self, line: &str) -> io::Result<()>;

    /// Tells the owner that lines are being lost, if there is anywhere else to say it.
    fn report(&self, _err: &io::Error) {}

    fn delete_old(&mut self, _now: u64) {}
}

struct StderrSink;

impl Sink for StderrSink {
    fn write(&mut self, line: &str) -> io::Result<()> {
        io::stderr().write_all(line.as_bytes())
    }
}

/// Writes one file for each day in UTC.
struct DirectorySink {
    path: PathBuf,
    days: u32,
    /// Whether the last line may have been cut short.
    is_torn: bool,
}

impl DirectorySink {
    fn open(path: &Path, days: u32) -> io::Result<Self> {
        let invalid = |message| Err(io::Error::new(io::ErrorKind::InvalidInput, message));
        if days == 0 {
            return invalid(
                "log files cannot be kept for 0 days; pass at least 1, or turn the log off"
                    .to_string(),
            );
        }
        if !path.is_dir() {
            return invalid(format!(
                "log directory {} does not exist or is not a directory; create it first",
                path.display()
            ));
        }
        let sink = DirectorySink {
            path: path.to_path_buf(),
            days,
            is_torn: false,
        };
        sink.file(&date(unix_seconds())).map_err(|err| {
            io::Error::new(
                err.kind(),
                format!(
                    "cannot write to log directory {} ({err}); check its permissions",
                    path.display()
                ),
            )
        })?;
        Ok(sink)
    }

    fn file(&self, date: &str) -> io::Result<File> {
        let mut options = OpenOptions::new();
        options.append(true).create(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        options.open(self.path.join(format!("rusty-gym-{date}.log")))
    }
}

impl Sink for DirectorySink {
    // Opening the file each time lets its owner move or delete it while the server runs.
    fn write(&mut self, line: &str) -> io::Result<()> {
        let mut file = self.file(&line[..DATE_LEN])?;
        let result = match self.is_torn {
            true => file.write_all(format!("\n{line}").as_bytes()),
            false => file.write_all(line.as_bytes()),
        };
        self.is_torn = result.is_err();
        result
    }

    fn report(&self, err: &io::Error) {
        warn(&format!(
            "cannot write to log directory {} ({err}); records are lost until this is put right",
            self.path.display()
        ));
    }

    fn delete_old(&mut self, now: u64) {
        let oldest = date(now.saturating_sub(u64::from(self.days) * SECONDS_PER_DAY));
        let Ok(entries) = fs::read_dir(&self.path) else {
            return;
        };
        for entry in entries.flatten() {
            if date_in_name(&entry.file_name().to_string_lossy())
                .is_some_and(|date| *date < *oldest)
            {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

/// Returns the date in the name of a log file, or `None` for any other name.
fn date_in_name(name: &str) -> Option<&str> {
    let date = name.strip_prefix("rusty-gym-")?.strip_suffix(".log")?;
    let is_date = date.len() == DATE_LEN
        && date.bytes().enumerate().all(|(i, byte)| match i {
            4 | 7 => byte == b'-',
            _ => byte.is_ascii_digit(),
        });
    is_date.then_some(date)
}

fn line(event: &str, fields: fmt::Arguments<'_>) -> String {
    format!("{} {event}{fields}\n", timestamp(unix_seconds()))
}

fn unix_seconds() -> u64 {
    // A clock that is set before 1970 is wrong, and no reason to stop.
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |time| time.as_secs())
}

fn timestamp(seconds: u64) -> String {
    let time = seconds % SECONDS_PER_DAY;
    format!(
        "{}T{:02}:{:02}:{:02}Z",
        date(seconds),
        time / 3600,
        time / 60 % 60,
        time % 60
    )
}

const DATE_LEN: usize = "2026-12-30".len();

/// Turns seconds since 1970 into a date in UTC. The method is `civil_from_days` from
/// <https://howardhinnant.github.io/date_algorithms.html>, where a year starts in March so that a
/// leap day comes last.
fn date(seconds: u64) -> String {
    let days = seconds / SECONDS_PER_DAY + 719_468; // from 1 March of the year 0
    let era = days / 146_097; // of 400 years
    let day_of_era = days % 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_from_march = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_from_march + 2) / 5 + 1;
    let month = (month_from_march + 2) % 12 + 1;
    let year = era * 400 + year_of_era + u64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

/// Writes a value as it is if it is one plain word, and otherwise quoted and escaped, so that it
/// can neither end a line nor look like another field.
struct Text<'a>(&'a str);

impl fmt::Display for Text<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let is_plain = !self.0.is_empty()
            && self
                .0
                .bytes()
                .all(|byte| byte.is_ascii_graphic() && !matches!(byte, b'"' | b'=' | b'\\'));
        match is_plain {
            true => f.write_str(self.0),
            false => write!(f, "{:?}", self.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        atomic::AtomicBool,
        mpsc::{Receiver, Sender as LineSender, channel},
    };

    use super::*;

    const HOUR: Duration = Duration::from_secs(3600);

    /// Passes lines to the test, once the gate is free, unless it is told to fail.
    struct TestSink {
        lines: LineSender<String>,
        gate: Arc<Mutex<()>>,
        fails: Arc<AtomicBool>,
        reports: Arc<AtomicU64>,
    }

    impl Sink for TestSink {
        fn write(&mut self, line: &str) -> io::Result<()> {
            let _open = self.gate.lock().unwrap();
            if self.fails.load(Ordering::SeqCst) {
                return Err(io::ErrorKind::StorageFull.into());
            }
            let _ = self.lines.send(line.to_string());
            Ok(())
        }

        fn report(&self, _err: &io::Error) {
            self.reports.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn sink() -> (TestSink, Receiver<String>) {
        let (sender, lines) = channel();
        let sink = TestSink {
            lines: sender,
            gate: Arc::default(),
            fails: Arc::default(),
            reports: Arc::default(),
        };
        (sink, lines)
    }

    /// A log whose allowances never start again while a test runs.
    fn log(has_users: bool, addresses: bool) -> (Log, Receiver<String>) {
        let (sink, lines) = sink();
        (Log::start(sink, has_users, addresses, HOUR).unwrap(), lines)
    }

    /// Ends the log and returns its lines without their times.
    fn finish(log: Log, lines: &Receiver<String>) -> Vec<String> {
        drop(log);
        lines
            .iter()
            .map(|line| {
                let (time, rest) = line.split_once(' ').unwrap();
                assert_eq!(time.len(), "2026-12-30T14:03:11Z".len(), "{line}");
                assert!(rest.ends_with('\n') && rest.matches('\n').count() == 1);
                rest.trim_end().to_string()
            })
            .collect()
    }

    fn ip(text: &str) -> IpAddr {
        text.parse().unwrap()
    }

    fn stranger(text: &str) -> Sender {
        Sender::Stranger(Network::of(ip(text)))
    }

    #[test]
    fn test_every_event_has_its_fields() {
        let (log, lines) = log(true, true);
        log.server_started("0.0.0.0:7450".parse().unwrap(), Some(12), true);
        log.server_started("[::1]:80".parse().unwrap(), None, false);
        log.user_added("alice");
        log.access_withdrawn("alice", false);
        log.access_withdrawn("alice", true);
        log.users_file_refused("users.txt:3: bad\nline");
        log.certificate_refused("no \"key\"");
        log.certificate_renewed();
        log.connection_failed(io::ErrorKind::PermissionDenied);
        log.connection(ip("198.51.100.9"))
            .refused(Reason::UnknownToken);
        let mut alice = log.connection(ip("::ffff:203.0.113.7"));
        alice.set_user("alice");
        alice.login();
        let mut batch = alice.batch_opened("Cart Pole", 4096, 2 * MIB + 1);
        batch.end(Reason::Idle);
        drop(batch);
        alice.refused(Reason::UserMemory);
        drop(alice);

        let version = env!("CARGO_PKG_VERSION");
        assert_eq!(
            finish(log, &lines),
            [
                &format!(
                    "server-started address=0.0.0.0:7450 version={version} users=12 encrypted=yes"
                ),
                &format!("server-started address=[::1]:80 version={version} encrypted=no"),
                "user-added user=alice",
                "access-withdrawn user=alice reason=removed",
                "access-withdrawn user=alice reason=new-token",
                r#"users-file-refused reason="users.txt:3: bad\nline""#,
                r#"certificate-refused reason="no \"key\"""#,
                "certificate-renewed",
                r#"connection-failed reason="permission denied""#,
                "login-refused connection=1 address=198.51.100.9 reason=unknown-token",
                "login connection=2 user=alice address=203.0.113.7",
                "batch-opened connection=2 user=alice address=203.0.113.7 environment=\"Cart Pole\" count=4096 memory-mib=3",
                "batch-ended connection=2 user=alice address=203.0.113.7 environment=\"Cart Pole\" reason=idle seconds=0",
                "refused connection=2 user=alice address=203.0.113.7 reason=user-memory",
            ]
        );
    }

    #[test]
    fn test_addresses_and_users_are_left_out() {
        let (users, user_lines) = log(true, false);
        let mut alice = users.connection(ip("203.0.113.7"));
        alice.refused(Reason::NoLogin);
        alice.set_user("alice");
        alice.login();
        drop(alice);
        assert_eq!(
            finish(users, &user_lines),
            [
                "login-refused connection=1 reason=no-login",
                "login connection=1 user=alice"
            ]
        );

        let (open, open_lines) = log(false, true);
        open.connection(ip("2001:db8::7"))
            .refused(Reason::ServerBatches);
        assert_eq!(
            finish(open, &open_lines),
            ["refused connection=1 address=2001:db8::7 reason=server-batches"]
        );
    }

    #[test]
    fn test_text_stays_one_plain_value() {
        for plain in ["CartPole", "a-b_c.d", "users.txt:3:"] {
            assert_eq!(Text(plain).to_string(), plain);
        }
        for (text, quoted) in [
            ("", r#""""#),
            ("a b", r#""a b""#),
            ("a=b", r#""a=b""#),
            ("a\"b", r#""a\"b""#),
            ("a\\b", r#""a\\b""#),
            ("a\r\nb\t", r#""a\r\nb\t""#),
            ("\u{1b}[2J", r#""\u{1b}[2J""#),
            ("\u{2028}\u{202e}", r#""\u{2028}\u{202e}""#),
        ] {
            assert_eq!(Text(text).to_string(), quoted);
        }
    }

    // The seconds come from `date -u -d DATE +%s`.
    #[test]
    fn test_known_dates() {
        for (seconds, expected) in [
            (0, "1970-01-01T00:00:00Z"),
            (951_782_400, "2000-02-29T00:00:00Z"),
            (1_709_164_800, "2024-02-29T00:00:00Z"),
            (1_735_603_200, "2024-12-31T00:00:00Z"),
            (1_798_761_599, "2026-12-31T23:59:59Z"),
            (1_798_761_600, "2027-01-01T00:00:00Z"),
            (4_107_456_000, "2100-02-28T00:00:00Z"),
            (4_107_542_400, "2100-03-01T00:00:00Z"),
        ] {
            assert_eq!(timestamp(seconds), expected);
        }
    }

    #[test]
    fn test_each_sender_has_an_allowance() {
        let mut window = Window::default();
        let alice = Sender::User("alice".into());
        let home = Sender::Address(Network::of(ip("192.0.2.1")));
        for (sender, limit) in [(&alice, 60), (&home, 60), (&Sender::System, 10)] {
            for _ in 0..limit {
                assert!(window.allow(sender));
            }
            assert!(!window.allow(sender));
            assert!(!window.allow(sender));
            assert_eq!(window.counts[sender].skipped, 2);
        }
        assert!(window.allow(&Sender::User("bob".into())));

        // Neighbours in one IPv6 network share an allowance, and all strangers share another.
        for i in 0..10 {
            assert!(window.allow(&stranger(&format!("2001:db8::{i}"))));
        }
        assert!(!window.allow(&stranger("2001:db8::ffff")));
        for i in 0..20 {
            assert!(window.allow(&stranger(&format!("192.0.2.{i}"))));
        }
        assert!(!window.allow(&stranger("198.51.100.1")));
        assert_eq!(window.others_skipped, 2);
        assert!(window.allow(&Sender::User("bob".into())));
    }

    #[test]
    fn test_a_flood_from_many_addresses_takes_little_memory() {
        let mut strangers = Window::default();
        let mut open = Window::default();
        for i in 0..10_000u32 {
            let network = Network::of(IpAddr::from(i.to_be_bytes()));
            strangers.allow(&Sender::Stranger(network));
            open.allow(&Sender::Address(network));
        }
        assert_eq!(strangers.counts.len(), 30);
        assert_eq!(strangers.others_skipped, 10_000 - 30);
        assert_eq!(open.counts.len(), MAX_SENDERS);
        assert_eq!(open.others_skipped, 10_000 - MAX_SENDERS as u64);
    }

    fn writer(sink: TestSink, addresses: bool) -> Writer<TestSink> {
        Writer {
            sink,
            shared: Arc::default(),
            addresses,
            failing: false,
        }
    }

    #[test]
    fn test_a_tick_reports_what_was_skipped_and_starts_again() {
        for addresses in [true, false] {
            let (sink, lines) = sink();
            let mut writer = writer(sink, addresses);
            let home = Sender::Address(Network::of(ip("2001:db8::7")));
            let alice = Sender::User("alice".into());
            for _ in 0..63 {
                writer.shared.window().allow(&alice);
                writer.shared.window().allow(&home);
            }
            for _ in 0..12 {
                writer.shared.window().allow(&stranger("192.0.2.1"));
            }
            writer.tick(0);
            assert!(writer.shared.window().allow(&alice));
            writer.tick(0);
            drop(writer);

            let mut lines: Vec<_> = lines.iter().map(|line| line[21..].to_string()).collect();
            lines.sort();
            let expected: &[&str] = match addresses {
                true => &[
                    "records-skipped count=2\n",
                    "records-skipped count=3 address=2001:db8::/64\n",
                    "records-skipped count=3 user=alice\n",
                ],
                false => &[
                    "records-skipped count=3 user=alice\n",
                    "records-skipped count=5\n",
                ],
            };
            assert_eq!(lines, expected);
        }
    }

    #[test]
    fn test_skipped_records_are_reported_without_a_further_record() {
        let (sink, lines) = sink();
        let log = Log::start(sink, true, true, Duration::from_millis(20)).unwrap();
        // More than one window can hold, whichever window they fall into.
        for _ in 0..10_000 {
            log.connection(ip("192.0.2.1")).refused(Reason::NoPlace);
        }
        loop {
            let line = lines.recv_timeout(Duration::from_secs(10)).unwrap();
            if line.contains("records-skipped") {
                break;
            }
        }
    }

    #[test]
    fn test_a_recorded_batch_always_gets_its_end() {
        let (log, lines) = log(true, true);
        let mut alice = log.connection(ip("192.0.2.1"));
        alice.set_user("alice");
        let recorded = alice.batch_opened("Pong", 1, 1);
        for _ in 0..59 {
            alice.login();
        }
        let skipped = alice.batch_opened("CartPole", 1, 1);
        drop(skipped);
        drop(recorded);
        assert_eq!(
            log.0.as_ref().unwrap().shared.window().counts[&alice.sender].skipped,
            2
        );
        drop(alice);
        let lines = finish(log, &lines);
        assert_eq!(lines.len(), 61);
        assert!(lines[60].starts_with("batch-ended") && lines[60].contains("environment=Pong"));
        assert!(!lines.iter().any(|line| line.contains("CartPole")));
    }

    #[test]
    fn test_a_panic_ends_the_batch() {
        let (log, lines) = log(false, true);
        let connection = log.connection(ip("127.0.0.1"));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _batch = connection.batch_opened("Pong", 1, 1);
            panic!("deliberate");
        }));
        assert!(result.is_err());
        drop(connection);
        assert!(finish(log, &lines)[1].contains("reason=panicked"));
    }

    #[test]
    fn test_recording_never_waits_for_the_writer() {
        let (sink, lines) = sink();
        let gate = Arc::clone(&sink.gate);
        let log = Log::start(sink, true, true, HOUR).unwrap();
        let blocked = gate.lock().unwrap();
        // This would hang here if recording waited, because only this thread opens the gate.
        for _ in 0..5_000 {
            log.certificate_renewed();
        }
        drop(blocked);
        let lines = finish(log, &lines);
        let renewed = lines.iter().filter(|line| *line == "certificate-renewed");
        let lost: u64 = lines
            .iter()
            .filter_map(|line| line.strip_prefix("records-lost count="))
            .map(|count| count.parse::<u64>().unwrap())
            .sum();
        // The writer holds one more line than the queue if it had already taken one.
        assert!(lost >= 5_000 - QUEUE_LEN as u64 - 1, "{lost}");
        assert_eq!(renewed.count() as u64 + lost, 5_000);
    }

    #[test]
    fn test_a_writer_that_fails_reports_once_and_recovers() {
        let (sink, lines) = sink();
        let (fails, reports) = (Arc::clone(&sink.fails), Arc::clone(&sink.reports));
        let mut writer = writer(sink, true);
        for round in 1..=2 {
            fails.store(true, Ordering::SeqCst);
            for _ in 0..3 {
                writer.write("lost\n");
            }
            writer.tick(0);
            assert_eq!(reports.load(Ordering::SeqCst), round);
            fails.store(false, Ordering::SeqCst);
            // The first round recovers with a record and the second one without.
            match round {
                1 => writer.write("kept\n"),
                _ => writer.tick(0),
            }
        }
        drop(writer);
        let lines: Vec<_> = lines.iter().collect();
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert_eq!(lines[0], "kept\n");
        assert!(lines[1].ends_with(" records-lost count=3\n"));
        assert!(lines[2].ends_with(" records-lost count=3\n"));
    }

    #[test]
    fn test_a_failure_to_write_the_lost_count_is_reported_too() {
        let (sink, lines) = sink();
        let (fails, reports) = (Arc::clone(&sink.fails), Arc::clone(&sink.reports));
        let mut writer = writer(sink, true);
        // The queue was full once, and then the disk fills up.
        writer.shared.lost.store(7, Ordering::SeqCst);
        fails.store(true, Ordering::SeqCst);
        writer.tick(0);
        writer.write("lost\n");
        assert_eq!(reports.load(Ordering::SeqCst), 1);
        fails.store(false, Ordering::SeqCst);
        writer.tick(0);
        drop(writer);
        let lines: Vec<_> = lines.iter().collect();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].ends_with(" records-lost count=8\n"), "{lines:?}");
    }

    #[test]
    fn test_a_batch_that_ends_in_a_later_minute_still_counts_for_its_user() {
        let mut window = Window::default();
        let alice = Sender::User("alice".into());
        window.skip(&alice);
        window.skip(&stranger("192.0.2.1"));
        assert_eq!(window.counts.len(), 1);
        assert_eq!(window.counts[&alice].skipped, 1);
        assert_eq!(window.others_skipped, 1);
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("rusty-gym-log-test-{}-{id}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn names(&self) -> Vec<String> {
            let entries = fs::read_dir(&self.0).unwrap();
            let mut names: Vec<_> = entries
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn test_a_directory_gets_a_file_for_each_day() {
        let dir = TempDir::new();
        let mut sink = DirectorySink::open(&dir.0, 14).unwrap();
        for name in dir.names() {
            fs::remove_file(dir.0.join(name)).unwrap();
        }
        let path = dir.0.join("rusty-gym-2026-12-30.log");
        sink.write("2026-12-30T10:00:00Z a\n").unwrap();
        sink.write("2026-12-30T10:00:01Z b\n").unwrap();
        sink.write("2026-12-31T00:00:00Z c\n").unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "2026-12-30T10:00:00Z a\n2026-12-30T10:00:01Z b\n"
        );
        assert_eq!(
            dir.names(),
            ["rusty-gym-2026-12-30.log", "rusty-gym-2026-12-31.log"]
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }

        // A file that its owner deletes comes back with the next record.
        fs::remove_file(&path).unwrap();
        sink.write("2026-12-30T10:00:02Z d\n").unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "2026-12-30T10:00:02Z d\n"
        );

        // A line that was cut short does not swallow the next one.
        fs::write(&path, "2026-12-30T10:00:03Z cut").unwrap();
        sink.is_torn = true;
        sink.write("2026-12-30T10:00:04Z e\n").unwrap();
        sink.write("2026-12-30T10:00:05Z f\n").unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "2026-12-30T10:00:03Z cut\n2026-12-30T10:00:04Z e\n2026-12-30T10:00:05Z f\n"
        );
    }

    #[test]
    fn test_old_files_are_deleted_and_others_are_left_alone() {
        let dir = TempDir::new();
        let others = [
            "rusty-gym-2026-01-01.log.gz",
            "rusty-gym-2026-1-1.log",
            "rusty-gym-2026x01-01.log",
            "server-2026-01-01.log",
            "users.txt",
        ];
        let kept = ["rusty-gym-2026-12-16.log", "rusty-gym-2027-01-01.log"];
        for name in ["rusty-gym-2026-12-15.log", "rusty-gym-1999-12-31.log"]
            .iter()
            .chain(&others)
            .chain(&kept)
        {
            fs::write(dir.0.join(name), "").unwrap();
        }
        let mut sink = DirectorySink {
            path: dir.0.clone(),
            days: 14,
            is_torn: false,
        };
        sink.delete_old(1_798_675_199); // the last second of 2026-12-30
        let mut expected: Vec<_> = others.iter().chain(&kept).copied().collect();
        expected.sort_unstable();
        assert_eq!(dir.names(), expected);
    }

    #[test]
    fn test_the_log_thread_deletes_old_files_by_itself() {
        let dir = TempDir::new();
        let old = dir.0.join("rusty-gym-1999-12-31.log");
        fs::write(&old, "").unwrap();
        let wait_until_gone = || {
            let start = Instant::now();
            while old.exists() {
                assert!(start.elapsed() < Duration::from_secs(10));
                thread::sleep(Duration::from_millis(5));
            }
        };
        let sink = DirectorySink::open(&dir.0, 1).unwrap();
        let _log = Log::start(sink, true, true, Duration::from_millis(20)).unwrap();
        wait_until_gone();
        fs::write(&old, "").unwrap();
        wait_until_gone();
    }

    #[test]
    fn test_open_explains_what_is_wrong_with_a_directory() {
        let dir = TempDir::new();
        let file = dir.0.join("file");
        fs::write(&file, "").unwrap();
        for (path, days, expected) in [
            (dir.0.clone(), 0, "at least 1"),
            (dir.0.join("missing"), 14, "create it first"),
            (file, 14, "not a directory"),
        ] {
            let config = LogConfig {
                target: LogTarget::Directory { path, days },
                addresses: true,
            };
            let err = Log::open(&config, false).err().unwrap();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            assert!(err.to_string().contains(expected), "{err}");
        }
    }

    #[test]
    fn test_the_log_is_off_unless_it_is_wanted() {
        let config = |target| LogConfig {
            target,
            addresses: true,
        };
        for (target, has_users, is_on) in [
            (LogTarget::Auto, false, false),
            (LogTarget::Auto, true, true),
            (LogTarget::Off, true, false),
            (LogTarget::Stderr, false, true),
        ] {
            let log = Log::open(&config(target), has_users).unwrap();
            assert_eq!(log.0.is_some(), is_on);
        }

        let off = Log::OFF;
        let mut connection = off.connection(ip("192.0.2.1"));
        connection.set_user("alice");
        assert!(matches!(connection.sender, Sender::Address(_)));
        drop(connection.batch_opened("Pong", 1, 1));
    }
}
