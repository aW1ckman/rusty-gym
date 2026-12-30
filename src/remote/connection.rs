use std::{
    io::{self, Read, Write},
    net::{Shutdown, TcpStream},
    time::{Duration, Instant},
};

use crate::core::batch::ConnectionError;
use crate::remote::{
    protocol::{BatchShape, HEADER_LEN, Header, MessageError, MessageKind},
    tls::Session,
};

// Windows accepts a write of any size at once, however slowly the other end reads. Smaller writes
// keep the time limit in force there, and limit what the system has to hold.
const MAX_WRITE_LEN: usize = 1024 * 1024;
// Limit each encrypted piece so a large message is never copied into rustls as a whole.
const MAX_TLS_WRITE_LEN: usize = 64 * 1024;
// First piece read when a receive buffer has to grow, so a large header alone cannot reserve more.
const INITIAL_READ_LEN: usize = 1024 * 1024;
// Systems differ in the longest timeout that a socket takes. Longer limits wait several times.
const MAX_SOCKET_WAIT: Duration = Duration::from_secs(10 * 60);

/// Deadline derived from a timeout, treating overflows as no limit.
pub(super) enum Deadline {
    None,
    At(Instant),
}

impl Deadline {
    /// Creates a deadline `timeout` from now, or no limit if `Instant::now() + timeout` overflows.
    pub(super) fn from_timeout(timeout: Duration) -> Self {
        match Instant::now().checked_add(timeout) {
            Some(instant) => Deadline::At(instant),
            None => Deadline::None,
        }
    }

    /// Returns the time remaining before the deadline, or `None` when there is no limit.
    /// Fails with [`ConnectionError::TimedOut`] once no time is left.
    pub(super) fn remaining(&self) -> Result<Option<Duration>, ConnectionError> {
        match self {
            Deadline::None => Ok(None),
            Deadline::At(instant) => {
                let left = instant.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    Err(ConnectionError::TimedOut)
                } else {
                    Ok(Some(left))
                }
            }
        }
    }

    /// Returns how long one socket call may wait, which can be shorter than the time remaining.
    /// Fails with [`ConnectionError::TimedOut`] once no time is left.
    fn socket_timeout(&self) -> Result<Option<Duration>, ConnectionError> {
        Ok(self.remaining()?.map(|left| left.min(MAX_SOCKET_WAIT)))
    }
}

/// Returns whether to look at the deadline and try again after `err`.
/// The system reports a connection that keepalive gave up on as timed out too. Trying again then
/// finds the connection closed, whereas only the deadline can say that time has run out.
fn is_temporary(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    )
}

/// Converts a socket I/O error into a [`ConnectionError`].
pub(super) fn map_io_error(err: io::Error) -> ConnectionError {
    match err.kind() {
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => ConnectionError::TimedOut,
        kind => ConnectionError::Lost(kind),
    }
}

/// Framed TCP connection, optionally encrypted with TLS, that enforces one deadline across each
/// sent or received message.
pub(super) struct Connection {
    stream: TcpStream,
    timeout: Duration,
    tls: Option<Session>,
}

/// Errors produced while receiving a framed message.
#[derive(Debug)]
pub(super) enum ReceiveError {
    Connection(ConnectionError),
    Message(MessageError),
}

// Fails once no time is left, or if the socket refuses the limit.
fn limit_next_read(stream: &TcpStream, deadline: &Deadline) -> Result<(), ConnectionError> {
    let timeout = deadline.socket_timeout()?;
    match stream.set_read_timeout(timeout) {
        // macOS refuses every option once a connection is closed in both directions. What has
        // arrived can still be read, such as the reason for closing, and such a read never
        // waits.
        Err(err) if err.kind() == io::ErrorKind::InvalidInput => Ok(()),
        result => result.map_err(map_io_error),
    }
}

fn flush_tls_by(
    stream: &mut TcpStream,
    tls: &mut Session,
    deadline: &Deadline,
) -> Result<(), ConnectionError> {
    while tls.wants_write() {
        let timeout = deadline.socket_timeout()?;
        stream.set_write_timeout(timeout).map_err(map_io_error)?;
        match tls.write_tls(stream) {
            Ok(0) => return Err(ConnectionError::Lost(io::ErrorKind::WriteZero)),
            Ok(_) => {}
            Err(err) if is_temporary(&err) => continue,
            Err(err) => return Err(map_io_error(err)),
        }
    }
    Ok(())
}

fn read_tls_once(
    stream: &mut TcpStream,
    tls: &mut Session,
    deadline: &Deadline,
) -> Result<(), ConnectionError> {
    loop {
        limit_next_read(stream, deadline)?;
        match tls.read_tls(stream) {
            Ok(0) => return Err(ConnectionError::Lost(io::ErrorKind::UnexpectedEof)),
            Ok(_) => return Ok(()),
            Err(err) if is_temporary(&err) => continue,
            Err(err) => return Err(map_io_error(err)),
        }
    }
}

impl Connection {
    /// Wraps `stream` with a per-message `timeout` and turns on `TCP_NODELAY`.
    /// Fails if enabling `TCP_NODELAY` fails.
    pub(super) fn new(stream: TcpStream, timeout: Duration) -> io::Result<Self> {
        stream.set_nodelay(true)?;
        Ok(Connection {
            stream,
            timeout,
            tls: None,
        })
    }

    /// Runs the TLS handshake for `tls` within `deadline` and attaches the session on success.
    /// Leaves the connection unencrypted if the handshake fails, so a server can still send a
    /// plain refusal to a plain client.
    pub(super) fn handshake_by(
        &mut self,
        mut tls: Session,
        deadline: &Deadline,
    ) -> Result<(), ConnectionError> {
        let mut wrote_any = false;
        while tls.is_handshaking() {
            let mut progressed = false;
            if tls.wants_write() {
                flush_tls_by(&mut self.stream, &mut tls, deadline)?;
                wrote_any = true;
                progressed = true;
            }
            if tls.is_handshaking() && tls.wants_read() {
                read_tls_once(&mut self.stream, &mut tls, deadline)?;
                tls.process_new_packets()
                    .map_err(|err| tls.handshake_error(err, wrote_any))?;
                progressed = true;
            }
            if !progressed {
                return Err(ConnectionError::Lost(io::ErrorKind::InvalidData));
            }
        }
        if tls.wants_write() {
            flush_tls_by(&mut self.stream, &mut tls, deadline)?;
        }
        self.tls = Some(tls);
        Ok(())
    }

    /// Closes the write half and drains already-buffered incoming bytes without waiting, so
    /// closing the socket after sending a refusal does not reset the peer before it reads it.
    pub(super) fn finish_refusal(&mut self) {
        let _ = self.stream.shutdown(Shutdown::Write);
        if self.stream.set_nonblocking(true).is_ok() {
            let mut scratch = [0u8; 4096];
            for _ in 0..16 {
                match self.stream.read(&mut scratch) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
            }
        }
    }

    /// Creates a fresh deadline from this connection's timeout.
    pub(super) fn deadline(&self) -> Deadline {
        Deadline::from_timeout(self.timeout)
    }

    #[cfg(all(test, feature = "tls"))]
    pub(super) fn take_tls_for_test(&mut self) -> Option<Session> {
        self.tls.take()
    }

    /// Sends `message` within one deadline across every write call.
    /// Fails with [`ConnectionError::TimedOut`] if the deadline runs out or
    /// [`ConnectionError::Lost`] on any other socket error.
    pub(super) fn send(&mut self, message: &[u8]) -> Result<(), ConnectionError> {
        let deadline = self.deadline();
        self.send_by(message, &deadline)
    }

    /// Sends `message` by `deadline` across every write call.
    /// Fails with [`ConnectionError::TimedOut`] if `deadline` runs out or
    /// [`ConnectionError::Lost`] on any other socket error.
    pub(super) fn send_by(
        &mut self,
        message: &[u8],
        deadline: &Deadline,
    ) -> Result<(), ConnectionError> {
        if let Some(tls) = &mut self.tls {
            deadline.remaining()?;
            // What rustls has to say by itself goes out even with an empty message.
            flush_tls_by(&mut self.stream, tls, deadline)?;
            let mut written = 0;
            while written < message.len() {
                let end = message.len().min(written + MAX_TLS_WRITE_LEN);
                match tls.write_plaintext(&message[written..end]) {
                    Ok(0) => return Err(ConnectionError::Lost(io::ErrorKind::WriteZero)),
                    Ok(n) => written += n,
                    Err(err) => return Err(map_io_error(err)),
                }
                flush_tls_by(&mut self.stream, tls, deadline)?;
            }
            return Ok(());
        }

        if message.is_empty() {
            deadline.remaining()?;
            return Ok(());
        }
        let mut written = 0;
        while written < message.len() {
            let timeout = deadline.socket_timeout()?;
            self.stream
                .set_write_timeout(timeout)
                .map_err(map_io_error)?;
            let end = message.len().min(written + MAX_WRITE_LEN);
            match self.stream.write(&message[written..end]) {
                Ok(0) => return Err(ConnectionError::Lost(io::ErrorKind::WriteZero)),
                Ok(n) => written += n,
                Err(err) if is_temporary(&err) => continue,
                Err(err) => return Err(map_io_error(err)),
            }
        }
        Ok(())
    }

    /// Reports whether something has arrived that was not read yet, without waiting for it.
    pub(super) fn has_unread(&self) -> bool {
        if self.stream.set_nonblocking(true).is_err() {
            return false;
        }
        let peeked = self.stream.peek(&mut [0u8; 1]);
        self.stream.set_nonblocking(false).is_ok() && matches!(peeked, Ok(1))
    }

    /// Waits until at least one decrypted byte can be read, without consuming it.
    /// `None` waits without a time limit; `Some(limit)` fails with [`ConnectionError::TimedOut`]
    /// once that time has passed. Fails with [`ConnectionError::Lost`] if the peer closes or the
    /// socket or TLS session errors.
    pub(super) fn wait_for_message(
        &mut self,
        limit: Option<Duration>,
    ) -> Result<(), ConnectionError> {
        let deadline = match limit {
            Some(limit) => Deadline::from_timeout(limit),
            None => Deadline::None,
        };
        if let Some(tls) = &mut self.tls {
            loop {
                let state = tls
                    .process_new_packets()
                    .map_err(|_| ConnectionError::Lost(io::ErrorKind::InvalidData))?;
                if state.plaintext_bytes > 0 {
                    return Ok(());
                }
                if state.peer_closed {
                    return Err(ConnectionError::Lost(io::ErrorKind::UnexpectedEof));
                }
                read_tls_once(&mut self.stream, tls, &deadline)?;
            }
        }

        let mut byte = [0u8; 1];
        loop {
            limit_next_read(&self.stream, &deadline)?;
            match self.stream.peek(&mut byte) {
                Ok(0) => return Err(ConnectionError::Lost(io::ErrorKind::UnexpectedEof)),
                Ok(_) => return Ok(()),
                Err(err) if is_temporary(&err) => continue,
                Err(err) => return Err(map_io_error(err)),
            }
        }
    }

    /// Receives one message within a single deadline. Checks that its kind is one of `allowed` and
    /// that its length is possible before making room for it in `body`.
    /// Reuses `body`'s allocation across calls. Fails with [`ReceiveError::Connection`] on socket
    /// or timeout errors and [`ReceiveError::Message`] on an invalid header, a kind that is not
    /// allowed or an impossible length.
    pub(super) fn receive(
        &mut self,
        allowed: &[MessageKind],
        shape: Option<&BatchShape>,
        body: &mut Vec<u8>,
    ) -> Result<MessageKind, ReceiveError> {
        let deadline = self.deadline();
        self.receive_by(allowed, shape, body, &deadline)
    }

    /// Receives one message by `deadline`. Checks that its kind is one of `allowed` and that its
    /// length is possible before making room for it in `body`.
    /// Reuses `body`'s allocation when it already fits; otherwise grows `body` as bytes arrive so
    /// an unfulfilled header cannot reserve more than has been sent.
    /// Fails with [`ReceiveError::Connection`] on socket or timeout errors and
    /// [`ReceiveError::Message`] on an invalid header, a kind that is not allowed or an impossible
    /// length.
    pub(super) fn receive_by(
        &mut self,
        allowed: &[MessageKind],
        shape: Option<&BatchShape>,
        body: &mut Vec<u8>,
        deadline: &Deadline,
    ) -> Result<MessageKind, ReceiveError> {
        let mut header_bytes = [0u8; HEADER_LEN];
        self.read_exact_deadline(&mut header_bytes, deadline)
            .map_err(ReceiveError::Connection)?;

        let header = Header::decode(&header_bytes).map_err(ReceiveError::Message)?;
        if !allowed.contains(&header.kind) {
            return Err(ReceiveError::Message(MessageError::Malformed(
                "this kind of message is not allowed here; send Login, List or Open first, then only Reset or Step",
            )));
        }
        header.check_length(shape).map_err(ReceiveError::Message)?;

        if body.capacity() >= header.len {
            body.resize(header.len, 0);
            self.read_exact_deadline(body, deadline)
                .map_err(ReceiveError::Connection)?;
        } else {
            // Room that an earlier message has already taken costs nothing to fill.
            let first = INITIAL_READ_LEN.max(body.capacity());
            let mut read = 0;
            while read < header.len {
                let piece = if read == 0 { first } else { read };
                let target = header.len.min(read.saturating_add(piece));
                body.reserve_exact(target.saturating_sub(body.len()));
                body.resize(target, 0);
                self.read_exact_deadline(&mut body[read..target], deadline)
                    .map_err(ReceiveError::Connection)?;
                read = target;
            }
        }

        Ok(header.kind)
    }

    fn read_exact_deadline(
        &mut self,
        mut buf: &mut [u8],
        deadline: &Deadline,
    ) -> Result<(), ConnectionError> {
        // Reading never writes. If the peer asks for new keys, rustls sends its answer in front of
        // the next message.
        if let Some(tls) = &mut self.tls {
            while !buf.is_empty() {
                deadline.remaining()?;
                // Take decrypted bytes first, touching the socket only when none are waiting.
                match tls.read_plaintext(buf) {
                    Ok(0) => return Err(ConnectionError::Lost(io::ErrorKind::UnexpectedEof)),
                    Ok(n) => {
                        buf = &mut buf[n..];
                        continue;
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {}
                    Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => {
                        return Err(ConnectionError::Lost(io::ErrorKind::UnexpectedEof));
                    }
                    Err(_) => return Err(ConnectionError::Lost(io::ErrorKind::InvalidData)),
                }

                read_tls_once(&mut self.stream, tls, deadline)?;
                let state = tls
                    .process_new_packets()
                    .map_err(|_| ConnectionError::Lost(io::ErrorKind::InvalidData))?;
                if state.plaintext_bytes == 0 && state.peer_closed {
                    return Err(ConnectionError::Lost(io::ErrorKind::UnexpectedEof));
                }
            }
            return Ok(());
        }

        while !buf.is_empty() {
            limit_next_read(&self.stream, deadline)?;
            match self.stream.read(buf) {
                Ok(0) => return Err(ConnectionError::Lost(io::ErrorKind::UnexpectedEof)),
                Ok(n) => buf = &mut buf[n..],
                Err(err) if is_temporary(&err) => continue,
                Err(err) => return Err(map_io_error(err)),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::{net::TcpListener, sync::mpsc, thread};

    use super::*;
    use crate::core::spaces::{ActionSpace, ObservationSpace, Space};

    fn connected_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let near = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (far, _) = listener.accept().unwrap();
        (near, far)
    }

    #[test]
    fn test_small_messages_are_not_delayed() {
        let (near, _far) = connected_pair();
        assert!(!near.nodelay().unwrap());
        let conn = Connection::new(near, Duration::from_secs(5)).unwrap();
        assert!(conn.stream.nodelay().unwrap());
    }

    #[test]
    fn test_unread_data_is_found_without_waiting_or_taking_it() {
        let (near, mut far) = connected_pair();
        let mut conn = Connection::new(near, Duration::from_secs(5)).unwrap();
        assert!(!conn.has_unread());

        // The socket still waits afterwards, or the loops here would keep a core busy.
        let pause = Duration::from_millis(50);
        conn.stream.set_read_timeout(Some(pause)).unwrap();
        let start = Instant::now();
        assert!(conn.stream.peek(&mut [0u8; 1]).is_err());
        assert!(start.elapsed() >= pause / 2);

        let writer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            far.write_all(&[0, 0, 0, 0, MessageKind::LoggedIn as u8])
                .unwrap();
            far
        });
        let limit = Some(Duration::from_secs(5));
        conn.wait_for_message(limit).unwrap();
        assert!(conn.has_unread());
        let mut body = Vec::new();
        let kind = conn.receive(&[MessageKind::LoggedIn], None, &mut body);
        assert_eq!(kind.unwrap(), MessageKind::LoggedIn);

        // The end of the stream is not a message.
        drop(writer.join().unwrap());
        assert_eq!(
            conn.wait_for_message(limit),
            Err(ConnectionError::Lost(io::ErrorKind::UnexpectedEof))
        );
        assert!(!conn.has_unread());
    }

    #[test]
    fn test_long_limits_are_waited_for_in_parts() {
        let year = Deadline::from_timeout(Duration::from_secs(365 * 24 * 60 * 60));
        assert_eq!(year.socket_timeout(), Ok(Some(MAX_SOCKET_WAIT)));
        let short = Deadline::from_timeout(Duration::from_secs(60));
        assert!(short.socket_timeout().unwrap().unwrap() <= Duration::from_secs(60));
        assert_eq!(Deadline::None.socket_timeout(), Ok(None));
    }

    #[test]
    fn test_sending_to_a_slow_reader_times_out() {
        let (near, mut far) = connected_pair();
        // The reader always takes something well inside the time limit, but would need far longer
        // than the limit for the whole message.
        thread::spawn(move || {
            let mut chunk = vec![0; 64 * 1024];
            while matches!(far.read(&mut chunk), Ok(n) if n > 0) {
                thread::sleep(Duration::from_millis(20));
            }
        });

        let mut conn = Connection::new(near, Duration::from_millis(300)).unwrap();
        let start = Instant::now();
        let result = conn.send(&vec![0; 64 * 1024 * 1024]);
        assert_eq!(result, Err(ConnectionError::TimedOut));
        assert!(start.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn test_large_header_with_silence_keeps_buffer_small() {
        const CLAIMED_LEN: usize = 32 * 1024 * 1024;
        let shape = BatchShape::for_spaces(
            32,
            &ObservationSpace::single(
                "img",
                Space::Byte {
                    shape: vec![1024, 1024],
                    low: vec![0],
                    high: vec![255],
                },
            ),
            &ActionSpace::Discrete(2),
        )
        .unwrap();

        let (near, mut far) = connected_pair();
        let (done_tx, done_rx) = mpsc::channel();
        let sender = thread::spawn(move || {
            let mut header = [0u8; HEADER_LEN];
            header[0..4].copy_from_slice(&(CLAIMED_LEN as u32).to_le_bytes());
            header[4] = MessageKind::Observations as u8;
            far.write_all(&header).unwrap();
            let _ = done_rx.recv();
        });

        let mut conn = Connection::new(near, Duration::from_millis(200)).unwrap();
        let mut body = Vec::new();
        let err = conn
            .receive(&[MessageKind::Observations], Some(&shape), &mut body)
            .unwrap_err();
        assert!(matches!(
            err,
            ReceiveError::Connection(ConnectionError::TimedOut)
        ));
        assert!(
            body.capacity() <= INITIAL_READ_LEN,
            "buffer grew to {} bytes without arriving data",
            body.capacity()
        );

        let _ = done_tx.send(());
        sender.join().unwrap();
    }

    #[test]
    fn test_multi_mib_body_grows_to_exact_length_and_reuses_buffer() {
        const BODY_LEN: usize = 5 * 1024 * 1024 + 123;
        let shape = BatchShape::for_spaces(
            1,
            &ObservationSpace::single(
                "img",
                Space::Byte {
                    shape: vec![BODY_LEN],
                    low: vec![0],
                    high: vec![255],
                },
            ),
            &ActionSpace::Discrete(2),
        )
        .unwrap();

        let (near, mut far) = connected_pair();
        let sender = thread::spawn(move || {
            let mut header = [0u8; HEADER_LEN];
            header[0..4].copy_from_slice(&(BODY_LEN as u32).to_le_bytes());
            header[4] = MessageKind::Observations as u8;
            for fill in [0x5au8, 0xa5u8] {
                far.write_all(&header).unwrap();
                far.write_all(&vec![fill; BODY_LEN]).unwrap();
            }
        });

        let mut conn = Connection::new(near, Duration::from_secs(5)).unwrap();
        let mut body = Vec::new();

        assert_eq!(
            conn.receive(&[MessageKind::Observations], Some(&shape), &mut body)
                .unwrap(),
            MessageKind::Observations
        );
        assert_eq!(body.len(), BODY_LEN);
        assert!(body.iter().all(|&b| b == 0x5a));
        assert_eq!(body.capacity(), BODY_LEN);

        assert_eq!(
            conn.receive(&[MessageKind::Observations], Some(&shape), &mut body)
                .unwrap(),
            MessageKind::Observations
        );
        assert_eq!(body.len(), BODY_LEN);
        assert!(body.iter().all(|&b| b == 0xa5));
        assert_eq!(body.capacity(), BODY_LEN);

        sender.join().unwrap();
    }

    #[cfg(feature = "tls")]
    mod tls_tests {
        use std::{fs, path::PathBuf};

        use super::*;
        use crate::remote::{
            client::Tls,
            tls::{ClientTls, ServerTls},
        };

        fn fixture(name: &str) -> PathBuf {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/data/tls")
                .join(name)
        }

        fn connected_tls_pair(timeout: Duration) -> (Connection, Connection) {
            let (near, far) = connected_pair();
            let server_tls = ServerTls::load(fixture("server.pem"), fixture("server.key")).unwrap();
            let client_tls =
                ClientTls::new(&Tls::Certificate(fs::read(fixture("server.pem")).unwrap()))
                    .unwrap();
            let server_session = server_tls.new_session().unwrap();
            let client_session = client_tls.new_session("127.0.0.1").unwrap();

            let server_thread = thread::spawn(move || {
                let mut conn = Connection::new(far, timeout).unwrap();
                let deadline = conn.deadline();
                conn.handshake_by(server_session, &deadline).unwrap();
                conn
            });

            let mut client = Connection::new(near, timeout).unwrap();
            let deadline = client.deadline();
            client.handshake_by(client_session, &deadline).unwrap();
            let server = server_thread.join().unwrap();
            (client, server)
        }

        #[test]
        fn test_tls_multi_mib_round_trip_and_slow_reader_timeout() {
            const BODY_LEN: usize = 4 * 1024 * 1024 + 321;
            let shape = BatchShape::for_spaces(
                1,
                &ObservationSpace::single(
                    "img",
                    Space::Byte {
                        shape: vec![BODY_LEN],
                        low: vec![0],
                        high: vec![255],
                    },
                ),
                &ActionSpace::Discrete(2),
            )
            .unwrap();

            let (mut client, mut server) = connected_tls_pair(Duration::from_secs(5));
            let shape_for_server = shape.clone();
            let server_thread = thread::spawn(move || {
                let mut body = Vec::new();
                assert_eq!(
                    server
                        .receive(
                            &[MessageKind::Observations],
                            Some(&shape_for_server),
                            &mut body
                        )
                        .unwrap(),
                    MessageKind::Observations
                );
                assert_eq!(body.len(), BODY_LEN);
                assert!(body.iter().all(|&b| b == 0x3c));

                let mut reply = Vec::with_capacity(HEADER_LEN + BODY_LEN);
                reply.extend_from_slice(&(BODY_LEN as u32).to_le_bytes());
                reply.push(MessageKind::Observations as u8);
                reply.resize(HEADER_LEN + BODY_LEN, 0xc3);
                server.send(&reply).unwrap();
            });

            let mut req = Vec::with_capacity(HEADER_LEN + BODY_LEN);
            req.extend_from_slice(&(BODY_LEN as u32).to_le_bytes());
            req.push(MessageKind::Observations as u8);
            req.resize(HEADER_LEN + BODY_LEN, 0x3c);
            client.send(&req).unwrap();

            let mut reply_body = Vec::new();
            assert_eq!(
                client
                    .receive(&[MessageKind::Observations], Some(&shape), &mut reply_body)
                    .unwrap(),
                MessageKind::Observations
            );
            assert_eq!(reply_body.len(), BODY_LEN);
            assert!(reply_body.iter().all(|&b| b == 0xc3));
            server_thread.join().unwrap();

            // Sending a large message over TLS to a slow reader times out within the deadline.
            let (mut sender, slow_reader) = connected_tls_pair(Duration::from_millis(300));
            let reader_thread = thread::spawn(move || {
                let mut raw = slow_reader.stream;
                let mut chunk = vec![0u8; 32 * 1024];
                while matches!(raw.read(&mut chunk), Ok(n) if n > 0) {
                    thread::sleep(Duration::from_millis(20));
                }
            });
            let start = Instant::now();
            let err = sender.send(&vec![0u8; 32 * 1024 * 1024]).unwrap_err();
            assert_eq!(err, ConnectionError::TimedOut);
            assert!(start.elapsed() < Duration::from_secs(2));
            drop(sender);
            reader_thread.join().unwrap();
        }

        #[test]
        fn test_tls_wait_for_message_ignores_key_update_and_preserves_first_byte() {
            let (mut client, mut server) = connected_tls_pair(Duration::from_secs(5));
            let (done_tx, done_rx) = mpsc::channel();

            let peer = thread::spawn(move || {
                // Trigger a TLS 1.3 KeyUpdate (a record with no application data) and flush it.
                client.tls.as_mut().unwrap().refresh_traffic_keys();
                client.send(&[]).unwrap();

                // Wait until the server confirms wait_for_message timed out despite the KeyUpdate.
                done_rx.recv().unwrap();

                // Now send two small messages back-to-back so the second is already decrypted when
                // the server waits for it.
                let mut msg = vec![0u8; HEADER_LEN];
                msg[4] = MessageKind::LoggedIn as u8;
                let mut two = Vec::with_capacity(msg.len() * 2);
                two.extend_from_slice(&msg);
                two.extend_from_slice(&msg);
                client.send(&two).unwrap();
            });
            // The key update has arrived, so the wait below has a record to ignore.
            let limit = Some(Duration::from_secs(2));
            server.stream.set_read_timeout(limit).unwrap();
            assert_eq!(server.stream.peek(&mut [0u8; 1]).unwrap(), 1);

            // KeyUpdate alone does not wake wait_for_message, so the short limit expires.
            assert_eq!(
                server.wait_for_message(Some(Duration::from_millis(120))),
                Err(ConnectionError::TimedOut)
            );
            done_tx.send(()).unwrap();

            // Once real application data arrives, wait_for_message returns without consuming it.
            server
                .wait_for_message(Some(Duration::from_secs(2)))
                .unwrap();
            let mut body = Vec::new();
            assert_eq!(
                server
                    .receive(&[MessageKind::LoggedIn], None, &mut body)
                    .unwrap(),
                MessageKind::LoggedIn
            );
            assert!(body.is_empty());

            // Second message was already decrypted; wait_for_message returns immediately.
            server
                .wait_for_message(Some(Duration::from_secs(2)))
                .unwrap();
            assert_eq!(
                server
                    .receive(&[MessageKind::LoggedIn], None, &mut body)
                    .unwrap(),
                MessageKind::LoggedIn
            );
            peer.join().unwrap();
        }

        #[test]
        fn test_tls_eof_and_corrupted_record_errors() {
            // Abrupt close without TLS close_notify -> Lost(UnexpectedEof).
            {
                let (client, mut server) = connected_tls_pair(Duration::from_secs(2));
                drop(client);
                assert_eq!(
                    server.wait_for_message(Some(Duration::from_secs(2))),
                    Err(ConnectionError::Lost(io::ErrorKind::UnexpectedEof))
                );
            }

            // Clean close_notify after a message delivers the message first, then UnexpectedEof.
            {
                let (mut client, mut server) = connected_tls_pair(Duration::from_secs(2));
                let mut msg = vec![0u8; HEADER_LEN];
                msg[4] = MessageKind::LoggedIn as u8;
                client.send(&msg).unwrap();
                client.tls.as_mut().unwrap().send_close_notify();
                client.send(&[]).unwrap();

                server
                    .wait_for_message(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut body = Vec::new();
                assert_eq!(
                    server
                        .receive(&[MessageKind::LoggedIn], None, &mut body)
                        .unwrap(),
                    MessageKind::LoggedIn
                );
                assert_eq!(
                    server.wait_for_message(Some(Duration::from_secs(2))),
                    Err(ConnectionError::Lost(io::ErrorKind::UnexpectedEof))
                );
                // Until here, only the goodbye can have ended the stream.
                drop(client);
            }

            // Corrupted TLS record after handshake -> Lost(InvalidData).
            {
                let (client, mut server) = connected_tls_pair(Duration::from_secs(2));
                let mut raw_client = client.stream.try_clone().unwrap();
                // Write a bogus TLS ApplicationData record directly on the socket.
                raw_client
                    .write_all(&[0x17, 0x03, 0x03, 0x00, 0x20])
                    .unwrap();
                raw_client.write_all(&[0xaa; 32]).unwrap();
                drop(raw_client);
                drop(client);

                let mut body = Vec::new();
                assert!(matches!(
                    server.receive(&[MessageKind::LoggedIn], None, &mut body),
                    Err(ReceiveError::Connection(ConnectionError::Lost(
                        io::ErrorKind::InvalidData
                    )))
                ));
            }
        }
    }
}
