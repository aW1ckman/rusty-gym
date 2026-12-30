use std::{
    io::{self, Read, Write},
    net::TcpStream,
    time::{Duration, Instant},
};

use crate::core::batch::ConnectionError;
use crate::remote::protocol::{BatchShape, HEADER_LEN, Header, MessageError, MessageKind};

// Windows accepts a write of any size at once, however slowly the other end reads. Smaller writes
// keep the time limit in force there, and limit what the system has to hold.
const MAX_WRITE_LEN: usize = 1024 * 1024;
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

/// Framed TCP connection that enforces one deadline across each sent or received message.
pub(super) struct Connection {
    stream: TcpStream,
    timeout: Duration,
}

/// Errors produced while receiving a framed message.
#[derive(Debug)]
pub(super) enum ReceiveError {
    Connection(ConnectionError),
    Message(MessageError),
}

impl Connection {
    /// Wraps `stream` with a per-message `timeout` and turns on `TCP_NODELAY`.
    /// Fails if enabling `TCP_NODELAY` fails.
    pub(super) fn new(stream: TcpStream, timeout: Duration) -> io::Result<Self> {
        stream.set_nodelay(true)?;
        Ok(Connection { stream, timeout })
    }

    /// Creates a fresh deadline from this connection's timeout.
    pub(super) fn deadline(&self) -> Deadline {
        Deadline::from_timeout(self.timeout)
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

    // Fails once no time is left, or if the socket refuses the limit.
    fn limit_next_read(&self, deadline: &Deadline) -> Result<(), ConnectionError> {
        let timeout = deadline.socket_timeout()?;
        match self.stream.set_read_timeout(timeout) {
            // macOS refuses every option once a connection is closed in both directions. What has
            // arrived can still be read, such as the reason for closing, and such a read never
            // waits.
            Err(err) if err.kind() == io::ErrorKind::InvalidInput => Ok(()),
            result => result.map_err(map_io_error),
        }
    }

    /// Waits until at least one byte can be read, without consuming it.
    /// `None` waits without a time limit; `Some(limit)` fails with [`ConnectionError::TimedOut`]
    /// once that time has passed. Fails with [`ConnectionError::Lost`] if the peer closes or the
    /// socket errors.
    pub(super) fn wait_for_message(
        &mut self,
        limit: Option<Duration>,
    ) -> Result<(), ConnectionError> {
        let deadline = match limit {
            Some(limit) => Deadline::from_timeout(limit),
            None => Deadline::None,
        };
        let mut byte = [0u8; 1];
        loop {
            self.limit_next_read(&deadline)?;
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
        while !buf.is_empty() {
            self.limit_next_read(deadline)?;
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
}
