use std::{
    io,
    net::{SocketAddr, TcpStream, ToSocketAddrs},
    time::Duration,
};

use crate::core::{
    batch::{Batch, BatchError, BatchStep, ConnectionError, validate_actions},
    environment::Environment,
    spaces::Space,
};
use crate::envs::spec::BatchSpec;
use crate::remote::{
    connection::{Connection, Deadline, ReceiveError, map_io_error},
    protocol::{
        BatchShape, MessageError, MessageKind, Refusal, StepBuffers, decode_failed,
        decode_observations, decode_opened, decode_stepped, encode_open, encode_reset, encode_step,
    },
};

/// Address and per-operation time limit for a remote batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteConfig {
    pub address: String,
    pub timeout: Duration,
}

impl RemoteConfig {
    /// Creates a configuration for `address` with a 30-second timeout.
    pub fn new(address: impl Into<String>) -> Self {
        RemoteConfig {
            address: address.into(),
            timeout: Duration::from_secs(30),
        }
    }
}

/// Client that implements [`Batch`] by forwarding `reset` and `step` to a server.
pub(crate) struct RemoteBatch {
    shape: BatchShape,
    observation_bounds: Space,
    action_space: Space,
    state: Result<Connection, ConnectionError>,
    wire_out: Vec<u8>,
    wire_in: Vec<u8>,
    observations: Vec<f32>,
    step_buffers: StepBuffers,
}

fn connect_with_timeout(address: &str, timeout: Duration) -> Result<TcpStream, ConnectionError> {
    let addrs: Vec<SocketAddr> = address
        .to_socket_addrs()
        .map_err(|err| ConnectionError::Lost(err.kind()))?
        .collect();
    if addrs.is_empty() {
        return Err(ConnectionError::Lost(io::ErrorKind::NotFound));
    }

    let deadline = Deadline::from_timeout(timeout);
    let mut last_err = None;
    for addr in addrs {
        let attempt_timeout = match deadline.remaining() {
            Ok(Some(left)) => left,
            Ok(None) => timeout,
            Err(err) => {
                last_err = Some(err);
                break;
            }
        };
        match TcpStream::connect_timeout(&addr, attempt_timeout) {
            Ok(stream) => return Ok(stream),
            Err(err) => last_err = Some(map_io_error(err)),
        }
    }

    Err(last_err.unwrap_or(ConnectionError::Lost(io::ErrorKind::NotFound)))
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
) -> Result<(), ConnectionError> {
    if conn.receive(&[expected, MessageKind::Failed], shape, body)? == expected {
        return Ok(());
    }
    let Refusal { code, message } = decode_failed(body)?;
    Err(ConnectionError::Refused { code, message })
}

impl RemoteBatch {
    /// Connects to a server, opens `spec`, and checks the server's reply against `env` from
    /// [`BatchSpec::validate`].
    /// Fails with a [`ConnectionError`] if connecting fails, the server refuses the batch, the
    /// reply is invalid or the timeout expires.
    pub(crate) fn connect(
        spec: &BatchSpec,
        env: &dyn Environment,
        config: &RemoteConfig,
    ) -> Result<Self, ConnectionError> {
        let stream = connect_with_timeout(&config.address, config.timeout)?;
        let mut conn = Connection::new(stream, config.timeout).map_err(map_io_error)?;

        let mut wire_out = Vec::new();
        let mut wire_in = Vec::new();
        encode_open(spec, &mut wire_out);
        conn.send(&wire_out)?;

        receive_reply(&mut conn, MessageKind::Opened, None, &mut wire_in)?;
        let shape = decode_opened(&wire_in, spec.count)?;
        if BatchShape::for_batch(spec.count, env) != Some(shape) {
            return Err(ConnectionError::InvalidReply);
        }

        let observations = Vec::with_capacity(shape.env_count() * shape.observation_len());
        let step_buffers = StepBuffers::new(&shape);

        Ok(RemoteBatch {
            shape,
            observation_bounds: env.observation_bounds(),
            action_space: env.action_space(),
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
        conn.send(&self.wire_out)?;
        receive_reply(conn, expected, Some(&self.shape), &mut self.wire_in)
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

    fn observation_len(&self) -> usize {
        self.shape.observation_len()
    }

    fn observation_bounds(&self) -> Space {
        self.observation_bounds.clone()
    }

    fn action_space(&self) -> Space {
        self.action_space.clone()
    }

    fn reset(&mut self, seed: Option<u64>) -> Result<&[f32], BatchError> {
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
        Ok(&self.observations)
    }

    fn step(&mut self, actions: &[usize]) -> Result<BatchStep<'_>, BatchError> {
        self.check_usable()?;
        validate_actions(actions, self.shape.env_count(), self.shape.num_actions())?;
        encode_step(actions, &mut self.wire_out);
        let result = self.exchange(MessageKind::Stepped).and_then(|()| {
            Ok(decode_stepped(
                &self.wire_in,
                &self.shape,
                &mut self.step_buffers,
            )?)
        });
        self.end_on_error(result)?;
        Ok(self.step_buffers.as_step())
    }
}

#[cfg(test)]
mod tests {
    use std::{
        io::Write,
        net::TcpListener,
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };

    use super::*;
    use crate::core::batch::Autoreset;
    use crate::core::batch::RefusalCode;
    use crate::envs::spec::EnvSpec;
    use crate::remote::protocol::{
        ANY_KIND, HEADER_LEN, Refusal, decode_open, encode_failed, encode_observations,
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
        let spec = BatchSpec {
            env: EnvSpec::CartPole,
            count,
            autoreset: Autoreset::SameStep,
        };
        let first = spec.validate().unwrap();
        let config = RemoteConfig {
            address: addr.to_string(),
            timeout,
        };
        RemoteBatch::connect(&spec, first.as_ref(), &config)
    }

    fn handshake_opened(conn: &mut Connection, count: usize) -> BatchShape {
        let mut body = Vec::new();
        let mut out = Vec::new();
        assert_eq!(
            conn.receive(ANY_KIND, None, &mut body).unwrap(),
            MessageKind::Open
        );
        let spec = decode_open(&body).unwrap();
        assert_eq!(spec.count, count);
        let shape = BatchShape::new(count, 4, 2).unwrap();
        encode_opened(&shape, &mut out);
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
        let err = batch.step(&[0, 1]).unwrap_err();
        assert!(matches!(
            err,
            BatchError::Connection(ConnectionError::Lost(_))
        ));

        assert_eq!(batch.step(&[0, 1]), Err(err.clone()));
        assert_eq!(batch.reset(Some(1)), Err(err.clone()));
        assert_eq!(batch.step(&[0]), Err(err));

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
            let mut out = Vec::new();
            encode_observations(&[1.0; 8], &mut out);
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
            batch.step(&[0, 1]),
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

            let mut out = Vec::new();
            encode_observations(&[0.5; COUNT * 4], &mut out);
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
        // 165 bytes at 15 ms each would take nearly 2.5 seconds; the whole-message deadline must
        // cut it off well before that.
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
        assert_eq!(batch.step(&[0, 1]), Err(expected.clone()));
        assert_eq!(batch.reset(None), Err(expected));
        server_step.join().unwrap();
    }

    #[test]
    fn test_wrong_replies_are_rejected() {
        // Opened with another observation length.
        let (addr, server) = spawn_fake_server(|stream| {
            let mut conn = Connection::new(stream, Duration::from_secs(5)).unwrap();
            let mut body = Vec::new();
            assert_eq!(
                conn.receive(ANY_KIND, None, &mut body).unwrap(),
                MessageKind::Open
            );
            let wrong_shape = BatchShape::new(2, 5, 2).unwrap();
            let mut out = Vec::new();
            encode_opened(&wrong_shape, &mut out);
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
            let mut out = Vec::new();
            encode_observations(&[0.0; 8], &mut out);
            conn.send(&out).unwrap();
        });
        let mut batch = connect_cartpole(addr, 2, Duration::from_secs(5)).unwrap();
        assert_eq!(
            batch.step(&[0, 1]),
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
            let step = BatchStep {
                observations: &[0.0; 8],
                rewards: &[1.0, 1.0],
                terminated: &[false, false],
                truncated: &[false, false],
                final_indices: &[],
                final_observations: &[],
            };
            let mut out = Vec::new();
            encode_stepped(&step, &mut out);
            // Flip terminated[0] to true while leaving finished_count at 0.
            let terminated_offset = HEADER_LEN + 8 * 4 + 2 * 4;
            out[terminated_offset] = 1;
            conn.send(&out).unwrap();
        });
        let mut batch = connect_cartpole(addr, 2, Duration::from_secs(5)).unwrap();
        assert_eq!(
            batch.step(&[0, 1]),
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
            batch.step(&[0, 1]),
            Err(BatchError::Connection(ConnectionError::InvalidReply))
        );
        server.join().unwrap();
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
            let mut out = Vec::new();
            encode_observations(&[0.25; 8], &mut out);
            conn.send(&out).unwrap();
        });

        let start = Instant::now();
        assert_eq!(
            connect_cartpole(addr, 2, Duration::ZERO).err(),
            Some(ConnectionError::TimedOut)
        );
        assert!(start.elapsed() < Duration::from_millis(500));

        let mut batch = connect_cartpole(addr, 2, Duration::MAX).unwrap();
        assert_eq!(batch.reset(None).unwrap(), &[0.25; 8]);
        server.join().unwrap();
    }
}
