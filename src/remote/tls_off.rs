//! Stands in for `tls.rs` in a build without the `tls` feature, so that the rest of the crate is
//! written once. No TLS configuration or session can be built, so none of its methods can run.

use std::{
    convert::Infallible,
    fmt,
    io::{self, Read, Write},
    path::PathBuf,
};

use crate::core::batch::ConnectionError;
use crate::remote::{client::Tls, log::Log};

/// Error returned because this build has no support for TLS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct TlsError;

impl TlsError {
    pub(super) fn io_kind(&self) -> io::ErrorKind {
        io::ErrorKind::Unsupported
    }
}

impl fmt::Display for TlsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "this build has no support for TLS; build with --features tls"
        )
    }
}

impl std::error::Error for TlsError {}

pub(super) struct ServerTls(Infallible);

impl ServerTls {
    pub(super) fn load(_chain_path: PathBuf, _key_path: PathBuf) -> Result<Self, TlsError> {
        Err(TlsError)
    }

    pub(super) fn new_session(&self) -> Result<Session, TlsError> {
        match self.0 {}
    }

    pub(super) fn refresh(&self, _log: &Log) {
        match self.0 {}
    }
}

pub(super) struct ClientTls(Infallible);

impl ClientTls {
    pub(super) fn new(_tls: &Tls) -> Result<Self, ConnectionError> {
        Err(ConnectionError::Insecure {
            message: "this build has no support for TLS; build with --features tls".to_string(),
        })
    }

    pub(super) fn new_session(&self, _host: &str) -> Result<Session, ConnectionError> {
        match self.0 {}
    }
}

pub(super) struct PacketInfo {
    pub(super) plaintext_bytes: usize,
    pub(super) peer_closed: bool,
}

pub(super) struct SessionError(Infallible);

pub(super) struct Session(Infallible);

impl Session {
    pub(super) fn is_handshaking(&self) -> bool {
        match self.0 {}
    }

    pub(super) fn wants_read(&self) -> bool {
        match self.0 {}
    }

    pub(super) fn wants_write(&self) -> bool {
        match self.0 {}
    }

    pub(super) fn read_tls(&mut self, _rd: &mut dyn Read) -> io::Result<usize> {
        match self.0 {}
    }

    pub(super) fn write_tls(&mut self, _wr: &mut dyn Write) -> io::Result<usize> {
        match self.0 {}
    }

    pub(super) fn process_new_packets(&mut self) -> Result<PacketInfo, SessionError> {
        match self.0 {}
    }

    pub(super) fn read_plaintext(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        match self.0 {}
    }

    pub(super) fn write_plaintext(&mut self, _buf: &[u8]) -> io::Result<usize> {
        match self.0 {}
    }

    pub(super) fn handshake_error(&self, _err: SessionError, _wrote_any: bool) -> ConnectionError {
        match self.0 {}
    }
}
