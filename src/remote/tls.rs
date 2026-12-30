use std::{
    fmt,
    fs::File,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
};

use rustls::{
    CertificateError, ClientConfig, ClientConnection, Connection as RustlsConnection,
    Error as RustlsError, RootCertStore, ServerConfig, ServerConnection,
    client::Resumption,
    crypto::aws_lc_rs,
    pki_types::{CertificateDer, PrivateKeyDer, ServerName, pem::PemObject},
    server::NoServerSessionStorage,
    sign::{CertifiedKey, SingleCertAndKey},
    version::TLS13,
};

use crate::core::batch::ConnectionError;
use crate::remote::{client::Tls, log::Log, watch::Watch};

const MAX_PEM_FILE_LEN: usize = 1024 * 1024;

/// Errors returned when loading or validating a server certificate and private key.
/// No variant contains a key or any file contents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TlsError {
    Io { path: PathBuf, kind: io::ErrorKind },
    TooLarge { path: PathBuf },
    NoCertificate { path: PathBuf },
    InvalidCertificate { path: PathBuf },
    NoPrivateKey { path: PathBuf },
    InvalidPrivateKey { path: PathBuf },
    KeyMismatch { chain: PathBuf, key: PathBuf },
    Config,
}

impl TlsError {
    /// Returns the [`io::ErrorKind`] to report when loading TLS files during server start-up fails.
    pub(super) fn io_kind(&self) -> io::ErrorKind {
        match self {
            TlsError::Io { kind, .. } => *kind,
            TlsError::TooLarge { .. }
            | TlsError::NoCertificate { .. }
            | TlsError::InvalidCertificate { .. }
            | TlsError::NoPrivateKey { .. }
            | TlsError::InvalidPrivateKey { .. }
            | TlsError::KeyMismatch { .. } => io::ErrorKind::InvalidInput,
            TlsError::Config => io::ErrorKind::Other,
        }
    }
}

impl fmt::Display for TlsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TlsError::Io { path, kind } => write!(
                f,
                "cannot read TLS file {} ({kind}); check the path and permissions",
                path.display()
            ),
            TlsError::TooLarge { path } => write!(
                f,
                "TLS file {} exceeds 1 MiB; pass a PEM certificate or private key file",
                path.display()
            ),
            TlsError::NoCertificate { path } => write!(
                f,
                "certificate file {} contains no PEM certificate; pass a PEM certificate chain",
                path.display()
            ),
            TlsError::InvalidCertificate { path } => write!(
                f,
                "certificate file {} is not valid PEM; pass a PEM certificate chain",
                path.display()
            ),
            TlsError::NoPrivateKey { path } => write!(
                f,
                "private key file {} contains no PEM private key; pass a PEM private key",
                path.display()
            ),
            TlsError::InvalidPrivateKey { path } => write!(
                f,
                "private key file {} is not a valid PEM private key; pass a single supported private key",
                path.display()
            ),
            TlsError::KeyMismatch { chain, key } => write!(
                f,
                "certificate {} and private key {} do not match; use the key that belongs to the certificate",
                chain.display(),
                key.display()
            ),
            TlsError::Config => write!(
                f,
                "cannot initialise TLS 1.3; check the certificate and private key"
            ),
        }
    }
}

impl std::error::Error for TlsError {}

/// Live TLS configuration shared by every connection on a server.
pub(super) struct ServerTls {
    chain_path: PathBuf,
    key_path: PathBuf,
    config: RwLock<Arc<ServerConfig>>,
    watch: Watch<(Vec<u8>, Vec<u8>)>,
}

impl ServerTls {
    /// Loads a certificate chain and private key from `chain_path` and `key_path`, checking that
    /// they belong together.
    /// Fails with [`TlsError`] if either file cannot be read, is too large, is not valid PEM, or
    /// if the key does not match the certificate.
    pub(super) fn load(chain_path: PathBuf, key_path: PathBuf) -> Result<Self, TlsError> {
        let pair = read_pair(&chain_path, &key_path)?;
        let config = build_server_config(&chain_path, &key_path, &pair.0, &pair.1)?;
        Ok(ServerTls {
            chain_path,
            key_path,
            config: RwLock::new(Arc::new(config)),
            watch: Watch::new(pair),
        })
    }

    /// Starts a new server TLS session using the currently active certificate.
    pub(super) fn new_session(&self) -> Result<Session, TlsError> {
        let config = Arc::clone(&self.config.read().unwrap_or_else(|err| err.into_inner()));
        ServerConnection::new(config)
            .map(|conn| Session(RustlsConnection::Server(conn)))
            .map_err(|_| TlsError::Config)
    }

    /// Re-reads the certificate and key files and applies a new pair once two readings in a row
    /// agree. Keeps the existing certificate on any error. Records in `log` a new
    /// certificate, and each distinct reason for an error once.
    pub(super) fn refresh(&self, log: &Log) {
        if self.refresh_with(|reason| log.certificate_refused(reason)) {
            log.certificate_renewed();
        }
    }

    /// Returns whether a new certificate took effect.
    fn refresh_with(&self, report: impl FnMut(&str)) -> bool {
        let mut is_renewed = false;
        self.watch.refresh(
            || read_pair(&self.chain_path, &self.key_path),
            |(chain, key)| build_server_config(&self.chain_path, &self.key_path, chain, key),
            |new_config| {
                let mut guard = self.config.write().unwrap_or_else(|err| err.into_inner());
                *guard = Arc::new(new_config);
                is_renewed = true;
            },
            report,
        );
        is_renewed
    }
}

/// Client-side TLS settings built from [`Tls`].
pub(super) struct ClientTls {
    config: Arc<ClientConfig>,
}

impl ClientTls {
    /// Builds a TLS 1.3 client configuration from `tls`, which must not be [`Tls::Off`].
    /// Fails with [`ConnectionError::Insecure`] if a PEM certificate is missing or invalid.
    pub(super) fn new(tls: &Tls) -> Result<Self, ConnectionError> {
        let mut roots = RootCertStore::empty();
        match tls {
            Tls::Off => unreachable!("ClientTls::new is only called when TLS is enabled"),
            Tls::PublicAuthorities => {
                roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            }
            Tls::Certificate(pem) => {
                let mut certs = Vec::new();
                for item in CertificateDer::pem_slice_iter(pem) {
                    let cert = item.map_err(|_| ConnectionError::Insecure {
                        message:
                            "TLS certificate PEM is invalid; pass a valid PEM certificate as tls"
                                .to_string(),
                    })?;
                    certs.push(cert);
                }
                if certs.is_empty() {
                    return Err(ConnectionError::Insecure {
                        message: "TLS certificate PEM contains no certificate; pass a PEM certificate as tls".to_string(),
                    });
                }
                for cert in certs {
                    roots.add(cert).map_err(|_| ConnectionError::Insecure {
                        message: "TLS certificate PEM is not a valid X.509 certificate; pass a valid PEM certificate as tls".to_string(),
                    })?;
                }
            }
        }

        let provider = Arc::new(aws_lc_rs::default_provider());
        let mut config = ClientConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&TLS13])
            .map_err(|_| ConnectionError::Lost(io::ErrorKind::InvalidInput))?
            .with_root_certificates(roots)
            .with_no_client_auth();
        config.resumption = Resumption::disabled();
        config.enable_early_data = false;

        Ok(ClientTls {
            config: Arc::new(config),
        })
    }

    /// Starts a client TLS session checking the server certificate against `host`.
    /// Fails with [`ConnectionError::Insecure`] if `host` is not a valid DNS name or IP address.
    pub(super) fn new_session(&self, host: &str) -> Result<Session, ConnectionError> {
        let server_name =
            ServerName::try_from(host.to_string()).map_err(|_| ConnectionError::Insecure {
                message:
                    "server address has an invalid host name for TLS; use a DNS name or IP address"
                        .to_string(),
            })?;
        let conn = ClientConnection::new(Arc::clone(&self.config), server_name)
            .map_err(|_| ConnectionError::Lost(io::ErrorKind::InvalidInput))?;
        Ok(Session(RustlsConnection::Client(conn)))
    }
}

/// Decrypted buffer state after processing incoming TLS packets.
pub(super) struct PacketInfo {
    pub(super) plaintext_bytes: usize,
    pub(super) peer_closed: bool,
}

/// Opaque TLS protocol error returned by [`Session::process_new_packets`].
#[derive(Debug)]
pub(super) struct SessionError(RustlsError);

/// One TLS 1.3 connection of either side, without a socket.
pub(super) struct Session(RustlsConnection);

impl Session {
    pub(super) fn is_handshaking(&self) -> bool {
        self.0.is_handshaking()
    }

    pub(super) fn wants_read(&self) -> bool {
        self.0.wants_read()
    }

    pub(super) fn wants_write(&self) -> bool {
        self.0.wants_write()
    }

    pub(super) fn read_tls(&mut self, rd: &mut dyn Read) -> io::Result<usize> {
        self.0.read_tls(rd)
    }

    pub(super) fn write_tls(&mut self, wr: &mut dyn Write) -> io::Result<usize> {
        self.0.write_tls(wr)
    }

    pub(super) fn process_new_packets(&mut self) -> Result<PacketInfo, SessionError> {
        let state = self.0.process_new_packets().map_err(SessionError)?;
        Ok(PacketInfo {
            plaintext_bytes: state.plaintext_bytes_to_read(),
            peer_closed: state.peer_has_closed(),
        })
    }

    pub(super) fn read_plaintext(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.reader().read(buf)
    }

    pub(super) fn write_plaintext(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.writer().write(buf)
    }

    #[cfg(test)]
    pub(super) fn refresh_traffic_keys(&mut self) {
        match &mut self.0 {
            RustlsConnection::Client(conn) => {
                conn.refresh_traffic_keys().expect("refresh client keys");
            }
            RustlsConnection::Server(conn) => {
                conn.refresh_traffic_keys().expect("refresh server keys");
            }
        }
    }

    #[cfg(test)]
    pub(super) fn send_close_notify(&mut self) {
        self.0.send_close_notify();
    }

    #[cfg(test)]
    pub(super) fn protocol_version(&self) -> Option<rustls::ProtocolVersion> {
        self.0.protocol_version()
    }

    /// Maps a handshake error to a [`ConnectionError`].
    /// `wrote_any` is whether this side has already written any TLS bytes on the socket.
    pub(super) fn handshake_error(&self, err: SessionError, wrote_any: bool) -> ConnectionError {
        match &self.0 {
            RustlsConnection::Server(_) => match err.0 {
                RustlsError::InvalidMessage(_) if !wrote_any => ConnectionError::Insecure {
                    message: "this server encrypts connections; turn on tls in the client"
                        .to_string(),
                },
                _ => ConnectionError::Lost(io::ErrorKind::InvalidData),
            },
            RustlsConnection::Client(_) => map_client_handshake_error(err.0),
        }
    }
}

fn map_client_handshake_error(err: RustlsError) -> ConnectionError {
    match err {
        RustlsError::InvalidCertificate(cert_err) => {
            let message = match cert_err {
                CertificateError::Expired | CertificateError::ExpiredContext { .. } => {
                    "server certificate has expired; ask the server owner to renew it"
                }
                CertificateError::NotValidYet | CertificateError::NotValidYetContext { .. } => {
                    "server certificate is not valid yet; check the system clock or ask the server owner for a valid certificate"
                }
                CertificateError::NotValidForName
                | CertificateError::NotValidForNameContext { .. } => {
                    "server certificate is not valid for this address; check the server address or ask the server owner for a matching certificate"
                }
                CertificateError::UnknownIssuer | CertificateError::BadSignature => {
                    "server certificate is not trusted; pass the certificate that the server's owner gave you as tls, or ask the owner about it"
                }
                _ => {
                    "server certificate could not be verified; ask the server owner to check it"
                }
            };
            ConnectionError::Insecure {
                message: message.to_string(),
            }
        }
        RustlsError::InvalidMessage(_) => ConnectionError::Insecure {
            message: "server does not encrypt connections; check the address, or ask the server owner to turn on encryption".to_string(),
        },
        RustlsError::NoCertificatesPresented => ConnectionError::Insecure {
            message: "server presented no certificate; check the server's TLS configuration"
                .to_string(),
        },
        RustlsError::PeerIncompatible(_) => ConnectionError::Insecure {
            message: "server does not support TLS 1.3; use a server that supports TLS 1.3"
                .to_string(),
        },
        _ => ConnectionError::Lost(io::ErrorKind::InvalidData),
    }
}

fn read_pem_file(path: &Path) -> Result<Vec<u8>, TlsError> {
    let file = File::open(path).map_err(|err| TlsError::Io {
        path: path.to_path_buf(),
        kind: err.kind(),
    })?;
    let mut bytes = Vec::new();
    file.take(MAX_PEM_FILE_LEN as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| TlsError::Io {
            path: path.to_path_buf(),
            kind: err.kind(),
        })?;
    if bytes.len() > MAX_PEM_FILE_LEN {
        return Err(TlsError::TooLarge {
            path: path.to_path_buf(),
        });
    }
    Ok(bytes)
}

fn read_pair(chain_path: &Path, key_path: &Path) -> Result<(Vec<u8>, Vec<u8>), TlsError> {
    let chain = read_pem_file(chain_path)?;
    let key = read_pem_file(key_path)?;
    Ok((chain, key))
}

fn build_server_config(
    chain_path: &Path,
    key_path: &Path,
    chain_bytes: &[u8],
    key_bytes: &[u8],
) -> Result<ServerConfig, TlsError> {
    let mut certs = Vec::new();
    for item in CertificateDer::pem_slice_iter(chain_bytes) {
        let cert = item.map_err(|_| TlsError::InvalidCertificate {
            path: chain_path.to_path_buf(),
        })?;
        certs.push(cert);
    }
    if certs.is_empty() {
        return Err(TlsError::NoCertificate {
            path: chain_path.to_path_buf(),
        });
    }

    let mut keys = Vec::new();
    for item in PrivateKeyDer::pem_slice_iter(key_bytes) {
        let key = item.map_err(|_| TlsError::InvalidPrivateKey {
            path: key_path.to_path_buf(),
        })?;
        keys.push(key);
    }
    if keys.is_empty() {
        return Err(TlsError::NoPrivateKey {
            path: key_path.to_path_buf(),
        });
    }
    if keys.len() > 1 {
        return Err(TlsError::InvalidPrivateKey {
            path: key_path.to_path_buf(),
        });
    }
    let key = keys.pop().expect("checked non-empty");

    let provider = Arc::new(aws_lc_rs::default_provider());
    let signing_key =
        provider
            .key_provider
            .load_private_key(key)
            .map_err(|_| TlsError::InvalidPrivateKey {
                path: key_path.to_path_buf(),
            })?;
    let certified_key = CertifiedKey::new(certs, signing_key);
    certified_key
        .keys_match()
        .map_err(|_| TlsError::KeyMismatch {
            chain: chain_path.to_path_buf(),
            key: key_path.to_path_buf(),
        })?;

    let mut config = ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&TLS13])
        .map_err(|_| TlsError::Config)?
        .with_no_client_auth()
        .with_cert_resolver(Arc::new(SingleCertAndKey::from(certified_key)));
    config.session_storage = Arc::new(NoServerSessionStorage {});
    config.send_tls13_tickets = 0;
    config.max_early_data_size = 0;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        sync::atomic::{AtomicU64, Ordering},
    };

    use super::*;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("rusty-gym-tls-test-{}-{id}", std::process::id()));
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

    #[test]
    fn test_server_tls_rejects_mismatched_and_invalid_files_without_leaking_contents() {
        let dir = TempDir::new();
        let key_text = fs::read_to_string(fixture("server.key")).unwrap();
        let key_line = key_text.lines().nth(1).unwrap();

        // Mismatched key.
        let err = ServerTls::load(fixture("server.pem"), fixture("renewed.key"))
            .err()
            .unwrap();
        assert!(matches!(err, TlsError::KeyMismatch { .. }), "{err:?}");
        assert_eq!(err.io_kind(), io::ErrorKind::InvalidInput);
        assert!(!err.to_string().contains(key_line));

        // Missing file.
        let err = ServerTls::load(dir.file("missing.pem"), fixture("server.key"))
            .err()
            .unwrap();
        assert_eq!(err.io_kind(), io::ErrorKind::NotFound);

        // Private key where certificate is expected -> NoCertificate, and key never leaks.
        let err = ServerTls::load(fixture("server.key"), fixture("server.key"))
            .err()
            .unwrap();
        assert!(matches!(err, TlsError::NoCertificate { .. }), "{err:?}");
        assert!(!err.to_string().contains(key_line));
        assert!(!format!("{err:?}").contains(key_line));

        // Corrupt PEM with canary text inside -> canary never appears in error.
        let canary = "SECRET_PRIVATE_KEY_CANARY_42";
        let bad_key = dir.file("bad.key");
        fs::write(
            &bad_key,
            format!("-----BEGIN PRIVATE KEY-----\n{canary}\n-----END PRIVATE KEY-----\n"),
        )
        .unwrap();
        let err = ServerTls::load(fixture("server.pem"), bad_key)
            .err()
            .unwrap();
        assert!(matches!(err, TlsError::InvalidPrivateKey { .. }), "{err:?}");
        assert!(!err.to_string().contains(canary));
        assert!(!format!("{err:?}").contains(canary));
    }

    #[test]
    fn test_server_tls_refresh_requires_two_matching_readings_and_keeps_old_on_mismatch() {
        let dir = TempDir::new();
        let chain = dir.file("cert.pem");
        let key = dir.file("cert.key");
        fs::copy(fixture("server.pem"), &chain).unwrap();
        fs::copy(fixture("server.key"), &key).unwrap();

        let tls = ServerTls::load(chain.clone(), key.clone()).unwrap();
        assert_eq!(tls.watch.parse_count(), 1);
        let initial = Arc::clone(&tls.config.read().unwrap());

        let mut errors = Vec::new();
        tls.refresh_with(|msg| errors.push(msg.to_string()));
        assert_eq!(tls.watch.parse_count(), 1);
        assert!(errors.is_empty());

        // Half-finished renewal: chain replaced, key still old. Even two readings keep the old
        // certificate and report the mismatch once.
        fs::copy(fixture("renewed.pem"), &chain).unwrap();
        tls.refresh_with(|msg| errors.push(msg.to_string()));
        assert!(errors.is_empty());
        assert!(Arc::ptr_eq(&initial, &tls.config.read().unwrap()));
        tls.refresh_with(|msg| errors.push(msg.to_string()));
        assert_eq!(errors.len(), 1);
        assert!(errors[0].contains("do not match"), "{}", errors[0]);
        assert!(Arc::ptr_eq(&initial, &tls.config.read().unwrap()));
        let parses_after_mismatch = tls.watch.parse_count();
        tls.refresh_with(|msg| errors.push(msg.to_string()));
        assert_eq!(errors.len(), 1);
        assert_eq!(tls.watch.parse_count(), parses_after_mismatch);

        // Finishing the renewal applies after two readings.
        fs::copy(fixture("renewed.key"), &key).unwrap();
        tls.refresh_with(|msg| errors.push(msg.to_string()));
        assert!(Arc::ptr_eq(&initial, &tls.config.read().unwrap()));
        tls.refresh_with(|msg| errors.push(msg.to_string()));
        assert!(!Arc::ptr_eq(&initial, &tls.config.read().unwrap()));
        assert_eq!(errors.len(), 1);
    }

    #[test]
    fn test_client_tls_rejects_empty_and_invalid_pem() {
        let canary = "CANARY_PEM_TEXT_99";
        let empty = ClientTls::new(&Tls::Certificate(canary.as_bytes().to_vec()))
            .err()
            .unwrap();
        match &empty {
            ConnectionError::Insecure { message } => {
                assert!(message.contains("no certificate"), "{message}");
                assert!(!message.contains(canary), "{message}");
            }
            other => panic!("expected Insecure, got {other:?}"),
        }

        let bad_pem = format!("-----BEGIN CERTIFICATE-----\n{canary}\n-----END CERTIFICATE-----\n");
        let invalid = ClientTls::new(&Tls::Certificate(bad_pem.into_bytes()))
            .err()
            .unwrap();
        match &invalid {
            ConnectionError::Insecure { message } => {
                assert!(message.contains("invalid"), "{message}");
                assert!(!message.contains(canary), "{message}");
            }
            other => panic!("expected Insecure, got {other:?}"),
        }
    }

    #[test]
    fn test_tls_uses_tls13_only_without_tickets_or_early_data() {
        let server_tls = ServerTls::load(fixture("server.pem"), fixture("server.key")).unwrap();
        {
            let cfg = server_tls.config.read().unwrap();
            assert_eq!(cfg.send_tls13_tickets, 0);
            assert_eq!(cfg.max_early_data_size, 0);
        }

        let pem = fs::read(fixture("server.pem")).unwrap();
        let client_tls = ClientTls::new(&Tls::Certificate(pem)).unwrap();
        assert!(!client_tls.config.enable_early_data);

        let mut client = client_tls.new_session("127.0.0.1").unwrap();
        let mut server = server_tls.new_session().unwrap();
        let mut wire = Vec::new();
        while client.is_handshaking() || server.is_handshaking() {
            while client.wants_write() {
                client.write_tls(&mut wire).unwrap();
            }
            if !wire.is_empty() {
                let mut slice = wire.as_slice();
                while !slice.is_empty() {
                    server.read_tls(&mut slice).unwrap();
                }
                wire.clear();
                server.process_new_packets().unwrap();
            }
            while server.wants_write() {
                server.write_tls(&mut wire).unwrap();
            }
            if !wire.is_empty() {
                let mut slice = wire.as_slice();
                while !slice.is_empty() {
                    client.read_tls(&mut slice).unwrap();
                }
                wire.clear();
                client.process_new_packets().unwrap();
            }
        }
        assert_eq!(
            client.protocol_version(),
            Some(rustls::ProtocolVersion::TLSv1_3)
        );
        assert_eq!(
            server.protocol_version(),
            Some(rustls::ProtocolVersion::TLSv1_3)
        );
        // Neither side emits post-handshake session tickets.
        assert!(!server.wants_write());
    }
}
