use std::{
    collections::{HashMap, HashSet},
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};

#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

use aws_lc_rs::{digest, rand as crypto_rand};

use crate::remote::{
    limits::{UserBudgets, UserLimits},
    log::Log,
    watch::Watch,
};

const MAX_USERS_FILE_LEN: usize = 16 * 1024 * 1024;
const MAX_USER_NAME_LEN: usize = 64;
const TOKEN_PREFIX: &str = "rgym_";
const TOKEN_RANDOM_BYTES: usize = 32;
const SHA256_BYTES: usize = 32;
const SHA256_HEX_LEN: usize = SHA256_BYTES * 2;
const MIB: u64 = 1024 * 1024;
const LIMIT_OPTIONS: &str = "batches=N, memory-mib=N and steps-at-once=N";

/// Errors returned when reading, validating or updating a users file.
/// No variant carries a token or a token hash.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum UsersError {
    Io {
        path: PathBuf,
        kind: io::ErrorKind,
    },
    TooLarge {
        path: PathBuf,
    },
    NotUtf8 {
        path: PathBuf,
    },
    InvalidLine {
        path: PathBuf,
        line: usize,
        reason: String,
    },
    InvalidName {
        name: String,
    },
    DuplicateName {
        name: String,
    },
    NotFound {
        name: String,
    },
    RandomFailed,
}

impl UsersError {
    /// Returns the [`io::ErrorKind`] to report when loading users during server start-up fails.
    pub(super) fn io_kind(&self) -> io::ErrorKind {
        match self {
            UsersError::Io { kind, .. } => *kind,
            UsersError::TooLarge { .. }
            | UsersError::NotUtf8 { .. }
            | UsersError::InvalidLine { .. }
            | UsersError::InvalidName { .. }
            | UsersError::DuplicateName { .. }
            | UsersError::NotFound { .. } => io::ErrorKind::InvalidInput,
            UsersError::RandomFailed => io::ErrorKind::Other,
        }
    }
}

impl fmt::Display for UsersError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UsersError::Io { path, kind } => write!(
                f,
                "cannot access users file {} ({kind}); check the path and permissions",
                path.display()
            ),
            UsersError::TooLarge { path } => write!(
                f,
                "users file {} exceeds 16 MiB; remove unused entries",
                path.display()
            ),
            UsersError::NotUtf8 { path } => write!(
                f,
                "users file {} is not valid UTF-8; save it as UTF-8 text",
                path.display()
            ),
            UsersError::InvalidLine { path, line, reason } => {
                write!(f, "{}:{line}: {reason}", path.display())
            }
            UsersError::InvalidName { name } => write!(
                f,
                "invalid user name {name:?}; use 1 to {MAX_USER_NAME_LEN} ASCII letters, digits, '-', '_' or '.', and do not start with '-'"
            ),
            UsersError::DuplicateName { name } => write!(
                f,
                "user {name:?} already exists; choose a different name or remove the user first"
            ),
            UsersError::NotFound { name } => {
                write!(f, "user {name:?} is not in the users file; check the name")
            }
            UsersError::RandomFailed => {
                write!(f, "could not generate random bytes for a token; try again")
            }
        }
    }
}

impl std::error::Error for UsersError {}

/// One user loaded from the users file.
pub(super) struct User {
    name: String,
    removed: AtomicBool,
    budgets: UserBudgets,
}

impl User {
    fn new(name: String, limits: UserLimits) -> Self {
        User {
            name,
            removed: AtomicBool::new(false),
            budgets: UserBudgets::new(limits),
        }
    }

    /// Reports whether this user has been removed or had their token hash replaced.
    pub(super) fn is_removed(&self) -> bool {
        self.removed.load(Ordering::Relaxed)
    }

    pub(super) fn name(&self) -> &str {
        &self.name
    }

    /// Returns the resource budgets and step gate for this user.
    pub(super) fn budgets(&self) -> &UserBudgets {
        &self.budgets
    }

    fn mark_removed(&self) {
        self.removed.store(true, Ordering::Relaxed);
    }
}

struct UserEntry {
    name: String,
    hash: [u8; SHA256_BYTES],
    limits: UserLimits,
}

/// Users whose token began or stopped working with a new version of the file.
#[derive(Default)]
struct Changes {
    added: Vec<Arc<User>>,
    withdrawn: Vec<Arc<User>>,
}

/// Live set of users shared by every connection on a server.
pub(super) struct Users {
    path: PathBuf,
    by_hash: RwLock<HashMap<[u8; SHA256_BYTES], Arc<User>>>,
    watch: Watch<Vec<u8>>,
}

impl Users {
    /// Loads and validates the users file at `path`.
    /// Fails with [`UsersError`] if the file cannot be read, exceeds 16 MiB, is not valid UTF-8,
    /// or contains an invalid or duplicate line.
    pub(super) fn load(path: PathBuf) -> Result<Self, UsersError> {
        let bytes = read_file_limited(&path)?;
        let entries = parse_users(&path, &bytes)?;
        let mut by_hash = HashMap::with_capacity(entries.len());
        for entry in entries {
            by_hash.insert(entry.hash, Arc::new(User::new(entry.name, entry.limits)));
        }
        Ok(Users {
            path,
            by_hash: RwLock::new(by_hash),
            watch: Watch::new(bytes),
        })
    }

    /// Looks up the user whose stored hash matches `token`.
    pub(super) fn find(&self, token: &str) -> Option<Arc<User>> {
        let hash = sha256(token.as_bytes());
        let map = self.by_hash.read().unwrap_or_else(|err| err.into_inner());
        map.get(&hash).map(Arc::clone)
    }

    /// Returns how many users there are.
    pub(super) fn count(&self) -> usize {
        let map = self.by_hash.read().unwrap_or_else(|err| err.into_inner());
        map.len()
    }

    /// Re-reads the users file and applies new contents once two readings in a row agree.
    /// Keeps existing users on any read or syntax error. Records in `log` who was added or
    /// withdrawn, and each distinct reason for an error once.
    pub(super) fn refresh(&self, log: &Log) {
        let changes = self.refresh_with(|reason| log.users_file_refused(reason));
        for user in &changes.withdrawn {
            let has_new_token = changes.added.iter().any(|added| added.name == user.name);
            log.access_withdrawn(&user.name, has_new_token);
        }
        for user in &changes.added {
            log.user_added(&user.name);
        }
    }

    fn refresh_with(&self, report: impl FnMut(&str)) -> Changes {
        let mut changes = Changes::default();
        self.watch.refresh(
            || read_file_limited(&self.path),
            |bytes| parse_users(&self.path, bytes),
            |entries| {
                let mut old_map = self.by_hash.write().unwrap_or_else(|err| err.into_inner());
                let mut new_map = HashMap::with_capacity(entries.len());
                for entry in entries {
                    let user = match old_map.get(&entry.hash) {
                        Some(existing) if existing.name == entry.name => {
                            existing.budgets.set_limits(entry.limits);
                            Arc::clone(existing)
                        }
                        _ => {
                            let user = Arc::new(User::new(entry.name, entry.limits));
                            changes.added.push(Arc::clone(&user));
                            user
                        }
                    };
                    new_map.insert(entry.hash, user);
                }
                for (old_hash, old_user) in &*old_map {
                    let kept = new_map
                        .get(old_hash)
                        .is_some_and(|current| Arc::ptr_eq(current, old_user));
                    if !kept {
                        old_user.mark_removed();
                        changes.withdrawn.push(Arc::clone(old_user));
                    }
                }
                *old_map = new_map;
            },
            report,
        );
        changes
    }
}

/// Adds every user in `names` to the users file at `path` with a newly generated token, returning
/// each name with its token. Creates the file if it does not exist, readable only by its owner on
/// Unix, and preserves existing lines, comments and permissions.
/// Fails with [`UsersError`] without modifying the file if any name is invalid, repeated in
/// `names`, or already present, or if reading or writing the file fails.
pub fn add_users(path: &Path, names: &[String]) -> Result<Vec<(String, String)>, UsersError> {
    let mut new_names = HashSet::with_capacity(names.len());
    for name in names {
        validate_name(name)?;
        if !new_names.insert(name.as_str()) {
            return Err(UsersError::DuplicateName { name: name.clone() });
        }
    }

    let (existing_bytes, existing_perms) = match File::open(path) {
        Ok(file) => {
            let perms = file
                .metadata()
                .map_err(|err| io_err(path, err))?
                .permissions();
            let bytes = read_open_file_limited(path, file)?;
            (Some(bytes), Some(perms))
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => (None, None),
        Err(err) => return Err(io_err(path, err)),
    };

    let existing_text = match &existing_bytes {
        Some(bytes) => {
            let entries = parse_users(path, bytes)?;
            let existing_names: HashSet<&str> =
                entries.iter().map(|entry| entry.name.as_str()).collect();
            for name in names {
                if existing_names.contains(name.as_str()) {
                    return Err(UsersError::DuplicateName { name: name.clone() });
                }
            }
            // `parse_users` already validated UTF-8.
            std::str::from_utf8(bytes).expect("validated UTF-8")
        }
        None => "",
    };

    if names.is_empty() && existing_bytes.is_some() {
        return Ok(Vec::new());
    }

    let mut out = String::with_capacity(existing_text.len() + names.len() * 140);
    out.push_str(existing_text);
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }

    let mut created = Vec::with_capacity(names.len());
    for name in names {
        let token = generate_token()?;
        let hash = sha256(token.as_bytes());
        out.push_str(name);
        out.push(' ');
        out.push_str(&encode_hex(&hash));
        out.push('\n');
        created.push((name.clone(), token));
    }

    write_file_atomically(path, out.as_bytes(), existing_perms)?;
    Ok(created)
}

/// Removes `name` from the users file at `path`, keeping every other line, comment and file
/// permission intact.
/// Fails with [`UsersError`] without modifying the file if `name` is invalid or not present, if
/// the file cannot be read or is invalid, or if replacing the file fails.
pub fn remove_user(path: &Path, name: &str) -> Result<(), UsersError> {
    validate_name(name)?;

    let file = File::open(path).map_err(|err| io_err(path, err))?;
    let perms = file
        .metadata()
        .map_err(|err| io_err(path, err))?
        .permissions();
    let bytes = read_open_file_limited(path, file)?;
    let entries = parse_users(path, &bytes)?;

    if !entries.iter().any(|entry| entry.name == name) {
        return Err(UsersError::NotFound {
            name: name.to_string(),
        });
    }

    let existing_text = std::str::from_utf8(&bytes).expect("validated UTF-8");
    let mut out = String::with_capacity(existing_text.len());
    for raw_line in existing_text.split_inclusive('\n') {
        let trimmed = raw_line.trim();
        if !trimmed.is_empty()
            && !trimmed.starts_with('#')
            && trimmed.split_whitespace().next() == Some(name)
        {
            continue;
        }
        out.push_str(raw_line);
    }

    write_file_atomically(path, out.as_bytes(), Some(perms))
}

fn validate_name(name: &str) -> Result<(), UsersError> {
    if is_valid_name(name) {
        Ok(())
    } else {
        Err(UsersError::InvalidName {
            name: name.to_string(),
        })
    }
}

fn is_valid_name(name: &str) -> bool {
    // A name that starts like an option is a slip on the command line.
    !name.is_empty()
        && !name.starts_with('-')
        && name.len() <= MAX_USER_NAME_LEN
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn generate_token() -> Result<String, UsersError> {
    let mut raw = [0u8; TOKEN_RANDOM_BYTES];
    crypto_rand::fill(&mut raw).map_err(|_| UsersError::RandomFailed)?;
    let mut token = String::with_capacity(TOKEN_PREFIX.len() + TOKEN_RANDOM_BYTES * 2);
    token.push_str(TOKEN_PREFIX);
    token.push_str(&encode_hex(&raw));
    Ok(token)
}

fn sha256(bytes: &[u8]) -> [u8; SHA256_BYTES] {
    let hash = digest::digest(&digest::SHA256, bytes);
    hash.as_ref()
        .try_into()
        .expect("SHA-256 always produces 32 bytes")
}

fn encode_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex_sha256(text: &str) -> Option<[u8; SHA256_BYTES]> {
    if text.len() != SHA256_HEX_LEN {
        return None;
    }
    let mut out = [0u8; SHA256_BYTES];
    let bytes = text.as_bytes();
    for (slot, pair) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

fn io_err(path: &Path, err: io::Error) -> UsersError {
    UsersError::Io {
        path: path.to_path_buf(),
        kind: err.kind(),
    }
}

fn read_file_limited(path: &Path) -> Result<Vec<u8>, UsersError> {
    let file = File::open(path).map_err(|err| io_err(path, err))?;
    read_open_file_limited(path, file)
}

fn read_open_file_limited(path: &Path, file: File) -> Result<Vec<u8>, UsersError> {
    let mut bytes = Vec::new();
    file.take(MAX_USERS_FILE_LEN as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| io_err(path, err))?;
    if bytes.len() > MAX_USERS_FILE_LEN {
        return Err(UsersError::TooLarge {
            path: path.to_path_buf(),
        });
    }
    Ok(bytes)
}

/// Limits given on one line of the users file. What is left out comes from elsewhere.
#[derive(Default)]
struct LimitOverrides {
    batches: Option<u32>,
    memory_mib: Option<u32>,
    steps_at_once: Option<u32>,
}

impl LimitOverrides {
    fn apply_to(self, mut limits: UserLimits) -> UserLimits {
        if let Some(number) = self.batches {
            limits.max_batches = number as usize;
        }
        if let Some(number) = self.memory_mib {
            limits.max_memory = u64::from(number) * MIB;
        }
        if let Some(number) = self.steps_at_once {
            limits.max_steps_at_once = number as usize;
        }
        limits
    }
}

fn invalid_line(path: &Path, line: usize, reason: impl Into<String>) -> UsersError {
    UsersError::InvalidLine {
        path: path.to_path_buf(),
        line,
        reason: reason.into(),
    }
}

// Errors never repeat text from the line, because it could be a token.
fn parse_limits<'a>(
    path: &Path,
    line: usize,
    parts: impl Iterator<Item = &'a str>,
) -> Result<LimitOverrides, UsersError> {
    let mut limits = LimitOverrides::default();
    for part in parts {
        let (key, value) = part.split_once('=').unwrap_or((part, ""));
        let (name, slot) = match key {
            "batches" => ("batches", &mut limits.batches),
            "memory-mib" => ("memory-mib", &mut limits.memory_mib),
            "steps-at-once" => ("steps-at-once", &mut limits.steps_at_once),
            _ => {
                return Err(invalid_line(
                    path,
                    line,
                    format!("unknown text after the user; the options are {LIMIT_OPTIONS}"),
                ));
            }
        };
        // `parse` alone would also accept a plus sign.
        let number = value
            .parse()
            .ok()
            .filter(|&number: &u32| number > 0 && !value.starts_with('+'));
        if number.is_none() {
            return Err(invalid_line(
                path,
                line,
                format!("{name} must be a whole number from 1 to {}", u32::MAX),
            ));
        }
        if slot.is_some() {
            return Err(invalid_line(
                path,
                line,
                format!("{name} is given twice; keep one"),
            ));
        }
        *slot = number;
    }
    Ok(limits)
}

fn parse_users(path: &Path, bytes: &[u8]) -> Result<Vec<UserEntry>, UsersError> {
    if bytes.len() > MAX_USERS_FILE_LEN {
        return Err(UsersError::TooLarge {
            path: path.to_path_buf(),
        });
    }
    let text = std::str::from_utf8(bytes).map_err(|_| UsersError::NotUtf8 {
        path: path.to_path_buf(),
    })?;

    let mut default_limits: Option<UserLimits> = None;
    let mut raw_entries = Vec::new();
    let mut seen_names = HashSet::new();
    let mut seen_hashes = HashSet::new();

    for (index, raw_line) in text.lines().enumerate() {
        let line = index + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let mut parts = trimmed.split_whitespace();
        let name = parts.next().expect("non-empty trimmed line has a token");
        if name == "*" {
            if default_limits.is_some() {
                return Err(invalid_line(
                    path,
                    line,
                    "duplicate default limits line '*'; keep at most one '*' line",
                ));
            }
            let overrides = parse_limits(path, line, parts)?;
            default_limits = Some(overrides.apply_to(UserLimits::default()));
            continue;
        }

        let Some(hash_hex) = parts.next() else {
            return Err(invalid_line(
                path,
                line,
                "missing token hash; put a name and a 64-digit lower-case hex SHA-256 hash on each line",
            ));
        };

        if !is_valid_name(name) {
            return Err(invalid_line(
                path,
                line,
                // The name is left out, because a token may be there by mistake.
                format!(
                    "invalid user name; use 1 to {MAX_USER_NAME_LEN} ASCII letters, digits, '-', '_' or '.', and do not start with '-'"
                ),
            ));
        }
        let Some(hash) = decode_hex_sha256(hash_hex) else {
            return Err(invalid_line(
                path,
                line,
                "invalid token hash; use 64 lower-case hexadecimal digits",
            ));
        };
        let overrides = parse_limits(path, line, parts)?;

        if !seen_names.insert(name.to_string()) {
            return Err(invalid_line(
                path,
                line,
                format!("duplicate user name {name:?}; keep only one line for each user"),
            ));
        }
        if !seen_hashes.insert(hash) {
            return Err(invalid_line(
                path,
                line,
                "duplicate token hash; give each user a distinct token",
            ));
        }

        raw_entries.push((name.to_string(), hash, overrides));
    }

    let base_limits = default_limits.unwrap_or_default();
    Ok(raw_entries
        .into_iter()
        .map(|(name, hash, overrides)| UserEntry {
            name,
            hash,
            limits: overrides.apply_to(base_limits),
        })
        .collect())
}

fn write_file_atomically(
    path: &Path,
    content: &[u8],
    existing_perms: Option<fs::Permissions>,
) -> Result<(), UsersError> {
    if content.len() > MAX_USERS_FILE_LEN {
        return Err(UsersError::TooLarge {
            path: path.to_path_buf(),
        });
    }

    let dir = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("users");
    let mut nonce = [0u8; 8];
    crypto_rand::fill(&mut nonce).map_err(|_| UsersError::RandomFailed)?;
    let tmp_path = dir.join(format!(".{file_name}.{}.tmp", encode_hex(&nonce)));

    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);

    let mut file = options.open(&tmp_path).map_err(|err| io_err(path, err))?;

    let write_result = (|| -> io::Result<()> {
        file.write_all(content)?;
        file.sync_all()?;
        if let Some(perms) = existing_perms {
            file.set_permissions(perms)?;
        } else {
            #[cfg(unix)]
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
        }
        drop(file);
        fs::rename(&tmp_path, path)
    })();

    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(io_err(path, err));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    use super::*;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("rusty-gym-users-test-{}-{id}", std::process::id()));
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

    #[test]
    fn test_add_and_remove_users_preserve_comments_and_permissions() {
        let dir = TempDir::new();
        let path = dir.file("users.txt");

        let first = add_users(&path, &["alice".to_string(), "bob_2.0-x".to_string()]).unwrap();
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].0, "alice");
        assert_eq!(first[1].0, "bob_2.0-x");
        assert_ne!(first[0].1, first[1].1);

        for (_, token) in &first {
            assert!(token.starts_with("rgym_"), "{token}");
            assert_eq!(token.len(), 5 + 64);
            assert!(
                token[5..]
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            );
        }

        #[cfg(unix)]
        {
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
            fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
        }

        // Insert comments and blank lines, and leave off the trailing newline to test both.
        let raw = fs::read_to_string(&path).unwrap();
        let annotated = format!(
            "# header comment\n\n  # indented comment\n{}",
            raw.trim_end()
        );
        fs::write(&path, &annotated).unwrap();

        let added = add_users(&path, &["carol".to_string()]).unwrap();
        assert_eq!(added.len(), 1);
        assert_eq!(added[0].0, "carol");

        let after_add = fs::read_to_string(&path).unwrap();
        assert!(after_add.starts_with("# header comment\n\n  # indented comment\n"));
        assert!(after_add.contains("alice "));
        assert!(after_add.contains("bob_2.0-x "));
        assert!(after_add.contains("carol "));

        #[cfg(unix)]
        {
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o640);
        }

        // Users can be looked up by their tokens and not by wrong ones.
        let users = Users::load(path.clone()).unwrap();
        assert_eq!(users.find(&first[0].1).unwrap().name, "alice");
        assert_eq!(users.find(&first[1].1).unwrap().name, "bob_2.0-x");
        assert_eq!(users.find(&added[0].1).unwrap().name, "carol");
        assert!(users.find("rgym_wrong").is_none());
        assert!(users.find(&first[0].1[5..]).is_none());

        // Removing bob leaves comments, alice and carol untouched and preserves permissions.
        remove_user(&path, "bob_2.0-x").unwrap();
        let after_remove = fs::read_to_string(&path).unwrap();
        assert!(after_remove.starts_with("# header comment\n\n  # indented comment\n"));
        assert!(after_remove.contains("alice "));
        assert!(!after_remove.contains("bob_2.0-x"));
        assert!(after_remove.contains("carol "));

        #[cfg(unix)]
        {
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o640);
        }
    }

    #[test]
    fn test_add_and_remove_reject_invalid_requests_without_changing_file() {
        let dir = TempDir::new();
        let path = dir.file("users.txt");

        add_users(&path, &["alice".to_string()]).unwrap();
        let before = fs::read_to_string(&path).unwrap();

        // Adding a mix of new and existing names adds none.
        assert_eq!(
            add_users(&path, &["bob".to_string(), "alice".to_string()]),
            Err(UsersError::DuplicateName {
                name: "alice".to_string()
            })
        );
        // Repeated name in the same call adds none.
        assert_eq!(
            add_users(&path, &["bob".to_string(), "bob".to_string()]),
            Err(UsersError::DuplicateName {
                name: "bob".to_string()
            })
        );
        // Invalid names add none.
        let long_name = "a".repeat(MAX_USER_NAME_LEN + 1);
        for bad_name in [
            "",
            "*",
            "--help",
            "a b",
            "alice@home",
            "a/b",
            "é",
            long_name.as_str(),
        ] {
            assert_eq!(
                add_users(&path, &["carol".to_string(), bad_name.to_string()]),
                Err(UsersError::InvalidName {
                    name: bad_name.to_string()
                })
            );
        }
        // Removing a missing or invalid user fails without changing the file.
        assert_eq!(
            remove_user(&path, "bob"),
            Err(UsersError::NotFound {
                name: "bob".to_string()
            })
        );
        assert_eq!(
            remove_user(&path, "*"),
            Err(UsersError::InvalidName {
                name: "*".to_string()
            })
        );

        assert_eq!(fs::read_to_string(&path).unwrap(), before);
    }

    #[test]
    fn test_invalid_users_files_report_line_numbers_and_never_leak_hashes() {
        let dir = TempDir::new();
        let canary_hash = "deadbeefcafe0123456789abcdef0123deadbeefcafe0123456789abcdef0123";
        let upper_hash = "DEADBEEFCAFE0123456789ABCDEF0123DEADBEEFCAFE0123456789ABCDEF0123";
        let short_hash = "deadbeefcafe0123";
        let bad_hex = "deadbeefcafe0123456789abcdef0123deadbeefcafe0123456789abcdef012z";
        let other_hash = "1111111111111111111111111111111111111111111111111111111111111111";

        let cases = [
            ("# ok\n\nalice\n".to_string(), 3, "missing"),
            (
                format!("alice {canary_hash} # inline\n"),
                1,
                "the options are batches=N",
            ),
            (format!("* {canary_hash}\n"), 1, "the options are batches=N"),
            // A token where the name should be, which must not reach the log.
            (
                format!("rgym_{canary_hash} alice\n"),
                1,
                "invalid user name",
            ),
            // A token or hash where an option or option value should be.
            (
                format!("alice {canary_hash} rgym_{canary_hash}\n"),
                1,
                "the options are batches=N",
            ),
            (
                format!("alice {canary_hash} batches=rgym_{canary_hash}\n"),
                1,
                "batches",
            ),
            (
                format!("alice {canary_hash} rgym_{canary_hash}=1\n"),
                1,
                "the options are batches=N",
            ),
            (
                format!("alice {canary_hash} {short_hash}=1\n"),
                1,
                "the options are batches=N",
            ),
            (
                format!("alice {canary_hash} {canary_hash}=1\n"),
                1,
                "the options are batches=N",
            ),
            (
                format!("{} {canary_hash}\n", "a".repeat(MAX_USER_NAME_LEN + 1)),
                1,
                "invalid user name",
            ),
            (format!("\nalice {upper_hash}\n"), 2, "invalid token hash"),
            (format!("alice {short_hash}\n"), 1, "invalid token hash"),
            (format!("alice {bad_hex}\n"), 1, "invalid token hash"),
            (
                format!("alice {canary_hash}\nalice {other_hash}\n"),
                2,
                "duplicate user name",
            ),
            (
                format!("alice {canary_hash}\n# note\nbob {canary_hash}\n"),
                3,
                "duplicate token hash",
            ),
        ];

        for (i, (contents, expected_line, expected_snippet)) in cases.iter().enumerate() {
            let path = dir.file(&format!("bad_{i}.txt"));
            fs::write(&path, contents).unwrap();
            let err = Users::load(path).err().unwrap();
            match &err {
                UsersError::InvalidLine { line, .. } => assert_eq!(line, expected_line, "{err}"),
                other => panic!("expected InvalidLine on line {expected_line}, got {other:?}"),
            }
            let display = err.to_string();
            let debug = format!("{err:?}");
            assert!(
                display.contains(expected_snippet),
                "expected {expected_snippet:?} in {display:?}"
            );
            assert!(display.contains(&format!(":{expected_line}:")), "{display}");
            for secret in ["deadbeef", "DEADBEEF", canary_hash, upper_hash, short_hash] {
                assert!(
                    !display.contains(secret),
                    "hash leaked in Display: {display}"
                );
                assert!(!debug.contains(secret), "hash leaked in Debug: {debug}");
            }
        }

        // Invalid UTF-8
        let bad_utf8 = dir.file("bad_utf8.txt");
        fs::write(&bad_utf8, [0xff, 0xfe, b'\n']).unwrap();
        assert!(matches!(
            Users::load(bad_utf8),
            Err(UsersError::NotUtf8 { .. })
        ));

        // File exceeding 16 MiB
        let huge = dir.file("huge.txt");
        fs::write(&huge, vec![b'\n'; MAX_USERS_FILE_LEN + 1]).unwrap();
        assert!(matches!(
            Users::load(huge),
            Err(UsersError::TooLarge { .. })
        ));

        // Missing file
        let missing = dir.file("missing.txt");
        assert!(matches!(
            Users::load(missing),
            Err(UsersError::Io {
                kind: io::ErrorKind::NotFound,
                ..
            })
        ));
    }

    #[test]
    fn test_refresh_requires_two_readings_and_handles_changes_and_errors() {
        let dir = TempDir::new();
        let path = dir.file("users.txt");

        let created = add_users(&path, &["alice".to_string(), "bob".to_string()]).unwrap();
        let alice_token = created[0].1.clone();
        let bob_token = created[1].1.clone();

        let users = Users::load(path.clone()).unwrap();
        assert_eq!(users.watch.parse_count(), 1);

        let alice_arc = users.find(&alice_token).unwrap();
        let bob_arc = users.find(&bob_token).unwrap();
        assert!(!alice_arc.is_removed());
        assert!(!bob_arc.is_removed());

        // Unchanged file does not re-parse.
        let mut errors = Vec::new();
        users.refresh_with(|msg| errors.push(msg.to_string()));
        users.refresh_with(|msg| errors.push(msg.to_string()));
        assert_eq!(users.watch.parse_count(), 1);
        assert!(errors.is_empty());

        // Half-written file (truncated for one reading, then restored) removes nobody.
        let saved = fs::read(&path).unwrap();
        fs::write(&path, "").unwrap();
        users.refresh_with(|msg| errors.push(msg.to_string()));
        assert!(!alice_arc.is_removed());
        assert!(!bob_arc.is_removed());
        assert!(users.find(&alice_token).is_some());
        assert!(users.find(&bob_token).is_some());

        fs::write(&path, &saved).unwrap();
        users.refresh_with(|msg| errors.push(msg.to_string()));
        assert!(!alice_arc.is_removed());
        assert!(!bob_arc.is_removed());
        assert_eq!(users.watch.parse_count(), 1);
        assert!(errors.is_empty());

        // Remove bob, add carol: takes two consecutive readings.
        remove_user(&path, "bob").unwrap();
        let carol_token = add_users(&path, &["carol".to_string()]).unwrap()[0]
            .1
            .clone();

        users.refresh_with(|msg| errors.push(msg.to_string()));
        assert!(!bob_arc.is_removed());
        assert!(users.find(&carol_token).is_none());

        users.refresh_with(|msg| errors.push(msg.to_string()));
        assert!(bob_arc.is_removed());
        assert!(users.find(&bob_token).is_none());
        assert!(!alice_arc.is_removed());
        // Alice stays the exact same Arc<User>.
        let alice_after = users.find(&alice_token).unwrap();
        assert!(Arc::ptr_eq(&alice_arc, &alice_after));
        let carol_arc = users.find(&carol_token).unwrap();
        assert_eq!(carol_arc.name, "carol");
        assert!(!carol_arc.is_removed());
        assert_eq!(users.watch.parse_count(), 2);

        // Changing alice's hash marks the old Arc removed and installs a new one.
        let alice_new_token = "rgym_new_alice_token_0123456789abcdef";
        let carol_hash = encode_hex(&sha256(carol_token.as_bytes()));
        let alice_new_hash = encode_hex(&sha256(alice_new_token.as_bytes()));
        fs::write(
            &path,
            format!("alice {alice_new_hash}\ncarol {carol_hash}\n"),
        )
        .unwrap();
        users.refresh_with(|msg| errors.push(msg.to_string()));
        assert!(!alice_arc.is_removed());
        users.refresh_with(|msg| errors.push(msg.to_string()));
        assert!(alice_arc.is_removed());
        assert!(users.find(&alice_token).is_none());
        let alice_replaced = users.find(alice_new_token).unwrap();
        assert!(!Arc::ptr_eq(&alice_arc, &alice_replaced));
        assert!(!alice_replaced.is_removed());
        assert!(Arc::ptr_eq(&carol_arc, &users.find(&carol_token).unwrap()));

        // A mistake in the file removes nobody, reports once, and does not re-parse while unchanged.
        fs::write(&path, "alice not_a_hash\n").unwrap();
        users.refresh_with(|msg| errors.push(msg.to_string()));
        assert!(errors.is_empty());
        users.refresh_with(|msg| errors.push(msg.to_string()));
        assert_eq!(errors.len(), 1);
        assert!(errors[0].contains(":1:"));
        let parses_after_error = users.watch.parse_count();

        // Same mistake does not report again or re-parse.
        users.refresh_with(|msg| errors.push(msg.to_string()));
        assert_eq!(errors.len(), 1);
        assert_eq!(users.watch.parse_count(), parses_after_error);
        assert!(!alice_replaced.is_removed());
        assert!(!carol_arc.is_removed());

        // A different mistake reports once more.
        fs::write(&path, "alice\n").unwrap();
        users.refresh_with(|msg| errors.push(msg.to_string()));
        users.refresh_with(|msg| errors.push(msg.to_string()));
        assert_eq!(errors.len(), 2);
        assert!(errors[1].contains("missing"));
        assert!(!alice_replaced.is_removed());

        // Unreadable (deleted) file keeps users and reports once.
        fs::remove_file(&path).unwrap();
        users.refresh_with(|msg| errors.push(msg.to_string()));
        users.refresh_with(|msg| errors.push(msg.to_string()));
        assert_eq!(errors.len(), 3);
        assert!(!alice_replaced.is_removed());
        assert!(!carol_arc.is_removed());
    }

    #[test]
    fn test_limit_options_wildcard_and_preserving_edits() {
        let dir = TempDir::new();
        let path = dir.file("users.txt");
        let alice_tok = "rgym_alice_limits_token";
        let bob_tok = "rgym_bob_limits_token";
        let carol_tok = "rgym_carol_limits_token";
        let alice_hash = encode_hex(&sha256(alice_tok.as_bytes()));
        let bob_hash = encode_hex(&sha256(bob_tok.as_bytes()));
        let carol_hash = encode_hex(&sha256(carol_tok.as_bytes()));

        // `*` appears after user lines, omits `steps-at-once`, and users set options in any order.
        fs::write(
            &path,
            format!(
                "# limits\n\
                 alice {alice_hash}\n\
                 bob {bob_hash} steps-at-once=5 batches=10\n\
                 carol {carol_hash} memory-mib=64 steps-at-once=1 batches=2\n\
                 * memory-mib=512 batches=6\n"
            ),
        )
        .unwrap();

        let users = Users::load(path.clone()).unwrap();
        let defaults = UserLimits::default();

        let alice = users.find(alice_tok).unwrap();
        assert_eq!(alice.budgets().batches().limit(), 6);
        assert_eq!(alice.budgets().connections().limit(), 10);
        assert_eq!(alice.budgets().memory().limit(), 512 * MIB);
        assert_eq!(alice.budgets().steps().limit(), defaults.max_steps_at_once);

        let bob = users.find(bob_tok).unwrap();
        assert_eq!(bob.budgets().batches().limit(), 10);
        assert_eq!(bob.budgets().connections().limit(), 14);
        assert_eq!(bob.budgets().memory().limit(), 512 * MIB);
        assert_eq!(bob.budgets().steps().limit(), 5);

        let carol = users.find(carol_tok).unwrap();
        assert_eq!(carol.budgets().batches().limit(), 2);
        assert_eq!(carol.budgets().connections().limit(), 6);
        assert_eq!(carol.budgets().memory().limit(), 64 * MIB);
        assert_eq!(carol.budgets().steps().limit(), 1);

        // `add_users` and `remove_user` keep the `*` line and every other user's limits verbatim.
        let dave_tok = add_users(&path, &["dave".to_string()]).unwrap()[0]
            .1
            .clone();
        remove_user(&path, "carol").unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("* memory-mib=512 batches=6\n"), "{text}");
        assert!(
            text.contains(&format!("bob {bob_hash} steps-at-once=5 batches=10\n")),
            "{text}"
        );
        assert!(!text.contains("carol"), "{text}");
        assert!(text.contains("dave "), "{text}");

        // Refreshing loads dave with the `*` defaults.
        users.refresh_with(|_| {});
        users.refresh_with(|_| {});
        let dave = users.find(&dave_tok).unwrap();
        assert_eq!(dave.budgets().batches().limit(), 6);
        assert_eq!(dave.budgets().memory().limit(), 512 * MIB);

        // A bare `*` line is allowed and leaves all limits at `UserLimits::default()`.
        let bare = dir.file("bare_star.txt");
        fs::write(&bare, format!("*\nalice {alice_hash}\n")).unwrap();
        let bare_users = Users::load(bare).unwrap();
        let bare_alice = bare_users.find(alice_tok).unwrap();
        assert_eq!(
            bare_alice.budgets().batches().limit(),
            defaults.max_batches as u64
        );
        assert_eq!(bare_alice.budgets().memory().limit(), defaults.max_memory);
        assert_eq!(
            bare_alice.budgets().steps().limit(),
            defaults.max_steps_at_once
        );
    }

    #[test]
    fn test_invalid_limits_name_the_line_and_the_limit_but_repeat_no_text() {
        let dir = TempDir::new();
        let path = dir.file("users.txt");
        let user = format!("alice {}", "1".repeat(64));
        // A hash or a token may end up in the wrong place, so no error repeats what it found.
        let secret = "deadbeef".repeat(8);
        let range = "whole number from 1 to 4294967295";
        for (contents, line, expected) in [
            (format!("{user} batch=4\n"), 1, "the options are batches=N"),
            (format!("{user} {secret}\n"), 1, "the options are batches=N"),
            (
                format!("{user} {secret}=4\n"),
                1,
                "the options are batches=N",
            ),
            (format!("{user} =4\n"), 1, "the options are batches=N"),
            (
                format!("{user} batches=4 batches=4\n"),
                1,
                "batches is given twice",
            ),
            (
                "* memory-mib=1 memory-mib=2\n".into(),
                1,
                "memory-mib is given twice",
            ),
            ("*\n* batches=2\n".into(), 2, "duplicate default limits"),
            (format!("\n{user} batches=0\n"), 2, range),
            (format!("{user} memory-mib=0\n"), 1, range),
            (format!("{user} steps-at-once=0\n"), 1, range),
            (format!("{user} batches=-1\n"), 1, range),
            (format!("{user} batches=+2\n"), 1, range),
            (format!("{user} batches=\n"), 1, range),
            (format!("{user} batches\n"), 1, range),
            (format!("{user} batches={secret}\n"), 1, range),
            (format!("{user} memory-mib=4294967296\n"), 1, range),
        ] {
            fs::write(&path, &contents).unwrap();
            let message = Users::load(path.clone()).err().unwrap().to_string();
            assert!(
                message.contains(&format!(":{line}:")),
                "{contents:?}: {message}"
            );
            assert!(message.contains(expected), "{contents:?}: {message}");
            assert!(!message.contains("deadbeef"), "{message}");
        }
    }

    #[test]
    fn test_refresh_updates_limits_on_same_user_arc_keeping_in_use() {
        let dir = TempDir::new();
        let path = dir.file("users.txt");
        let tok = "rgym_refresh_limits_token";
        let hash = encode_hex(&sha256(tok.as_bytes()));

        fs::write(&path, format!("* batches=2\nalice {hash} memory-mib=4\n")).unwrap();
        let users = Users::load(path.clone()).unwrap();
        let alice = users.find(tok).unwrap();

        let _batch_guard = alice.budgets().batches().try_claim(2).unwrap();
        let _mem_guard = alice.budgets().memory().try_claim(2 * MIB).unwrap();
        assert!(alice.budgets().batches().try_claim(1).is_none());

        // Raise limits through both `*` and alice's line, keeping the same Arc<User>.
        fs::write(
            &path,
            format!("* batches=5\nalice {hash} memory-mib=8 steps-at-once=4\n"),
        )
        .unwrap();
        users.refresh_with(|_| {});
        users.refresh_with(|_| {});

        let alice_after = users.find(tok).unwrap();
        assert!(Arc::ptr_eq(&alice, &alice_after));
        assert_eq!(alice.budgets().batches().limit(), 5);
        assert_eq!(alice.budgets().connections().limit(), 9);
        assert_eq!(alice.budgets().memory().limit(), 8 * MIB);
        assert_eq!(alice.budgets().steps().limit(), 4);
        assert_eq!(alice.budgets().batches().in_use(), 2);
        assert_eq!(alice.budgets().memory().in_use(), 2 * MIB);
    }
}
