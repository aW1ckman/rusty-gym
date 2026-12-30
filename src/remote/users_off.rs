//! Stands in for `users.rs` in a build without the `tls` feature, so that the rest of the server
//! is written once. No list of users can be loaded, so none of its methods can be called.

use std::{
    convert::Infallible,
    fmt, io,
    path::{Path, PathBuf},
    sync::Arc,
};

use crate::remote::{limits::UserBudgets, log::Log};

/// Error returned because this build cannot handle a list of users.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsersError;

impl UsersError {
    pub(super) fn io_kind(&self) -> io::ErrorKind {
        io::ErrorKind::Unsupported
    }
}

impl fmt::Display for UsersError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "this build has no support for users; build with --features tls"
        )
    }
}

impl std::error::Error for UsersError {}

pub(super) struct User(Infallible);

impl User {
    pub(super) fn is_removed(&self) -> bool {
        match self.0 {}
    }

    pub(super) fn name(&self) -> &str {
        match self.0 {}
    }

    pub(super) fn budgets(&self) -> &UserBudgets {
        match self.0 {}
    }
}

pub(super) struct Users(Infallible);

impl Users {
    pub(super) fn load(_path: PathBuf) -> Result<Self, UsersError> {
        Err(UsersError)
    }

    pub(super) fn find(&self, _token: &str) -> Option<Arc<User>> {
        match self.0 {}
    }

    pub(super) fn count(&self) -> usize {
        match self.0 {}
    }

    pub(super) fn refresh(&self, _log: &Log) {
        match self.0 {}
    }
}

/// Always fails, because this build has no support for users.
pub fn add_users(_path: &Path, _names: &[String]) -> Result<Vec<(String, String)>, UsersError> {
    Err(UsersError)
}

/// Always fails, because this build has no support for users.
pub fn remove_user(_path: &Path, _name: &str) -> Result<(), UsersError> {
    Err(UsersError)
}
