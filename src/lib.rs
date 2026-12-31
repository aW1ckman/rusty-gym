#![doc = include_str!("../README.md")]

// Compiles the examples in the guide and its pages, which are not part of the published crate.
#[cfg(doctest)]
mod documents {
    #[doc = include_str!("../docs/guide.md")]
    mod guide {}
    #[doc = include_str!("../docs/rust-environments.md")]
    mod rust_environments {}
    #[doc = include_str!("../docs/server.md")]
    mod server {}
}

pub mod core;
pub mod envs;
pub mod open;
// Public only so that the server program and the Python package can reach it.
#[doc(hidden)]
pub mod program;
pub mod remote;
