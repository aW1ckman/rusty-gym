#![doc = include_str!("../README.md")]

// Compiles the examples in the guide, which is not part of the published crate.
#[cfg(doctest)]
#[doc = include_str!("../docs/guide.md")]
mod guide {}

pub mod core;
pub mod envs;
pub mod open;
// Public only so that the server program and the Python package can reach it.
#[doc(hidden)]
pub mod program;
pub mod remote;
