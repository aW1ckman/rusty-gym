# Changelog

This file lists what changes for people who use rusty-gym, with the newest release first. [Versions](README.md#versions) explains the numbers.

## [Unreleased]

- The Python package has the command `rusty-gym`, which starts the server.
- One build of the Python package works on every Python version from 3.11.

## [0.1.0] (2026-12-30)

The first release, for Rust on [crates.io](https://crates.io/crates/rusty-gym/0.1.0). The Python package is still built from the repository.

- Batches of environments that step with one call, in-process or on a server, through the same interface
- The environments GridWorld, CartPole, Pong, Pendulum, MiniGridEmpty and MiniGridDoorKey
- Settings for every number that shapes an environment, by name or as a Rust struct
- Environments of your own in Rust, with a checker for the rules that they must follow
- A server program with limits on memory, idle batches and connections
- Login, TLS 1.3, limits for each user and a log, with the feature `tls`
- The feature `minigrid`, on by default. Turn it off to build without the MiniGrid environments, which are under the Apache License 2.0 only

[Unreleased]: https://github.com/aW1ckman/rusty-gym/compare/v0.1.0...main
[0.1.0]: https://github.com/aW1ckman/rusty-gym/releases/tag/v0.1.0
