# Changelog

This file lists what changes for people who use rusty-gym, with the newest release first. [The guide](docs/guide.md#versions) explains the numbers.

## [Unreleased]

- A rewritten [guide](docs/guide.md), with pages of their own for [servers](docs/server.md) and for environments that you write in [Python](docs/python-environments.md) or [Rust](docs/rust-environments.md)
- [A page](docs/environments.md) with every action, observation and setting of the built-in environments
- A form to report security faults in private, and [a policy](SECURITY.md) that says what happens next

## [0.1.1] (2026-12-31)

The first release for Python on [PyPI](https://pypi.org/project/rusty-gym/0.1.1/).

- Ready-built Python packages for Linux, Windows and Macs with Apple silicon, for Python 3.11 and later
- The command `rusty-gym` in the Python package, which starts the server
- A refusal that names the version a server needs, for a client whose version does not fit

## [0.1.0] (2026-12-30)

The first release, for Rust on [crates.io](https://crates.io/crates/rusty-gym/0.1.0). The Python package is still built from the repository.

- Batches of environments that step with one call, in-process or on a server, through the same interface
- The environments GridWorld, CartPole, Pong, Pendulum, MiniGridEmpty and MiniGridDoorKey
- Settings for every number that shapes an environment, by name or as a Rust struct
- Environments of your own in Rust, with a checker for the rules that they must follow
- A server program with limits on memory, idle batches and connections
- Login, TLS 1.3, limits for each user and a log, with the feature `tls`
- The feature `minigrid`, on by default. Turn it off to build without the MiniGrid environments, which are under the Apache License 2.0 only

[Unreleased]: https://github.com/aW1ckman/rusty-gym/compare/v0.1.1...main
[0.1.1]: https://github.com/aW1ckman/rusty-gym/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/aW1ckman/rusty-gym/releases/tag/v0.1.0
