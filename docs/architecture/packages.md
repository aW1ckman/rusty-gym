# Ready-built Python packages

Status: built, except for the first release. [Not checked yet](#not-checked-yet) lists what only that can show.

`pip install rusty-gym` will install a ready-built package in seconds, without Rust or a C compiler. It includes the server. The same release goes to crates.io under the same number, and the Rust library does not change for it.

## Scope

The first version leaves out the following. [Room for later changes](#room-for-later-changes) says what would bring each back.

- Packages for ARM Linux, Intel Macs, Alpine Linux and Python without the global interpreter lock, which can all build from source
- A Python class that starts a server inside a training script
- A separate package for the server alone
- New messages between client and server within one `0.y`, and new settings for environments that exist already

## How a release is made

```mermaid
flowchart LR
    tag["Tag v0.y.z"]

    subgraph workflow["Release workflow on GitHub"]
        check["Check version<br/>and changelog"]
        build["Build on Linux,<br/>Windows and macOS"]
        test["Install and test<br/>the built files"]
        approve{"Owner<br/>approves"}
    end

    pypi["PyPI"]
    crates["crates.io"]
    user["pip install"]
    rust["cargo add"]

    tag --> check --> build --> test --> approve
    approve --> pypi --> user
    approve --> crates --> rust
```

| Part | File | Purpose |
|---|---|---|
| Release workflow | `.github/workflows/release.yml`, `.github/release/` | Builds, tests and publishes a tagged version |
| Weekly check | `.github/workflows/weekly.yml` | Finds faults that appear without a change here |
| Comparison with released versions | `compat/` | Checks that old and new versions work together, and compares their speed |
| Server command | `src/program.rs`, `python/py/rusty_gym/_server.py` | Run the server program from Rust or from Python |

## Versions of client and server

Every release with the same `y` works with every other as client and server, so 0.1.0 works with 0.1.9. The message version may therefore rise only together with `y`. An environment's own version already follows that rule.

Releases with a different `y` also work together while the message version is the same, but nobody is promised that. When it differs, the server refuses the client as today. The refusal will name the release that the server needs, such as `0.2`, because the number of a message version means nothing to a user.

This needs no new code in the messages. Environments travel by name, so a release can add one, and a client already keeps a refusal code that it does not know. The cost is that two kinds of addition have to wait for the next `y`. One is a new message. The other is a new setting for an environment that exists already, because a typed Rust client sends every setting it has, and an older server refuses one that it does not know.

The alternative is a second, smaller version number that lets both ends agree on what they support. It cannot help 0.1.0, which is published and refuses any message version but 7. Reconsider it when a new message cannot wait for the next `y`. At that point, also consider letting a server accept the previous message version, so that users need not upgrade on the same day.

## Files

| File | For |
|---|---|
| `cp311-abi3-manylinux_2_28_x86_64` | Linux on Intel and AMD, with glibc 2.28 or later, such as Debian 10, Ubuntu 20.04 and RHEL 8 |
| `cp311-abi3-win_amd64` | Windows on Intel and AMD |
| `cp311-abi3-macosx_11_0_arm64` | Macs with Apple silicon |
| Source package | Everything else, with Rust and a C compiler |

Each file works with Python 3.11 and every later version, because it uses only the part of Python's C interface that stays stable (`abi3`). One file for each Python version would mean twelve builds instead of three today, and another three every year.

| Environments | One build for each version | One build for all |
|---|---|---|
| 1 | 1.11 | 1.16 |
| 256 | 5.3 | 5.6 |
| 4,096 | 67 | 68 |
| 32,768 | 571 | 567 |

These are microseconds for one step of a batch of CartPoles from Python, as the median of three runs on one Linux machine (WSL2). All 404 Python tests passed with one such build on Python 3.11, 3.13 and 3.14.

The packages contain the MiniGrid environments. A build from source can still leave them out.

## The server

Installing the package adds the command `rusty-gym`, with the same options as the Rust program.

```bash
rusty-gym 127.0.0.1:7450
```

The server's code is already in the compiled module, because the client and the server share a library. The body of `src/main.rs` moves to `src/program.rs`, and both the Rust program and the Python command call it. The function is public so that the bindings can reach it, but it is hidden from the documentation and carries no promise. The Python command gives Ctrl-C back its usual meaning first, because Python would otherwise hold the signal until the server returned, which it never does.

| | Rust program | Python command |
|---|---|---|
| Step of 1 CartPole | 33.7 µs | 33.7 µs |
| Step of 256 | 40.8 µs | 41.3 µs |
| Step of 4,096 | 131 µs | 128 µs |
| Memory at rest | 4 MB | 15 MB |

The server runs outside the interpreter, which explains why the speed is the same. These figures come from a prototype on the same machine. Ctrl-C ended both at once there, and Windows has not been tried.

A separate package for the server would need neither NumPy nor Python's extra memory. It would also be a second name and a second set of files to publish. Reconsider it if people run servers from Python on machines that never train.

## Publishing

A pushed tag such as `v0.1.1` starts the release workflow.

1. It checks that the tag, the version in `Cargo.toml` and the newest entry in the changelog agree, that nothing is left under "Unreleased", and that breaking changes come with a new `y`.
2. It collects the licence texts and builds the files on the three systems.
3. It installs each file into an empty environment with the oldest and the newest Python, where nothing may be built, and runs all Python tests on it. They include the server command. Each system builds and tests on one machine, because macOS machines are hard to get.
4. It waits for the owner to approve in GitHub.
5. It publishes to PyPI and to crates.io, in two separate jobs.

The first step of a release also checks that the ordinary tests have passed for the same commit, on `main` or on a branch for urgent fixes. Those runs include macOS. Running them again would need a second macOS machine, and those are hard to get. A trial skips this check, because its commit is on no branch.

A tag for a trial, such as `v0.1.1-rc.1`, goes to TestPyPI only and never to crates.io. A pull request with the label `release` runs the same builds and tests, and publishes nothing. Use it when a change touches the packages or their dependencies.

Both sites trust this one workflow by name, so no password or token is stored anywhere. Only the publishing jobs get that permission. They upload files that earlier jobs built and tested, and compile nothing, so no code from a dependency runs beside it.

Neither site lets anyone replace a published version. If one job fails, the owner runs only that job again. If a published file turns out to be faulty, the owner withdraws it and releases the next `z`. A macOS machine sometimes never arrives. The workflow then stops before anything is published, and the owner runs the missing job again. A machine tends to come within seconds or after 5 or 10 minutes, so cancelling a job that has waited for a minute and running it again is often quicker.

`main` may hold breaking changes when an urgent fix is needed. The fix then starts from the last tag, on a branch such as `release/0.1`, which GitHub tests like `main`, and is released from there. Fixes for the Python package alone also publish a new crate, because the two share a number.

The first Python release will be 0.1.1, since everything after 0.1.0 has been an addition so far.

## Weekly check

The packages contain a TLS library, and environments written in Python rely on the internals of Numba. Both can fail without a change in this project. A job therefore runs once a week.

- `cargo deny` looks for published faults, withdrawn versions and licences that are not on a list of accepted ones.
- The Python tests run with the newest NumPy, Gymnasium and Numba.

GitHub sends an email when the job fails. A fault in the TLS library then needs a new release soon, because users cannot update it by themselves. The package sets no upper limit on the version of Numba, because such a limit blocks people from upgrading for other reasons, and the weekly run gives early warning.

## Licences of what is inside

The compiled module contains about 40 other libraries, whose licences ask that their text goes along. The workflow collects these texts with `cargo about` into `THIRD-PARTY-LICENSES.md`, which is about 100 KB, and each ready-built file carries it. The build stops at a licence that is not on the accepted list. A build from source has no such file and does not need one, because it passes nothing on.

## Keeping the Rust library fast

The Rust library never depends on Python, and nothing about the packages touches the loop that steps a batch. Two checks protect this.

- The tests on GitHub fail if PyO3 or NumPy appears among the dependencies of the library.
- `compat/` is a small Rust program that uses the last release from crates.io and the working copy side by side. It times both in turn, which cancels most of the noise of the machine. The owner runs it before each release. GitHub's machines vary too much to judge speed.

The same program runs in the ordinary tests without the timing. It connects each version's client to the other's server, with and without a login, and compares the spaces and settings of every environment, all the numbers of every step and the codes of refusals with the last release. It opens each environment by name, with a changed setting and by type. A difference fails the test unless the changelog announces a breaking change since the last release, so nobody can break the promise without noticing.

The current code and 0.1.0 agree in all of this. In two runs of nine timings each, from 1 to 32,768 environments and with and without a server, they differed by at most 1.9% in either direction, which is within the usual noise.

## Changes to the other designs

- [Server](server.md) said that client and server must be upgraded together. It gives the promise above instead.
- [Python](python.md) left out ready-built packages and starting a server, and points here now.
- [Access](server-access.md) left the match of versions to this design, and asked for an automatic check of dependencies before a public server opens. The weekly check is that.

## Steps

1. Move the server program into the library, add the Python command, and switch to one build for all Python versions.
2. Add `compat/`, the check for PyO3 and the new text of the refusal.
3. Add the weekly check and the list of accepted licences.
4. Add the release workflow, and try it on TestPyPI.
5. Update the README and the designs, and release 0.1.1.

The owner sets up the following once.

| Where | What |
|---|---|
| GitHub, environments | `release`, with the owner as required reviewer and only tags `v*` allowed. `trial`, with only tags `v*` allowed |
| PyPI, pending publisher | Project `rusty-gym`, owner `aW1ckman`, repository `rusty-gym`, workflow `release.yml`, environment `release` |
| TestPyPI, pending publisher | The same with environment `trial` |
| crates.io, settings of `rusty-gym`, trusted publishing | Owner `aW1ckman`, repository `rusty-gym`, workflow `release.yml`, environment `release` |

## Not checked yet

- The Windows and macOS builds with `abi3`, and the build in the official image for old Linux systems
- Ctrl-C for the Python command on Windows
- Publishing itself, which step 4 tries on TestPyPI

A build for glibc 2.28 with Zig as the C compiler passed all Python tests on the development machine.

## Room for later changes

| Later change | What would bring it back |
|---|---|
| ARM Linux | The first request, or a wish to run servers on ARM machines in the cloud. GitHub has the machines, so it adds one more build |
| Python without the global interpreter lock | Numba and Gymnasium supporting it well. It needs a second build for each system |
| Starting a server from a script | Serving environments written in Python, which [their design](python-environments.md#room-for-later-changes) covers |
| A package for the server alone | People who run servers on machines that never train |
| New messages or settings within one `y` | One that cannot wait for the next `y`. For a setting, a typed client could leave out those that hold their default |
