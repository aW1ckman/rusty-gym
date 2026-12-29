# Server

Status: built.

Training code steps a batch of environments through one Rust interface, whether the environments run inside its own process or on a server. The server exists for callers that cannot link the library, or that need the environments on another machine. The calls are the same in both cases, but their cost is not. A call over a local socket added roughly 50 to 600 µs in the measurements below, so small batches run much more slowly through the server.

## Scope

This design covers the shared interface, a client, a server and the messages between them. The client and server use TCP, so the same code serves one machine or two.

It leaves out the following.

- Login and encryption. The server listens only on its own machine unless told otherwise. Anyone who can reach an open server can use it, so open it only on a trusted network or reach it through an SSH tunnel.
- Python. [The bindings](python.md) wrap the Rust interface, so they need no second client.
- Custom environments on a server. They work in-process, but a server can only build the environments compiled into it.
- Resuming a batch after a lost connection.

## Structure

```mermaid
flowchart LR
    trainer["Training code"]
    python["Python bindings"]

    subgraph library["rusty-gym library"]
        open["open(spec, location)"]
        batch["Batch trait"]
        local["BatchEnv<br/>in-process"]
        remote["RemoteBatch<br/>client"]
    end

    subgraph server["rusty-gym server process"]
        listener["Listener"]
        worker["One thread per connection"]
        served["BatchEnv<br/>one per connection"]
    end

    python --> open
    trainer --> open
    open --> batch
    batch --> local
    batch --> remote
    remote <-->|"TCP, binary messages"| worker
    listener --> worker
    worker --> served
```

| Part | File | Purpose |
|---|---|---|
| `Batch`, `BatchEnv`, `Autoreset`, `BatchStep`, `BatchCreateError`, `BatchError`, `ConnectionError`, `RefusalCode` | `src/core/batch.rs` | The shared interface, and the in-process version |
| `EnvSpec`, `BatchSpec`, `BatchSpecError` | `src/envs/spec.rs` | Describe environments as plain data and build them |
| `SettingError` | `src/envs/setting.rs` | Says which setting is wrong and what it must be |
| `Location`, `OpenError`, `open` | `src/open.rs` | Choose between in-process and remote |
| Messages | `src/remote/protocol.rs` | Turn messages into bytes and back, private to the crate |
| `RemoteConfig` | `src/remote/client.rs` | Server address and time limit |
| `RemoteBatch` | `src/remote/client.rs` | Implements `Batch` over a connection, private to the crate |
| `Server`, `ServerConfig` | `src/remote/server.rs` | Accepts connections and runs one batch for each |
| Server binary | `src/main.rs` | Reads the address and starts `Server` |

## Shared interface

```rust
pub trait Batch: Send {
    fn env_count(&self) -> usize;
    fn observation_len(&self) -> usize;
    fn observation_bounds(&self) -> Space;
    fn action_space(&self) -> Space;
    fn reset(&mut self, seed: Option<u64>) -> Result<&[f32], BatchError>;
    fn step(&mut self, actions: &[usize]) -> Result<BatchStep<'_>, BatchError>;
}

pub enum EnvSpec {
    GridWorld(GridWorldConfig),
    CartPole(CartPoleConfig),
    Pong(PongConfig),
}

pub struct BatchSpec {
    pub env: EnvSpec,
    pub count: usize,
    pub autoreset: Autoreset, // SameStep or NextStep
}

pub struct RemoteConfig {
    pub address: String,   // host name or IP address, with a port
    pub timeout: Duration, // 30 seconds from RemoteConfig::new(address)
}

pub enum Location {
    InProcess,
    Remote(RemoteConfig),
}

pub fn open(spec: &BatchSpec, location: &Location) -> Result<Box<dyn Batch>, OpenError>;
```

[The settings design](settings.md) covers the config structs that `EnvSpec` holds. `Autoreset` chooses whether a finished environment restarts in the same step or the next one, as [the Python design](python.md) explains. The `BatchEnv` constructor stays separate, so a caller can still batch environments of their own. `RemoteBatch` holds its own buffers and returns slices borrowed from them, as `BatchEnv` does. It takes the spaces from an environment built on the client, so only `reset` and `step` use the network.

The interface sits at the batch and not at `Environment`, because a call for one environment takes about 0.03 µs in-process and 56 µs over a local socket.

The cost to in-process callers is that `reset` returns a `Result`, and that `BatchError` has a connection case they never meet.

`Server::bind(config)` opens the port, `local_addr` reports the address in use, and `run` serves until the process ends. The server program takes an address as its only argument, and prints a warning if other machines can reach it.

## Errors

```rust
pub enum BatchError {
    WrongActionCount { expected: usize, got: usize },
    InvalidAction { index: usize, action: usize },
    Connection(ConnectionError),
}

pub enum ConnectionError {
    Lost(io::ErrorKind),
    TimedOut,
    Refused { code: RefusalCode, message: String },
    InvalidReply,
}

pub enum BatchSpecError {
    Environment(SettingError),
    Batch(BatchCreateError),
}

pub enum OpenError {
    Spec(BatchSpecError),
    Connection(ConnectionError),
}
```

`BatchError` covers `reset` and `step` only. `BatchEnv::new` has its own `BatchCreateError`, so that creating a batch in-process can never report a connection error. `SettingError` names the setting that is wrong and the rule it breaks. All of these can be cloned and compared, but `BatchError` cannot be copied, because a refusal carries text.

A mistake by the caller leaves the batch unchanged, in-process or remote. `RemoteBatch` checks the number and range of the actions before it sends them, using the same function as `BatchEnv`, so both give the same error. The server checks again, because it cannot trust its clients.

A connection failure ends the batch. The client cannot tell whether the server ran the last step, and sending it again could step the environments twice. `RemoteBatch` closes the connection, keeps the error and returns it from every later call, before it looks at the actions. The caller opens a new batch and loses the episodes in progress. A reply that takes too long counts as a failure as well, because a late reply could be mistaken for the answer to the next request.

`BatchSpec::validate` rejects a count of zero or one too large for a `u32`, then builds and returns one environment to check its settings. `open` calls it before it connects, so these mistakes give the same error in both cases. `open` and the server then use `BatchSpec::build_from`, which adds the rest of the environments to that first one. `BatchSpec::build` does both steps for callers that want a `BatchEnv` directly.

## Messages

Each message is a four-byte length, a one-byte kind and a body. Numbers are little-endian. The client sends a request and the server answers each one in order.

| Request | Body | Reply | Body |
|---|---|---|---|
| `Open` | Marker, version, environment name, settings, count, restart mode | `Opened` | Observation length, action count |
| `Reset` | Optional seed | `Observations` | First observations |
| `Step` | One action per environment | `Stepped` | Every field of `BatchStep`, including the final observations |

Seeds and whole-number settings are sent as `u64`. Counts, indices, lengths and actions are `u32`. Observations, rewards and the other settings are `f32`, and flags are one byte. A value that does not fit its type is an error and is never cut short.

The server can answer any request with `Failed`, which holds a code and a readable message and is always the last message on a connection. The codes are wrong version, unknown environment, invalid settings, batch too large, server full and invalid request. The client reports each one as `ConnectionError::Refused`. On some systems, a client that sends more before it reads the reply may see a lost connection instead. The Rust client never does this.

`Open` begins with a fixed marker and a version number, whose layout never changes. `Failed` keeps its layout too, so an older client can read why it was refused. Any other change to the messages raises the version, and so does a change to the spaces or behaviour of an environment. The server refuses a client with a different version, so the two must be upgraded together. The client also compares `Opened` with the environment it built, and treats a difference as an invalid reply.

The receiver checks the kind and length of each message before it reserves memory. `Open` and `Failed` may be at most 64 KiB. Both sides know the largest valid size of every other message from the count and the observation length. Flags and indices are checked before use.

Each message is built in one buffer, and both ends turn on `TCP_NODELAY`. Without this, a message sent in two parts took 86 ms for each exchange in a test, compared with 38 µs. A message of up to 1 MiB is sent with one write. Longer ones take several, because Windows accepts a write of any size at once and the time limit would never apply.

The format is written by hand and adds no dependency. The main alternative is gRPC, which would give other languages a ready-made client, but it brings in an asynchronous runtime and generated code. Python uses the Rust client, so nothing planned needs that. The cost is that each new environment or setting needs a few lines to encode and decode it.

## Server behaviour

Each connection has its own thread and holds one batch. A trainer that wants two batches opens two connections. Nothing is shared between connections except the counts of connections and open batches. A panic in one batch ends only that connection, and the client sees a lost connection, whereas an in-process caller would see the panic itself. A guard gives back the place in both counts and also runs during a panic, so a failed batch does not use one up for good. This relies on the default panic setting, which unwinds the thread. If the system cannot start another thread, the server closes the new connection and carries on.

Threads suit this work because each client keeps its thread busy computing. In the measurements below, total throughput was still rising at 16 clients. An asynchronous server would suit thousands of mostly idle clients, which is not the expected use.

`ServerConfig` holds these settings.

| Setting | Default | Reason |
|---|---|---|
| Address | `127.0.0.1:7450` | Closed to other machines until the user opens it |
| Open batches | 64 | Limits memory. The next client is refused with a message |
| Connections | 128 | Limits threads, including clients that have not sent `Open`. Any more are closed at once |
| Environments per batch | 65,536 | Limits the memory one client can claim |
| Largest message | 64 MiB | Limits memory for environments with large observations |
| Time limit | 30 seconds | Frees connections that stall |

The limits on environments and message size apply only to the server, so a very large batch can work in-process and be refused remotely. The server builds one environment to learn its observation length, and checks the limits before it builds the rest.

## Stalled and lost connections

Every time limit covers a whole message, and `Server::bind` rejects a limit of zero. On the client, a limit of zero times out at once. A limit on each read would not be enough, because a sender that delivers one byte at a time would never reach it.

- The client applies its limit to connecting, sending a request and receiving the reply. Looking up a host name uses the operating system's own limit.
- The server applies its limit to receiving `Open`, to sending each reply, and to receiving the rest of a request once its first byte has arrived.
- The server waits without a limit for the first byte of the next request, because a trainer may spend minutes learning between steps.

If the client process ends, its operating system closes the connection and the server frees the batch. If the whole machine or its network vanishes, nothing closes the connection. The server therefore turns on TCP keepalive, which sends a probe after 60 quiet seconds and then every 10 seconds. On Linux, with its default of nine unanswered probes, the batch is freed after about two and a half minutes. Stable Rust has no keepalive setting in its standard library, so this needs the `socket2` crate.

## Repeatable results

The same seed and actions give the same results in-process and remotely when both run the same build on the same platform. CartPole uses `sin` and `cos`, which can differ between platforms, so its episodes may drift apart between two unlike machines.

## Measured cost

These figures come from the release build, with the client and server in one process on one Linux machine (WSL2, 32 logical cores). They are microseconds per step of a whole batch, as the median of five runs. Speed varies with the state of the machine. An early prototype took about a third less time on one occasion than on another, so treat these as a guide. Performance between two machines has not been measured and will be slower.

| Environment | Count | In-process | Local TCP |
|---|---|---|---|
| CartPole | 1 | 0.034 | 56 |
| CartPole | 256 | 4.1 | 67 |
| CartPole | 4,096 | 57 | 162 |
| CartPole | 32,768 | 503 | 1,024 |
| Pong | 256 | 6.6 | 71 |
| Pong | 4,096 | 102 | 229 |
| Pong | 32,768 | 848 | 1,455 |

With 4,096 CartPole environments for each client, one client reached 22 million environment steps a second, and 16 clients reached 133 million between them.

## Testing

One set of tests runs against both `BatchEnv` and `RemoteBatch`, and checks that every environment gives identical results and errors for the same seed and actions. A second set covers failures.

- A connection lost during a step, a late reply, and the same error on later calls
- A client that stalls partway through a message, and one that sends it a byte at a time
- A version mismatch, and messages that are cut short, too long or contain invalid values
- Each server limit, including a place becoming free after a batch closes or panics
- A panic in one batch while another carries on

## Room for later changes

- Requests are answered in order, so a client could later send one before reading the last reply without a change to the messages.
- Login and encryption would wrap the connection and leave the messages alone.
