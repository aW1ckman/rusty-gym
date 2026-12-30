# Server

Status: built.

Training code steps a batch of environments through one Rust interface, whether the environments run inside its own process or on a server. The server exists for callers that cannot link the library, or that need the environments on another machine. The calls are the same in both cases, but their cost is not. A call over a local socket added roughly 50 to 600 µs in the measurements below, so small batches run much more slowly through the server.

## Scope

This design covers the shared interface, a client, a server and the messages between them. The client and server use TCP, so the same code serves one machine or two.

It leaves out the following.

- Login, encryption and limits for each user. [The access design](server-access.md) covers them, and they are off unless the owner turns them on. Without them, anyone who can reach the server can use it, so open it only on a trusted network or reach it through an SSH tunnel. [The limits design](server-limits.md) says what a client that means harm can still do.
- Python. [The bindings](python.md) wrap the Rust interface, so they need no second client.
- Code sent by a client. A server runs only the environments that its owner compiled into it, and [the environments design](environments.md) explains how to add one.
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
| `Batch`, `BatchEnv`, `Autoreset`, `BatchStep`, `EnvDescription`, `BatchCreateError`, `BatchError`, `ConnectionError`, `RefusalCode` | `src/core/batch.rs` | The shared interface, and the in-process version |
| `EnvConfig`, `BatchSpec`, `BatchSpecError` | `src/envs/spec.rs` | Tie settings to an environment, and describe a batch |
| `Registry`, `EnvInfo` | `src/envs/registry.rs` | Hold the environments that a server offers, by name |
| `SettingError` | `src/envs/setting.rs` | Says which setting is wrong and what it must be |
| `Location`, `OpenError`, `open`, `environments` | `src/open.rs` | Choose between in-process and remote |
| Messages | `src/remote/protocol/` | Turn messages into bytes and back, private to the crate |
| `RemoteConfig`, `Tls`, `Token` | `src/remote/client.rs` | Server address, time limit, largest message, encryption and login |
| `RemoteBatch` | `src/remote/client.rs` | Implements `Batch` over a connection, private to the crate |
| `Server`, `ServerConfig` | `src/remote/server.rs` | Accepts connections and runs one batch for each |
| `LogConfig`, `LogTarget` | `src/remote/server.rs` | Say where [the log](server-log.md) goes |
| Server program | `src/program.rs` | Reads the address and options, and starts `Server` |

## Shared interface

```rust
pub trait Batch: Send {
    fn env_count(&self) -> usize;
    fn observation_space(&self) -> &ObservationSpace;
    fn action_space(&self) -> &ActionSpace;
    fn reset(&mut self, seed: Option<u64>) -> Result<Observations<'_>, BatchError>;
    fn step(&mut self, actions: Actions<'_>) -> Result<BatchStep<'_>, BatchError>;
    fn env(&self) -> Option<&EnvDescription>; // name, version and settings in use
}

impl BatchSpec {
    pub fn new<C: EnvConfig>(config: C, count: usize) -> Self;
    pub fn named(name: impl Into<String>, count: usize) -> Self; // for code the caller lacks
}

pub struct RemoteConfig {
    pub address: String,   // host name or IP address, with a port
    pub timeout: Duration, // for a whole call, 30 seconds from RemoteConfig::new(address)
    pub max_message_len: usize, // 64 MiB from RemoteConfig::new(address)
    pub tls: Tls,             // off unless the caller turns it on
    pub token: Option<Token>, // for a server that asks for a login
}

pub enum Location {
    InProcess,
    Remote(RemoteConfig),
}

pub fn open(spec: &BatchSpec, location: &Location) -> Result<Box<dyn Batch>, OpenError>;
pub fn environments(location: &Location) -> Result<Vec<EnvInfo>, ConnectionError>;
```

[The environments design](environments.md) covers spaces, configs and names, and [the settings design](settings.md) covers what can be changed. `Autoreset` chooses whether a finished environment restarts in the same step or the next one, as [the Python design](python.md) explains. The `BatchEnv` constructor stays separate, so a caller can still batch environments that they built one by one. `RemoteBatch` holds its own buffers and returns slices borrowed from them, as `BatchEnv` does. The server describes the spaces when the batch opens, so after that only `reset` and `step` use the network.

The interface sits at the batch and not at `Environment`, because a call for one environment takes about 0.03 µs in-process and 56 µs over a local socket.

The cost to in-process callers is that `reset` returns a `Result`, and that `BatchError` has a connection case they never meet.

`Server::bind(config, registry)` opens the port and offers the environments in the registry, `local_addr` reports the address in use, and `run` serves until the process ends. The server program takes an address and [options for two of its limits](server-limits.md#options-of-the-server-program), and prints a warning if other machines can reach it.

## Errors

```rust
pub enum BatchError {
    WrongActionKind,
    WrongActionCount { expected: usize, got: usize },
    InvalidAction { index: usize, action: u32 },
    NonFiniteAction { index: usize },
    Connection(ConnectionError),
    EnvironmentFailed { message: String },
}

pub enum ConnectionError {
    Lost(io::ErrorKind),
    TimedOut,
    Refused { code: RefusalCode, message: String },
    InvalidReply,
    Insecure { message: String }, // see the access design
}

pub enum BatchSpecError {
    UnknownEnvironment { name: String, known: Vec<String> },
    Environment(SettingError),
    Batch(BatchCreateError),
    TooLarge { reason: String }, // the settings do not fit in a message
}

pub enum OpenError {
    Spec(BatchSpecError),
    Connection(ConnectionError),
}
```

`BatchError` covers `reset` and `step` only. `BatchEnv::new` has its own `BatchCreateError`, so that creating a batch in-process can never report a connection error. `EnvironmentFailed` comes only from [environments written in Python](python-environments.md), which a server cannot hold. `SettingError` names the setting that is wrong and the rule it breaks. All of these can be cloned and compared, but `BatchError` cannot be copied, because a refusal carries text.

A mistake by the caller leaves the batch unchanged, in-process or remote. `RemoteBatch` checks the number and range of the actions before it sends them, using the same function as `BatchEnv`, so both give the same error. The server checks again, because it cannot trust its clients.

A connection failure ends the batch. The client cannot tell whether the server ran the last step, and sending it again could step the environments twice. `RemoteBatch` closes the connection, keeps the error and returns it from every later call, before it looks at the actions. The caller opens a new batch and loses the episodes in progress. A reply that takes too long counts as a failure as well, because a late reply could be mistaken for the answer to the next request.

A `BatchSpec` made from a config is checked before `open` connects, by building one environment, so a mistake gives the same error in both cases. The server's spaces must then equal those of that environment. A spec made from a name is checked where the environment is, so on a server a mistake comes back as a refusal with the same message.

## Messages

Each message is a four-byte length, a one-byte kind and a body. Numbers are little-endian. The client sends a request and the server answers each one in order.

| Request | Body | Reply | Body |
|---|---|---|---|
| `List` | Marker, version | `Listing` | Name, version and settings of each environment, with defaults and descriptions |
| `Open` | Marker, version, environment name and version, settings by name, count, restart mode | `Opened` | Environment version, spaces, and the settings in use |
| `Reset` | Optional seed | `Observations` | First observations |
| `Step` | One action per environment | `Stepped` | Every field of `BatchStep`, including the final observations and episode totals |

On a server with a list of users, a connection first sends `Login`, which [the access design](server-access.md#messages) describes. It may then send `List` as often as it likes before `Open`. [The environments design](environments.md) explains the two kinds of version.

Seeds are sent as `u64`. Counts, indices, lengths, discrete actions and discrete observations are `u32`. Real observations, continuous actions and rewards are `f32`, bytes are `u8`, and flags are one byte. Observations travel one part after another. Each setting carries its name and the kind of its value. A value that does not fit its type is an error and is never cut short.

The server can answer any request with `Failed`, which holds a code and a readable message and is always the last message on a connection. The codes are wrong version, unknown environment, invalid setting value, batch too large, server full, invalid request, unknown setting, wrong setting type, wrong environment version, idle, login required, login refused and user limit. The client reports each one as `ConnectionError::Refused`. On some systems, a client that sends more before it reads the reply may see a lost connection instead. The Rust client does this only when the server ends a batch by itself, because the batch was idle or its user was removed. [The limits design](server-limits.md#idle-batches) says how it finds the reason.

`Open`, `List` and `Login` begin with a fixed marker and a version number, whose layout never changes. `Failed` keeps its layout too, and a client keeps the message of a code that it does not know, so an older client can read why it was refused. Any other change to the layout of a message raises the version. The server refuses a client with a different version and names the release that it needs. The version rises only with the middle number of a release, so all releases with the same one work together, as [the packages design](packages.md#versions-of-client-and-server) promises. A change to an environment raises that environment's own version instead.

The receiver checks the kind and length of each message, and then makes room for it as it arrives. `Open` and `Failed` may be at most 64 KiB, `Listing` 1 MiB and `Opened` 16 MiB. Inside them, the numbers of parts, dimensions, settings, list items and values in all settings together, the lengths of names and texts, and the depth of lists all have limits. Both sides know the largest valid size of every other message from the count and the spaces, and a client refuses a batch whose messages could pass its own limit, which is 64 MiB unless a Rust caller changes it. Flags, indices and discrete values are checked before use.

Each message is built in one buffer, and both ends turn on `TCP_NODELAY`. Without this, a message sent in two parts took 86 ms for each exchange in a test, compared with 38 µs. A message of up to 1 MiB is sent with one write. Longer ones take several, because Windows accepts a write of any size at once and the time limit would never apply.

The format is written by hand and adds no dependency. The main alternative is gRPC, which would give other languages a ready-made client, but it brings in an asynchronous runtime and generated code. Python uses the Rust client, so nothing planned needs that. New environments and settings need no change to the messages, because they travel by name.

## Server behaviour

Each connection has its own thread and holds one batch. A trainer that wants two batches opens two connections. Nothing is shared between connections except the counts of connections, open batches and memory in use. A panic in one batch ends only that connection, and the client sees a lost connection, whereas an in-process caller would see the panic itself. A guard gives back what a connection holds of each count and also runs during a panic, so a failed batch does not use anything up for good. This relies on the default panic setting, which unwinds the thread. If the system cannot start another thread, the server closes the new connection and carries on.

Threads suit this work because each client keeps its thread busy computing. In the measurements below, total throughput was still rising at 16 clients. An asynchronous server would suit thousands of mostly idle clients, which is not the expected use.

`ServerConfig` holds these settings.

| Setting | Default | Reason |
|---|---|---|
| Address | `127.0.0.1:7450` | Closed to other machines until the user opens it |
| Open batches | 64 | Limits threads that compute. The next client is refused with a message |
| Memory of all batches | 4 GiB | Stops many large batches from filling the machine. A batch that does not fit is refused with a message |
| Connections | 128 | Limits threads, including clients that have not sent `Open`. Any more are closed at once |
| Environments per batch | 65,536 | Limits the work and memory of one batch |
| Largest message | 64 MiB | Limits memory for environments with large observations or many action values |
| Time limit | 30 seconds | Frees connections that stall |
| Idle limit | 1 hour | Frees batches whose client has forgotten them |
| Log | stderr with a list of users, otherwise off | Shows an owner who uses the server. [The log design](server-log.md) covers it |

The limits on environments and message size apply only to the server, so a very large batch can work in-process and be refused remotely. The server builds one environment to learn its spaces and its size, and checks the limits before it builds the rest. Clients choose the settings, so an environment still has to limit any setting that decides how much memory it takes, as MiniGrid limits its size. [The limits design](server-limits.md) explains how the memory of a batch is worked out, and why an idle batch ends.

## Stalled and lost connections

Every time limit covers at least a whole message, and `Server::bind` rejects a limit of zero. On the client, a limit of zero times out at once. A limit on each read would not be enough, because a sender that delivers one byte at a time would never reach it.

- The client applies its limit to each call as a whole, which is connecting, sending a request and receiving the reply. Looking up a host name uses the operating system's own limit.
- The server applies one limit to everything before a complete `Open`, including any `List`. After that it applies the limit to sending each reply, and to receiving the rest of a request once its first byte has arrived.
- The server waits up to an hour for the first byte of the next request, because a trainer may spend minutes learning between steps. `idle_timeout` changes this or turns it off.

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
- Each server limit, including a place and its memory becoming free after a batch closes, panics or is idle for too long
- A panic in one batch while another carries on

## Room for later changes

- Requests are answered in order, so a client could later send one before reading the last reply without a change to the messages.
