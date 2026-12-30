# Log of a server

Status: built.

The server records who logged in, who was refused, which batches ran and why they ended. An owner can then see whose access to withdraw. A server with a list of users writes this log to stderr unless told otherwise, and a server without one records nothing unless asked. Stepping a batch records nothing.

[The access design](server-access.md) asks for this log before a first public server. [The server design](server.md) covers the server as a whole.

## Scope

The log answers three questions for an owner. Who uses the server, who tried to and failed, and what stopped a batch.

It leaves out the following.

- Figures on use for each user, such as steps. They are a separate item in the access design.
- A record of the server stopping. It ends only by being killed today, so the next `server-started` marks the gap.
- Requests for the list of environments, and connections that close before they log in or fail at anything. Port scanners make many of those.

## Structure

```mermaid
flowchart LR
    subgraph server["rusty-gym server process"]
        accept["Accepting connections"]
        conn["Connection threads"]
        refresh["Watching the users file<br/>and certificate"]
        limit["Allowance<br/>for each user and address"]
        queue["Queue of 1,024 records"]
        writer["Log thread"]
    end
    stderr["stderr"]
    files["Directory<br/>one file a day"]

    accept --> limit
    conn --> limit
    refresh --> queue
    limit -->|"within the allowance"| queue
    limit -.->|"over it: only counted"| writer
    queue --> writer
    writer --> stderr
    writer -->|"or"| files
    writer -->|"deletes old files"| files
```

| Part | File | Purpose |
|---|---|---|
| `Log` | `src/remote/log.rs` | Turns events into lines, applies the allowances and owns the log thread. Private to the crate |
| `LogConfig`, `LogTarget` | `src/remote/server.rs` | Say where the log goes and whether it holds addresses |
| `--log` and two more options | `src/program.rs` | The same for the server program |

The log needs no new dependency and works in a build without the feature `tls`.

## Records

Each record is one line with the time, the event and its fields.

```text
2026-12-30T14:03:10Z server-started address=0.0.0.0:7450 version=0.1.0 users=12 encrypted=yes
2026-12-30T14:03:11Z login connection=17 user=alice address=203.0.113.7
2026-12-30T14:03:11Z batch-opened connection=17 user=alice address=203.0.113.7 environment=CartPole count=4096 memory-mib=2
2026-12-30T14:05:40Z refused connection=21 user=bob address=198.51.100.42 reason=user-memory
2026-12-30T14:06:02Z login-refused connection=22 address=198.51.100.9 reason=unknown-token
2026-12-30T15:10:42Z batch-ended connection=17 user=alice address=203.0.113.7 environment=CartPole reason=idle seconds=4051
```

People can read this in a terminal, and `grep user=bob` finds everything about Bob. A program splits a line at its spaces. A value with a space, a quotation mark, an equals sign or a control character is put in quotation marks and escaped, so a record never takes more than one line. JSON is the main alternative. Every language can read it, but it is hard on the eyes, and the first reader is an owner at a terminal.

| Event | When | Fields besides the time |
|---|---|---|
| `server-started` | The server begins to accept connections | Address, version, number of users, whether it encrypts |
| `login` | A user is let in | Connection, user, address |
| `login-refused` | A connection fails before it is logged in | Connection, address, reason |
| `refused` | A request is refused or a limit is reached | Connection, user, address, reason |
| `batch-opened` | A batch is ready | Connection, user, address, environment, count, memory |
| `batch-ended` | An open batch ends | Connection, user, address, environment, reason, seconds it was open |
| `user-added`, `access-withdrawn` | A changed users file takes effect | User. A withdrawal also says whether the user is gone or has a new token |
| `users-file-refused`, `certificate-refused` | A changed file has a mistake, so the old contents stay | Reason |
| `certificate-renewed` | A new certificate takes effect | None |
| `connection-failed` | The system cannot accept a connection or start a thread for it | Reason |
| `records-skipped`, `records-lost` | Records were left out, as [below](#strangers-and-loops) | Number, and the user or address that they belong to |

A connection number counts up from 1 when the server starts. It ties a login to the batch that follows, since each connection holds at most one. Without a list of users, records have no user.

The reasons are fixed words.

- `login-refused` has `unknown-token`, `no-login`, `no-encryption`, `handshake-failed`, `wrong-version`, `invalid-request`, `timed-out` and `no-place`.
- `refused` has `user-connections`, `user-batches`, `user-memory`, `server-connections`, `server-batches`, `server-memory`, `batch-too-large`, and a word for each other refusal code, such as `unknown-environment`.
- `refused` also takes the words of `login-refused` on a server that has no list of users.
- `batch-ended` has `closed`, `idle`, `access-withdrawn`, `invalid-request`, `timed-out`, `connection-lost` and `panicked`.

### What never reaches the log

No text that a client sent is recorded. An environment is named only once the server has found it in its own registry, and a refusal is recorded as its reason and not as the message, which can repeat what the client asked for. A client that sends its token in the wrong place therefore cannot put it in the log. Nobody can forge a line or send control codes to an owner's terminal either.

The cost is that the log does not say which unknown environment somebody asked for. The client has that message.

Each event has its own typed fields, such as a user, an address or a number, and there is no general way to log text. The only free text is the reason why a file was refused. Those errors already leave out tokens, hashes and keys.

### Time

Times are in UTC to the second, in the form of RFC 3339. The standard library gives the seconds since 1970, and about 15 lines of arithmetic turn them into a date. A prototype agreed with the system's `date` on five dates, among them two leap days. A crate such as `jiff` or `time` would mainly add time zones, which a log in UTC does not need.

## Where the log goes

| `LogTarget` | Records go to | Who keeps and deletes them |
|---|---|---|
| `Auto`, the default | stderr with a list of users, and nowhere without one | As below |
| `Off` | Nowhere | Nobody |
| `Stderr` | stderr | Whatever runs the server, such as systemd or Docker |
| `Directory` | One file a day, such as `rusty-gym-2026-12-30.log` | The server, which deletes files after 14 days |

stderr suits an owner whose system already keeps the output of services. A directory suits everyone else, such as an owner who runs the server in a terminal or on Windows. Offering stderr alone would be simpler, but those owners would keep no log, and nothing would delete the addresses in it.

The date in the name is the day in UTC. The server looks once a minute whether a file has become too old, even if nothing happens, so a quiet server deletes on time too. It deletes only files whose names have exactly this form. A file name that never changes would be easier to follow with `tail -f`, but it has to be renamed each day, and on Windows another program that has the file open can prevent that.

The directory must exist, so that a spelling mistake is reported and does not create a new one. Each server needs a directory of its own. On Unix, only the owner's account can read the files.

With the log off, a refused users file or certificate still prints a warning to stderr, as it does today.

## Addresses

An address is personal data in many countries, and so may be the name of a user. Names can be made up, but an address has to be deleted or left out.

- Files are deleted after 14 days. `--log-days` changes this. A record is therefore at most 15 days old.
- `--log-without-addresses` leaves out the addresses of clients. The log can then still name the user to remove, but it cannot say whether a token is in use from two places, or which address a firewall should block.
- With stderr, the owner has to set the time in the system that keeps the output.
- The port of a client is never recorded.

Two weeks is a judgement and not a legal limit. It leaves time to look into a complaint. An owner has to check what applies to them, and tell their users what is kept.

Shortened addresses were the other choice. They would no longer single out one machine for a firewall, and may still count as personal data.

Behind a proxy or tunnel on the same machine, every client has the address `127.0.0.1`.

## Strangers and loops

Anyone who can reach a server can cause records, and so can a user's program that keeps trying again. Records are therefore limited in each minute.

| Who | Records in a minute |
|---|---|
| Everyone who has not logged in, together | 30 |
| One address among them, or one `/64` network in IPv6 | 10 |
| One user, or one address on a server without users | 60 |
| Connections that the system could not accept | 10 |

Records over the limit are counted, and a `records-skipped` line gives the number once the minute is over. A record over the limit is never even put together, so it costs a lookup and an addition. The server remembers at most 1,024 users and addresses in a minute. If a batch has its opening recorded, its end is always recorded as well. Changes to the users file and certificate have no limit, because only the owner causes them.

Strangers can thus write about 5 MB a day, or 75 MB in the 15 files that exist at most. A user whose program opens batches in a loop can add about 15 MB a day. The limit for one address keeps a single noisy machine from hiding everyone else. Strangers with many addresses can still use up the 30, and then the log shows how many records are missing but not whose. Their connections were refused all the same.

The numbers are estimates. They have not been tried against real traffic from the internet.

### When writing fails or blocks

A connection never waits for the log. It puts a finished line in a queue, and one thread writes the lines. If that thread is held up, for example by a paused terminal, the queue fills up at 1,024 records and later ones are lost. Writing straight from each connection would need no thread or queue, but a paused terminal would then stop every login and the thread that withdraws access.

A full disk also loses records, and so does a directory that has disappeared. The server carries on and says so once on stderr if the log goes to a directory. Once writing works again, `records-lost` gives the number. Each record opens the file, adds a line and closes it, so the log recovers by itself after a file was moved or deleted.

A server can thus run for a while without a complete log. The other choice was to refuse connections until the log works, and that would let a full disk stop everyone's training. An owner who needs a complete record should reconsider this.

Records that are still in the queue when the server is killed are lost.

## Options of the server program

| Option | Default | Meaning |
|---|---|---|
| `--log WHERE` | `stderr` with `--users`, otherwise `off` | `stderr`, `off` or a directory |
| `--log-days N` | 14 | Days to keep the files in the directory, at least 1 |
| `--log-without-addresses` | Addresses are recorded | Leave out the addresses of clients |

```rust
pub struct LogConfig {
    pub target: LogTarget,
    pub addresses: bool, // true by default
}

pub enum LogTarget {
    Auto,
    Off,
    Stderr,
    Directory { path: PathBuf, days: u32 },
}
```

`ServerConfig` gains `log: LogConfig`. `Server::bind` fails if the directory does not exist or cannot be written, or if the number of days is zero.

An owner who builds a server in Rust may want the records in a logger of their own. The crates `log` and `tracing` exist for that, but such an owner would get no log until they had set one up. Another case of `LogTarget` could pass records to a function when somebody asks for it.

## Cost

Nothing in the loop that steps a batch touches the log. A batch causes three records in its life, for the login, the opening and the end, or two on a server without users. That is about 350 bytes.

These are microseconds in the release build before and after the log was added, with the log written to a directory. Steps are the median of nine runs and opening the median of 41. Client and server ran in one process on one Linux machine (WSL2, 32 logical cores).

| What | Before | With the log |
|---|---|---|
| Step of 1 CartPole | 30.6 | 30.4 |
| Step of 256 CartPoles | 37.2 | 37.0 |
| Step of 4,096 CartPoles | 119.0 | 120.9 |
| Step of 4,096 CartPoles, with TLS and a login | 176.6 | 174.9 |
| Opening and closing a batch, every record written | 109 | 102 |

The differences are smaller than those between two runs of the same server, so the log costs less than this test can show.

The server program took 3.9 MB at rest with a list of users and the log on, and 3.8 MB before. It has one thread more, which sleeps while there is nothing to write. After about 21,000 refused connections in five seconds it took 4.3 MB, against 4.2 MB before, and the log held 11 lines. With the log off there is no thread and no queue.

A full queue adds about 0.2 MB. Slower disks, network drives and other systems were not measured. They would delay the log thread and nobody else.

## Testing

- Each event with its fields and every reason, from a real connection wherever one can cause it
- A search of the whole log for every token and hash, after logins that work and fail, a token sent in place of an environment name, and a users file and key with mistakes
- An environment name with a line break and control codes from a client
- Known dates, such as leap days and the ends of years and centuries
- Each allowance, the count that follows it, and the end of a batch after its allowance is used up
- A writer that blocks while users log in, step and are withdrawn, and one that fails and recovers
- Old files deleted without a new record, and files with other names left alone
- A batch that panics
- No output from a server without users, and no address anywhere when they are left out
