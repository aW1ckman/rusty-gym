# Access to a public server

Status: approved, being built.

This design lets an owner open a server to the internet for people they know. Each user gets a token, the connection is encrypted, and each user has limits of their own. A server on one machine or a trusted network works as it does today.

[The server design](server.md) covers the server as a whole, and [the limits design](server-limits.md) the budgets that this one builds on.

## Scope

A public server can be gated, where the owner gives access to people they know, or truly public, where anyone signs up. This design covers the gated one, for up to perhaps a hundred users. The owner needs no database, no website and no service run by anyone else.

It leaves out the following.

- Sign-up by strangers. Most of that work lies outside the server, and [a later section](#truly-public-hosting) says where it would attach.
- Protection from floods of connections. A firewall or the hosting provider has to do that.
- Different rights for different users. Everyone with a token may use every environment.

## Ways to run a server

| Way | Who can use it | What the owner sets |
|---|---|---|
| Own machine | Every program and user on that machine | Nothing, as today |
| Trusted network | Everyone on the network | An address, as today, with the same warning |
| SSH tunnel or a proxy on the same machine | Whoever the tunnel or proxy lets in | Nothing, or a list of users to have limits for each |
| Public but gated | Users with a token | A list of users and a certificate |

A server that has a list of users but no certificate starts only on an address that other machines cannot reach. Anywhere else, the tokens would travel unencrypted.

A server on a trusted network still starts with a warning and without a login. It could instead refuse to start unless the owner says that the network is safe. That would protect an owner who ignores the warning, but it would add a step for everyone who uses the server as it is meant today.

## Structure

```mermaid
flowchart LR
    owner["Owner"]
    users["Users file<br/>names, token hashes, limits"]
    cert["Certificate<br/>and private key"]

    subgraph client["Training machine"]
        trainer["Training code<br/>holds a token"]
        remote["RemoteBatch<br/>checks the certificate"]
    end

    subgraph server["rusty-gym server process"]
        gate["Not logged in<br/>few places, 10 seconds"]
        user["User<br/>connections, batches,<br/>memory, steps at once"]
        batch["BatchEnv"]
    end

    owner -->|"adds and removes users"| users
    owner -->|"gives each user a token"| trainer
    trainer --> remote
    remote -->|"TLS 1.3, then Login"| gate
    gate -->|"token matches"| user
    user --> batch
    users -->|"read every 5 seconds"| server
    cert -->|"read every 5 seconds"| server
```

| Part | File | Purpose |
|---|---|---|
| `Tls`, `Token` | `src/remote/client.rs` | Say whom a client trusts, and hold a token without showing it |
| `Users`, `UserLimits` | `src/remote/users.rs`, new | Read the users file, find a user by token, and hold their budgets |
| TLS set-up | `src/remote/tls.rs`, new | Turns certificates into settings for `rustls`, private to the crate |
| `Connection` | `src/remote/connection.rs` | Sends and receives over TCP or TLS |
| `Login`, `LoggedIn` | `src/remote/protocol/` | The new messages |
| `add-user`, `remove-user` | `src/main.rs` | Edit the users file |

## Users and tokens

A token is 32 random bytes, written as `rgym_` and 64 hexadecimal digits. The owner makes one for each user and passes it on privately. One command can add several users.

```text
$ rusty-gym add-user users.txt alice bob
alice  rgym_5d0c...
bob    rgym_e71a...
```

The program shows a token once and stores only its SHA-256 hash, so a copy of the file lets nobody in. A slow hash, as used for passwords, is not needed, because nobody can guess 32 random bytes. For the same reason, failed logins need no lockout. The prefix lets tools that search code for leaked secrets recognise a token.

The users file is plain text, with one user on each line.

```text
# name   token hash     limits that differ from the usual ones
*                       batches=4 memory-mib=1024 steps-at-once=2
alice    9f86d081...
bob      60303ae2...    batches=16 steps-at-once=8
```

The strongest alternative is a certificate or key for each user, as SSH has. No secret would ever leave the user's machine. It would also need either a certificate authority run by the owner or a second key file for each user, and it would not work behind a proxy, which ends the encrypted connection. Look at it again if tokens leak in practice. One secret shared by everyone is simpler, but the server could then neither limit nor remove one person.

### Room for other ways to hand out tokens

Handing out tokens is the manual part of this design. An owner with many users may later want invite codes, or a login through an existing account elsewhere. Both change how someone gets a token, so what a token means is kept in one place.

- The client sends the text of a token as it is. It checks only that the text is printable and at most 512 bytes long.
- `Login` carries that text and says nothing about its form.
- `Users` alone turns a token into a user. The rest of the server sees a user with a name and limits, and never a token.
- The users file is the only link to whatever hands out tokens. Another program can write it, as `add-user` does, by replacing the whole file at once. Only one program should write it, or one could undo the changes of the other.

A sign-up service would therefore change nothing in the client, the messages or the limits. A token that proves itself, such as one signed by another service, would change only `Users`.

### Withdrawing access

A new user can log in within about 10 seconds. `remove-user` takes the line out, and so does an editor. The server reads the file every five seconds and acts on a change once two readings agree, so that a half-saved file removes nobody. Every connection notes when its user is gone. A busy one checks before each request, and a waiting one every five seconds. A removed user is therefore out within about 15 seconds, and is told why. A new token for the same person works the same way, and ends the batches opened with the old one.

If the file cannot be read or has a mistake, the server keeps the users it had and prints the reason. The cost is that a typing mistake can delay a withdrawal, so `remove-user` is the safer way. The other choice was to shut everyone out, which would end every batch over a slip of the keyboard.

## Encryption

The client and server speak TLS 1.3 themselves, through `rustls`.

| Choice | Extra dependencies | What a user has to do | What an owner has to do |
|---|---|---|---|
| TLS in the program | 17 crates and a C compiler, when turned on | Pass `tls=True` | Provide a certificate |
| TLS in a proxy | The same in the client | The same | Provide a certificate, and run the proxy |
| SSH tunnel or VPN | None | Keep a second program running | Give each user an account or key on the machine |

A proxy does not avoid the dependency, because the client must speak TLS to reach it. Once the client has `rustls`, the server can use it at no further cost. This leaves a tunnel as the real alternative. It needs no code at all and suits a small team well, so the documentation keeps recommending it for one.

The main trade-off is what the dependency brings. It takes the library from 8 crates to 25, and the owner of a public server has to keep up with its security fixes. It is therefore a Cargo feature, `tls`, which the server also needs for its list of users. It is off by default in Rust. The Python package always has it, since Python users cannot choose features. Installing that package from source will then need a C compiler, until there are ready-built packages. The library was built only on Linux for this design, so Windows and macOS need a test first. A server built without the feature refuses `--users` and `--cert`, and says how to build it.

`rustls` can use two cryptography libraries. This design uses `aws-lc-rs`. The other, `ring`, brings fewer crates, but `rustls` marked it as deprecated in version 0.23.48 because it lacks post-quantum algorithms.

### Certificates

An owner with a domain name gets a certificate from a public authority such as Let's Encrypt. The client checks it against Mozilla's list of authorities, which is built in so that every system behaves the same.

An owner without one makes their own certificate, and gives its public half to each user as a file. The client then trusts that certificate and no other. Changing it means sending everyone a new file.

```bash
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 365 \
  -subj "/CN=rusty-gym" -addext "subjectAltName=DNS:gym.example.org,IP:203.0.113.5" \
  -addext "basicConstraints=critical,CA:FALSE" -keyout key.pem -out cert.pem
```

The documentation has to give this whole command. Without the last `-addext`, `openssl` makes a certificate that `rustls` refuses.

In both cases the client checks the name in the address before it sends the token. The server reads the certificate and key again when the files change, so a renewal needs no restart and ends no batch. If the new pair does not fit together, it keeps the old one and prints the reason.

### Mixed-up connections

A client never falls back to an unencrypted connection. The first bytes of a TLS client read as a message far longer than `Open` may be, so each side can tell when the other expects something different. The error then says whether to turn `tls` on or off.

## What a client may do before login

On a server with users, a connection must finish the TLS handshake and send a valid `Login` within 10 seconds. The 30 seconds that it has for `Open` start after that. Nothing else is served first, including `List`. The list would show strangers the names and settings of an owner's private environments, and a request of 13 bytes can bring a reply of up to 1 MiB.

Connections that have not logged in have 64 places of their own, apart from the 128 for users. At most 8 of those may come from one address, or from one `/64` network in IPv6. Honest clients hold such a place for a fraction of a second, so many of them can share an address. Connections from the same machine are exempt from the 8, because everything behind a tunnel or proxy looks like that. When no place is free, a new connection is closed at once.

A stranger with enough addresses can still fill the 64 places and keep others from logging in. Users who are already logged in keep their connections and their places. Strangers can also make the server work through handshakes, at about 74 µs of processor time each, which slows the steps of others if they send enough.

## Limits for each user

Each user has their own budgets inside the server's. A batch claims from the user first and from the server second, with the guards that the server already uses, so every place comes back in the same way.

| Limit | Default | How it works |
|---|---|---|
| Batches | 4 | A budget like the server's |
| Memory | 1 GiB | The same estimate as in the limits design, claimed from both budgets |
| Connections | 4 more than batches | Leaves room for `List` and for opening. Not a setting |
| Steps at once | 2 | Further steps by the same user wait for one to finish |

A user over a limit is refused with a message that names the limit. That differs from a full server, where trying again later can help. Changed limits apply to batches opened afterwards.

The defaults leave room for training and evaluating two agents at once. They let one user take a sixteenth of the places and a quarter of the memory. Together, the users can still ask for more than the server has, and then whoever comes first is served. An owner who needs a guarantee sets limits that add up to no more than the server's.

### Processor time

The operating system shares the processor between threads, so a user with 16 batches gets far more of it than a user with one. Limiting how many steps one user runs at once narrows that gap.

A prototype tested this over TLS, with the server held to 4 cores. Every batch had about 4,096 CartPoles, and each row is one run of 2.5 seconds. Alone on the server, the user with one batch made 6,067 steps a second.

| Batches of the other user | Limit on the other user | Steps a second, one batch | Steps a second, other user |
|---|---|---|---|
| 8 | None | 2,837 | 21,902 |
| 8 | 1 step at once | 4,684 | 9,681 |
| 8 | 2 steps at once | 3,329 | 15,971 |
| 16 | None | 1,521 | 22,659 |
| 16 | 2 steps at once | 3,242 | 15,840 |

The limit narrows the gap and does not close it. It covers building a batch, stepping it and packing the reply. Encryption and sending are left out, because a slow network would otherwise hold up the user's other batches. A limit of one step therefore still let the other user fill about 1.6 cores. The limit costs about 0.1 µs a step while nobody waits.

The strongest alternative gives each user an allowance of processor time, measured for each thread, and makes them wait once it is spent. It counts everything, and in the same test it gave nearly the same balance between the two users. With 16 batches and an allowance of 2 cores, they made 3,708 and 12,812 steps a second. It needs `unsafe` code for each operating system, and Windows measures a thread's time only in steps of about 16 ms. Choose it if users have to be billed, or if strangers get access.

A step cannot be interrupted, so one very large batch can hold a core for some milliseconds.

## Passing credentials

```rust
pub struct RemoteConfig {
    pub address: String,
    pub timeout: Duration,
    pub max_message_len: usize,
    pub tls: Tls,             // Off from RemoteConfig::new(address)
    pub token: Option<Token>, // None from RemoteConfig::new(address)
}

pub enum Tls {
    Off,
    PublicAuthorities,
    Certificate(Vec<u8>), // trust only this one, in PEM form
}

impl Token {
    pub fn new(text: &str) -> Result<Self, TokenError>;
    pub fn from_env(name: &str) -> Result<Self, TokenError>;
    pub fn from_file(path: &Path) -> Result<Self, TokenError>;
}
```

```python
batch = Batch(
    "CartPole",
    1024,
    address="gym.example.org:7450",
    tls=True,                                # or the path of the owner's certificate
    token=Token.from_env("RUSTY_GYM_TOKEN"), # or Token.from_file(path)
)
```

`VectorEnv` and `environments` take the same two keywords. An environment can then no longer have a setting called `tls` or `token`, just as it cannot have one called `address`.

These rules keep a token from leaking.

- `Token` prints as `Token(hidden)`, in Rust and in Python, so `RemoteConfig` can still be printed. It has no way to read the text back, and Python cannot pickle it.
- No error contains a token or part of one, including the error for text that cannot be a token.
- `Batch` accepts a `Token` and not a string. `from_env` and `from_file` read the text inside Rust, so it never becomes a Python string that a tool could print with a traceback, as `pytest --showlocals` does.
- `Batch` and `VectorEnv` keep no token once the batch is open, and it never appears in `settings`.
- The client refuses to send a token without TLS, unless the address it has looked up is on the same machine.
- The library never looks for a token by itself. If it did, a changed address would send the token to the wrong server.
- The server never prints a token or its hash. It names the user instead.

`Token::new` remains for programs that get the text from elsewhere, and Python has the same as `Token(text)`. The caller's own copy of the text can then still leak. The documentation uses the other two, and warns against writing a token in a script or on a command line.

A token sent without TLS to the same machine can still reach the wrong program, if another user of that machine has taken the port. A tunnel on a shared machine has that weakness.

## Messages

| Request | Body | Reply | Body |
|---|---|---|---|
| `Login` | Marker, version, the text of a token | `LoggedIn` | Empty |

`Login` comes first and at most once. It has a reply of its own, so the client sends nothing further until it is let in. A client that sent `Open` straight after it could lose the reason for a refusal on Windows. This costs one exchange when a batch opens and nothing for each step.

A client without a token never sends `Login`, and its conversation with a server without users is the same as today, byte for byte apart from the version. A server without users refuses `Login` as an invalid request and says why. Accepting it would hide that the owner forgot to turn on the list of users.

| New refusal code | Meaning |
|---|---|
| Login required | The server has users, and the client sent `List` or `Open` first |
| Login refused | The token is not in the list. The same code ends an open connection whose user was removed, with a message that says so |
| User limit | The user has reached one of their own limits |

`ConnectionError` gains `Insecure { message }`, for a certificate that cannot be trusted, a mixed-up connection, or a token that would travel unencrypted. In Python the last of these is a `ValueError`, because the caller can correct it, and the others are a `ConnectionError`.

The message version rises to 7. The marker, the version and the layout of `Failed` stay where they are. The server checks the version before it asks for a login, so an old client learns that it is old.

One rule has to change with this. A client that receives a refusal code it does not know reports an invalid reply and drops the message, so an older client cannot always read why it was refused. `RefusalCode` should gain a case for unknown codes that keeps the message. This is cheap now and impossible for clients that are already published.

Login also makes the exact match of versions harder to live with, because owners and users are now different people who upgrade at different times. The design of the ready-built packages has to settle that.

## Options of the server program

| Option | Meaning |
|---|---|
| `--users FILE` | Require a login, with the users in this file |
| `--cert FILE`, `--key FILE` | Encrypt connections with this certificate and private key |

`--cert` also works without `--users`, for encryption on a trusted network. The warning that the server prints then says only what is still missing.

## Measured cost

A prototype put TLS inside the present client and server. These are microseconds per step of a whole batch in the release build, as the median of seven runs. Everything ran on one Linux machine (WSL2, 32 logical cores) that was also doing other work.

| Environment | Count | In-process | Plain | TLS | TLS ended by a proxy |
|---|---|---|---|---|---|
| CartPole | 256 | 4.5 | 45 | 50 | 84 |
| CartPole | 4,096 | 70 | 140 | 184 | 232 |
| CartPole | 32,768 | 566 | 879 | 1,197 | 1,224 |
| Pong | 4,096 | 82 | 148 | 193 | 244 |

TLS added about 12% at 256 environments and about a third at 4,096 and above. The proxy was a minimal one on the same machine, so a real one is likely to cost more. Over a real network, though, its extra 40 µs would hardly be noticed, so speed is a weak reason to avoid one. With 16 clients of 4,096 CartPoles each, throughput fell from 132 to 97 million environment steps a second, with clients and server sharing the same cores.

These figures use AES in hardware, which current desktop and server processors have. The cipher for those without it, ChaCha20, took 235 µs in place of 184. Opening and closing a batch took 0.59 ms in place of 0.14. An SSH tunnel and a real network were not measured. Between two machines the network is likely to cost more than the encryption.

A server that does not use TLS pays nothing.

## What must exist before a first public server

This design is not enough by itself. The first four items below should come before any server is opened to the public.

1. A log of logins, refusals and limits reached, with the user and the address. Without it, an owner cannot tell whose access to withdraw. It should say how long to keep addresses, which are personal data in many countries.
2. A second security review, with damaged messages and handshakes sent before login. That code is what strangers can reach.
3. An automatic check for published faults in the dependencies, because a fault in TLS would now matter.
4. A guide for owners that covers running as a user without other rights, a firewall that limits new connections, and updates.
5. Limits on network traffic. A busy batch can send hundreds of megabytes a second, and many hosts charge for that.
6. A way to stop the server gently. A restart ends every batch today.
7. Figures on use for each user, such as batches, memory and steps.

## Truly public hosting

Sign-up would be a separate program that writes the users file, so the server would need no change to the way it checks tokens. It would add the following work.

- Proof of who someone is, such as an existing account elsewhere. Limits for each user mean nothing to someone who can open a hundred accounts.
- Allowances over time and an end date for tokens, because an owner cannot judge strangers one by one.
- A fair way to share a full server, such as a queue.
- Terms of use, handling of abuse, and care of stored personal data.

Reconsider the file if the list grows to many thousands of users or changes every few seconds.

## Changes to other designs

These follow if this design is approved. None has been made.

- The server design says that login and encryption would leave the messages alone. They would now add `Login`, because TLS on its own says who the server is and not who the client is.
- The server design would point here from its scope, and correct what it says about older clients and refusal codes.
- The limits design would point here from "What stays possible".
- The Python design would gain the two keywords, and the need for a C compiler.

## Building it

Each step leaves every test passing. The ready-built Python packages should come before the fourth, so that nobody needs a C compiler to install the package.

1. Unknown refusal codes, `Login`, the users file and login on the same machine, without TLS
2. TLS in `Connection`, certificates and the rule against unencrypted tokens
3. Limits for each user, and the separate places before login
4. The Python keywords, the server's options and the documents

The main risk is step 2. The server now waits for a request by looking at the socket, and with TLS the bytes there may hold no request, or a request may already be decrypted. The wait has to look at decrypted bytes, or idle batches would be judged wrongly.

## Testing

- Each kind of wrong token, `List` and `Open` before `Login`, and a second `Login`
- A user removed while stepping, while idle and while the file is half written
- Each limit for one user while another user carries on, and every place coming back after a batch closes, panics or is withdrawn
- Strangers who fill every place before login while logged-in users step and open batches
- Certificates that are expired, for another name, from an unknown authority, or changed while the server runs
- A plain client with a TLS server, and the reverse
- A search for the token in every error, every `repr` and everything the server prints
- The present tests again over TLS, with the same results for the same seeds
