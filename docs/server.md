# Use a server

A server runs environments for training code in another process or on another machine. Your code stays the same, except for the address. If you can run everything in one process, do that instead, because a server adds a delay to every step.

## Start a server

The Python package includes the server. To start it, run:

```console
$ rusty-gym
rusty-gym server listening on 127.0.0.1:7450
```

Only programs on the same machine can reach this address. Press Ctrl-C to stop the server.

Without Python, install the server with Cargo first, which needs a C compiler:

```bash
cargo install rusty-gym --features tls
```

## Connect to a server

In Python, pass the address:

```py
from rusty_gym import Batch

batch = Batch("CartPole", 1024, address="127.0.0.1:7450")
observations = batch.reset(seed=42)
```

`VectorEnv` takes the same argument:

```py
from rusty_gym.gymnasium import VectorEnv

envs = VectorEnv("CartPole", 1024, address="127.0.0.1:7450")
```

In Rust, change the location:

```rust,no_run
use rusty_gym::envs::spec::BatchSpec;
use rusty_gym::open::{Location, open};
use rusty_gym::remote::client::RemoteConfig;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let location = Location::Remote(RemoteConfig::new("127.0.0.1:7450"));
    let mut batch = open(&BatchSpec::named("CartPole", 1024), &location)?;
    batch.reset(Some(42))?;
    Ok(())
}
```

To see which environments a server offers, list them:

```py
from rusty_gym import environments

print(list(environments(address="127.0.0.1:7450")))
```

## Let other machines connect

> **Warning:** this server has no login or encryption. Anyone who can reach it can use it, and one client can take every slot, so only do this on a network where you trust everyone. Otherwise, [ask for a login](#ask-for-a-login).

To accept connections from other machines, give an address:

```bash
rusty-gym 0.0.0.0:7450
```

Clients then connect to the name or IP address of your machine, such as `address="192.168.1.20:7450"`.

## Ask for a login

With a login, each person has a token of their own, and all connections are encrypted. You need a list of users and a certificate.

**1. Add the users.** This creates `users.txt` and prints a token for each person:

```console
$ rusty-gym add-user users.txt alice bob
alice  rgym_3c5429...
bob    rgym_88b88b...
each token is shown only this once; store it safely and pass it on privately
```

**2. Get a certificate.** If your server has a domain name, use the files from a certificate authority, such as `fullchain.pem` and `privkey.pem` from Let's Encrypt.

Without a domain name, make your own. Put the name or IP address that clients will use in `subjectAltName`:

```bash
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 365 \
  -subj "/CN=rusty-gym" -addext "subjectAltName=DNS:gym.example.org,IP:203.0.113.5" \
  -addext "basicConstraints=critical,CA:FALSE" -keyout key.pem -out cert.pem
```

Give `cert.pem` to your users, and keep `key.pem` to yourself.

**3. Start the server** with both:

```bash
rusty-gym 0.0.0.0:7450 --users users.txt --cert cert.pem --key key.pem
```

**4. Connect with a token.** Keep it in an environment variable, so that it never appears in a script:

```py
from rusty_gym import Batch, Token

batch = Batch(
    "CartPole",
    1024,
    address="gym.example.org:7450",
    tls=True,  # or tls="cert.pem", if the owner made the certificate
    token=Token.from_env("RUSTY_GYM_TOKEN"),
)
```

In Rust, set the same two fields:

```rust,no_run
use rusty_gym::remote::client::{RemoteConfig, Tls, Token};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut config = RemoteConfig::new("gym.example.org:7450");
    config.tls = Tls::PublicAuthorities; // or Tls::Certificate(std::fs::read("cert.pem")?)
    config.token = Some(Token::from_env("RUSTY_GYM_TOKEN")?);
    Ok(())
}
```

A login isn't enough to open a server to the whole internet. Nothing limits its network traffic yet, and restarting it ends every batch.

## Remove a user

To take away someone's access, run:

```bash
rusty-gym remove-user users.txt alice
```

This ends their batches within about 15 seconds. The server doesn't need a restart.

## Change what each user may use

Each user may have 4 batches, 1 GiB of memory and 2 steps running at once. To change this, edit `users.txt`. A line that starts with `*` applies to everyone, and options at the end of a user's line apply to that user:

```text
*      batches=8 memory-mib=2048
alice  9f86d081...  steps-at-once=4
```

The new limits apply to batches opened from then on.

## Keep a log

A server with users logs every login, refusal and batch to stderr. To write the log to files instead, name a directory that exists:

```bash
rusty-gym 0.0.0.0:7450 --users users.txt --cert cert.pem --key key.pem --log logs
```

Each line is one event:

```text
2026-12-31T12:49:38Z login connection=1 user=carol address=127.0.0.1
2026-12-31T12:49:38Z batch-opened connection=1 user=carol address=127.0.0.1 environment=CartPole count=1024 memory-mib=1
```

The log holds the addresses of clients, so files are deleted after 14 days. To leave the addresses out, add `--log-without-addresses`.

## Server options

| Option | Default | What it does |
|---|---|---|
| `ADDRESS` | `127.0.0.1:7450` | Where the server listens |
| `--max-memory-mib N` | 4096 | Limits the memory of all batches together |
| `--idle-minutes N` | 60 | Ends a batch after this long without a request. 0 means never |
| `--users FILE` | None | Asks for a login, with the users in this file |
| `--cert FILE`, `--key FILE` | None | Encrypts connections |
| `--log WHERE` | `stderr` with `--users`, otherwise `off` | `stderr`, `off` or a directory |
| `--log-days N` | 14 | Deletes log files after this many days |
| `--log-without-addresses` | Off | Leaves the addresses of clients out of the log |

## When a connection fails

A failed connection ends the batch. In Python it raises `ConnectionError`, and so does every later call. Fix the cause and open a new batch.

| Message | What to do |
|---|---|
| `connection failed (connection refused)` | Check that the server is running and that the address and port are right |
| `this server encrypts connections` | Pass `tls=True`, or `tls="cert.pem"` if the owner made the certificate |
| `server certificate is not trusted` | Pass the `cert.pem` that the owner gave you as `tls` |
| `login required` | Pass `token` |
| `login refused` | Check the token, or ask the owner for a new one |
| `this server has no list of users` | Leave out `token` |
| `batch waited 3600s without a request` | Open a new batch. The owner can raise `--idle-minutes` |

The server may also refuse a client of another version. [Versions](guide.md#versions) says which ones work together.
