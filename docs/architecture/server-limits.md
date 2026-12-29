# Limits on the whole server

Status: approved on 2026-12-29, not built. [The server design](server.md) describes what exists today.

The server already limits each message and each batch. This design adds limits on what all clients use together, and on what a server can make a client use. It keeps the existing rule that anyone who can reach the server may use it.

## What goes wrong today

These faults were measured or found in the code on 2026-12-29.

| Fault | Effect |
|---|---|
| Nothing limits the memory of all batches together | One allowed batch takes 267 MB, so the 64 allowed batches could take about 16.7 GB |
| An open batch may stay idle for ever | 64 forgotten batches fill the server |
| Each `List` starts a new time limit | A client that never sends `Open` can hold a connection for ever |
| The client makes room for whatever a server describes | A reply of 45 bytes made a Python `VectorEnv` use 6.2 GB |
| The client limits connecting, sending and receiving separately | A step can take twice the `timeout` given, and opening a batch three times |

## Life of a connection

```mermaid
flowchart TD
    accept["Connection accepted"]
    opening["Waiting for Open<br/>one time limit, List included"]
    claim["Claim a place and the memory<br/>before building the batch"]
    ready["Waiting for a request<br/>idle limit"]
    work["Receive, step and reply<br/>existing time limits"]
    refused["Send Failed with a reason"]
    closed["Close, then give back<br/>the memory and the place"]

    accept --> opening
    opening -->|"Open"| claim
    opening -->|"time runs out"| closed
    claim -->|"both free"| ready
    claim -->|"no room"| refused
    ready -->|"request"| work
    work --> ready
    ready -->|"idle too long"| refused
    ready -->|"client leaves"| closed
    refused --> closed
```

## Memory of all batches

`ServerConfig` gains `max_memory`, a number of bytes with a default of 4 GiB. Before the server builds a batch, it works out what the batch will take and claims that much. The claim is given back when the batch ends, in the same way as its place.

The size of a batch is the sum of these parts.

- Observations, held twice, because the final ones have a store of their own
- The largest request and the largest reply
- Rewards, flags, totals and actions
- Each environment, which is the size of its type plus what it stores on the heap

The first three follow from the spaces and the count. For the last, `Environment` gains a method with a default, `heap_size(&self) -> usize`, which returns 0. An environment that holds a `Vec` or a `Box` returns the most bytes that they will ever take. The server already builds one environment to learn its spaces, so it asks that one.

Worked out by hand, this sum gives 267 MB for the worst MiniGrid batch and 15 MB for 65,536 CartPoles. Both match what the server was measured to use.

The buffers for requests and replies are made at their full size when the batch opens. A buffer that grew as needed could end up at almost twice the size claimed.

A batch that could never fit is refused as too large, and one that does not fit at the moment as server full. Both codes exist already.

The limit is only as good as `heap_size`. An environment that leaves it out counts too little, and nothing would report it. The guide for authors therefore asks for it, next to the advice to limit any setting that decides memory. The other choice was a limit on the total number of environments, which needs no new method. One number would not suit both CartPole, at about 240 bytes for each environment, and a large MiniGrid, at over 4,000.

## Idle batches

`ServerConfig` gains `idle_timeout`, with a default of one hour, which can be turned off. It covers the wait for the first byte of the next request.

When it runs out, the server sends `Failed` with a new code, idle, and closes the connection. The trainer finds this on its next call, as an error that says the batch was idle for too long and what to do. A client therefore looks for a waiting `Failed` when its own send fails. This worked on Linux with messages of up to 64 MiB. Windows may discard the reason and report a lost connection, as it can for other refusals today.

The main trade-off of this design is here. A trainer that pauses for longer than the limit loses its episodes and has to open a new batch. The other choice was to end an idle batch only when another client needs its place. That would interrupt fewer trainers, but whether one survives a pause would depend on what other people do, and connections would have to reach into each other. If an hour proves too short in practice, look at that choice again.

The default is long on purpose. The limit exists to clear away forgotten clients, and ending the batch of a trainer that is still working costs more than holding a place for longer.

## Time before `Open`

One time limit covers everything from accepting the connection to receiving a complete `Open`, including every `List` and its reply. It uses the existing `timeout` of 30 seconds. The library's own client asks for a list on a connection of its own and closes it at once, so it does not notice.

## What a server can make a client use

- `RemoteConfig` gains `max_message_len`, with a default of 64 MiB to match the server's. It replaces a fixed limit of 1 GiB. An owner who raises the limit on the server tells the clients to raise theirs. Python always uses the default. A Python client therefore cannot open a batch with larger messages on a server whose owner raised the limit, which it can do today up to 1 GiB. Add a keyword to `Batch` when someone needs that.
- Memory for a body grows as the bytes arrive, up to the length in the header. Once a buffer is large enough it is used again without growing, so steps cost no more than now.
- The stores for observations start empty and take their size from the first reply.
- The settings of one environment may hold at most 16,384 values in all, counting every item of every list.

A hostile server can still make a client use a few hundred megabytes. In the test above, an observation of 32 MB, the largest that the new limit allows, took 416 MB in `VectorEnv`. That is a nuisance and no longer enough to stop most machines.

## Time limit of a client's call

`timeout` covers one call as a whole. For `reset` and `step` that is sending and receiving, and for opening a batch or listing environments it includes connecting. Looking up a host name still uses the operating system's own limit. A call that needs almost the whole limit twice today will time out, and the caller can raise `timeout`.

## Options of the server program

The program takes two options, so that an owner need not write Rust to change the new limits.

| Option | Default | Meaning |
|---|---|---|
| `--max-memory-mib N` | 4096 | Memory for all batches together |
| `--idle-minutes N` | 60 | How long a batch may wait for a request, or 0 for no limit |

## What stays possible

These limits protect against mistakes and forgotten clients. They do not stop a client that means harm, because it can hold every place by sending a small request now and then. A limit for each client address would stop that from one machine. It is left out because every client on one computer, or behind one SSH tunnel, shares an address, so it would also stop ordinary use. The server must therefore not be open to the public, or to any network whose users do not trust each other.

Public hosting would need three things that this design leaves out. Login would say who a client is, encryption would keep others from reading or taking over a connection, and limits for each user would stop one account from holding everything. They need a design of their own, which can build on the memory budget here.

The README and the server's warning will say this. They will also say that every user of a shared machine can reach a server on `127.0.0.1`, and that a client should connect only to a server it trusts.

## Changes to messages and other designs

- `Failed` gains code 10, idle, and the message version becomes 6. Without a new version, an older client would report the unknown code as an invalid reply.
- [The server design](server.md) takes in this document once it is built.
- [The environments design](environments.md) gains `heap_size` and drops the statement that a server does not limit what an environment stores.
- [The Python design](python.md) states the 64 MiB limit, and that `timeout` covers a whole call.

## Testing

- A batch is refused when the memory left is one byte too small, and accepted once another batch closes.
- The memory worked out for each built-in environment is compared with a count of what it allocates, so that a missing `heap_size` fails a test.
- An idle batch ends with the right code and gives back its place and memory. A batch that keeps stepping past the limit does not end.
- A client that repeats `List` is closed at the time limit.
- A fake server sends a header for a large body and then nothing, and the client's buffer stays small.
- A fake server spreads one reply over more than the time limit, after a slow send, and the call ends on time.

## Build order

1. Client limits, one time limit for each call, and one before `Open`. None of this changes a message.
2. `heap_size` and `max_memory`.
3. `idle_timeout`, its code and message version 6.
4. Options of the server program, README and the other designs.
