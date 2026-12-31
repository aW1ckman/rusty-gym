# Security

Please report security faults in private, through [this form](https://github.com/aW1ckman/rusty-gym/security/advisories/new), and not as a public issue. Say which version you use, what an attacker could do and how to repeat it.

You can expect a first answer within about a week. Once a fix is released, the fault is published with credit to you, unless you would rather not be named.

Only the newest release gets fixes.

## Known limits

- A server has no login or encryption unless its owner [turns them on](docs/guide.md#ask-for-a-login).
- Even with a login, a server is not yet ready for the whole internet.
- The keys in `tests/data/tls` are public on purpose, and only the tests use them.
