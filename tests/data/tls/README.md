Certificates and keys for the tests of encrypted connections. The keys are public, so never use these files for a server.

`server` and `renewed` are two certificates for this machine, `other_name` is for another host, and `expired` ended in 2021. Each was made with the `openssl` command in [the server guide](../../../docs/server.md#ask-for-a-login), with other names and dates.
