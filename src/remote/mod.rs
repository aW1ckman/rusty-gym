#[cfg_attr(
    not(test),
    expect(dead_code, reason = "only the client and server use this module")
)]
mod protocol;
