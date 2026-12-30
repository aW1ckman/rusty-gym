use std::net::IpAddr;

pub mod client;
mod connection;
mod limits;
#[cfg_attr(not(feature = "tls"), allow(dead_code))]
mod log;
pub(crate) mod protocol;
pub mod server;
#[cfg_attr(not(feature = "tls"), path = "tls_off.rs")]
mod tls;
#[cfg_attr(not(feature = "tls"), path = "users_off.rs")]
pub mod users;
#[cfg(feature = "tls")]
mod watch;

/// Reports whether `ip` stays on this machine, including IPv4 loopback addresses mapped into IPv6.
pub(super) fn is_loopback(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
    }
}
