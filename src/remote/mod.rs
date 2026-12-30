use std::net::IpAddr;

pub mod client;
mod connection;
pub(crate) mod protocol;
pub mod server;
#[cfg_attr(not(feature = "tls"), path = "users_off.rs")]
pub mod users;

/// Reports whether `ip` stays on this machine, including IPv4 loopback addresses mapped into IPv6.
pub(super) fn is_loopback(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
    }
}
