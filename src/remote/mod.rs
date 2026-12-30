use std::{
    fmt,
    net::{IpAddr, Ipv6Addr},
};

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

/// Where a client comes from, for limits on each one. That is its address, or its whole `/64` in
/// IPv6, because a single client has all of that to choose from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Network(IpAddr);

impl Network {
    fn of(ip: IpAddr) -> Self {
        Network(match ip.to_canonical() {
            IpAddr::V6(v6) => Ipv6Addr::from(u128::from(v6) >> 64 << 64).into(),
            v4 => v4,
        })
    }
}

impl fmt::Display for Network {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            IpAddr::V4(v4) => write!(f, "{v4}"),
            IpAddr::V6(v6) => write!(f, "{v6}/64"),
        }
    }
}
