// Only `users.rs` creates and changes the limits of users, and a build without `tls` leaves it out.
#![cfg_attr(not(feature = "tls"), allow(dead_code))]

use std::{
    collections::HashMap,
    net::{IpAddr, Ipv4Addr},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::remote::is_loopback;

pub(super) const DEFAULT_MAX_BATCHES: usize = 4;
pub(super) const DEFAULT_MAX_MEMORY: u64 = 1024 * 1024 * 1024;
pub(super) const DEFAULT_MAX_STEPS_AT_ONCE: usize = 2;
pub(super) const EXTRA_USER_CONNECTIONS: u64 = 4;

const MAX_LOBBY_TOTAL: usize = 64;
const MAX_LOBBY_PER_ADDRESS: usize = 8;

/// Shared atomic counter with a limit that can change while claims are held.
pub(super) struct Budget {
    in_use: AtomicU64,
    limit: AtomicU64,
}

/// Releases its claimed amount back to a [`Budget`] when dropped, including while unwinding.
pub(super) struct BudgetGuard {
    budget: Arc<Budget>,
    amount: u64,
}

impl Budget {
    /// Creates a budget starting at zero with `limit` available.
    pub(super) fn new(limit: u64) -> Self {
        Budget {
            in_use: AtomicU64::new(0),
            limit: AtomicU64::new(limit),
        }
    }

    /// Changes the limit for future claims. A limit below what is already in use keeps existing
    /// guards valid and refuses new claims until enough is returned.
    pub(super) fn set_limit(&self, limit: u64) {
        self.limit.store(limit, Ordering::Release);
    }

    /// Claims `amount` if doing so stays within the current limit, returning `None` otherwise.
    pub(super) fn try_claim(self: &Arc<Self>, amount: u64) -> Option<BudgetGuard> {
        self.try_claim_or_limit(amount).ok()
    }

    /// Claims `amount` if doing so stays within the current limit, or returns the active limit
    /// that refused the claim.
    pub(super) fn try_claim_or_limit(self: &Arc<Self>, amount: u64) -> Result<BudgetGuard, u64> {
        let mut current = self.in_use.load(Ordering::Acquire);
        loop {
            let limit = self.limit.load(Ordering::Acquire);
            match current.checked_add(amount) {
                Some(next) if next <= limit => {
                    match self.in_use.compare_exchange_weak(
                        current,
                        next,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            return Ok(BudgetGuard {
                                budget: Arc::clone(self),
                                amount,
                            });
                        }
                        Err(actual) => current = actual,
                    }
                }
                _ => return Err(limit),
            }
        }
    }

    #[cfg(test)]
    pub(super) fn limit(&self) -> u64 {
        self.limit.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(super) fn in_use(&self) -> u64 {
        self.in_use.load(Ordering::Acquire)
    }
}

impl Drop for BudgetGuard {
    fn drop(&mut self) {
        self.budget.in_use.fetch_sub(self.amount, Ordering::Release);
    }
}

/// Per-user resource limits parsed from the users file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct UserLimits {
    pub(super) max_batches: usize,
    pub(super) max_memory: u64,
    pub(super) max_steps_at_once: usize,
}

impl Default for UserLimits {
    fn default() -> Self {
        UserLimits {
            max_batches: DEFAULT_MAX_BATCHES,
            max_memory: DEFAULT_MAX_MEMORY,
            max_steps_at_once: DEFAULT_MAX_STEPS_AT_ONCE,
        }
    }
}

/// Live resource budgets and step gate held by one user across all of their connections.
pub(super) struct UserBudgets {
    connections: Arc<Budget>,
    batches: Arc<Budget>,
    memory: Arc<Budget>,
    steps: StepGate,
}

impl UserBudgets {
    /// Creates budgets and a step gate from `limits`. The connection limit is always
    /// `max_batches` plus 4.
    pub(super) fn new(limits: UserLimits) -> Self {
        UserBudgets {
            connections: Arc::new(Budget::new(connection_limit(limits.max_batches))),
            batches: Arc::new(Budget::new(limits.max_batches as u64)),
            memory: Arc::new(Budget::new(limits.max_memory)),
            steps: StepGate::new(limits.max_steps_at_once),
        }
    }

    /// Applies updated `limits` to every budget and the step gate in place.
    pub(super) fn set_limits(&self, limits: UserLimits) {
        self.connections
            .set_limit(connection_limit(limits.max_batches));
        self.batches.set_limit(limits.max_batches as u64);
        self.memory.set_limit(limits.max_memory);
        self.steps.set_limit(limits.max_steps_at_once);
    }

    pub(super) fn connections(&self) -> &Arc<Budget> {
        &self.connections
    }

    pub(super) fn batches(&self) -> &Arc<Budget> {
        &self.batches
    }

    pub(super) fn memory(&self) -> &Arc<Budget> {
        &self.memory
    }

    pub(super) fn steps(&self) -> &StepGate {
        &self.steps
    }
}

fn connection_limit(max_batches: usize) -> u64 {
    (max_batches as u64).saturating_add(EXTRA_USER_CONNECTIONS)
}

struct StepGateState {
    active: usize,
    limit: usize,
}

/// Limits how many callers may build or step at once, making further callers wait for a pass.
pub(super) struct StepGate {
    state: Mutex<StepGateState>,
    available: Condvar,
}

/// Returns a pass to its [`StepGate`] when dropped, including while unwinding.
pub(super) struct StepGuard<'a> {
    gate: &'a StepGate,
}

impl StepGate {
    /// Creates a gate that allows at most `limit` callers at once.
    pub(super) fn new(limit: usize) -> Self {
        StepGate {
            state: Mutex::new(StepGateState { active: 0, limit }),
            available: Condvar::new(),
        }
    }

    /// Waits until fewer than `limit` callers hold a pass, then takes one.
    pub(super) fn acquire(&self) -> StepGuard<'_> {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        while state.active >= state.limit {
            state = self
                .available
                .wait(state)
                .unwrap_or_else(|err| err.into_inner());
        }
        state.active += 1;
        StepGuard { gate: self }
    }

    /// Changes the number of passes allowed at once, waking waiting callers if the limit rose.
    pub(super) fn set_limit(&self, limit: usize) {
        let notify = {
            let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
            let raised = limit > state.limit;
            state.limit = limit;
            raised && state.active < state.limit
        };
        if notify {
            self.available.notify_all();
        }
    }

    #[cfg(test)]
    pub(super) fn limit(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .limit
    }

    #[cfg(test)]
    pub(super) fn active(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .active
    }
}

impl Drop for StepGuard<'_> {
    fn drop(&mut self) {
        let notify = {
            let mut state = self
                .gate
                .state
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            state.active -= 1;
            state.active < state.limit
        };
        if notify {
            self.gate.available.notify_one();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum LobbyKey {
    V4(Ipv4Addr),
    V6Prefix(u64),
}

fn lobby_key(ip: IpAddr) -> Option<LobbyKey> {
    if is_loopback(ip) {
        return None;
    }
    Some(match ip {
        IpAddr::V4(v4) => LobbyKey::V4(v4),
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => LobbyKey::V4(v4),
            None => LobbyKey::V6Prefix((u128::from(v6) >> 64) as u64),
        },
    })
}

struct LobbyState {
    total: usize,
    by_key: HashMap<LobbyKey, usize>,
}

/// Counts connections that have not logged in, enforcing both a total limit and a per-address
/// limit for non-loopback peers.
pub(super) struct Lobby {
    max_total: usize,
    max_per_address: usize,
    state: Mutex<LobbyState>,
}

/// Releases one place in a [`Lobby`] when dropped, including while unwinding.
pub(super) struct LobbyGuard {
    lobby: Arc<Lobby>,
    key: Option<LobbyKey>,
}

impl Default for Lobby {
    fn default() -> Self {
        Lobby::new(MAX_LOBBY_TOTAL, MAX_LOBBY_PER_ADDRESS)
    }
}

impl Lobby {
    /// Creates a lobby with `max_total` places overall and at most `max_per_address` from one
    /// non-loopback address or IPv6 `/64` network.
    pub(super) fn new(max_total: usize, max_per_address: usize) -> Self {
        Lobby {
            max_total,
            max_per_address,
            state: Mutex::new(LobbyState {
                total: 0,
                by_key: HashMap::new(),
            }),
        }
    }

    /// Claims one lobby place for `ip`, or returns `None` if the lobby or the address limit is
    /// full. Loopback addresses count towards the total limit only.
    pub(super) fn enter(self: &Arc<Self>, ip: IpAddr) -> Option<LobbyGuard> {
        let key = lobby_key(ip);
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        if state.total >= self.max_total {
            return None;
        }
        if let Some(key) = key {
            let count = state.by_key.get(&key).copied().unwrap_or(0);
            if count >= self.max_per_address {
                return None;
            }
            state.by_key.insert(key, count + 1);
        }
        state.total += 1;
        Some(LobbyGuard {
            lobby: Arc::clone(self),
            key,
        })
    }

    #[cfg(test)]
    pub(super) fn total(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .total
    }

    #[cfg(test)]
    fn tracked_addresses(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .by_key
            .len()
    }
}

impl Drop for LobbyGuard {
    fn drop(&mut self) {
        let mut state = self
            .lobby
            .state
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        state.total -= 1;
        if let Some(key) = self.key
            && let Some(count) = state.by_key.get_mut(&key)
        {
            *count -= 1;
            if *count == 0 {
                state.by_key.remove(&key);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        net::Ipv6Addr,
        sync::{
            Barrier,
            atomic::{AtomicUsize, Ordering},
        },
        thread,
        time::{Duration, Instant},
    };

    use super::*;

    #[test]
    fn test_budget_claim_does_not_wrap() {
        let budget = Arc::new(Budget::new(u64::MAX));
        let first = budget.try_claim(1).unwrap();
        assert!(budget.try_claim(u64::MAX).is_none());
        drop(first);
        let full = budget.try_claim(u64::MAX).unwrap();
        assert!(budget.try_claim(1).is_none());
        drop(full);
        assert_eq!(budget.in_use(), 0);
    }

    #[test]
    fn test_budget_set_limit_raises_and_lowers_while_in_use() {
        let budget = Arc::new(Budget::new(3));
        let a = budget.try_claim(2).unwrap();
        let b = budget.try_claim(1).unwrap();
        assert_eq!(budget.try_claim_or_limit(1).err(), Some(3));

        // Lowering below what is in use keeps existing guards and blocks new claims.
        budget.set_limit(1);
        assert_eq!(budget.try_claim_or_limit(1).err(), Some(1));
        drop(b);
        assert_eq!(budget.in_use(), 2);
        assert_eq!(budget.try_claim_or_limit(1).err(), Some(1));
        drop(a);
        assert_eq!(budget.in_use(), 0);

        let c = budget.try_claim(1).unwrap();
        assert_eq!(budget.try_claim_or_limit(1).err(), Some(1));

        // Raising while in use immediately allows further claims.
        budget.set_limit(4);
        let d = budget.try_claim(3).unwrap();
        assert_eq!(budget.in_use(), 4);
        assert_eq!(budget.try_claim_or_limit(1).err(), Some(4));
        drop(c);
        drop(d);
        assert_eq!(budget.in_use(), 0);
    }

    #[test]
    fn test_user_limits_defaults_and_user_budgets_update() {
        let defaults = UserLimits::default();
        assert_eq!(defaults.max_batches, 4);
        assert_eq!(defaults.max_memory, 1024 * 1024 * 1024);
        assert_eq!(defaults.max_steps_at_once, 2);

        let budgets = UserBudgets::new(defaults);
        assert_eq!(budgets.connections().limit(), 8);
        assert_eq!(budgets.batches().limit(), 4);
        assert_eq!(budgets.memory().limit(), 1024 * 1024 * 1024);
        assert_eq!(budgets.steps().limit(), 2);

        let batch = budgets.batches().try_claim(1).unwrap();
        let mem = budgets.memory().try_claim(512).unwrap();
        let conn = budgets.connections().try_claim(1).unwrap();

        budgets.set_limits(UserLimits {
            max_batches: 10,
            max_memory: 2048,
            max_steps_at_once: 5,
        });
        assert_eq!(budgets.connections().limit(), 14);
        assert_eq!(budgets.batches().limit(), 10);
        assert_eq!(budgets.memory().limit(), 2048);
        assert_eq!(budgets.steps().limit(), 5);
        assert_eq!(budgets.batches().in_use(), 1);
        assert_eq!(budgets.memory().in_use(), 512);
        assert_eq!(budgets.connections().in_use(), 1);

        drop(batch);
        drop(mem);
        drop(conn);
        assert_eq!(budgets.batches().in_use(), 0);
        assert_eq!(budgets.memory().in_use(), 0);
        assert_eq!(budgets.connections().in_use(), 0);
    }

    #[test]
    fn test_step_gate_bounds_concurrency_and_recovers_from_panic_and_poison() {
        let gate = Arc::new(StepGate::new(2));
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(6));

        let mut handles = Vec::new();
        for _ in 0..6 {
            let gate = Arc::clone(&gate);
            let active = Arc::clone(&active);
            let peak = Arc::clone(&peak);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                for _ in 0..8 {
                    let _guard = gate.acquire();
                    let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(now, Ordering::SeqCst);
                    thread::sleep(Duration::from_millis(2));
                    active.fetch_sub(1, Ordering::SeqCst);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(peak.load(Ordering::SeqCst) <= 2);
        assert_eq!(gate.active(), 0);

        // Dropping a guard during a panic returns its pass.
        let panicking_gate = Arc::clone(&gate);
        let panicked = thread::spawn(move || {
            let _guard = panicking_gate.acquire();
            panic!("intentional panic holding StepGuard");
        })
        .join();
        assert!(panicked.is_err());
        assert_eq!(gate.active(), 0);

        // Poisoning the internal mutex does not stop acquire, set_limit or drop.
        let poison_gate = Arc::clone(&gate);
        let _ = thread::spawn(move || {
            let _locked = poison_gate.state.lock().unwrap();
            panic!("intentional panic poisoning StepGate mutex");
        })
        .join();
        assert!(gate.state.is_poisoned());
        gate.set_limit(1);
        let guard = gate.acquire();
        assert_eq!(gate.active(), 1);
        drop(guard);
        assert_eq!(gate.active(), 0);
    }

    #[test]
    fn test_step_gate_set_limit_while_callers_wait() {
        let gate = Arc::new(StepGate::new(1));
        let first = gate.acquire();

        let waiter_gate = Arc::clone(&gate);
        let entered = Arc::new(AtomicUsize::new(0));
        let entered_flag = Arc::clone(&entered);
        let waiter = thread::spawn(move || {
            let _guard = waiter_gate.acquire();
            entered_flag.store(1, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(10));
        });

        // Give the waiter a moment to block on the gate, then confirm it has not entered yet.
        thread::sleep(Duration::from_millis(30));
        assert_eq!(entered.load(Ordering::SeqCst), 0);

        // Raising the limit wakes the waiter while `first` is still held.
        gate.set_limit(2);
        let deadline = Instant::now() + Duration::from_secs(1);
        while entered.load(Ordering::SeqCst) == 0 {
            assert!(Instant::now() < deadline, "waiter was not woken on raise");
            thread::sleep(Duration::from_millis(5));
        }
        waiter.join().unwrap();

        // Lowering below active holds back a new caller until existing passes drop.
        let second = gate.acquire();
        gate.set_limit(1);
        let third_entered = Arc::new(AtomicUsize::new(0));
        let third_flag = Arc::clone(&third_entered);
        let third_gate = Arc::clone(&gate);
        let third = thread::spawn(move || {
            let _guard = third_gate.acquire();
            third_flag.store(1, Ordering::SeqCst);
        });

        thread::sleep(Duration::from_millis(30));
        assert_eq!(third_entered.load(Ordering::SeqCst), 0);
        // Dropping one pass brings active from 2 to 1, still at the limit of 1.
        drop(second);
        thread::sleep(Duration::from_millis(30));
        assert_eq!(third_entered.load(Ordering::SeqCst), 0);
        // Dropping the last pass brings active to 0, letting the waiter proceed.
        drop(first);
        third.join().unwrap();
        assert_eq!(third_entered.load(Ordering::SeqCst), 1);
        assert_eq!(gate.active(), 0);
    }

    #[test]
    fn test_lobby_limits_address_normalisation_and_cleanup() {
        let lobby = Arc::new(Lobby::default());

        // IPv4 and IPv4-mapped IPv6 share the limit of 8.
        let v4 = IpAddr::V4(Ipv4Addr::new(203, 0, 113, 5));
        let v4_mapped = IpAddr::V6(Ipv4Addr::new(203, 0, 113, 5).to_ipv6_mapped());
        let mut guards = Vec::new();
        for _ in 0..4 {
            guards.push(lobby.enter(v4).unwrap());
            guards.push(lobby.enter(v4_mapped).unwrap());
        }
        assert!(lobby.enter(v4).is_none());
        assert!(lobby.enter(v4_mapped).is_none());
        assert_eq!(lobby.tracked_addresses(), 1);
        assert_eq!(lobby.total(), 8);

        // IPv6 addresses in the same /64 share the limit of 8; another /64 has its own.
        let v6_a = IpAddr::V6(Ipv6Addr::new(0x2001, 0xdb8, 1, 2, 0, 0, 0, 1));
        let v6_b = IpAddr::V6(Ipv6Addr::new(0x2001, 0xdb8, 1, 2, 0xaaaa, 0xbbbb, 0, 99));
        let v6_other = IpAddr::V6(Ipv6Addr::new(0x2001, 0xdb8, 1, 3, 0, 0, 0, 1));
        for _ in 0..4 {
            guards.push(lobby.enter(v6_a).unwrap());
            guards.push(lobby.enter(v6_b).unwrap());
        }
        assert!(lobby.enter(v6_a).is_none());
        assert!(lobby.enter(v6_b).is_none());
        assert_eq!(lobby.tracked_addresses(), 2);
        guards.push(lobby.enter(v6_other).unwrap());
        assert_eq!(lobby.tracked_addresses(), 3);
        assert_eq!(lobby.total(), 17);

        // Dropping all guards empties the table completely.
        guards.clear();
        assert_eq!(lobby.total(), 0);
        assert_eq!(lobby.tracked_addresses(), 0);

        // Loopback addresses are exempt from the limit of 8, but still share the limit of 64.
        let loopbacks = [
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2)),
            IpAddr::V6(Ipv6Addr::LOCALHOST),
            IpAddr::V6(Ipv4Addr::LOCALHOST.to_ipv6_mapped()),
        ];
        for i in 0..64 {
            guards.push(lobby.enter(loopbacks[i % loopbacks.len()]).unwrap());
        }
        assert_eq!(lobby.total(), 64);
        assert_eq!(lobby.tracked_addresses(), 0);
        // 65th fails for both loopback and non-loopback addresses.
        assert!(lobby.enter(loopbacks[0]).is_none());
        assert!(lobby.enter(v4).is_none());

        // Freeing one place allows another connection, and dropping cleans up.
        guards.pop();
        let non_loopback = lobby.enter(v4).unwrap();
        assert_eq!(lobby.total(), 64);
        assert_eq!(lobby.tracked_addresses(), 1);
        drop(non_loopback);
        assert_eq!(lobby.tracked_addresses(), 0);
        guards.clear();
        assert_eq!(lobby.total(), 0);
    }
}
