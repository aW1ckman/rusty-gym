use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use rusty_gym::core::{environment::Environment, layout::ActionKind};
#[cfg(feature = "minigrid")]
use rusty_gym::envs::minigrid::{
    door_key::{MiniGridDoorKey, MiniGridDoorKeyConfig},
    empty::{MiniGridEmpty, MiniGridEmptyConfig},
};
use rusty_gym::envs::{
    cartpole::{CartPole, CartPoleConfig},
    gridworld::{GridWorld, GridWorldConfig},
    pendulum::{Pendulum, PendulumConfig},
    pong::{Pong, PongConfig},
};

struct CountingAlloc;

// Counted for each thread, because the test runner allocates on another one at the same time.
thread_local! {
    static LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
}

fn count(change: isize) {
    LIVE_BYTES.with(|live| live.set(live.get() + change));
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            count(layout.size() as isize);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            count(layout.size() as isize);
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            count(new_size as isize - layout.size() as isize);
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn live_bytes() -> isize {
    LIVE_BYTES.with(Cell::get)
}

fn exercise<E: Environment>(mut env: E, action: <E::Action as ActionKind>::Value<'_>) -> E {
    let _ = env.reset(Some(1));
    let _ = env.step(action).unwrap();
    env
}

fn check_heap_size<E: Environment>(
    name: &str,
    make: impl FnOnce() -> E,
    action: <E::Action as ActionKind>::Value<'_>,
) -> usize {
    let before = live_bytes();
    let env = exercise(make(), action);
    let after = live_bytes();
    let reported = env.heap_size();
    assert_eq!(
        after - before,
        reported as isize,
        "{name} kept {} bytes on the heap, but heap_size() returned {reported}",
        after - before
    );
    drop(env);
    assert_eq!(
        live_bytes(),
        before,
        "{name} did not free all heap memory on drop"
    );
    reported
}

#[test]
fn test_builtin_environments_match_heap_size() {
    // Build one of each first, so that anything allocated only once is not counted.
    let _ = exercise(GridWorld::new(GridWorldConfig::default()).unwrap(), 0);
    let _ = exercise(CartPole::new(CartPoleConfig::default()).unwrap(), 0);
    let _ = exercise(Pong::new(PongConfig::default()).unwrap(), 0);
    let _ = exercise(
        Pendulum::new(PendulumConfig::default()).unwrap(),
        &[0.0][..],
    );

    assert_eq!(
        check_heap_size(
            "GridWorld",
            || GridWorld::new(GridWorldConfig::default()).unwrap(),
            0,
        ),
        0
    );
    assert_eq!(
        check_heap_size(
            "CartPole",
            || CartPole::new(CartPoleConfig::default()).unwrap(),
            0,
        ),
        0
    );
    assert!(check_heap_size("Pong", || Pong::new(PongConfig::default()).unwrap(), 0) > 0);
    assert_eq!(
        check_heap_size(
            "Pendulum",
            || Pendulum::new(PendulumConfig::default()).unwrap(),
            &[0.0][..],
        ),
        0
    );
}

#[cfg(feature = "minigrid")]
#[test]
fn test_minigrid_matches_heap_size() {
    // As above, build one of each first.
    let _ = exercise(
        MiniGridEmpty::new(MiniGridEmptyConfig::default()).unwrap(),
        0,
    );
    let _ = exercise(
        MiniGridDoorKey::new(MiniGridDoorKeyConfig::default()).unwrap(),
        0,
    );

    let empty_small = check_heap_size(
        "MiniGridEmpty(size=4)",
        || {
            MiniGridEmpty::new(MiniGridEmptyConfig {
                size: 4,
                ..Default::default()
            })
            .unwrap()
        },
        0,
    );
    let empty_large = check_heap_size(
        "MiniGridEmpty(size=12)",
        || {
            MiniGridEmpty::new(MiniGridEmptyConfig {
                size: 12,
                ..Default::default()
            })
            .unwrap()
        },
        0,
    );
    assert!(empty_small > 0 && empty_large > empty_small);

    let doorkey_small = check_heap_size(
        "MiniGridDoorKey(size=5)",
        || {
            MiniGridDoorKey::new(MiniGridDoorKeyConfig {
                size: 5,
                ..Default::default()
            })
            .unwrap()
        },
        0,
    );
    let doorkey_large = check_heap_size(
        "MiniGridDoorKey(size=12)",
        || {
            MiniGridDoorKey::new(MiniGridDoorKeyConfig {
                size: 12,
                ..Default::default()
            })
            .unwrap()
        },
        0,
    );
    assert!(doorkey_small > 0 && doorkey_large > doorkey_small);
}
