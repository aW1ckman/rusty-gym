use std::{fmt, marker::PhantomData};

use crate::core::spaces::{ActionSpace, ObservationSpace, Part, Space};

mod private {
    pub trait LayoutSealed {}
    pub trait SinglePart: LayoutSealed {}
    pub trait ActionSealed {}
}

pub(crate) mod sealed {
    pub trait PartStoreSealed {}
}

/// Marker for an observation part holding an array of `T` (`f32` or `u8`).
pub struct Array<T>(PhantomData<T>);

/// Marker for a discrete observation part or a discrete action space.
pub struct Discrete;

/// Marker for a continuous action space.
pub struct Continuous;

/// Describes the memory layout of an environment's observation.
///
/// Implemented only for `Array<f32>`, `Array<u8>`, `Discrete`, and tuples of two to four of them.
pub trait Layout: private::LayoutSealed + 'static {
    /// What an environment writes into for one row, such as `&mut [f32]`.
    type Row<'a>;
    /// Backing storage for one or more rows.
    type Store: Send + PartStore;

    /// Allocates zeroed storage for `rows` rows whose part lengths are given by `lens`.
    fn store(rows: usize, lens: &[usize]) -> Self::Store;

    /// Borrows row `row` for writing.
    fn row<'a>(store: &'a mut Self::Store, lens: &[usize], row: usize) -> Self::Row<'a>;

    /// Removes all rows from `store` while keeping its capacity.
    fn clear(store: &mut Self::Store);

    /// Appends row `row` of `from` onto `to`.
    fn push(to: &mut Self::Store, from: &Self::Store, lens: &[usize], row: usize);

    /// Returns whether `spaces` has the same number and kinds of parts as this layout.
    fn matches(spaces: &[Space]) -> bool;
}

impl private::LayoutSealed for Array<f32> {}
impl private::SinglePart for Array<f32> {}
impl private::LayoutSealed for Array<u8> {}
impl private::SinglePart for Array<u8> {}
impl private::LayoutSealed for Discrete {}
impl private::SinglePart for Discrete {}

impl sealed::PartStoreSealed for Vec<f32> {}
impl sealed::PartStoreSealed for Vec<u8> {}
impl sealed::PartStoreSealed for Vec<u32> {}

impl PartStore for Vec<f32> {
    fn part(&self, index: usize) -> PartData<'_> {
        assert_eq!(
            index, 0,
            "part index {index} out of bounds for single-part store"
        );
        PartData::Real(self)
    }
}

impl PartStore for Vec<u8> {
    fn part(&self, index: usize) -> PartData<'_> {
        assert_eq!(
            index, 0,
            "part index {index} out of bounds for single-part store"
        );
        PartData::Byte(self)
    }
}

impl PartStore for Vec<u32> {
    fn part(&self, index: usize) -> PartData<'_> {
        assert_eq!(
            index, 0,
            "part index {index} out of bounds for single-part store"
        );
        PartData::Discrete(self)
    }
}

impl Layout for Array<f32> {
    type Row<'a> = &'a mut [f32];
    type Store = Vec<f32>;

    fn store(rows: usize, lens: &[usize]) -> Vec<f32> {
        vec![0.0; rows * lens[0]]
    }

    #[inline]
    fn row<'a>(store: &'a mut Vec<f32>, lens: &[usize], row: usize) -> &'a mut [f32] {
        let len = lens[0];
        &mut store[row * len..(row + 1) * len]
    }

    #[inline]
    fn clear(store: &mut Vec<f32>) {
        store.clear();
    }

    #[inline]
    fn push(to: &mut Vec<f32>, from: &Vec<f32>, lens: &[usize], row: usize) {
        let len = lens[0];
        to.extend_from_slice(&from[row * len..(row + 1) * len]);
    }

    fn matches(spaces: &[Space]) -> bool {
        matches!(spaces, [Space::Real { .. }])
    }
}

impl Layout for Array<u8> {
    type Row<'a> = &'a mut [u8];
    type Store = Vec<u8>;

    fn store(rows: usize, lens: &[usize]) -> Vec<u8> {
        vec![0; rows * lens[0]]
    }

    #[inline]
    fn row<'a>(store: &'a mut Vec<u8>, lens: &[usize], row: usize) -> &'a mut [u8] {
        let len = lens[0];
        &mut store[row * len..(row + 1) * len]
    }

    #[inline]
    fn clear(store: &mut Vec<u8>) {
        store.clear();
    }

    #[inline]
    fn push(to: &mut Vec<u8>, from: &Vec<u8>, lens: &[usize], row: usize) {
        let len = lens[0];
        to.extend_from_slice(&from[row * len..(row + 1) * len]);
    }

    fn matches(spaces: &[Space]) -> bool {
        matches!(spaces, [Space::Byte { .. }])
    }
}

impl Layout for Discrete {
    type Row<'a> = &'a mut u32;
    type Store = Vec<u32>;

    fn store(rows: usize, _lens: &[usize]) -> Vec<u32> {
        vec![0; rows]
    }

    #[inline]
    fn row<'a>(store: &'a mut Vec<u32>, _lens: &[usize], row: usize) -> &'a mut u32 {
        &mut store[row]
    }

    #[inline]
    fn clear(store: &mut Vec<u32>) {
        store.clear();
    }

    #[inline]
    fn push(to: &mut Vec<u32>, from: &Vec<u32>, _lens: &[usize], row: usize) {
        to.push(from[row]);
    }

    fn matches(spaces: &[Space]) -> bool {
        matches!(spaces, [Space::Discrete(_)])
    }
}

macro_rules! impl_tuple_layout {
    ($count:literal; $(($ty:ident, $idx:tt)),+) => {
        impl<$($ty: Layout + private::SinglePart),+> private::LayoutSealed for ($($ty,)+) {}

        impl<$($ty: PartStore + Send),+> sealed::PartStoreSealed for ($($ty,)+) {}

        impl<$($ty: PartStore + Send),+> PartStore for ($($ty,)+) {
            fn part(&self, index: usize) -> PartData<'_> {
                match index {
                    $($idx => self.$idx.part(0),)+
                    _ => panic!(
                        "part index {index} out of bounds for {}-part store",
                        $count
                    ),
                }
            }
        }

        impl<$($ty: Layout + private::SinglePart),+> Layout for ($($ty,)+) {
            type Row<'a> = ($($ty::Row<'a>,)+);
            type Store = ($($ty::Store,)+);

            fn store(rows: usize, lens: &[usize]) -> Self::Store {
                ($($ty::store(rows, &lens[$idx..]),)+)
            }

            #[inline]
            fn row<'a>(store: &'a mut Self::Store, lens: &[usize], row: usize) -> Self::Row<'a> {
                ($($ty::row(&mut store.$idx, &lens[$idx..], row),)+)
            }

            #[inline]
            fn clear(store: &mut Self::Store) {
                $($ty::clear(&mut store.$idx);)+
            }

            #[inline]
            fn push(to: &mut Self::Store, from: &Self::Store, lens: &[usize], row: usize) {
                $($ty::push(&mut to.$idx, &from.$idx, &lens[$idx..], row);)+
            }

            fn matches(spaces: &[Space]) -> bool {
                spaces.len() == $count $(&& $ty::matches(&spaces[$idx..$idx + 1]))+
            }
        }
    };
}

impl_tuple_layout!(2; (A, 0), (B, 1));
impl_tuple_layout!(3; (A, 0), (B, 1), (C, 2));
impl_tuple_layout!(4; (A, 0), (B, 1), (C, 2), (D, 3));

/// The values of one part for every row.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum PartData<'a> {
    Real(&'a [f32]),
    Byte(&'a [u8]),
    Discrete(&'a [u32]),
}

impl PartData<'_> {
    fn kind_name(&self) -> &'static str {
        match self {
            PartData::Real(_) => "f32",
            PartData::Byte(_) => "u8",
            PartData::Discrete(_) => "discrete u32",
        }
    }
}

/// Lets a caller read any store part by part.
/// Implemented by each [`Layout::Store`] and by the remote client's buffers.
pub trait PartStore: sealed::PartStoreSealed + Sync {
    /// Returns the flat slice of values for part `index` across all rows.
    fn part(&self, index: usize) -> PartData<'_>;
}

/// Observations of a whole batch, without copying.
#[derive(Clone, Copy)]
pub struct Observations<'a> {
    space: &'a ObservationSpace,
    store: &'a dyn PartStore,
}

impl<'a> Observations<'a> {
    pub(crate) fn new(space: &'a ObservationSpace, store: &'a dyn PartStore) -> Self {
        Observations { space, store }
    }

    /// Returns the observation space describing every part.
    pub fn space(&self) -> &'a ObservationSpace {
        self.space
    }

    /// Iterates over every part with its values, in the order of [`ObservationSpace::parts`].
    pub fn parts(&self) -> impl Iterator<Item = (&'a Part, PartData<'a>)> + use<'a> {
        let store = self.store;
        self.space
            .parts
            .iter()
            .enumerate()
            .map(move |(index, part)| (part, store.part(index)))
    }

    /// Returns the values of the part named `name`, or `None` if no part has that name.
    pub fn part(&self, name: &str) -> Option<PartData<'a>> {
        let index = self.space.parts.iter().position(|part| part.name == name)?;
        Some(self.store.part(index))
    }

    /// Returns the `f32` values of the part named `name`.
    /// Panics with a message naming the part if it is missing or holds another type.
    pub fn f32(&self, name: &str) -> &'a [f32] {
        match self.part(name) {
            Some(PartData::Real(values)) => values,
            Some(other) => panic!(
                "observation part {name:?} holds {}, not f32",
                other.kind_name()
            ),
            None => panic!("observation has no part named {name:?}"),
        }
    }

    /// Returns the `u8` values of the part named `name`.
    /// Panics with a message naming the part if it is missing or holds another type.
    pub fn u8(&self, name: &str) -> &'a [u8] {
        match self.part(name) {
            Some(PartData::Byte(values)) => values,
            Some(other) => panic!(
                "observation part {name:?} holds {}, not u8",
                other.kind_name()
            ),
            None => panic!("observation has no part named {name:?}"),
        }
    }

    /// Returns the discrete `u32` values of the part named `name`.
    /// Panics with a message naming the part if it is missing or holds another type.
    pub fn discrete(&self, name: &str) -> &'a [u32] {
        match self.part(name) {
            Some(PartData::Discrete(values)) => values,
            Some(other) => panic!(
                "observation part {name:?} holds {}, not discrete u32",
                other.kind_name()
            ),
            None => panic!("observation has no part named {name:?}"),
        }
    }
}

impl fmt::Debug for Observations<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut map = f.debug_map();
        for (part, data) in self.parts() {
            map.entry(&part.name, &data);
        }
        map.finish()
    }
}

impl PartialEq for Observations<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.space == other.space
            && self
                .parts()
                .zip(other.parts())
                .all(|((_, left), (_, right))| left == right)
    }
}

/// Actions for every environment in a batch.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Actions<'a> {
    Discrete(&'a [u32]),
    /// The actions of each environment, one after another.
    Continuous(&'a [f32]),
}

/// Describes the type of action an environment accepts.
///
/// Implemented only for [`Discrete`] and [`Continuous`].
pub trait ActionKind: private::ActionSealed + 'static {
    /// What `Environment::step_into` receives for one environment.
    type Value<'a>: Copy;
    /// Reusable storage for prepared actions inside a batch.
    type Buffer: Send;
    /// Borrowed slice of prepared actions for every environment in the batch.
    type Prepared<'a>: Copy;

    /// Returns whether `space` matches this action kind.
    fn matches(space: &ActionSpace) -> bool;

    /// Allocates reusable action storage for `count` environments.
    fn buffer(count: usize, space: &ActionSpace) -> Self::Buffer;

    /// Extracts (and for continuous spaces, clamps) already-validated `actions`.
    fn prepare<'a>(
        actions: Actions<'a>,
        space: &ActionSpace,
        buffer: &'a mut Self::Buffer,
    ) -> Self::Prepared<'a>;

    /// Returns the action for environment `row`.
    fn get<'a>(prepared: Self::Prepared<'a>, action_len: usize, row: usize) -> Self::Value<'a>;
}

impl private::ActionSealed for Discrete {}
impl private::ActionSealed for Continuous {}

impl ActionKind for Discrete {
    type Value<'a> = u32;
    type Buffer = ();
    type Prepared<'a> = &'a [u32];

    fn matches(space: &ActionSpace) -> bool {
        matches!(space, ActionSpace::Discrete(_))
    }

    fn buffer(_count: usize, _space: &ActionSpace) {}

    #[inline]
    fn prepare<'a>(actions: Actions<'a>, _space: &ActionSpace, _buffer: &'a mut ()) -> &'a [u32] {
        match actions {
            Actions::Discrete(values) => values,
            Actions::Continuous(_) => {
                unreachable!("validate_actions rejects continuous actions for a discrete batch")
            }
        }
    }

    #[inline]
    fn get<'a>(prepared: Self::Prepared<'a>, _action_len: usize, row: usize) -> Self::Value<'a> {
        prepared[row]
    }
}

impl ActionKind for Continuous {
    type Value<'a> = &'a [f32];
    type Buffer = Vec<f32>;
    type Prepared<'a> = &'a [f32];

    fn matches(space: &ActionSpace) -> bool {
        matches!(space, ActionSpace::Continuous { .. })
    }

    fn buffer(count: usize, space: &ActionSpace) -> Vec<f32> {
        vec![0.0; count * space.len()]
    }

    fn prepare<'a>(
        actions: Actions<'a>,
        space: &ActionSpace,
        buffer: &'a mut Vec<f32>,
    ) -> &'a [f32] {
        let Actions::Continuous(values) = actions else {
            unreachable!("validate_actions rejects discrete actions for a continuous batch")
        };
        let ActionSpace::Continuous { low, high, .. } = space else {
            unreachable!("BatchEnv::new checks that action_space matches ActionKind")
        };
        let dim = low.len();
        // Stepping by chunks avoids a division per action when indexing `low` and `high`.
        for (dst, src) in buffer.chunks_exact_mut(dim).zip(values.chunks_exact(dim)) {
            for ((out, &val), (&lo, &hi)) in dst.iter_mut().zip(src).zip(low.iter().zip(high)) {
                *out = val.clamp(lo, hi);
            }
        }
        buffer.as_slice()
    }

    #[inline]
    fn get<'a>(prepared: Self::Prepared<'a>, action_len: usize, row: usize) -> Self::Value<'a> {
        &prepared[row * action_len..(row + 1) * action_len]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tuple_layout_stores_and_reads_parts() {
        type Mixed = (Array<u8>, Discrete, Array<f32>);

        let space = ObservationSpace::new([
            (
                "image",
                Space::Byte {
                    shape: vec![2, 2],
                    low: vec![0],
                    high: vec![255],
                },
            ),
            ("dir", Space::Discrete(4)),
            (
                "state",
                Space::Real {
                    shape: vec![2],
                    low: vec![-1.0],
                    high: vec![1.0],
                    labels: vec![],
                },
            ),
        ]);
        let spaces: Vec<Space> = space.parts.iter().map(|p| p.space.clone()).collect();
        assert!(Mixed::matches(&spaces));
        assert!(!<(Array<f32>, Discrete, Array<u8>) as Layout>::matches(
            &spaces
        ));

        let lens = [4, 1, 2];
        let mut store = Mixed::store(2, &lens);
        let (img, dir, state) = Mixed::row(&mut store, &lens, 0);
        img.copy_from_slice(&[1, 2, 3, 4]);
        *dir = 2;
        state.copy_from_slice(&[0.5, -0.5]);

        let (img, dir, state) = Mixed::row(&mut store, &lens, 1);
        img.copy_from_slice(&[5, 6, 7, 8]);
        *dir = 3;
        state.copy_from_slice(&[1.0, -1.0]);

        let obs = Observations::new(&space, &store);
        assert_eq!(obs.u8("image"), &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(obs.discrete("dir"), &[2, 3]);
        assert_eq!(obs.f32("state"), &[0.5, -0.5, 1.0, -1.0]);
        assert_eq!(obs.part("missing"), None);

        let mut finals = Mixed::store(2, &lens);
        Mixed::clear(&mut finals);
        Mixed::push(&mut finals, &store, &lens, 1);
        let final_obs = Observations::new(&space, &finals);
        assert_eq!(final_obs.u8("image"), &[5, 6, 7, 8]);
        assert_eq!(final_obs.discrete("dir"), &[3]);
        assert_eq!(final_obs.f32("state"), &[1.0, -1.0]);
        assert_ne!(obs, final_obs);
    }

    #[test]
    #[should_panic(expected = "missing")]
    fn test_missing_part_panics_with_name() {
        let space = ObservationSpace::single("dir", Space::Discrete(4));
        let store = vec![0u32];
        let obs = Observations::new(&space, &store);
        let _ = obs.f32("missing");
    }

    #[test]
    #[should_panic(expected = "dir")]
    fn test_wrong_part_type_panics_with_name() {
        let space = ObservationSpace::single("dir", Space::Discrete(4));
        let store = vec![0u32];
        let obs = Observations::new(&space, &store);
        let _ = obs.u8("dir");
    }
}
