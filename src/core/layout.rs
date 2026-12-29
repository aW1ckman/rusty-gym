use std::{fmt, marker::PhantomData};

use crate::core::spaces::{ActionSpace, ObservationSpace, Part, Space};

mod private {
    pub trait LayoutSealed {}
    pub trait SinglePart: LayoutSealed {}
    pub trait ActionSealed {}
    pub trait PartStoreSealed {}
}

/// Marker for an observation part holding an array of `T` (`f32` or `u8`).
pub struct Array<T>(PhantomData<T>);

/// Marker for a discrete observation part or a discrete action space.
pub struct Discrete;

/// Marker for a continuous action space.
pub struct Continuous;

/// Marker for an action or observation whose types are known only at run time, from its spaces.
pub struct Dynamic;

/// Describes the memory layout of an environment's observation.
///
/// Implemented only for `Array<f32>`, `Array<u8>`, `Discrete`, tuples of two to four of them, and
/// [`Dynamic`].
pub trait Layout: private::LayoutSealed + 'static {
    /// What an environment writes into for one row, such as `&mut [f32]`.
    type Row<'a>;
    /// Backing storage for one or more rows.
    type Store: Send + PartStore;

    /// Allocates zeroed storage for `rows` rows whose parts are described by `parts`.
    fn store(rows: usize, parts: &[Part]) -> Self::Store;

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

impl private::PartStoreSealed for Vec<f32> {}
impl private::PartStoreSealed for Vec<u8> {}
impl private::PartStoreSealed for Vec<u32> {}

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

    fn store(rows: usize, parts: &[Part]) -> Vec<f32> {
        vec![0.0; rows * parts[0].space.len()]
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

    fn store(rows: usize, parts: &[Part]) -> Vec<u8> {
        vec![0; rows * parts[0].space.len()]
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

    fn store(rows: usize, _parts: &[Part]) -> Vec<u32> {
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

        impl<$($ty: PartStore + Send),+> private::PartStoreSealed for ($($ty,)+) {}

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

            fn store(rows: usize, parts: &[Part]) -> Self::Store {
                ($($ty::store(rows, &parts[$idx..]),)+)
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

#[derive(Debug, Clone, PartialEq)]
enum PartStorage {
    Real { values: Vec<f32>, row_len: usize },
    Byte { values: Vec<u8>, row_len: usize },
    Discrete(Vec<u32>),
}

/// Part kind and row length used when pre-allocating a [`DynamicStore`] for decoded replies.
pub(crate) enum PartKind {
    Real(usize),
    Byte(usize),
    Discrete,
}

/// Mutable handle to one part's vector inside a [`DynamicStore`], for decoding in place.
pub(crate) enum PartVecMut<'a> {
    Real(&'a mut Vec<f32>),
    Byte(&'a mut Vec<u8>),
    Discrete(&'a mut Vec<u32>),
}

/// Storage for [`Dynamic`] observations, and for the replies that a client decodes.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicStore {
    parts: Vec<PartStorage>,
}

impl DynamicStore {
    /// Creates an empty store with room for `rows` rows of each part.
    pub(crate) fn with_capacity(rows: usize, parts: impl IntoIterator<Item = PartKind>) -> Self {
        let parts = parts
            .into_iter()
            .map(|part| match part {
                PartKind::Real(row_len) => PartStorage::Real {
                    values: Vec::with_capacity(rows * row_len),
                    row_len,
                },
                PartKind::Byte(row_len) => PartStorage::Byte {
                    values: Vec::with_capacity(rows * row_len),
                    row_len,
                },
                PartKind::Discrete => PartStorage::Discrete(Vec::with_capacity(rows)),
            })
            .collect();
        DynamicStore { parts }
    }

    pub(crate) fn part_count(&self) -> usize {
        self.parts.len()
    }

    pub(crate) fn parts_mut(&mut self) -> impl Iterator<Item = PartVecMut<'_>> {
        self.parts.iter_mut().map(|part| match part {
            PartStorage::Real { values, .. } => PartVecMut::Real(values),
            PartStorage::Byte { values, .. } => PartVecMut::Byte(values),
            PartStorage::Discrete(values) => PartVecMut::Discrete(values),
        })
    }
}

/// One row of a [`DynamicStore`], for writing.
#[derive(Debug)]
pub struct DynamicRow<'a> {
    store: &'a mut DynamicStore,
    row: usize,
}

impl DynamicRow<'_> {
    /// Returns the number of observation parts in this row.
    pub fn part_count(&self) -> usize {
        self.store.parts.len()
    }

    /// Returns the values of part `index` in this row for writing.
    /// Panics if `index` is not below `part_count`.
    pub fn part(&mut self, index: usize) -> PartMut<'_> {
        let count = self.store.parts.len();
        let Some(part) = self.store.parts.get_mut(index) else {
            panic!("part index {index} out of bounds for {count}-part row");
        };
        let row = self.row;
        match part {
            PartStorage::Real { values, row_len } => {
                PartMut::Real(&mut values[row * *row_len..(row + 1) * *row_len])
            }
            PartStorage::Byte { values, row_len } => {
                PartMut::Byte(&mut values[row * *row_len..(row + 1) * *row_len])
            }
            PartStorage::Discrete(values) => PartMut::Discrete(&mut values[row]),
        }
    }
}

/// The values of one part in one row, for writing.
#[derive(Debug, PartialEq)]
#[non_exhaustive]
pub enum PartMut<'a> {
    Real(&'a mut [f32]),
    Byte(&'a mut [u8]),
    Discrete(&'a mut u32),
}

impl private::LayoutSealed for Dynamic {}
impl private::PartStoreSealed for DynamicStore {}

impl PartStore for DynamicStore {
    fn part(&self, index: usize) -> PartData<'_> {
        let Some(part) = self.parts.get(index) else {
            panic!(
                "part index {index} out of bounds for {}-part store",
                self.parts.len()
            );
        };
        match part {
            PartStorage::Real { values, .. } => PartData::Real(values),
            PartStorage::Byte { values, .. } => PartData::Byte(values),
            PartStorage::Discrete(values) => PartData::Discrete(values),
        }
    }
}

impl Layout for Dynamic {
    type Row<'a> = DynamicRow<'a>;
    type Store = DynamicStore;

    fn store(rows: usize, parts: &[Part]) -> DynamicStore {
        let parts = parts
            .iter()
            .map(|part| match part.space {
                Space::Real { .. } => {
                    let row_len = part.space.len();
                    PartStorage::Real {
                        values: vec![0.0; rows * row_len],
                        row_len,
                    }
                }
                Space::Byte { .. } => {
                    let row_len = part.space.len();
                    PartStorage::Byte {
                        values: vec![0; rows * row_len],
                        row_len,
                    }
                }
                Space::Discrete(_) => PartStorage::Discrete(vec![0; rows]),
            })
            .collect();
        DynamicStore { parts }
    }

    #[inline]
    fn row<'a>(store: &'a mut DynamicStore, _lens: &[usize], row: usize) -> DynamicRow<'a> {
        DynamicRow { store, row }
    }

    #[inline]
    fn clear(store: &mut DynamicStore) {
        for part in &mut store.parts {
            match part {
                PartStorage::Real { values, .. } => values.clear(),
                PartStorage::Byte { values, .. } => values.clear(),
                PartStorage::Discrete(values) => values.clear(),
            }
        }
    }

    #[inline]
    fn push(to: &mut DynamicStore, from: &DynamicStore, _lens: &[usize], row: usize) {
        assert_eq!(
            to.parts.len(),
            from.parts.len(),
            "cannot push between dynamic stores with different part counts"
        );
        for (dst, src) in to.parts.iter_mut().zip(&from.parts) {
            match (dst, src) {
                (
                    PartStorage::Real {
                        values: dst,
                        row_len: dst_len,
                    },
                    PartStorage::Real {
                        values: src,
                        row_len: src_len,
                    },
                ) => {
                    assert_eq!(
                        dst_len, src_len,
                        "cannot push between dynamic stores with different part lengths"
                    );
                    dst.extend_from_slice(&src[row * *src_len..(row + 1) * *src_len]);
                }
                (
                    PartStorage::Byte {
                        values: dst,
                        row_len: dst_len,
                    },
                    PartStorage::Byte {
                        values: src,
                        row_len: src_len,
                    },
                ) => {
                    assert_eq!(
                        dst_len, src_len,
                        "cannot push between dynamic stores with different part lengths"
                    );
                    dst.extend_from_slice(&src[row * *src_len..(row + 1) * *src_len]);
                }
                (PartStorage::Discrete(dst), PartStorage::Discrete(src)) => {
                    dst.push(src[row]);
                }
                _ => panic!("cannot push between dynamic stores with different part types"),
            }
        }
    }

    fn matches(spaces: &[Space]) -> bool {
        !spaces.is_empty()
    }
}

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
/// Implemented only by each [`Layout::Store`].
pub trait PartStore: private::PartStoreSealed + Sync {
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

/// One environment's action.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum DynamicAction<'a> {
    Discrete(u32),
    Continuous(&'a [f32]),
}

/// Describes the type of action an environment accepts.
///
/// Implemented only for [`Discrete`], [`Continuous`] and [`Dynamic`].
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
impl private::ActionSealed for Dynamic {}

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

impl ActionKind for Dynamic {
    type Value<'a> = DynamicAction<'a>;
    type Buffer = Vec<f32>;
    type Prepared<'a> = Actions<'a>;

    fn matches(space: &ActionSpace) -> bool {
        matches!(
            space,
            ActionSpace::Discrete(_) | ActionSpace::Continuous { .. }
        )
    }

    fn buffer(count: usize, space: &ActionSpace) -> Vec<f32> {
        match space {
            ActionSpace::Discrete(_) => Vec::new(),
            ActionSpace::Continuous { .. } => Continuous::buffer(count, space),
        }
    }

    #[inline]
    fn prepare<'a>(
        actions: Actions<'a>,
        space: &ActionSpace,
        buffer: &'a mut Vec<f32>,
    ) -> Actions<'a> {
        match space {
            ActionSpace::Discrete(_) => {
                let Actions::Discrete(values) = actions else {
                    unreachable!("validate_actions rejects continuous actions for a discrete batch")
                };
                Actions::Discrete(values)
            }
            ActionSpace::Continuous { .. } => {
                Actions::Continuous(Continuous::prepare(actions, space, buffer))
            }
        }
    }

    #[inline]
    fn get<'a>(prepared: Self::Prepared<'a>, action_len: usize, row: usize) -> Self::Value<'a> {
        match prepared {
            Actions::Discrete(values) => {
                DynamicAction::Discrete(Discrete::get(values, action_len, row))
            }
            Actions::Continuous(values) => {
                DynamicAction::Continuous(Continuous::get(values, action_len, row))
            }
        }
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
        let mut store = Mixed::store(2, &space.parts);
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

        let mut finals = Mixed::store(2, &space.parts);
        Mixed::clear(&mut finals);
        Mixed::push(&mut finals, &store, &lens, 1);
        let final_obs = Observations::new(&space, &finals);
        assert_eq!(final_obs.u8("image"), &[5, 6, 7, 8]);
        assert_eq!(final_obs.discrete("dir"), &[3]);
        assert_eq!(final_obs.f32("state"), &[1.0, -1.0]);
        assert_ne!(obs, final_obs);
    }

    #[test]
    fn test_dynamic_layout_stores_and_reads_parts() {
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
        assert!(<Dynamic as Layout>::matches(&spaces));
        assert!(!<Dynamic as Layout>::matches(&[]));

        let lens = [4, 1, 2];
        let mut store = Dynamic::store(2, &space.parts);
        {
            let mut row = Dynamic::row(&mut store, &lens, 0);
            assert_eq!(row.part_count(), 3);
            let PartMut::Byte(img) = row.part(0) else {
                panic!("expected byte part");
            };
            img.copy_from_slice(&[1, 2, 3, 4]);
            let PartMut::Discrete(dir) = row.part(1) else {
                panic!("expected discrete part");
            };
            *dir = 2;
            let PartMut::Real(state) = row.part(2) else {
                panic!("expected real part");
            };
            state.copy_from_slice(&[0.5, -0.5]);
        }
        {
            let mut row = Dynamic::row(&mut store, &lens, 1);
            let PartMut::Byte(img) = row.part(0) else {
                panic!("expected byte part");
            };
            img.copy_from_slice(&[5, 6, 7, 8]);
            let PartMut::Discrete(dir) = row.part(1) else {
                panic!("expected discrete part");
            };
            *dir = 3;
            let PartMut::Real(state) = row.part(2) else {
                panic!("expected real part");
            };
            state.copy_from_slice(&[1.0, -1.0]);
        }

        let obs = Observations::new(&space, &store);
        assert_eq!(obs.u8("image"), &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(obs.discrete("dir"), &[2, 3]);
        assert_eq!(obs.f32("state"), &[0.5, -0.5, 1.0, -1.0]);
        assert_eq!(obs.part("missing"), None);

        let mut finals = Dynamic::store(2, &space.parts);
        Dynamic::clear(&mut finals);
        let cleared = Observations::new(&space, &finals);
        assert_eq!(cleared.u8("image"), &[]);
        assert_eq!(cleared.discrete("dir"), &[]);
        assert_eq!(cleared.f32("state"), &[]);

        Dynamic::push(&mut finals, &store, &lens, 1);
        let final_obs = Observations::new(&space, &finals);
        assert_eq!(final_obs.u8("image"), &[5, 6, 7, 8]);
        assert_eq!(final_obs.discrete("dir"), &[3]);
        assert_eq!(final_obs.f32("state"), &[1.0, -1.0]);
        assert_ne!(obs, final_obs);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn test_dynamic_row_part_out_of_bounds_panics() {
        let space = ObservationSpace::new([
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
        let lens = [1, 2];
        let mut store = Dynamic::store(1, &space.parts);
        let mut row = Dynamic::row(&mut store, &lens, 0);
        let _ = row.part(2);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn test_dynamic_store_part_out_of_bounds_panics() {
        let space = ObservationSpace::single("dir", Space::Discrete(4));
        let store = Dynamic::store(1, &space.parts);
        let _ = store.part(1);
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
