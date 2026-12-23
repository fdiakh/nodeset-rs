use super::fold::Row;
use super::idset::IdRangeProduct;
use super::parsers::CustomError;
use super::parsers::MAX_NESTING;
use super::parsers::Parser;
use crate::IdSet;
use crate::Resolver;
use crate::idrange::CachedTranslation;
use crate::idrange::IdRange;
use crate::idrange::IdRangeBuilder;
use crate::idrange::IdRangeIter;
use crate::idrange::RangeStepError;
use std::borrow::Borrow;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;
use std::ops::{BitAnd, BitOr, BitXor, Sub};

/// An unordered collection of nodes indexed in one or more dimensions.
///
/// The ids of nodes are stored as intervals of contiguous ids.
#[derive(Debug, Clone, Default, Eq, PartialEq, Hash)]
pub struct NodeSet {
    pub(crate) bases: BTreeMap<NodeSetDimensions, IdSetKind>,
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub(crate) enum IdSetKind {
    None,
    Single(IdRange),
    Multiple(IdSet),
}

#[derive(Debug, Clone)]
/// An iterator over nodes in a `NodeSet` which knows how many remain
///
/// This iterator is created by the `iter_exact` method on `NodeSet`.
pub struct ExactNodeSetIter<'a> {
    /// Iterator which gives the nodes
    nodes: NodeSetIter<'a>,
    /// Number of nodes of the set
    len: usize,
}

impl ExactNodeSetIter<'_> {
    /// Returns the name of the next node as UTF-8 bytes
    ///
    /// The name is only valid until the next call, which allows to go through
    /// the names of a set without allocating memory for each of them.
    pub fn next_bytes(&mut self) -> Option<&[u8]> {
        self.nodes.next_bytes()
    }
}

impl Iterator for ExactNodeSetIter<'_> {
    type Item = String;

    fn next(&mut self) -> Option<Self::Item> {
        self.nodes.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.len - self.nodes.yielded;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for ExactNodeSetIter<'_> {}

#[derive(Debug, Clone)]
/// An iterator over nodes in a `NodeSet`
///
/// This iterator is created by the `iter` method on `NodeSet`.
pub struct NodeSetIter<'a> {
    /// Set whose nodes are iterated
    set: &'a NodeSet,
    /// Number of nodes returned so far, or `usize::MAX` if it is larger
    yielded: usize,
    /// Remaining base names of the set
    dim_iter: std::collections::btree_map::Iter<'a, NodeSetDimensions, IdSetKind>,
    /// Base name which `products` belong to
    dims: Option<&'a NodeSetDimensions>,
    /// Remaining products of ranges of `dims`
    products: std::slice::Iter<'a, IdRangeProduct>,
    /// Names of the nodes of the product which is being iterated
    names: Option<ProductNames<'a>>,
}

impl<'a> NodeSetIter<'a> {
    /// Returns an iterator positioned before the first node of `set`
    fn new(set: &'a NodeSet) -> Self {
        Self {
            set,
            yielded: 0,
            dim_iter: set.bases.iter(),
            dims: None,
            products: [].iter(),
            names: None,
        }
    }

    /// Returns the name of the next node as UTF-8 bytes
    ///
    /// The name is only valid until the next call, which allows to go through
    /// the names of a set without allocating memory for each of them.
    pub fn next_bytes(&mut self) -> Option<&[u8]> {
        loop {
            if self.names.as_mut().is_some_and(|names| names.advance()) {
                break;
            }

            if let (Some(dims), Some(product)) = (self.dims, self.products.next()) {
                self.names = Some(ProductNames::new(dims, &product.ranges));
                continue;
            }

            let Some((dims, set)) = self.dim_iter.next() else {
                self.names = None;
                return None;
            };
            self.dims = None;
            self.names = match set {
                IdSetKind::None => Some(ProductNames::new(dims, &[])),
                IdSetKind::Single(range) => {
                    Some(ProductNames::new(dims, std::slice::from_ref(range)))
                }
                IdSetKind::Multiple(set) => {
                    self.dims = Some(dims);
                    self.products = set.products().iter();
                    None
                }
            };
        }

        self.yielded = self.yielded.saturating_add(1);
        self.names.as_ref().map(|names| names.name.as_slice())
    }
}

impl Iterator for NodeSetIter<'_> {
    type Item = String;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_bytes()
            .map(|name| String::from_utf8(name.to_vec()).expect("node names should be valid UTF-8"))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self.set.checked_len() {
            Some(len) => {
                let remaining = len - self.yielded;
                (remaining, Some(remaining))
            }
            None => (usize::MAX - self.yielded, None),
        }
    }
}

impl<'a> IntoIterator for &'a NodeSet {
    type Item = String;
    type IntoIter = NodeSetIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Generates the names of the nodes of a product of ranges
///
/// The name of the current node is kept in a buffer in which only the digits
/// that differ from the previous node are updated.
#[derive(Debug, Clone)]
struct ProductNames<'a> {
    /// Base name of the nodes
    dims: &'a NodeSetDimensions,
    /// Ranges of ids of each axis
    ranges: &'a [IdRange],
    /// Position in the range of each axis
    iters: Vec<IdRangeIter<'a>>,
    /// Current id of each axis
    ids: Vec<CachedTranslation>,
    /// Offset of the digits of each id in `name`
    offsets: Vec<usize>,
    /// Name of the current node
    name: Vec<u8>,
    /// Whether the first node has been reached
    started: bool,
}

impl<'a> ProductNames<'a> {
    /// Returns a generator positioned before the first node of the product
    fn new(dims: &'a NodeSetDimensions, ranges: &'a [IdRange]) -> Self {
        Self {
            dims,
            ranges,
            iters: Vec::with_capacity(ranges.len()),
            ids: Vec::with_capacity(ranges.len()),
            offsets: Vec::with_capacity(ranges.len()),
            name: Vec::new(),
            started: false,
        }
    }

    /// Moves to the next node of the product and updates `name` accordingly
    ///
    /// Returns false once all nodes have been visited.
    fn advance(&mut self) -> bool {
        if !self.started {
            self.started = true;
            for range in self.ranges {
                let mut iter = range.iter();
                let Some(first) = iter.next() else {
                    return false;
                };
                self.ids.push(CachedTranslation::new(first));
                self.iters.push(iter);
            }
            self.write_name();
            return true;
        }

        // The last axis changes first. An axis which has no id left starts
        // again from its first id and the previous axis moves on.
        let mut resized = false;
        for axis in (0..self.ranges.len()).rev() {
            if let Some(rank) = self.iters[axis].next() {
                resized |= self.set_id(axis, self.ids[axis].interpolate(rank));
                if resized {
                    self.write_name();
                }
                return true;
            }

            self.iters[axis] = self.ranges[axis].iter();
            let first = self.iters[axis]
                .next()
                .expect("ranges of a product should not be empty");
            resized |= self.set_id(axis, CachedTranslation::new(first));
        }

        false
    }

    /// Changes the id of an axis and updates its digits in `name`
    ///
    /// Returns true if the digits could not be updated because their number
    /// changed: the whole name has to be written again.
    fn set_id(&mut self, axis: usize, id: CachedTranslation) -> bool {
        let previous = std::mem::replace(&mut self.ids[axis], id);
        let num_digits = id.num_digits();
        if num_digits != previous.num_digits() {
            return true;
        }

        let digits = &mut self.name[self.offsets[axis]..][..num_digits];
        if id.is_successor_of(&previous) {
            for digit in digits.iter_mut().rev() {
                if *digit != b'9' {
                    *digit += 1;
                    break;
                }
                *digit = b'0';
            }
        } else {
            id.write_digits(digits);
        }

        false
    }

    /// Writes the whole name of the current node
    fn write_name(&mut self) {
        self.name.clear();
        self.offsets.clear();

        let mut dimnames = self.dims.dimnames.iter();
        for id in &self.ids {
            self.name.extend_from_slice(
                dimnames
                    .next()
                    .expect("should be at least as many names as ranges")
                    .as_bytes(),
            );
            let offset = self.name.len();
            self.offsets.push(offset);
            self.name.resize(offset + id.num_digits(), b'0');
            id.write_digits(&mut self.name[offset..]);
        }

        if let Some(suffix) = dimnames.next() {
            self.name.extend_from_slice(suffix.as_bytes());
        }
    }
}

/// Returns the union of two sets
impl BitOr<&NodeSet> for &NodeSet {
    type Output = NodeSet;

    fn bitor(self, other: &NodeSet) -> NodeSet {
        self.union(other)
    }
}

/// Returns the intersection of two sets
impl BitAnd<&NodeSet> for &NodeSet {
    type Output = NodeSet;

    fn bitand(self, other: &NodeSet) -> NodeSet {
        self.intersection(other)
    }
}

/// Returns the nodes of the first set which are not in the second one
impl Sub<&NodeSet> for &NodeSet {
    type Output = NodeSet;

    fn sub(self, other: &NodeSet) -> NodeSet {
        self.difference(other)
    }
}

/// Returns the nodes which are in only one of two sets
impl BitXor<&NodeSet> for &NodeSet {
    type Output = NodeSet;

    fn bitxor(self, other: &NodeSet) -> NodeSet {
        self.symmetric_difference(other)
    }
}

/// Adds the nodes of each set
///
/// The set is folded once, after the nodes of the last set are added.
impl Extend<NodeSet> for NodeSet {
    fn extend<I: IntoIterator<Item = NodeSet>>(&mut self, sets: I) {
        self.extend_from(sets);
    }
}

/// Adds the nodes of each set
///
/// The set is folded once, after the nodes of the last set are added.
impl<'a> Extend<&'a NodeSet> for NodeSet {
    fn extend<I: IntoIterator<Item = &'a NodeSet>>(&mut self, sets: I) {
        self.extend_from(sets);
    }
}

/// Returns the union of all sets
///
/// The sets are folded together once, where successive calls to
/// [`NodeSet::union`] fold their result each time.
impl FromIterator<NodeSet> for NodeSet {
    fn from_iter<I: IntoIterator<Item = NodeSet>>(sets: I) -> Self {
        let mut union = NodeSet::new();
        union.extend_from(sets);
        union
    }
}

/// Returns the union of all sets
///
/// The sets are folded together once, where successive calls to
/// [`NodeSet::union`] fold their result each time:
///
/// ```rust
/// use nodeset::NodeSet;
///
/// fn main() -> Result<(), Box<dyn std::error::Error>> {
///     let racks: Vec<NodeSet> = vec![
///         "r1n[1-4]".parse()?,
///         "r2n[1-4]".parse()?,
///         "r3n[1-4]".parse()?,
///     ];
///     let all: NodeSet = racks.iter().collect();
///     assert_eq!(all.to_string(), "r[1-3]n[1-4]");
///
///     Ok(())
/// }
/// ```
impl<'a> FromIterator<&'a NodeSet> for NodeSet {
    fn from_iter<I: IntoIterator<Item = &'a NodeSet>>(sets: I) -> Self {
        let mut union = NodeSet::new();
        union.extend_from(sets);
        union
    }
}

impl NodeSet {
    /// Returns an empty set
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of elements in the set, or `usize::MAX` if it is
    /// larger
    pub fn len(&self) -> usize {
        self.checked_len().unwrap_or(usize::MAX)
    }

    /// Returns the number of elements in the set, or `None` if it is larger
    /// than `usize::MAX`
    pub fn checked_len(&self) -> Option<usize> {
        self.bases.values().try_fold(0, |len: usize, set| {
            len.checked_add(match set {
                IdSetKind::None => 1,
                IdSetKind::Single(set) => set.len(),
                IdSetKind::Multiple(set) => set.checked_len()?,
            })
        })
    }

    /// Returns true if the set contains no element
    pub fn is_empty(&self) -> bool {
        self.bases.is_empty()
    }

    /// Returns whether the set contains the node named `node`
    ///
    /// `node` must be the name of one node such as `node12`. Anything else
    /// fails with `NodeSetParseError::NodeName`, including nodeset
    /// expressions which designate a single node such as `node[12]`. Groups
    /// are not resolved.
    pub fn contains(&self, node: &str) -> Result<bool, NodeSetParseError> {
        let Some(name) = Parser::split_plain_name(node) else {
            return self.contains_parsed(node);
        };

        let base: &dyn Dimensions = &name.base();
        Ok(match self.bases.get(base) {
            None => false,
            Some(IdSetKind::None) => true,
            Some(IdSetKind::Single(range)) => {
                name.ranks().first().is_some_and(|id| range.contains(*id))
            }
            Some(IdSetKind::Multiple(set)) => set.contains(name.ranks()),
        })
    }

    /// Returns whether the set contains the node named `node`, for any form
    /// of node name
    ///
    /// Fails with `NodeSetParseError::NodeName` if `node` is not the name of
    /// one node.
    fn contains_parsed(&self, node: &str) -> Result<bool, NodeSetParseError> {
        match Parser::single_node(node) {
            Some(parsed) if parsed.to_string() == node => Ok(!parsed.intersection(self).is_empty()),
            _ => Err(NodeSetParseError::NodeName(node.to_string())),
        }
    }

    /// Returns an iterator over all elements of the set
    pub fn iter(&self) -> NodeSetIter<'_> {
        NodeSetIter::new(self)
    }

    /// Returns an iterator over all elements of the set which knows how many
    /// remain, or `None` if the set has more than `usize::MAX` elements
    pub fn iter_exact(&self) -> Option<ExactNodeSetIter<'_>> {
        Some(ExactNodeSetIter {
            nodes: self.iter(),
            len: self.checked_len()?,
        })
    }

    /// Folds and deduplicates the internal representation of the set
    fn fold(&mut self) -> &mut Self {
        self.bases.values_mut().for_each(|s| match s {
            IdSetKind::None | IdSetKind::Single(_) => {}
            IdSetKind::Multiple(set) => {
                set.fold();
            }
        });

        self
    }

    /// Adds the nodes of a nodeset expression such as `node1` or
    /// `node[1-5],login2` to the set
    ///
    /// Groups are resolved with the global resolver.
    ///
    /// The set is folded at each call. [`NodeSet::into_builder`] makes
    /// incremental updates cheaper by folding the set once, after the last
    /// of them.
    ///
    /// # Errors
    ///
    /// Fails if the expression is invalid. The set is then left as it was:
    /// none of the nodes of the expression is added.
    pub fn insert(&mut self, nodes: &str) -> Result<(), NodeSetParseError> {
        self.union_with(&nodes.parse()?);

        Ok(())
    }

    /// Returns a builder which holds the nodes of the set, to make
    /// incremental updates to it without folding it at each of them
    ///
    /// The nodes added to the builder are folded with those of the set once,
    /// when the builder is turned back into a set, where [`NodeSet::insert`]
    /// folds the set each time it is called.
    pub fn into_builder(self) -> NodeSetBuilder {
        NodeSetBuilder::from(self)
    }

    /// Adds the nodes of each of `sets` to the set
    fn extend_from<S: Borrow<NodeSet>>(&mut self, sets: impl IntoIterator<Item = S>) {
        let mut builder = std::mem::take(self).into_builder();
        for set in sets {
            builder.extend(set.borrow());
        }
        *self = builder.into_nodeset();
    }

    /// Adds the nodes of `other` to the set
    fn union_with(&mut self, other: &Self) {
        for (dimname, oset) in other.bases.iter() {
            match (self.bases.get_mut(dimname), oset) {
                (None, _) => {
                    self.bases.insert(dimname.clone(), oset.clone());
                }
                (Some(IdSetKind::None), IdSetKind::None) => {}
                (Some(IdSetKind::Single(set)), IdSetKind::Single(oset)) => set.union_with(oset),
                (Some(IdSetKind::Multiple(set)), IdSetKind::Multiple(oset)) => {
                    set.extend(oset);
                    set.fold();
                }
                _ => {
                    panic!("Mismatched set kinds");
                }
            }
        }
    }

    /// Returns a new set containing elements found in `self` and `other`
    ///
    /// To unite more than two sets, `collect` an iterator over them: they
    /// are folded together once.
    pub fn union(&self, other: &Self) -> Self {
        let mut dimnames = BTreeMap::<NodeSetDimensions, IdSetKind>::new();
        for (dimname, set) in self.bases.iter() {
            let merged = match (set, other.bases.get(dimname)) {
                (_, None) | (IdSetKind::None, Some(IdSetKind::None)) => set.clone(),
                (IdSetKind::Single(set), Some(IdSetKind::Single(oset))) => {
                    IdSetKind::Single(set.union(oset))
                }
                (IdSetKind::Multiple(set), Some(IdSetKind::Multiple(oset))) => {
                    let mut set = set.clone();
                    set.extend(oset);
                    IdSetKind::Multiple(set)
                }
                _ => {
                    panic!("Mismatched set kinds");
                }
            };
            dimnames.insert(dimname.clone(), merged);
        }
        for (dimname, set) in other.bases.iter() {
            if !self.bases.contains_key(dimname) {
                dimnames.insert(dimname.clone(), set.clone());
            }
        }

        NodeSet::from_dims(dimnames)
    }

    /// Returns a new set containing elements found in `self` but not in `other`
    pub fn difference(&self, other: &Self) -> Self {
        let mut dimnames = BTreeMap::<NodeSetDimensions, IdSetKind>::new();
        for (dimname, set) in self.bases.iter() {
            if let Some(oset) = other.bases.get(dimname) {
                match (set, oset) {
                    (IdSetKind::None, IdSetKind::None) => continue,
                    (IdSetKind::Single(set), IdSetKind::Single(oset)) => {
                        let result = set.difference(oset);
                        if !result.is_empty() {
                            dimnames.insert(dimname.clone(), IdSetKind::Single(result));
                        }
                    }
                    (IdSetKind::Multiple(set), IdSetKind::Multiple(oset)) => {
                        if let Some(nset) = set.difference(oset) {
                            dimnames.insert(dimname.clone(), IdSetKind::Multiple(nset));
                        }
                    }
                    _ => {
                        panic!("Mismatched set kinds");
                    }
                }
            } else {
                dimnames.insert(dimname.clone(), set.clone());
            }
        }

        NodeSet::from_dims(dimnames)
    }

    /// Returns a new set containing elements that are in both `self` and `other`
    pub fn intersection(&self, other: &Self) -> Self {
        let mut dimnames = BTreeMap::<NodeSetDimensions, IdSetKind>::new();
        for (dimname, set) in self.bases.iter() {
            if let Some(oset) = other.bases.get(dimname) {
                match (set, oset) {
                    (IdSetKind::None, IdSetKind::None) => {
                        dimnames.insert(dimname.clone(), IdSetKind::None);
                    }
                    (IdSetKind::Single(set), IdSetKind::Single(oset)) => {
                        let result = set.intersection(oset);
                        if !result.is_empty() {
                            dimnames.insert(dimname.clone(), IdSetKind::Single(result));
                        }
                    }
                    (IdSetKind::Multiple(set), IdSetKind::Multiple(oset)) => {
                        if let Some(nset) = set.intersection(oset) {
                            dimnames.insert(dimname.clone(), IdSetKind::Multiple(nset));
                        }
                    }
                    _ => {
                        panic!("Mismatched set kinds");
                    }
                }
            }
        }

        NodeSet::from_dims(dimnames)
    }

    /// Returns a new set containing the elements found in either `self` or `other` but not in both
    pub fn symmetric_difference(&self, other: &Self) -> Self {
        let mut dimnames = BTreeMap::<NodeSetDimensions, IdSetKind>::new();
        for (dimname, set) in self.bases.iter() {
            if let Some(oset) = other.bases.get(dimname) {
                match (set, oset) {
                    (IdSetKind::None, IdSetKind::None) => continue,
                    (IdSetKind::Single(set), IdSetKind::Single(oset)) => {
                        let result = set.symmetric_difference(oset);
                        if !result.is_empty() {
                            dimnames.insert(dimname.clone(), IdSetKind::Single(result));
                        }
                    }
                    (IdSetKind::Multiple(set), IdSetKind::Multiple(oset)) => {
                        if let Some(nset) = set.symmetric_difference(oset) {
                            dimnames.insert(dimname.clone(), IdSetKind::Multiple(nset));
                        }
                    }
                    _ => {
                        panic!("Mismatched set kinds");
                    }
                }
            } else {
                dimnames.insert(dimname.clone(), set.clone());
            }
        }
        for (dimname, set) in other.bases.iter() {
            if !self.bases.contains_key(dimname) {
                dimnames.insert(dimname.clone(), set.clone());
            }
        }
        NodeSet::from_dims(dimnames)
    }

    /// Create a NodeSet from a mapping of NodeSetDimensions to IdSets
    fn from_dims(dimnames: BTreeMap<NodeSetDimensions, IdSetKind>) -> Self {
        let mut res = NodeSet { bases: dimnames };
        res.fold();

        res
    }
}

/// A builder which collects nodes and folds them into a `NodeSet` on request
///
/// [`NodeSet::insert`] folds the set each time it is called, at a cost which
/// grows with the size of the set. When nodes are added through many
/// successive updates, a builder avoids this cost: [`push`](Self::push) only
/// records the nodes, in any order, and they are sorted and folded once, when
/// [`into_nodeset`](Self::into_nodeset) returns the set.
/// [`NodeSet::into_builder`] returns a builder to update an existing set.
///
/// The builder keeps a record of each update until it returns the set, so
/// its memory grows with the number of updates, including those which add
/// nodes it already holds.
///
/// ```rust
/// use nodeset::{NodeSet, NodeSetBuilder};
///
/// fn main() -> Result<(), Box<dyn std::error::Error>> {
///     let mut builder = NodeSetBuilder::new();
///     for node in ["node3", "node1", "node[5-6]", "node2"] {
///         builder.push(node)?;
///     }
///     let nodes: NodeSet = builder.into_nodeset();
///     assert_eq!(nodes.to_string(), "node[1-3,5-6]");
///
///     // Adding nodes to an existing set
///     let mut builder = nodes.into_builder();
///     builder.push("node4")?;
///     assert_eq!(builder.into_nodeset().to_string(), "node[1-6]");
///
///     Ok(())
/// }
/// ```
#[derive(Debug, Clone)]
pub struct NodeSetBuilder {
    /// The nodes added so far, except for those whose ids are in `pending`
    set: NodeSet,
    /// Ids to add to `set`, along with their base name
    pending: Vec<(NodeSetDimensions, PendingIds)>,
    /// Position in `pending` of the ids of each base name
    positions: BTreeMap<NodeSetDimensions, usize>,
    /// Position in `pending` of the ids which were added last
    last: usize,
}

/// Ids which are waiting to be added to a set
#[derive(Debug, Clone)]
enum PendingIds {
    /// Ids of nodes which have a single id
    Range(IdRangeBuilder),
    /// Ranks of the ids of nodes which have several ids, one row per node
    Rows(Vec<Row>),
}

impl Default for NodeSetBuilder {
    fn default() -> Self {
        Self::from(NodeSet::default())
    }
}

/// Returns a builder which holds the nodes of a set
impl From<NodeSet> for NodeSetBuilder {
    fn from(set: NodeSet) -> Self {
        Self {
            set,
            pending: Vec::new(),
            positions: BTreeMap::new(),
            last: 0,
        }
    }
}

/// Returns the set of all the nodes which were added to a builder
impl From<NodeSetBuilder> for NodeSet {
    fn from(builder: NodeSetBuilder) -> Self {
        builder.into_nodeset()
    }
}

impl NodeSetBuilder {
    /// Returns a builder which holds no node
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds the nodes of a nodeset expression such as `node1` or
    /// `node[1-5],login2`
    ///
    /// Groups are resolved with the global resolver.
    ///
    /// # Errors
    ///
    /// Fails if the expression is invalid. The builder is then left as it
    /// was: none of the nodes of the expression is added.
    pub fn push(&mut self, nodes: &str) -> Result<(), NodeSetParseError> {
        if Parser::add_plain_name(nodes, self, true).is_none() {
            self.extend(&nodes.parse()?);
        }

        Ok(())
    }

    /// Returns the builder of the ids of the nodes which have the given base
    /// name
    ///
    /// The base name must have exactly one dimension.
    pub(crate) fn range_builder<D>(&mut self, base: &D) -> &mut IdRangeBuilder
    where
        D: Dimensions,
    {
        match self.pending(base, || PendingIds::Range(IdRangeBuilder::default())) {
            PendingIds::Range(builder) => builder,
            PendingIds::Rows(_) => panic!("Mismatched set kinds"),
        }
    }

    /// Adds a node which has the given base name and whose ids have the
    /// ranks of `row`
    ///
    /// The base name must have from 2 to `ROW_WIDTH` dimensions, and the node
    /// an id for each of them.
    pub(crate) fn push_row<D>(&mut self, base: &D, row: Row)
    where
        D: Dimensions,
    {
        match self.pending(base, || PendingIds::Rows(Vec::new())) {
            PendingIds::Rows(rows) => rows.push(row),
            PendingIds::Range(_) => panic!("Mismatched set kinds"),
        }
    }

    /// Returns the ids which are waiting to be added to the nodes which have
    /// the given base name, starting from those `new` returns if there are
    /// none
    fn pending<D>(&mut self, base: &D, new: impl FnOnce() -> PendingIds) -> &mut PendingIds
    where
        D: Dimensions,
    {
        let same_as_last = self
            .pending
            .get(self.last)
            .is_some_and(|(last, _)| last.is_same(base));

        if !same_as_last {
            let base: &dyn Dimensions = base;
            self.last = match self.positions.get(base) {
                Some(&position) => position,
                None => {
                    let dimensions = NodeSetDimensions::from(base);
                    self.positions
                        .insert(dimensions.clone(), self.pending.len());
                    self.pending.push((dimensions, new()));
                    self.pending.len() - 1
                }
            };
        }

        &mut self.pending[self.last].1
    }

    /// Adds a node whose name has no id
    pub(crate) fn push_name(&mut self, base: &dyn Dimensions) {
        if !self.set.bases.contains_key(base) {
            self.set.bases.insert(base.into(), IdSetKind::None);
        }
    }

    /// Adds the nodes whose ids are in a product of ranges, one per
    /// dimension of the given base name
    pub(crate) fn push_product(&mut self, base: &dyn Dimensions, ranges: Vec<IdRange>) {
        let product = IdRangeProduct { ranges };

        match self.set.bases.get_mut(base) {
            None => {
                let mut set = IdSet::new();
                set.push(product);
                self.set.bases.insert(base.into(), IdSetKind::Multiple(set));
            }
            Some(IdSetKind::Multiple(set)) => set.push(product),
            Some(_) => {
                panic!("Mismatched set kinds");
            }
        }
    }

    /// Adds the nodes of `other`
    pub fn extend(&mut self, other: &NodeSet) {
        for (dimname, oset) in other.bases.iter() {
            match oset {
                IdSetKind::None => {
                    if !self.set.bases.contains_key(dimname) {
                        self.set.bases.insert(dimname.clone(), IdSetKind::None);
                    }
                }
                IdSetKind::Single(range) => {
                    if self.positions.contains_key(dimname) || self.set.bases.contains_key(dimname)
                    {
                        self.range_builder(dimname).extend(range);
                    } else {
                        self.set.bases.insert(dimname.clone(), oset.clone());
                    }
                }
                IdSetKind::Multiple(products) => match self.set.bases.get_mut(dimname) {
                    None => {
                        self.set.bases.insert(dimname.clone(), oset.clone());
                    }
                    Some(IdSetKind::Multiple(set)) => set.extend(products),
                    Some(_) => {
                        panic!("Mismatched set kinds");
                    }
                },
            }
        }
    }

    /// Returns the set of all the nodes which were added
    ///
    /// The nodes are sorted and folded by this call, whose cost grows with
    /// the number of updates which the builder received.
    pub fn into_nodeset(mut self) -> NodeSet {
        for (dimname, ids) in self.pending {
            let ids = match ids {
                PendingIds::Range(builder) => IdSetKind::Single(builder.build()),
                PendingIds::Rows(mut rows) => {
                    let width = dimname.dimnames.len() - usize::from(dimname.has_suffix);
                    IdSetKind::Multiple(IdSet::from_rows(&mut rows, width))
                }
            };

            match (self.set.bases.get_mut(&dimname), ids) {
                (None, ids) => {
                    self.set.bases.insert(dimname, ids);
                }
                (Some(IdSetKind::Single(range)), IdSetKind::Single(ids)) => range.union_with(&ids),
                (Some(IdSetKind::Multiple(set)), IdSetKind::Multiple(ids)) => set.extend(&ids),
                _ => {
                    panic!("Mismatched set kinds");
                }
            }
        }
        self.set.fold();

        self.set
    }
}

impl std::str::FromStr for NodeSet {
    type Err = NodeSetParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let resolver = Resolver::get_global();
        Parser::with_resolver(resolver, None).parse(s)
    }
}

impl From<CustomError<&str>> for NodeSetParseError {
    fn from(e: CustomError<&str>) -> Self {
        match e {
            CustomError::NodeSetError(e) => e,
            CustomError::Nom(e, _) => NodeSetParseError::Generic(e.to_string()),
        }
    }
}

/// List of names for each dimension of a NodeSet along with an optional suffix
#[derive(PartialEq, Eq, PartialOrd, Ord, Hash, Clone, Default, Debug)]
pub(crate) struct NodeSetDimensions {
    /// The names associated with each dimension of a nodeset
    dimnames: Vec<String>,
    /// If true, the last name is a suffix meaning that there is one more name
    /// than ranges
    has_suffix: bool,
}

/// Names of the dimensions of nodes along with an optional suffix
///
/// It is implemented by names borrowed from an expression so that they can
/// be looked up among `NodeSetDimensions` without being copied.
pub(crate) trait Dimensions {
    /// Returns the name of the dimension at the given position, or the suffix
    /// at the position which follows the last dimension
    fn name(&self, index: usize) -> Option<&str>;

    /// Returns whether there is a suffix
    fn has_suffix(&self) -> bool;
}

impl Dimensions for NodeSetDimensions {
    fn name(&self, index: usize) -> Option<&str> {
        self.dimnames.get(index).map(String::as_str)
    }

    fn has_suffix(&self) -> bool {
        self.has_suffix
    }
}

impl<'a> Borrow<dyn Dimensions + 'a> for NodeSetDimensions {
    fn borrow(&self) -> &(dyn Dimensions + 'a) {
        self
    }
}

impl From<&dyn Dimensions> for NodeSetDimensions {
    fn from(dimensions: &dyn Dimensions) -> Self {
        Self {
            dimnames: (0..)
                .map_while(|index| dimensions.name(index))
                .map(String::from)
                .collect(),
            has_suffix: dimensions.has_suffix(),
        }
    }
}

// Same order as `NodeSetDimensions` which it is looked up among
impl Ord for dyn Dimensions + '_ {
    fn cmp(&self, other: &Self) -> Ordering {
        for index in 0.. {
            match (self.name(index), other.name(index)) {
                (Some(name), Some(other_name)) => match name.cmp(other_name) {
                    Ordering::Equal => continue,
                    ordering => return ordering,
                },
                (None, None) => break,
                (None, Some(_)) => return Ordering::Less,
                (Some(_), None) => return Ordering::Greater,
            }
        }

        self.has_suffix().cmp(&other.has_suffix())
    }
}

impl PartialOrd for dyn Dimensions + '_ {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for dyn Dimensions + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for dyn Dimensions + '_ {}

impl NodeSetDimensions {
    /// Returns whether these are the same names and suffix as `other`
    fn is_same(&self, other: &impl Dimensions) -> bool {
        self.has_suffix == other.has_suffix()
            && other.name(self.dimnames.len()).is_none()
            && self
                .dimnames
                .iter()
                .enumerate()
                .all(|(index, name)| other.name(index) == Some(name))
    }

    pub(crate) fn fmt_ranges(&self, f: &mut dyn fmt::Write, ranges: &[IdRange]) -> fmt::Result {
        let mut dimnames = self.dimnames.iter();
        for r in ranges {
            f.write_str(
                dimnames
                    .next()
                    .expect("should be at least as many names as ranges"),
            )?;
            if self.is_rangeset() {
                write!(f, "{:#}", r)?;
            } else {
                write!(f, "{}", r)?;
            }
        }

        if let Some(suffix) = dimnames.next() {
            f.write_str(suffix)?;
        }

        Ok(())
    }

    fn is_rangeset(&self) -> bool {
        self.dimnames.len() == 1 && self.dimnames[0].is_empty()
    }
}

impl fmt::Display for NodeSet {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut first = true;

        for (dim, set) in &self.bases {
            if !first {
                f.write_str(",")?;
            }
            match set {
                IdSetKind::None => {
                    write!(f, "{}", dim.dimnames[0])?;
                }
                IdSetKind::Single(set) => {
                    dim.fmt_ranges(f, std::slice::from_ref(set))?;
                }
                IdSetKind::Multiple(set) => {
                    set.fmt_dims(f, dim)?;
                }
            }

            first = false;
        }
        Ok(())
    }
}

/// Errors that may happen when parsing configuration files
#[derive(thiserror::Error, Debug)]
pub enum ConfigurationError {
    /// A YAML configuration file cannot be parsed
    #[error("invalid yaml file")]
    InvalidYamlFile(#[from] serde_yaml::Error),

    /// An INI configuration file cannot be parsed
    #[error("invalid ini file")]
    InvalidIniFile(#[from] ini::Error),

    /// A property is missing in the configuration file
    #[error("missing ini property: {0}")]
    MissingProperty(String),

    /// An unexpected property was found in the configuration file
    #[error("unexpected ini property: {0}")]
    UnexpectedProperty(String),
}

/// Errors that may happen when parsing nodesets
#[derive(thiserror::Error, Debug)]
pub enum NodeSetParseError {
    /// A range of ids is invalid, such as `[9-2]` or `[2-9/0]`.
    #[error("invalid range")]
    RangeError(#[from] RangeStepError),

    /// An error occurred while parsing an integer.
    #[error("invalid integer")]
    ParseIntError(#[from] std::num::ParseIntError),

    /// An index is out of range.
    #[error("value out of range")]
    OverFlow(#[from] std::num::TryFromIntError),

    /// An error occurred while executing an external command as specified in the dynamic configuration file.
    #[error("external command execution failed")]
    Command(#[from] std::io::Error),

    /// A parsing error which does not fit in any other category.
    #[error("unable to parse '{0}'")]
    Generic(String),

    /// Padding sizes at both ends of a range do not match (ie `[01-003]`).
    #[error("mismatched padding: '{0}'")]
    Padding(String),

    /// A string which should be the name of one node is something else, such
    /// as a nodeset expression.
    #[error("'{0}' is not a valid node name")]
    NodeName(String),

    /// A reference was made to a group source that does not exist.
    #[error("Unknown group source: '{0}'")]
    Source(String),

    /// Parentheses and groups defined from other groups are nested too
    /// deeply, which is the case of a group defined from itself.
    #[error("more than {MAX_NESTING} levels of nested parentheses or groups")]
    Nesting,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_to_fold(ns: &str) -> Result<String, NodeSetParseError> {
        ns.parse::<NodeSet>().map(|ns| ns.to_string())
    }

    fn parse_to_vec(ns: &str) -> Result<Vec<String>, NodeSetParseError> {
        ns.parse::<NodeSet>().map(|ns| {
            let mut r: Vec<_> = ns.iter().collect();
            r.sort();
            r
        })
    }

    /// Returns the folded form of an expression and its number of nodes
    fn folded(expression: &str) -> (String, usize) {
        let nodes: NodeSet = expression.parse().expect("the expression should be valid");

        (nodes.to_string(), nodes.len())
    }

    #[test]
    fn test_nodeset_names_with_several_ids() {
        assert_eq!(
            folded("r1c2,r2c1,r1c1,r2c2"),
            ("r[1-2]c[1-2]".to_string(), 4)
        );
        assert_eq!(
            folded("r1c1n01-ib r1c1n02-ib r1c2n01-ib"),
            ("r1c1n[01-02]-ib,r1c2n01-ib".to_string(), 3)
        );
        assert_eq!(folded("r1c01,r1c1,r2c1"), ("r1c[1,01],r2c1".to_string(), 3));
        assert_eq!(
            folded("r2c2,r1c1,r2c1,node3,node1,r1c2,node2"),
            ("node[1-3],r[1-2]c[1-2]".to_string(), 7)
        );
    }

    #[test]
    fn test_nodeset_names_with_many_ids() {
        assert_eq!(
            folded("a1b1c1d1e2,a1b1c1d1e1,a1b1c1d1e3"),
            ("a1b1c1d1e[1-3]".to_string(), 3)
        );
        assert_eq!(
            folded("a1b1c1d1e1f1,a1b1c1d1e1f2"),
            ("a1b1c1d1e1f[1-2]".to_string(), 2)
        );
    }

    #[test]
    fn test_nodeset_names_and_ranges() {
        assert_eq!(
            folded("r1c1,r[1-2]c2,r2c1"),
            ("r[1-2]c[1-2]".to_string(), 4)
        );
        assert_eq!(
            folded("r[1-2]c[1-2],r3c1,r3c2"),
            ("r[1-3]c[1-2]".to_string(), 6)
        );
    }

    #[test]
    fn test_nodeset_repeated_names() {
        assert_eq!(folded("r1c1,r1c1,r1c2,r1c1"), ("r1c[1-2]".to_string(), 2));
    }

    #[test]
    fn test_nodeset_operations_on_names() {
        assert_eq!(
            folded("r1c1,r1c2,r2c1,r2c2!(r1c2,r2c2)"),
            ("r[1-2]c1".to_string(), 2)
        );
        assert_eq!(
            folded("r1c1,r1c2,r2c1&(r1c1,r2c1,r3c1)"),
            ("r[1-2]c1".to_string(), 2)
        );
        assert_eq!(folded("r1c1,r1c2^(r1c2,r1c3)"), ("r1c[1,3]".to_string(), 2));

        let names: NodeSet = "r1c1,r1c2,r2c1,r2c2"
            .parse()
            .expect("the expression should be valid");
        let others: NodeSet = "r2c2,r3c2,r1c2"
            .parse()
            .expect("the expression should be valid");
        assert_eq!(names.union(&others).to_string(), "r[1-2]c[1-2],r3c2");
        assert_eq!(names.intersection(&others).to_string(), "r[1-2]c2");
        assert_eq!(names.difference(&others).to_string(), "r[1-2]c1");
        assert_eq!(
            names.symmetric_difference(&others).to_string(),
            "r[1-2]c1,r3c2"
        );
    }

    #[test]
    fn test_nodeset_builder_names_with_several_ids() {
        let mut builder = NodeSetBuilder::default();
        for name in ["r1c1", "r2c2", "r1c2", "r1c1"] {
            builder.push(name).expect("the name should be valid");
        }
        let nodes = builder.into_nodeset();
        assert_eq!(nodes.to_string(), "r1c[1-2],r2c2");
        assert_eq!(nodes.len(), 3);

        let mut builder = nodes.into_builder();
        builder.push("r2c1").expect("the name should be valid");
        builder.push("r3c[1-2]").expect("the names should be valid");
        assert!(builder.push("r4c1,r4c[").is_err());
        let nodes = builder.into_nodeset();
        assert_eq!(nodes.to_string(), "r[1-3]c[1-2]");
        assert_eq!(nodes.len(), 6);
    }

    #[test]
    fn test_nodeset_empty() {
        let id1: NodeSet = "".parse().unwrap();
        assert!(id1.is_empty());

        let id1: NodeSet = "x[1-2],b".parse().unwrap();
        let id2: NodeSet = "x[3-4],c".parse().unwrap();

        assert!(id1.intersection(&id2).is_empty());
    }

    #[test]
    fn test_nodeset_dangling_operator() {
        for expression in [
            "a1,",
            "a1&",
            "a1 !",
            "a1 ^ ",
            "a1 - ",
            "(a1&)",
            "a1,(a2,)",
            "r1c1,r1c2,",
        ] {
            assert!(parse_to_fold(expression).is_err(), "{expression:?}");
        }
    }

    #[test]
    fn test_nodeset_surrounding_spaces() {
        for (expression, expected) in [
            ("a1 ", "a1"),
            (" a1 , a2 ", "a[1-2]"),
            ("(a1 )", "a1"),
            ("a1 -", "-,a1"),
        ] {
            assert_eq!(
                parse_to_fold(expression).expect("the expression should be valid"),
                expected,
                "{expression:?}"
            );
        }
    }

    #[test]
    fn test_nodeset_parse() {
        let id1: NodeSet = "x[1-10/2,5]y[1-7]z3,x[1-10/2,5]y[1-7]z2".parse().unwrap();
        let id2: NodeSet = "x[2-5]y7z[2,3]".parse().unwrap();

        assert_eq!(id1.to_string(), "x[1,3,5,7,9]y[1-7]z[2-3]");
        assert_eq!(id2.to_string(), "x[2-5]y7z[2-3]");
        assert_eq!(id1.intersection(&id2).to_string(), "x[3,5]y7z[2-3]");
    }

    #[test]
    fn test_rangeset_parse() {
        let id1: NodeSet = "12,3".parse().unwrap();
        let id2: NodeSet = "0-10/2,3".parse().unwrap();

        assert_eq!(id1.to_string(), "3,12");
        assert_eq!(id2.to_string(), "0,2-4,6,8,10");
        assert_eq!(id1.intersection(&id2).to_string(), "3");

        assert_eq!(parse_to_vec("[1,2]").unwrap(), vec!["1", "2"]);
    }

    #[test]
    fn test_rangeset_parse_affix() {
        assert_eq!(parse_to_vec("50[01,20]").unwrap(), vec!["5001", "5020"]);
        assert_eq!(parse_to_vec("[01,2]50").unwrap(), vec!["0150", "250"]);
        assert_eq!(
            parse_to_vec("05[1,10]05").unwrap(),
            vec!["051005", "05105",]
        );
        assert!(parse_to_vec("05[1,10]05[0]").is_err());
        assert!(parse_to_vec("[1][0]").is_err());
    }

    #[test]
    fn test_rangeset_nodeset_parse() {
        assert_eq!(parse_to_vec("1,2a").unwrap(), vec!["1", "2a"]);

        assert_eq!(parse_to_vec("1-2a").unwrap(), vec!["1-2a"]);

        assert_eq!(parse_to_vec("0-4/20a").unwrap(), vec!["0-4/20a"]);
        assert_eq!(
            parse_to_vec("0-4/2,0a").unwrap(),
            vec!["0", "0a", "2", "4",]
        );
    }

    #[test]
    fn test_nodeset_parse_with_suffix_component() {
        assert_eq!(parse_to_fold("a[1-3]_e,a4_e").unwrap(), "a[1-4]_e");
        assert_eq!(
            parse_to_vec("a[1-3]_e,a4_e").unwrap(),
            vec!["a1_e", "a2_e", "a3_e", "a4_e"]
        );

        assert_eq!(
            parse_to_fold("a[10-11]b[2-3]_cd").unwrap(),
            "a[10-11]b[2-3]_cd"
        );
        assert_eq!(
            parse_to_vec("a[10-11]b[2-3]_cd").unwrap(),
            vec!["a10b2_cd", "a10b3_cd", "a11b2_cd", "a11b3_cd"]
        );
    }

    #[test]
    fn test_nodeset_parse_with_affix_id() {
        assert_eq!(
            parse_to_vec("a10[1-3]").unwrap(),
            vec!["a101", "a102", "a103"]
        );

        assert_eq!(
            parse_to_vec("a[1-3]10").unwrap(),
            vec!["a110", "a210", "a310"]
        );

        assert_eq!(
            parse_to_vec("a10[1-3]10").unwrap(),
            vec!["a10110", "a10210", "a10310"]
        );

        assert_eq!(
            parse_to_vec("a00[1-3]00").unwrap(),
            vec!["a00100", "a00200", "a00300"]
        );

        assert_eq!(
            parse_to_vec("a20[0-100/20]5").unwrap(),
            vec!["a2005", "a201005", "a20205", "a20405", "a20605", "a20805"]
        );

        assert_eq!(
            parse_to_vec("a02[0-100/20]05").unwrap(),
            vec![
                "a02005", "a0210005", "a022005", "a024005", "a026005", "a028005",
            ]
        );
    }

    #[test]
    fn test_nodeset_intersect() {
        let id1: NodeSet = "x[1-10/2,5]y[1-7]z3,x[1-10/2,5]y[1-7]z2".parse().unwrap();
        let id2: NodeSet = "x[2-5]y7z[2,3]".parse().unwrap();

        assert_eq!(id1.intersection(&id2).fold().to_string(), "x[3,5]y7z[2-3]");

        let id1: NodeSet = "a1 a2".parse().unwrap();
        let id2: NodeSet = "b1 b2".parse().unwrap();

        assert!(id1.intersection(&id2).is_empty(),);
    }

    #[test]
    fn test_nodeset_overflow() {
        assert!(parse_to_vec("a10000000000").is_err());
        assert!(parse_to_vec("a[9999999999-10000000000]").is_err());
        assert_eq!(parse_to_vec("a3183856184").unwrap(), vec!["a3183856184"]);
        assert!(parse_to_vec("a03183856185").is_err());
        assert!(parse_to_vec("a[3183856184-3183856185]").is_err());
        assert!(parse_to_vec("a00000000000").is_err());
        assert_eq!(parse_to_vec("a0000000000").unwrap(), vec!["a0000000000"]);
        assert_eq!(
            parse_to_vec("a[3183856183-3183856184]").unwrap(),
            vec!["a3183856183", "a3183856184"]
        );
        assert_eq!(
            parse_to_vec("a[3183856170-3183856184/10]").unwrap(),
            vec!["a3183856170", "a3183856180"]
        );

        assert_eq!(
            parse_to_vec("a[3183856170-3183856184/2000000000]").unwrap(),
            vec!["a3183856170"]
        );
        assert!(parse_to_vec("a[3183856170-3183856184/20000000000]").is_err(),);
    }

    #[test]
    fn test_nodeset_overflow_affix() {
        assert!(parse_to_vec("a10000[0,1]00000").is_err());
        assert!(parse_to_vec("a00000[0,1]00000").is_err());
        assert_eq!(
            parse_to_vec("n000000000[0-0]").unwrap(),
            vec!["n0000000000"]
        );
        assert!(parse_to_vec("n000000000[0-10]").is_err());
        assert_eq!(
            parse_to_fold("n00000000[0-10]").unwrap(),
            "n[000000000-000000009,0000000010]"
        );

        assert_eq!(
            parse_to_fold("n31838561[0-84]").unwrap(),
            "n[318385610-318385619,3183856110-3183856184]"
        );

        assert_eq!("a318385[0-61]84".parse::<NodeSet>().unwrap().len(), 62);
        assert!(parse_to_fold("a318385[0-62]84").is_err());
        assert!(parse_to_fold("a318385[0-61]85").is_err());

        assert_eq!("a[3183855-3183856]84".parse::<NodeSet>().unwrap().len(), 2);
        assert_eq!(
            parse_to_vec("a[31838560-31838561]84").unwrap(),
            vec!["a3183856084", "a3183856184"]
        );
    }

    #[test]
    fn test_nodeset_zero_step() {
        for ns in ["a[1-5/0]", "[1-5/0]"] {
            assert!(matches!(
                parse_to_fold(ns),
                Err(NodeSetParseError::RangeError(RangeStepError::ZeroStep))
            ));
        }
    }

    #[test]
    fn test_nodeset_symmetric_diff() {
        let id1: NodeSet = "x[1-10/2,5]y[1-7]z3,x[1-10/2,5]y[1-7]z2".parse().unwrap();
        let id2: NodeSet = "x[2-5]y7z[2,3]".parse().unwrap();

        assert_eq!(
            id1.symmetric_difference(&id2).fold().to_string(),
            "x[1,7,9]y[1-7]z[2-3],x[2,4]y7z[2-3],x[3,5]y[1-6]z[2-3]"
        );

        let id1: NodeSet = "a1 b1 a2".parse().unwrap();
        let id2: NodeSet = "b1 a2 a3".parse().unwrap();

        assert_eq!(id1.symmetric_difference(&id2).to_string(), "a[1,3]");
    }

    #[test]
    fn test_nodeset_len() {
        let id1: NodeSet = "a b".parse().unwrap();
        let id2: NodeSet = "a[0-9]b".parse().unwrap();
        let id3: NodeSet = "a[0-9]b[0-8]".parse().unwrap();
        let id4: NodeSet = "a[0-10000] b[0-100]".parse().unwrap();
        let id5: NodeSet = "a[00-20]".parse().unwrap();

        assert_eq!(id1.len(), 2);
        assert_eq!(id2.len(), 10);
        assert_eq!(id3.len(), 90);
        assert_eq!(id4.len(), 10102);
        assert_eq!(id5.len(), 21);
    }

    #[test]
    fn test_nodeset_fold() {
        assert_eq!(
            parse_to_fold("a[1-10/2,5]b[1-7]c3,a[1-10/2,5]b[1-7]c2").unwrap(),
            "a[1,3,5,7,9]b[1-7]c[2-3]"
        );
        assert_eq!(
            parse_to_fold("a[0-10]b[0-10],a[0-20]b[0-10]").unwrap(),
            "a[0-20]b[0-10]"
        );
        assert_eq!(
            parse_to_fold("x[0-10]y[0-10],x[8-18]y[8-18],x[11-18]y[0-7]").unwrap(),
            "x[0-7]y[0-10],x[8-18]y[0-18]"
        );
        assert_eq!(
            parse_to_fold("x[10-11]y[0,2]z1,x10y1z1").unwrap(),
            "x10y[0-2]z1,x11y[0,2]z1"
        );
        assert_eq!(
            parse_to_fold(
                "x4y[5-9],x[6-10]y[3-5],x[4-8]y[7-11],x[6-10]y[0-3],x[3-6]y[6-7],x[5-9]y5,\
                 x[7-11]y[1-2]"
            )
            .unwrap(),
            "x3y[6-7],x[4-5]y[5-11],x6y[0-11],x[7-8]y[0-5,7-11],x[9-10]y[0-5],x11y[1-2]"
        );
    }

    /// Returns the nodes of a set in the order they are iterated
    fn parse_to_list(ns: &str) -> Vec<String> {
        ns.parse::<NodeSet>().unwrap().iter().collect()
    }

    #[test]
    fn test_nodeset_iter() {
        assert_eq!(
            parse_to_vec("a[1-2]b[1-2]").unwrap(),
            vec!["a1b1", "a1b2", "a2b1", "a2b2"]
        );

        // The last axis changes first
        let mut expected = Vec::new();
        for (x, y, z, w) in itertools::iproduct!(0..2, 2..4, 5..7, 7..9) {
            expected.push(format!("x{x}y{y}z{z}w{w}"));
        }
        assert_eq!(parse_to_list("x[0-1]y[2-3]z[5-6]w[7-8]"), expected);

        // Ids whose number of digits changes
        assert_eq!(parse_to_list("a[8-11]"), vec!["a8", "a9", "a10", "a11"]);
        assert_eq!(
            parse_to_list("a[098-101]"),
            vec!["a098", "a099", "a100", "a101"]
        );
        assert_eq!(
            parse_to_list("r[9-10]c[99-100]"),
            vec!["r9c99", "r9c100", "r10c99", "r10c100"]
        );

        // Several base names, with a suffix or without id
        assert_eq!(
            parse_to_list("c3,b,a[1-2]-ib"),
            vec!["a1-ib", "a2-ib", "b", "c3"]
        );
    }

    #[test]
    fn test_nodeset_iter_exhausted() {
        for ns in ["a[1-2]", "a[1-2]b[1-2]", "a,b", "a[1-2],b[1-2]c[1-2],d", ""] {
            let ns: NodeSet = ns.parse().unwrap();

            let mut nodes = ns.iter();
            assert_eq!(nodes.by_ref().count(), ns.len());
            assert_eq!(nodes.next(), None);
            assert_eq!(nodes.next_bytes(), None);
            assert_eq!(nodes.next(), None);

            let mut nodes = ns.iter();
            let mut count = 0;
            while nodes.next_bytes().is_some() {
                count += 1;
            }
            assert_eq!(count, ns.len());
            assert_eq!(nodes.next_bytes(), None);
            assert_eq!(nodes.next(), None);
        }
    }

    #[test]
    fn test_nodeset_padded() {
        assert_eq!(
            parse_to_fold("a01 a02 a9 a0 a00 a1 a09 a10").unwrap(),
            "a[0-1,9,00-02,09-10]"
        );

        assert_eq!(
            parse_to_fold("n[001-999] n[1000]").unwrap(),
            "n[001-999,1000]"
        );

        assert_eq!(
            parse_to_fold("n[000-999] n[1000] n1001 n0 n1").unwrap(),
            "n[0-1,000-999,1000-1001]"
        );

        assert_eq!(
            parse_to_fold("n[0000-1000] n[1000-10000] n1001 n1 n00").unwrap(),
            "n[1,00,0000-9999,10000]"
        );

        assert_eq!(
            parse_to_fold("n[0000000000-0000000001]").unwrap(),
            "n[0000000000-0000000001]"
        );

        assert_eq!(parse_to_fold("a9,a010").unwrap(), "a[9,010]");
        assert_eq!(parse_to_fold("a99,a0100").unwrap(), "a[99,0100]");
        assert_eq!(
            parse_to_fold("a[8-9],a[010-011]").unwrap(),
            "a[8-9,010-011]"
        );

        assert_eq!(parse_to_fold("a0500000000").unwrap(), "a0500000000");
        assert_eq!(parse_to_vec("a0500000000").unwrap(), vec!["a0500000000"]);

        assert_eq!(
            parse_to_fold("a0999999999,a999999999").unwrap(),
            "a[999999999,0999999999]"
        );

        let ns: NodeSet = "a[0999999998-1000000001]".parse().unwrap();
        assert_eq!(ns.to_string(), "a[0999999998-1000000001]");
        assert_eq!(ns.len(), 4);
    }

    #[test]
    fn test_nodeset_fold_digit_boundaries() {
        for folded in [
            "a[9-10]",
            "a[09-10]",
            "a[99-100]",
            "a[099-100]",
            "a[8-11]",
            "a[0-1005]",
            "a[0-9,00-99]",
            "a[5-9,00-05]",
            "a[9,00-10]",
            "a[08-99,100]",
            "a[0999999998-1000000001]",
            "a[3183856183-3183856184]",
        ] {
            assert_eq!(parse_to_fold(folded).unwrap(), folded);
        }

        assert_eq!(
            "a[8-11]"
                .parse::<NodeSet>()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec!["a8", "a9", "a10", "a11"]
        );
        assert_eq!("a[5-9,00-05]".parse::<NodeSet>().unwrap().len(), 11);
    }

    #[test]
    fn test_nodeset_parse_operators() {
        assert_eq!(
            parse_to_fold("node[0-10] - (node[0-5] + node[7-8], node9 node10)").unwrap(),
            "node6"
        );
        assert_eq!(parse_to_fold("node[1-2] ^ node[2-3]").unwrap(), "node[1,3]");
        assert_eq!(parse_to_fold("node[1-2]^node[2-3]").unwrap(), "node[1,3]");

        assert_eq!(parse_to_fold("node[1-2] ! node[2-3]").unwrap(), "node1");
        assert_eq!(parse_to_fold("node[1-2]!node[2-3]").unwrap(), "node1");
        assert_eq!(parse_to_fold("node[1-2] - node[2-3]").unwrap(), "node1");

        assert_eq!(
            parse_to_vec("node[1-2]-node[2-3]").unwrap(),
            vec!["node1-node2", "node1-node3", "node2-node2", "node2-node3"]
        );
    }

    #[test]
    fn test_rangeset_parse_operators() {
        assert_eq!(parse_to_fold("[0-10] - ([0-5] + [7-8],9 10)").unwrap(), "6");
        assert_eq!(parse_to_fold("0-10 - (0-5 + 7-8,9 10)").unwrap(), "6");
        assert_eq!(parse_to_fold("1-2 ^ 2-3").unwrap(), "1,3");
        assert_eq!(parse_to_fold("[1-2] ^ [2-3]").unwrap(), "1,3");
        assert_eq!(parse_to_fold("[1-2]^[2-3]").unwrap(), "1,3");
        assert_eq!(parse_to_fold("1-2^2-3").unwrap(), "1,3");

        assert_eq!(parse_to_fold("1-2 ! 2-3").unwrap(), "1");
        assert_eq!(parse_to_fold("[1-2] ! [2-3]").unwrap(), "1");
        assert_eq!(parse_to_fold("1-2 ! 2-3").unwrap(), "1");
        assert_eq!(parse_to_fold("[1-2] ! [2-3]").unwrap(), "1");
        assert_eq!(parse_to_fold("1-2!2-3").unwrap(), "1");
        assert_eq!(parse_to_fold("[1-2]![2-3]").unwrap(), "1");

        assert_eq!(parse_to_fold("1-2 - 2-3").unwrap(), "1");
        assert_eq!(parse_to_fold("[1-2] - [2-3]").unwrap(), "1");
        assert_eq!(
            parse_to_vec("[1-2]-[2-3]").unwrap(),
            vec!["1-2", "1-3", "2-2", "2-3"]
        );
    }

    #[test]
    fn test_nodeset_late_fold() {
        let id1: NodeSet = "a[1-2]b[1-2]".parse().unwrap();
        let id2: NodeSet = "a[1-2]b[1-4]".parse().unwrap();
        let id3: NodeSet = "a1b1".parse().unwrap();
        let mut builder = id1.into_builder();
        builder.extend(&id2);

        let mut builder = builder.into_nodeset().difference(&id3).into_builder();
        builder.extend(&id3);

        let id4 = builder.into_nodeset();
        assert_eq!(id4.to_string(), "a[1-2]b[1-4]",);
    }

    #[test]
    fn test_nodeset_builder() {
        let mut builder = NodeSetBuilder::default();
        builder.push("a3").unwrap();
        builder.push("a1,b[1-2]c1").unwrap();
        builder.extend(&"a2,b[1-2]c2".parse().unwrap());
        assert!(builder.push("a[1-").is_err());

        let ns = builder.into_nodeset();
        assert_eq!(ns.to_string(), "a[1-3],b[1-2]c[1-2]");

        let mut builder = ns.into_builder();
        builder.push("a0").unwrap();
        assert_eq!(NodeSet::from(builder).to_string(), "a[0-3],b[1-2]c[1-2]");

        assert!(NodeSetBuilder::default().into_nodeset().is_empty());
    }

    #[test]
    fn test_nodeset_insert() {
        let mut ns: NodeSet = "a[1-3,7-9]".parse().unwrap();

        for (nodes, expected) in [
            ("a5", "a[1-3,5,7-9]"),
            ("a4", "a[1-5,7-9]"),
            ("a6", "a[1-9]"),
            ("a2", "a[1-9]"),
            ("a0", "a[0-9]"),
            ("a[10-12],b1", "a[0-12],b1"),
            ("c1d1", "a[0-12],b1,c1d1"),
            ("c1d2", "a[0-12],b1,c1d[1-2]"),
        ] {
            ns.insert(nodes).unwrap();
            assert_eq!(ns.to_string(), expected);
        }

        assert!(ns.insert("a[1-").is_err());
        assert_eq!(ns.to_string(), "a[0-12],b1,c1d[1-2]");
    }

    #[test]
    fn test_nodeset_multiple_bases() {
        assert_eq!(
            parse_to_vec("a1,n[40-41],y[100-101],[2-3]y").unwrap(),
            vec!["2y", "3y", "a1", "n40", "n41", "y100", "y101",]
        );
        assert_eq!(parse_to_vec("a1,a, 1a").unwrap(), vec!["1a", "a", "a1"]);
        assert_eq!(parse_to_vec("a1a,a1a1").unwrap(), vec!["a1a", "a1a1"]);
    }

    #[test]
    fn test_nodeset_unsorted() {
        let ns: NodeSet = "a3,a1,a3,a2".parse().unwrap();
        assert_eq!(ns.to_string(), "a[1-3]");
        assert_eq!(ns.len(), 3);

        assert_eq!(parse_to_fold("a3,a1 - a2").unwrap(), "a[1,3]");
        assert_eq!(parse_to_fold("(a3,a1) ^ (a2 a1)").unwrap(), "a[2-3]");
        assert_eq!(parse_to_fold("a5,a1,a9 & a[1-5]").unwrap(), "a[1,5]");
    }

    #[test]
    fn test_nodeset_intersection_names() {
        assert_eq!(parse_to_fold("a & a").unwrap(), "a");
        assert_eq!(
            parse_to_fold("(login,node[1-2]) & (login,node2,z)").unwrap(),
            "login,node2"
        );
        assert_eq!(parse_to_fold("login & node1").unwrap(), "");
    }

    #[test]
    fn test_nodeset_sorted() {
        assert_eq!(
            "h1,z,a2,a0a,a1a1"
                .parse::<NodeSet>()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec!["a2", "a1a1", "a0a", "h1", "z"]
        );
    }

    #[test]
    fn test_nodeset_into_iterator() {
        let ns = set("a[1-3],r1c[1-2],z");
        let mut nodes = Vec::new();
        for node in &ns {
            nodes.push(node);
        }
        assert_eq!(nodes, ns.iter().collect::<Vec<_>>());
    }

    #[test]
    fn test_nodeset_operators() {
        for (a, b) in [
            ("a[1-5],b1", "a[3-8],c1"),
            ("r[1-3]c[1-3]", "r[2-4]c[2-4],z"),
        ] {
            let (a, b) = (set(a), set(b));
            assert_eq!(&a | &b, a.union(&b));
            assert_eq!(&a & &b, a.intersection(&b));
            assert_eq!(&a - &b, a.difference(&b));
            assert_eq!(&a ^ &b, a.symmetric_difference(&b));
        }
    }

    #[test]
    fn test_nodeset_collect_sets() {
        let sets = [set("a[1-2],r1c1"), set("a[2-3],z"), set("r1c2,r2c[1-2]")];
        let expected = "a[1-3],r[1-2]c[1-2],z";

        assert_eq!(sets.iter().collect::<NodeSet>().to_string(), expected);
        assert_eq!(
            sets.clone().into_iter().collect::<NodeSet>().to_string(),
            expected
        );
        assert_eq!(
            Vec::<NodeSet>::new().into_iter().collect::<NodeSet>(),
            NodeSet::new()
        );

        let mut ns = set("a[4-5],r3c1");
        ns.extend(&sets);
        assert_eq!(ns.to_string(), "a[1-5],r[1-2]c[1-2],r3c1,z");

        let mut ns = set("a[4-5],r3c1");
        ns.extend(sets);
        assert_eq!(ns.to_string(), "a[1-5],r[1-2]c[1-2],r3c1,z");
    }

    #[test]
    fn test_nodeset_hash() {
        let mut sets = std::collections::HashSet::new();
        sets.insert(set("a[1-3],r1c[1-2],r2c[1-2],z"));
        sets.insert(set("z,r[1-2]c2,a3,r[1-2]c1,a[1-2]"));
        sets.insert(set("a[1-3]"));

        assert_eq!(sets.len(), 2);
        assert!(sets.contains(&set("z,a[1-3],r[1-2]c[1-2]")));
    }

    #[test]
    fn test_nodeset_iter_size_hint() {
        for ns in SMALL_SETS {
            let ns = set(ns);
            let mut nodes = ns.iter();
            for remaining in (1..=ns.len()).rev() {
                assert_eq!(nodes.size_hint(), (remaining, Some(remaining)));
                assert!(nodes.next().is_some());
            }
            assert_eq!(nodes.size_hint(), (0, Some(0)));
            assert!(nodes.next().is_none());
            assert_eq!(nodes.size_hint(), (0, Some(0)));
        }
    }

    #[test]
    fn test_nodeset_iter_size_hint_huge() {
        let ns = set(HUGE_SET);
        let mut nodes = ns.iter();

        assert_eq!(nodes.size_hint(), (usize::MAX, None));
        assert_eq!(nodes.by_ref().take(3).count(), 3);
        assert_eq!(nodes.size_hint(), (usize::MAX - 3, None));
    }

    #[test]
    fn test_nodeset_iter_exact() {
        for ns in SMALL_SETS {
            let ns = set(ns);
            let mut nodes = ns.iter_exact().expect("the set should be countable");
            assert!(nodes.clone().eq(ns.iter()));

            for remaining in (1..=ns.len()).rev() {
                assert_eq!(nodes.len(), remaining);
                assert!(nodes.next().is_some());
            }
            assert_eq!(nodes.len(), 0);
            assert!(nodes.next().is_none());
            assert_eq!(nodes.len(), 0);
        }
    }

    #[test]
    fn test_nodeset_iter_exact_huge() {
        assert!(set(HUGE_SET).iter_exact().is_none());
    }

    #[test]
    fn test_nodeset_contains() {
        let ns = set("a[1-5,8-9],b1");
        for node in ["a1", "a5", "a8", "a9", "b1"] {
            assert!(has(&ns, node), "{node} should be in {ns}");
        }
        for node in ["a0", "a6", "a7", "a10", "b2", "c1"] {
            assert!(!has(&ns, node), "{node} should not be in {ns}");
        }
    }

    #[test]
    fn test_nodeset_contains_padded() {
        let ns = set("node[01-03],n1");
        for node in ["node01", "node03", "n1"] {
            assert!(has(&ns, node), "{node} should be in {ns}");
        }
        for node in ["node1", "node001", "n01"] {
            assert!(!has(&ns, node), "{node} should not be in {ns}");
        }
    }

    #[test]
    fn test_nodeset_contains_names_and_suffixes() {
        let ns = set("login,node[1-2]-ib,a1");
        for node in ["login", "node1-ib", "node2-ib", "a1"] {
            assert!(has(&ns, node), "{node} should be in {ns}");
        }
        for node in ["logi", "login1", "node1", "node3-ib", "node1-ib1", "a"] {
            assert!(!has(&ns, node), "{node} should not be in {ns}");
        }
    }

    #[test]
    fn test_nodeset_contains_several_ids() {
        let ns = set("r1c1,r2c2,s[1-3]p[1-4],s5p7");
        for node in ["r1c1", "r2c2", "s2p3", "s3p4", "s5p7"] {
            assert!(has(&ns, node), "{node} should be in {ns}");
        }
        for node in ["r1c2", "r2c1", "s5p4", "s2p7", "r1", "r1c1n1"] {
            assert!(!has(&ns, node), "{node} should not be in {ns}");
        }
    }

    #[test]
    fn test_nodeset_contains_unusual_names() {
        let ns = set("a1b2c3d4e[5-6],[2-3]y,1a,1-5");
        for node in ["a1b2c3d4e5", "a1b2c3d4e6", "2y", "1a", "3"] {
            assert!(has(&ns, node), "{node} should be in {ns}");
        }
        for node in ["a1b2c3d4e7", "a1b2c3d4", "4y", "2a", "6", "5-1"] {
            assert!(!has(&ns, node), "{node} should not be in {ns}");
        }
    }

    #[test]
    fn test_nodeset_contains_expressions() {
        let ns = set("node[1-2],a1,a2,1-5");
        for node in [
            "",
            "node[1-2]",
            "node[1]",
            "node[1-",
            "a1,a2",
            "a1 a2",
            "a1 & a1",
            "1-5",
            "@group",
            " a1",
            "a1 ",
        ] {
            assert!(
                is_refused(&ns, node),
                "'{node}' should not be accepted as a node name"
            );
        }
    }

    #[test]
    fn test_nodeset_contains_ranges() {
        let ns = set("a[0-9],a[0-9]7,[0-9],3-3");
        for node in ["a[0-9/2]", "0-9/2", "a[0-9]7", "3-3"] {
            assert!(
                is_refused(&ns, node),
                "'{node}' should not be accepted as a node name"
            );
        }
    }

    #[test]
    fn test_nodeset_contains_all_nodes() {
        let ns = set("a[1-3],r1c[1-2],z,[2-3]y,a1b2c3d4e[5-6],node[01-10]-ib,5-1,7");
        let other = set("a[4-6],r1c[3-4],x,[4-5]y,a1b2c3d4e[7-8],node[1-9]-ib,6-1,8");

        for node in &ns {
            assert!(has(&ns, &node), "{node} should be in {ns}");
        }
        for node in &other {
            assert!(!has(&ns, &node), "{node} should not be in {ns}");
        }
    }

    #[test]
    fn test_nodeset_affix_overflow() {
        for ns in [
            "a[3183856-3183857]184",
            "a[4294967-4294968]999",
            "a[3183856]185",
            "a3183856185",
            "9[1-2]184000000",
        ] {
            let parsed = ns.parse::<NodeSet>();
            assert!(parsed.is_err(), "{ns} should be rejected: {parsed:?}");
        }

        assert_eq!(set("a[1-2]184").to_string(), "a[1184,2184]");
        assert_eq!(set("a[3183856]184").to_string(), "a3183856184");
    }

    #[test]
    fn test_nodeset_len_huge() {
        let plane = "[0-3100000000]y[0-3100000000]";
        let planes = format!("p{plane},q{plane}");
        for nodes in [HUGE_SET, planes.as_str()] {
            let ns = set(nodes);

            assert_eq!(ns.checked_len(), None, "{nodes}");
            assert_eq!(ns.len(), usize::MAX, "{nodes}");
            assert!(matches!(
                ns.contains(nodes),
                Err(NodeSetParseError::NodeName(_))
            ));
        }

        let ns = set("x[0-400000000]y[0-400000000]");
        assert_eq!(ns.checked_len(), Some(400000001 * 400000001));
        assert_eq!(ns.len(), 400000001 * 400000001);
    }

    /// Sets of a few nodes, with and without ids
    const SMALL_SETS: [&str; 5] = [
        "a[1-5,8]",
        "r[1-2]c[1-3],r5c7",
        "a,b,c",
        "a[1-2],r1c[1-2],z",
        "",
    ];

    /// Set which has more than `usize::MAX` nodes
    const HUGE_SET: &str = "x[0-400000000]y[0-400000000]z[0-400000000]";

    fn has(ns: &NodeSet, node: &str) -> bool {
        ns.contains(node)
            .expect("the string should be the name of a node")
    }

    /// Returns whether `ns` refuses to tell if it holds `node`, as it is not
    /// the name of a node
    fn is_refused(ns: &NodeSet, node: &str) -> bool {
        matches!(ns.contains(node), Err(NodeSetParseError::NodeName(name)) if name == node)
    }

    fn set(ns: &str) -> NodeSet {
        ns.parse()
            .expect("the expression should be a valid nodeset")
    }
}
