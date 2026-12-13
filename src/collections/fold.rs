//! Folding of nodes with several dimensions into products of ranges
//!
//! Nodes are folded one axis after the other. The ids of an axis are cut into
//! pieces which are followed by the same nodes on the next axes. What follows
//! each piece is folded first, which gives a set of boxes: products of ranges
//! of the next axes. Each distinct box is then given the pieces it follows,
//! which makes a box of one more axis.
//!
//! Distinct boxes are numbered so that they are compared as integers.

use super::idset::IdRangeProduct;
use crate::idrange::{IdRange, IdRangeBuilder};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Number which stands for the absence of a box
const NO_BOX: u32 = u32::MAX;

/// Position which stands for the absence of a product
const NO_PRODUCT: u32 = u32::MAX;

/// Folds products of ranges into products which hold each of their nodes once
///
/// The resulting products only depend on the nodes of `products`, not on the
/// way they are spread over them. `products` must not be empty and all of
/// them must have the same number of ranges.
pub(crate) fn fold_products<T>(mut products: Vec<IdRangeProduct<T>>) -> Vec<IdRangeProduct<T>>
where
    T: IdRange,
{
    let width = products[0].ranges.len();
    let count = u32::try_from(products.len())
        .ok()
        .filter(|&count| count != NO_PRODUCT)
        .expect("there should be less than 2^32 - 1 products");
    let positions: Vec<u32> = (0..count).collect();

    let mut folder = Folder {
        products: &products,
        boxes: Boxes::with_capacity(products.len() * width),
    };
    let mut axes: Vec<Axis> = (0..width).map(Axis::new).collect();
    let mut folded = Vec::new();
    folder.fold(&mut axes, &positions, &mut folded);

    folder.boxes.into_products(width, &folded, &mut products)
}

/// Number of ranks of a row
pub(crate) const ROW_WIDTH: usize = 4;

/// Ranks of the ids of a node, from its first id
///
/// The ranks which follow those of the ids of the node are 0.
pub(crate) type Row = [u32; ROW_WIDTH];

/// Folds nodes given by the ranks of their ids into products of ranges which
/// hold each of them once
///
/// The resulting products only depend on the nodes. `width` is the number of
/// ids of each node, which is at most `ROW_WIDTH`. `rows` are sorted and
/// their duplicates removed; they must not be empty.
pub(crate) fn fold_rows<T>(rows: &mut Vec<Row>, width: usize) -> Vec<IdRangeProduct<T>>
where
    T: IdRange,
{
    if let [row] = rows[..] {
        let ranges = row[..width].iter().map(|&rank| T::from(rank)).collect();
        return vec![IdRangeProduct { ranges }];
    }

    rows.sort_unstable();
    rows.dedup();

    let mut boxes = Boxes::with_capacity(0);
    let mut axes: Vec<Axis> = (0..width).map(Axis::new).collect();
    let mut folded = Vec::new();
    fold_sorted_rows(&mut boxes, &mut axes, rows, &mut folded);

    boxes.into_products(width, &folded, &mut [])
}

/// Folds the ranks that rows have on `axes` and appends the numbers of the
/// resulting boxes to `folded`
///
/// `rows` must be sorted without duplicates, have the same ranks before
/// `axes` and not be empty.
fn fold_sorted_rows<T>(boxes: &mut Boxes<T>, axes: &mut [Axis], rows: &[Row], folded: &mut Vec<u32>)
where
    T: IdRange,
{
    let (axis, next_axes) = axes
        .split_first_mut()
        .expect("nodes should have an id for each axis");
    let index = axis.index;

    if next_axes.is_empty() {
        boxes.begin(NO_BOX);
        for interval in rows.chunk_by(|row, next| next[index] == end(row[index])) {
            boxes.push(interval[0][index], end(interval[interval.len() - 1][index]));
        }
        folded.push(boxes.number(NO_PRODUCT));
        return;
    }

    axis.pieces.clear();
    for same_rank in rows.chunk_by(|row, next| row[index] == next[index]) {
        axis.following.clear();
        fold_sorted_rows(boxes, next_axes, same_rank, &mut axis.following);

        let start = same_rank[0][index];
        axis.pieces
            .extend(axis.following.iter().map(|&following| Piece {
                following,
                start,
                end: end(start),
                source: NO_PRODUCT,
            }));
    }

    boxes.group(&mut axis.pieces, folded);
}

/// Folds the nodes of products of ranges into boxes
struct Folder<'a, T> {
    /// Products to fold
    products: &'a [IdRangeProduct<T>],
    /// Distinct boxes of all axes
    boxes: Boxes<T>,
}

impl<T> Folder<'_, T>
where
    T: IdRange,
{
    /// Folds the ranges that the products at `positions` have on `axes` and
    /// appends the numbers of the resulting boxes to `folded`
    ///
    /// `positions` must not be empty.
    fn fold(&mut self, axes: &mut [Axis], positions: &[u32], folded: &mut Vec<u32>) {
        let (axis, next_axes) = axes
            .split_first_mut()
            .expect("products should have a range for each axis");
        let Axis {
            index,
            pieces,
            following,
            sorted,
            bounds,
            covering,
            places,
            covered,
        } = axis;

        let products = self.products;
        let range = |position: u32| &products[position as usize].ranges[*index];
        let same_range = positions
            .iter()
            .all(|&position| range(position) == range(positions[0]));

        // The axis is not cut when all products have the same range
        if same_range {
            let following = if next_axes.is_empty() {
                &[NO_BOX][..]
            } else {
                following.clear();
                self.fold(next_axes, positions, following);
                &following[..]
            };
            for &following in following {
                self.boxes.begin(following);
                range(positions[0])
                    .for_each_interval(|first, last| self.boxes.push(first, end(last)));
                folded.push(self.boxes.number(positions[0]));
            }
            return;
        }

        if next_axes.is_empty() {
            let mut union = T::Builder::default();
            for &position in positions {
                union.extend(range(position));
            }
            let union = union.build();

            self.boxes.begin(NO_BOX);
            union.for_each_interval(|first, last| self.boxes.push(first, end(last)));
            let number = self.boxes.number(NO_PRODUCT);
            self.boxes.set_range(number, union);
            folded.push(number);
            return;
        }

        pieces.clear();

        // Nor is it cut where their ranges are either equal or one after
        // the other
        sorted.clear();
        sorted.extend_from_slice(positions);
        sorted.sort_unstable_by(|&a, &b| range(a).cmp(range(b)));
        if sorted.windows(2).all(|pair| {
            let (range, next) = (range(pair[0]), range(pair[1]));
            range == next || range.last() < next.first()
        }) {
            for same_range in sorted.chunk_by(|&a, &b| range(a) == range(b)) {
                following.clear();
                self.fold(next_axes, same_range, following);
                range(same_range[0]).for_each_interval(|first, last| {
                    pieces.extend(following.iter().map(|&following| Piece {
                        following,
                        start: first,
                        end: end(last),
                        source: same_range[0],
                    }));
                });
            }
            self.boxes.group(pieces, folded);
            return;
        }

        bounds.clear();
        for (product, &position) in (0..).zip(positions) {
            range(position).for_each_interval(|first, last| {
                bounds.push((first, true, product));
                bounds.push((end(last), false, product));
            });
        }
        bounds.sort_unstable();

        covering.clear();
        places.clear();
        places.resize(positions.len(), usize::MAX);

        let mut next = 0;
        while next < bounds.len() {
            let rank = bounds[next].0;
            while next < bounds.len() && bounds[next].0 == rank {
                let (_, starts, product) = bounds[next];
                if starts {
                    places[product] = covering.len();
                    covering.push(product);
                } else {
                    let place = std::mem::replace(&mut places[product], usize::MAX);
                    covering.swap_remove(place);
                    if let Some(&moved) = covering.get(place) {
                        places[moved] = place;
                    }
                }
                next += 1;
            }
            if covering.is_empty() || next == bounds.len() {
                continue;
            }

            // The same products cover the axis up to the next bound
            covered.clear();
            covered.extend(covering.iter().map(|&product| positions[product]));
            following.clear();
            self.fold(next_axes, covered, following);
            pieces.extend(following.iter().map(|&following| Piece {
                following,
                start: rank,
                end: bounds[next].0,
                source: NO_PRODUCT,
            }));
        }

        self.boxes.group(pieces, folded);
    }
}

/// Buffers of the fold of an axis
struct Axis {
    /// Position of the axis in products
    index: usize,
    /// Pieces of the axis along with a box which follows them
    pieces: Vec<Piece>,
    /// Boxes which follow a piece
    following: Vec<u32>,
    /// Positions of products ordered by their range on the axis
    sorted: Vec<u32>,
    /// Ranks from which a product starts or stops covering the axis, with
    /// whether it starts and which of the folded products it is
    bounds: Vec<(u32, bool, usize)>,
    /// Folded products which cover a piece
    covering: Vec<usize>,
    /// Place in `covering` of each folded product
    places: Vec<usize>,
    /// Positions of the products which cover a piece
    covered: Vec<u32>,
}

impl Axis {
    /// Returns the buffers of the axis which is at `index` in products
    fn new(index: usize) -> Self {
        Self {
            index,
            pieces: Vec::new(),
            following: Vec::new(),
            sorted: Vec::new(),
            bounds: Vec::new(),
            covering: Vec::new(),
            places: Vec::new(),
            covered: Vec::new(),
        }
    }
}

/// Ids of an axis which are followed by a box on the next axes
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Piece {
    /// Number of the box
    following: u32,
    /// First id
    start: u32,
    /// Id which follows the last id
    end: u32,
    /// Position of the product whose range on the axis this piece is an
    /// interval of, when the box follows all of this range
    source: u32,
}

/// Returns the id which follows the last id of an interval
#[inline]
fn end(last: u32) -> u32 {
    last.checked_add(1)
        .expect("ranks should be lower than u32::MAX")
}

/// Distinct boxes, numbered from 0
///
/// A box is described by the number of the box which follows it on the next
/// axes, then by the intervals of ids it has on its first axis, each of them
/// as its first id and the id which follows its last one.
struct Boxes<T> {
    /// Descriptions of the boxes one after the other, followed by the
    /// description of the box which is being numbered
    descriptions: Vec<u32>,
    /// What is known of each box
    entries: Vec<Entry>,
    /// Latest box by hash of description
    by_hash: HashMap<u64, u32, BuildHasherDefault<HashAsIs>>,
    /// Range that boxes have on their first axis, for the first boxes and
    /// when it has been built
    ranges: Vec<Option<T>>,
}

/// What is known of a box besides its description
struct Entry {
    /// Position of the end of its description
    end: usize,
    /// Box before it whose description has the same hash
    same_hash: u32,
    /// Position of a product whose range on the first axis of the box is the
    /// range of the box
    source: u32,
}

impl<T> Boxes<T>
where
    T: IdRange,
{
    /// Returns an empty set of boxes with room for `capacity` boxes
    fn with_capacity(capacity: usize) -> Self {
        Self {
            descriptions: Vec::with_capacity(4 * capacity),
            entries: Vec::with_capacity(capacity),
            by_hash: HashMap::with_capacity_and_hasher(capacity, BuildHasherDefault::default()),
            ranges: Vec::new(),
        }
    }

    /// Gives each distinct box of `pieces` the pieces it follows and appends
    /// the numbers of the resulting boxes to `folded`
    ///
    /// The pieces that a box follows must not overlap.
    fn group(&mut self, pieces: &mut [Piece], folded: &mut Vec<u32>) {
        pieces.sort_unstable();

        for same_box in pieces.chunk_by(|a, b| a.following == b.following) {
            self.begin(same_box[0].following);

            let (mut start, mut end) = (same_box[0].start, same_box[0].end);
            let mut source = same_box[0].source;
            for piece in &same_box[1..] {
                if piece.start == end {
                    end = piece.end;
                } else {
                    self.push(start, end);
                    (start, end) = (piece.start, piece.end);
                }
                if piece.source != source {
                    source = NO_PRODUCT;
                }
            }
            self.push(start, end);

            folded.push(self.number(source));
        }
    }

    /// Starts the description of a box which is followed by box `following`
    fn begin(&mut self, following: u32) {
        self.descriptions.push(following);
    }

    /// Adds an interval of ids to the box which is being described
    ///
    /// Intervals must be given in increasing order and must not touch.
    fn push(&mut self, first: u32, end: u32) {
        self.descriptions.extend([first, end]);
    }

    /// Returns the number of the box which is being described
    ///
    /// `source` is the position of a product whose range on the first axis
    /// of the box is the range of the box, or `NO_PRODUCT`.
    fn number(&mut self, source: u32) -> u32 {
        let (known, description) = self
            .descriptions
            .split_at(self.entries.last().map_or(0, |entry| entry.end));
        let hash = hash(description);

        let mut candidate = self.by_hash.get(&hash).copied().unwrap_or(NO_BOX);
        while candidate != NO_BOX {
            let start = (candidate as usize)
                .checked_sub(1)
                .map_or(0, |before| self.entries[before].end);
            let entry = &self.entries[candidate as usize];
            if known[start..entry.end] == *description {
                self.descriptions.truncate(known.len());
                return candidate;
            }
            candidate = entry.same_hash;
        }

        let number = u32::try_from(self.entries.len())
            .ok()
            .filter(|&number| number != NO_BOX)
            .expect("there should be less than 2^32 - 1 boxes");
        self.entries.push(Entry {
            end: self.descriptions.len(),
            same_hash: self.by_hash.insert(hash, number).unwrap_or(NO_BOX),
            source,
        });

        number
    }

    /// Sets the range that a box has on its first axis
    fn set_range(&mut self, number: u32, range: T) {
        let number = number as usize;
        if self.ranges.len() <= number {
            self.ranges.resize_with(number + 1, || None);
        }
        self.ranges[number] = Some(range);
    }

    /// Returns the products of ranges of the boxes `folded`, which must have
    /// `width` axes
    ///
    /// `sources` are the products that the sources of boxes refer to. Their
    /// ranges are moved to the result.
    fn into_products(
        mut self,
        width: usize,
        folded: &[u32],
        sources: &mut [IdRangeProduct<T>],
    ) -> Vec<IdRangeProduct<T>> {
        // Number of products which have each box, counted when a product
        // has to be built
        let mut uses = Vec::new();

        folded
            .iter()
            .map(|&number| {
                let mut number = number as usize;
                if let Some(product) = self.source(number, width, sources) {
                    return IdRangeProduct {
                        ranges: std::mem::take(&mut product.ranges),
                    };
                }

                if uses.is_empty() {
                    uses = self.uses(width, folded);
                    self.ranges.resize_with(self.entries.len(), || None);
                }

                let mut ranges = Vec::with_capacity(width);
                for axis in 0..width {
                    let entry = &self.entries[number];
                    let description = &self.descriptions[self.start(number)..entry.end];

                    let range = &mut self.ranges[number];
                    if range.is_none() {
                        let source = sources
                            .get_mut(entry.source as usize)
                            .and_then(|product| product.ranges.get_mut(axis))
                            .filter(|source| !source.is_empty());
                        *range = Some(match source {
                            Some(source) => std::mem::replace(source, T::new()),
                            None => {
                                let mut range = T::Builder::default();
                                for interval in description[1..].chunks_exact(2) {
                                    range.push_range(interval[0], interval[1] - 1);
                                }
                                range.build()
                            }
                        });
                    }

                    uses[number] -= 1;
                    let range = if uses[number] == 0 {
                        range.take()
                    } else {
                        range.clone()
                    };
                    ranges.push(range.expect("the range of a box should be known"));
                    number = description[0] as usize;
                }

                IdRangeProduct { ranges }
            })
            .collect()
    }

    /// Returns the number of boxes of `folded` which have each box on one of
    /// their `width` axes
    fn uses(&self, width: usize, folded: &[u32]) -> Vec<u32> {
        let mut uses = vec![0; self.entries.len()];
        for &number in folded {
            let mut number = number as usize;
            for _ in 0..width {
                uses[number] += 1;
                number = self.descriptions[self.start(number)] as usize;
            }
        }

        uses
    }

    /// Returns the product of `sources` that the source of a box of `width`
    /// axes refers to, if it still has its ranges and they are the ranges of
    /// the box
    fn source<'a>(
        &self,
        number: usize,
        width: usize,
        sources: &'a mut [IdRangeProduct<T>],
    ) -> Option<&'a mut IdRangeProduct<T>> {
        let source = self.entries[number].source;
        let product = sources
            .get_mut(source as usize)
            .filter(|product| product.ranges.len() == width)?;

        let mut number = number;
        for range in &product.ranges {
            let same_range = self.entries[number].source == source || self.has_range(number, range);
            if range.is_empty() || !same_range {
                return None;
            }
            number = self.descriptions[self.start(number)] as usize;
        }

        Some(product)
    }

    /// Returns whether `range` is the range that a box has on its first axis
    fn has_range(&self, number: usize, range: &T) -> bool {
        let description = &self.descriptions[self.start(number)..self.entries[number].end];
        let mut intervals = description[1..].chunks_exact(2);
        let mut same = true;
        range.for_each_interval(|first, last| {
            same &= intervals
                .next()
                .is_some_and(|interval| interval[0] == first && interval[1] - 1 == last);
        });

        same && intervals.next().is_none()
    }

    /// Returns the position of the start of the description of a box
    fn start(&self, number: usize) -> usize {
        number
            .checked_sub(1)
            .map_or(0, |before| self.entries[before].end)
    }
}

/// Returns a hash of the description of a box
#[inline]
fn hash(description: &[u32]) -> u64 {
    let hash = description.chunks(2).fold(0u64, |hash, values| {
        let value = values
            .iter()
            .fold(0, |value, &half| (value << 32) | u64::from(half));
        (hash.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95)
    });

    // The multiplication leaves little entropy in the low bits
    hash ^ (hash >> 32)
}

/// Hasher of values which are already hashes
#[derive(Default)]
struct HashAsIs(u64);

impl Hasher for HashAsIs {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut value = [0; 8];
            value[..chunk.len()].copy_from_slice(chunk);
            self.0 ^= u64::from_le_bytes(value);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}
