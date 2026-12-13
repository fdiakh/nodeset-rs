use super::{
    pow10, rank_offset, CachedTranslation, IdRange, IdRangeBuilder, RankRanges, MAX_U32_PAD,
};
use std::fmt::{self, Display};

/// A 1D set of indexes stored as a sorted list of intervals
///
/// The memory used by the set and the cost of most operations depend on the
/// number of intervals of contiguous indexes rather than on the number of
/// indexes.
#[derive(Debug, Clone, PartialEq, Eq, Default, PartialOrd, Ord)]
pub struct IdRangeIntervals {
    /// Bounds of the intervals in strictly increasing order: the first index
    /// of the first interval, the index following its last one, the first
    /// index of the second interval and so on.
    bounds: Vec<u32>,
}

/// Accumulates indexes in any order to build an `IdRangeIntervals`
#[derive(Debug, Clone, Default)]
pub struct IdRangeIntervalsBuilder {
    /// Individual indexes in the order they were added
    indexes: Vec<u32>,
    /// Intervals of several indexes in the order they were added, as their
    /// first index and the index following their last one
    intervals: Vec<(u32, u32)>,
}

/// An iterator over the indexes of an `IdRangeIntervals`
#[derive(Debug, Clone)]
pub struct IdRangeIntervalsIter<'a> {
    /// Remaining intervals
    intervals: std::slice::ChunksExact<'a, u32>,
    /// Remaining indexes of the current interval
    indexes: std::ops::Range<u32>,
}

impl IdRange for IdRangeIntervals {
    type Iter<'a> = IdRangeIntervalsIter<'a>;
    type Builder = IdRangeIntervalsBuilder;

    fn new() -> Self {
        Self::default()
    }

    fn union(&self, other: &Self) -> Self {
        self.combine(other, |a, b| a || b)
    }

    fn union_with(&mut self, other: &Self) {
        let [start, end] = other.bounds[..] else {
            *self = self.union(other);
            return;
        };

        // The interval is merged with the ones it overlaps or touches: an
        // odd number of bounds before a position means that it is inside an
        // interval or right after its last index
        let mut first = self.bounds.partition_point(|&bound| bound < start);
        let mut last = self.bounds.partition_point(|&bound| bound <= end);
        let mut merged = [start, end];
        if first % 2 == 1 {
            first -= 1;
            merged[0] = self.bounds[first];
        }
        if last % 2 == 1 {
            merged[1] = self.bounds[last];
            last += 1;
        }

        self.bounds.splice(first..last, merged);
    }

    fn intersection(&self, other: &Self) -> Self {
        self.combine(other, |a, b| a && b)
    }

    fn difference(&self, other: &Self) -> Self {
        self.combine(other, |a, b| a && !b)
    }

    fn symmetric_difference(&self, other: &Self) -> Self {
        self.combine(other, |a, b| a != b)
    }

    fn is_disjoint(&self, other: &Self) -> bool {
        let (mut a, mut b) = (self.intervals(), other.intervals());
        let (mut x, mut y) = (a.next(), b.next());

        while let (Some(ia), Some(ib)) = (x, y) {
            if ia[1] <= ib[0] {
                x = a.next();
            } else if ib[1] <= ia[0] {
                y = b.next();
            } else {
                return false;
            }
        }

        true
    }

    fn is_subset(&self, other: &Self) -> bool {
        let mut b = other.intervals();
        let mut y = b.next();

        for ia in self.intervals() {
            while y.is_some_and(|ib| ib[1] <= ia[0]) {
                y = b.next();
            }
            if !y.is_some_and(|ib| ib[0] <= ia[0] && ia[1] <= ib[1]) {
                return false;
            }
        }

        true
    }

    fn contains(&self, id: u32) -> bool {
        self.bounds.partition_point(|&bound| bound <= id) % 2 == 1
    }

    fn iter(&self) -> Self::Iter<'_> {
        IdRangeIntervalsIter {
            intervals: self.intervals(),
            indexes: 0..0,
        }
    }

    fn first(&self) -> Option<u32> {
        self.bounds.first().copied()
    }

    fn last(&self) -> Option<u32> {
        self.bounds.last().map(|end| end - 1)
    }

    fn for_each_interval(&self, mut visit: impl FnMut(u32, u32)) {
        for interval in self.intervals() {
            visit(interval[0], interval[1] - 1);
        }
    }

    fn is_empty(&self) -> bool {
        self.bounds.is_empty()
    }

    fn len(&self) -> usize {
        self.intervals()
            .map(|interval| (interval[1] - interval[0]) as usize)
            .sum()
    }
}

impl Iterator for IdRangeIntervalsIter<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(index) = self.indexes.next() {
                return Some(index);
            }
            let interval = self.intervals.next()?;
            self.indexes = interval[0]..interval[1];
        }
    }
}

impl IdRangeBuilder for IdRangeIntervalsBuilder {
    type Range = IdRangeIntervals;

    fn push(&mut self, id: u32) {
        self.indexes.push(id);
    }

    fn push_range(&mut self, first: u32, last: u32) {
        if first == last {
            self.indexes.push(first);
        } else {
            self.intervals.push((first, following(last)));
        }
    }

    fn push_idrs(&mut self, ranges: impl RankRanges) {
        for (start, end, step) in ranges.rank_ranges() {
            if start == end {
                self.indexes.push(start);
            } else if step == 1 {
                self.intervals.push((start, following(end)));
            } else {
                // Inclusive ranges are much slower to iterate with a step
                self.indexes
                    .extend((start..following(end)).step_by(step as usize));
            }
        }
    }

    fn extend(&mut self, range: &Self::Range) {
        for interval in range.intervals() {
            if interval[1] - interval[0] == 1 {
                self.indexes.push(interval[0]);
            } else {
                self.intervals.push((interval[0], interval[1]));
            }
        }
    }

    fn build(mut self) -> Self::Range {
        self.indexes.sort_unstable();
        self.intervals.sort_unstable();

        let from_indexes = IdRangeIntervals {
            bounds: coalesce_indexes(&self.indexes),
        };
        if self.intervals.is_empty() {
            return from_indexes;
        }

        let from_intervals = IdRangeIntervals {
            bounds: coalesce(self.intervals.iter().copied()),
        };
        if from_indexes.is_empty() {
            return from_intervals;
        }

        from_intervals.union(&from_indexes)
    }
}

impl From<u32> for IdRangeIntervals {
    fn from(index: u32) -> Self {
        Self {
            bounds: vec![index, following(index)],
        }
    }
}

impl From<Vec<u32>> for IdRangeIntervals {
    fn from(indexes: Vec<u32>) -> Self {
        IdRangeIntervalsBuilder {
            indexes,
            intervals: Vec::new(),
        }
        .build()
    }
}

impl Display for IdRangeIntervals {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let brackets = !f.alternate() && (self.bounds.len() > 2 || self.len() > 1);
        if brackets {
            f.write_str("[")?;
        }

        let mut folded: Option<FoldedRange> = None;
        for interval in self.intervals() {
            for span in pad_spans(interval[0], interval[1]) {
                match &mut folded {
                    Some(range) if range.can_extend(&span) => range.extend(&span),
                    Some(range) => {
                        write!(f, "{range},")?;
                        *range = FoldedRange::from(span);
                    }
                    None => folded = Some(FoldedRange::from(span)),
                }
            }
        }
        if let Some(range) = folded {
            write!(f, "{range}")?;
        }

        if brackets {
            f.write_str("]")?;
        }

        Ok(())
    }
}

impl IdRangeIntervals {
    /// Returns the set of indexes that `keep` selects depending on whether
    /// they belong to `self` and to `other`
    ///
    /// `keep` must return false for indexes which belong to neither set.
    fn combine(&self, other: &Self, keep: impl Fn(bool, bool) -> bool) -> Self {
        let (a, b) = (&self.bounds[..], &other.bounds[..]);
        let mut bounds = vec![0; a.len() + b.len()];
        let (mut i, mut j, mut len) = (0, 0, 0);
        let mut kept = false;

        // An index belongs to a set when an odd number of its bounds are
        // lower than or equal to it
        while i < a.len() && j < b.len() {
            let bound = a[i].min(b[j]);
            i += usize::from(a[i] == bound);
            j += usize::from(b[j] == bound);

            // The bound is always written but it is only retained when it
            // changes whether indexes are kept
            let keeps = keep(i % 2 == 1, j % 2 == 1);
            bounds[len] = bound;
            len += usize::from(keeps != kept);
            kept = keeps;
        }
        bounds.truncate(len);

        // Past the end of a set the bounds of the other one are either all
        // retained or all dropped
        if keep(true, false) {
            bounds.extend_from_slice(&a[i..]);
        }
        if keep(false, true) {
            bounds.extend_from_slice(&b[j..]);
        }

        Self { bounds }
    }

    /// Returns the intervals as slices of their two bounds
    fn intervals(&self) -> std::slice::ChunksExact<'_, u32> {
        self.bounds.chunks_exact(2)
    }
}

/// Returns the bounds of the intervals made of sorted indexes
fn coalesce_indexes(sorted: &[u32]) -> Vec<u32> {
    let mut bounds = Vec::new();

    let Some(&first) = sorted.first() else {
        return bounds;
    };
    let (mut start, mut last) = (first, first);
    for &index in &sorted[1..] {
        if index - last > 1 {
            bounds.push(start);
            bounds.push(following(last));
            start = index;
        }
        last = index;
    }
    bounds.push(start);
    bounds.push(following(last));

    bounds
}

/// Merges intervals sorted by their first index into the bounds of disjoint
/// intervals which are not adjacent to each other
fn coalesce(mut intervals: impl Iterator<Item = (u32, u32)>) -> Vec<u32> {
    let mut bounds = Vec::new();

    let Some((mut start, mut end)) = intervals.next() else {
        return bounds;
    };
    for (next_start, next_end) in intervals {
        if next_start > end {
            bounds.push(start);
            bounds.push(end);
            start = next_start;
            end = next_end;
        } else {
            end = end.max(next_end);
        }
    }
    bounds.push(start);
    bounds.push(end);

    bounds
}

/// Returns the index which follows `index`
fn following(index: u32) -> u32 {
    index
        .checked_add(1)
        .expect("indexes should be lower than u32::MAX")
}

/// A range of ids as displayed in a folded set
#[derive(Debug, Clone, PartialEq, Eq)]
struct FoldedRange {
    /// Number of digits of the first id
    first_pad: u32,
    /// First id of the range
    first: u32,
    /// Number of digits of the last id
    last_pad: u32,
    /// Last id of the range
    last: u32,
}

impl FoldedRange {
    /// Returns whether the ids of `span` can be displayed as the end of this
    /// range
    ///
    /// `span` must hold the ids which come next in the set.
    fn can_extend(&self, span: &IdSpan) -> bool {
        let has_leading_zero = self.first_pad > 1 && self.first < pow10(self.first_pad - 1);

        !has_leading_zero
            && span.pad == self.last_pad + 1
            && span.first == self.last + 1
            && span.first == pow10(self.last_pad)
    }

    /// Moves the end of the range to the end of `span`
    fn extend(&mut self, span: &IdSpan) {
        self.last_pad = span.pad;
        self.last = span.last;
    }
}

impl From<IdSpan> for FoldedRange {
    fn from(span: IdSpan) -> Self {
        Self {
            first_pad: span.pad,
            first: span.first,
            last_pad: span.pad,
            last: span.last,
        }
    }
}

impl Display for FoldedRange {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let (first, first_pad) = (self.first, self.first_pad as usize);
        write!(f, "{first:0>first_pad$}")?;

        if (self.first_pad, self.first) != (self.last_pad, self.last) {
            let (last, last_pad) = (self.last, self.last_pad as usize);
            write!(f, "-{last:0>last_pad$}")?;
        }

        Ok(())
    }
}

/// Consecutive zero-padded ids which have the same number of digits
#[derive(Debug, Clone, PartialEq, Eq)]
struct IdSpan {
    /// Number of digits of the ids
    pad: u32,
    /// First id
    first: u32,
    /// Last id
    last: u32,
}

/// Splits the ranks from `start` to `end` excluded into spans of ids which
/// have the same number of digits
fn pad_spans(start: u32, end: u32) -> impl Iterator<Item = IdSpan> {
    let mut rank = start;

    std::iter::from_fn(move || {
        if rank >= end {
            return None;
        }

        let first = CachedTranslation::new(rank);
        let next_pad_rank = if first.pad < MAX_U32_PAD {
            rank_offset(first.pad + 1)
        } else {
            u32::MAX
        };
        let span_end = end.min(next_pad_rank);
        let span = IdSpan {
            pad: first.pad,
            first: first.id,
            last: first.id + (span_end - rank - 1),
        };
        rank = span_end;

        Some(span)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Intervals of ranks given by their first rank, last rank and step
    struct Ranks(Vec<(u32, u32, u32)>);

    impl RankRanges for Ranks {
        fn rank_ranges(&self) -> Vec<(u32, u32, u32)> {
            self.0.clone()
        }
    }

    /// Builds a set from intervals given by their first and last indexes
    fn set(intervals: &[(u32, u32)]) -> IdRangeIntervals {
        let mut builder = IdRangeIntervalsBuilder::default();
        builder.push_idrs(Ranks(
            intervals
                .iter()
                .map(|&(start, end)| (start, end, 1))
                .collect(),
        ));
        builder.build()
    }

    /// Returns the first and last indexes of the intervals of a set
    fn intervals(range: &IdRangeIntervals) -> Vec<(u32, u32)> {
        range
            .intervals()
            .map(|interval| (interval[0], interval[1] - 1))
            .collect()
    }

    #[test]
    fn test_builder() {
        assert_eq!(intervals(&set(&[])), vec![]);
        assert_eq!(intervals(&set(&[(10, 12), (0, 2)])), vec![(0, 2), (10, 12)]);
        assert_eq!(intervals(&set(&[(0, 4), (5, 9)])), vec![(0, 9)]);
        assert_eq!(intervals(&set(&[(0, 6), (4, 9)])), vec![(0, 9)]);
        assert_eq!(intervals(&set(&[(0, 9), (2, 3)])), vec![(0, 9)]);
        assert_eq!(intervals(&set(&[(3, 3), (3, 3)])), vec![(3, 3)]);
        assert_eq!(intervals(&set(&[(9, 9), (4, 8), (3, 3)])), vec![(3, 9)]);
        assert_eq!(
            intervals(&set(&[(9, 9), (5, 6), (0, 0)])),
            vec![(0, 0), (5, 6), (9, 9)]
        );
    }

    #[test]
    fn test_builder_step() {
        let mut builder = IdRangeIntervalsBuilder::default();
        builder.push_idrs(Ranks(vec![(0, 5, 2), (10, 12, 1)]));
        assert_eq!(
            intervals(&builder.build()),
            vec![(0, 0), (2, 2), (4, 4), (10, 12)]
        );
    }

    #[test]
    fn test_builder_extend() {
        let mut builder = IdRangeIntervalsBuilder::default();
        builder.extend(&set(&[(5, 9), (20, 20)]));
        builder.extend(&set(&[(0, 4), (21, 21)]));
        assert_eq!(intervals(&builder.build()), vec![(0, 9), (20, 21)]);
    }

    #[test]
    fn test_from() {
        assert_eq!(intervals(&IdRangeIntervals::from(7)), vec![(7, 7)]);
        assert_eq!(
            intervals(&IdRangeIntervals::from(vec![5, 1, 2, 5, 3, 9])),
            vec![(1, 3), (5, 5), (9, 9)]
        );
    }

    #[test]
    fn test_operations() {
        let a = set(&[(0, 9), (20, 29)]);
        let b = set(&[(5, 24)]);

        assert_eq!(intervals(&a.union(&b)), vec![(0, 29)]);
        assert_eq!(intervals(&a.intersection(&b)), vec![(5, 9), (20, 24)]);
        assert_eq!(intervals(&a.difference(&b)), vec![(0, 4), (25, 29)]);
        assert_eq!(intervals(&b.difference(&a)), vec![(10, 19)]);
        assert_eq!(
            intervals(&a.symmetric_difference(&b)),
            vec![(0, 4), (10, 19), (25, 29)]
        );
    }

    #[test]
    fn test_operations_empty() {
        let a = set(&[(0, 9), (20, 29)]);
        let empty = IdRangeIntervals::new();

        assert_eq!(a.union(&empty), a);
        assert_eq!(empty.union(&a), a);
        assert_eq!(a.intersection(&empty), empty);
        assert_eq!(a.difference(&empty), a);
        assert_eq!(empty.difference(&a), empty);
        assert_eq!(a.symmetric_difference(&empty), a);
        assert_eq!(empty.union(&empty), empty);
    }

    #[test]
    fn test_operations_identical() {
        let a = set(&[(0, 9), (20, 29)]);
        let empty = IdRangeIntervals::new();

        assert_eq!(a.union(&a), a);
        assert_eq!(a.intersection(&a), a);
        assert_eq!(a.difference(&a), empty);
        assert_eq!(a.symmetric_difference(&a), empty);
    }

    #[test]
    fn test_operations_touching_and_nested() {
        let low = set(&[(0, 4)]);
        let high = set(&[(5, 9)]);
        let all = set(&[(0, 9)]);
        let inner = set(&[(3, 5)]);

        assert_eq!(low.union(&high), all);
        assert!(low.intersection(&high).is_empty());
        assert_eq!(low.symmetric_difference(&high), all);
        assert_eq!(intervals(&all.difference(&inner)), vec![(0, 2), (6, 9)]);
        assert_eq!(all.intersection(&inner), inner);
        assert_eq!(all.union(&inner), all);
    }

    #[test]
    fn test_union_with() {
        let a = set(&[(0, 4), (10, 14)]);

        for (added, expected) in [
            ((7, 7), vec![(0, 4), (7, 7), (10, 14)]),
            ((20, 22), vec![(0, 4), (10, 14), (20, 22)]),
            ((5, 5), vec![(0, 5), (10, 14)]),
            ((9, 9), vec![(0, 4), (9, 14)]),
            ((15, 16), vec![(0, 4), (10, 16)]),
            ((5, 9), vec![(0, 14)]),
            ((2, 3), vec![(0, 4), (10, 14)]),
            ((3, 12), vec![(0, 14)]),
            ((0, 30), vec![(0, 30)]),
        ] {
            let mut range = a.clone();
            range.union_with(&set(&[added]));
            assert_eq!(intervals(&range), expected);
        }

        let mut range = IdRangeIntervals::new();
        range.union_with(&set(&[(3, 3)]));
        range.union_with(&set(&[(0, 1), (5, 6)]));
        range.union_with(&IdRangeIntervals::new());
        assert_eq!(intervals(&range), vec![(0, 1), (3, 3), (5, 6)]);
    }

    #[test]
    fn test_predicates() {
        let a = set(&[(0, 9), (20, 29)]);

        assert!(a.is_disjoint(&set(&[(10, 19), (30, 30)])));
        assert!(!a.is_disjoint(&set(&[(10, 20)])));
        assert!(a.is_disjoint(&IdRangeIntervals::new()));

        assert!(set(&[(2, 3), (20, 29)]).is_subset(&a));
        assert!(a.is_subset(&a));
        assert!(IdRangeIntervals::new().is_subset(&a));
        assert!(!set(&[(8, 10)]).is_subset(&a));
        assert!(!set(&[(9, 20)]).is_subset(&a));
        assert!(!a.is_subset(&IdRangeIntervals::new()));
    }

    #[test]
    fn test_accessors() {
        let a = set(&[(3, 5), (20, 21)]);

        assert_eq!(a.iter().collect::<Vec<_>>(), vec![3, 4, 5, 20, 21]);
        assert_eq!(a.len(), 5);
        assert_eq!(a.first(), Some(3));
        assert_eq!(a.last(), Some(21));
        assert!(!a.is_empty());
        for (id, expected) in [(2, false), (3, true), (5, true), (6, false), (21, true)] {
            assert_eq!(a.contains(id), expected);
        }

        let empty = IdRangeIntervals::new();
        assert_eq!(empty.first(), None);
        assert_eq!(empty.last(), None);
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
        assert!(!empty.contains(0));
    }
}
