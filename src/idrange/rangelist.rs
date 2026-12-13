use super::{CachedTranslation, IdRange, IdRangeBuilder, IdRangeStep, RankRanges};

use std::cmp::Ordering;
use std::fmt::{self, Display};
use std::iter;

/// A 1D set of indexes stored in a Vec
#[derive(Debug, Clone, PartialEq, Eq, Default, PartialOrd, Ord)]
pub struct IdRangeList {
    /// Indexes in increasing order without duplicates
    indexes: Vec<u32>,
}

/// Accumulates indexes in any order to build an `IdRangeList`
#[derive(Debug, Clone, Default)]
pub struct IdRangeListBuilder {
    /// Indexes in the order they were added
    indexes: Vec<u32>,
}

impl IdRange for IdRangeList {
    type Iter<'a> = std::iter::Copied<std::slice::Iter<'a, u32>>;
    type Builder = IdRangeListBuilder;

    fn new() -> Self {
        Self::default()
    }

    fn union(&self, other: &Self) -> Self {
        self.combine(other, |a, b| a || b)
    }

    fn union_with(&mut self, other: &Self) {
        if let [index] = other.indexes[..] {
            if let Err(pos) = self.indexes.binary_search(&index) {
                self.indexes.insert(pos, index);
            }
        } else {
            *self = self.union(other);
        }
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
        let (mut a, mut b) = (&self.indexes[..], &other.indexes[..]);

        while let (Some(x), Some(y)) = (a.first(), b.first()) {
            match x.cmp(y) {
                Ordering::Less => a = &a[exponential_search_idx(a, y)..],
                Ordering::Greater => b = &b[exponential_search_idx(b, x)..],
                Ordering::Equal => return false,
            }
        }

        true
    }

    fn is_subset(&self, other: &Self) -> bool {
        let mut candidates = &other.indexes[..];

        for index in &self.indexes {
            match exponential_search(candidates, index) {
                Ok(pos) => candidates = &candidates[pos + 1..],
                Err(_) => return false,
            }
        }

        true
    }

    fn contains(&self, id: u32) -> bool {
        self.indexes.binary_search(&id).is_ok()
    }

    fn iter(&self) -> Self::Iter<'_> {
        self.indexes.iter().copied()
    }

    fn first(&self) -> Option<u32> {
        self.indexes.first().copied()
    }

    fn last(&self) -> Option<u32> {
        self.indexes.last().copied()
    }

    fn is_empty(&self) -> bool {
        self.indexes.is_empty()
    }

    fn len(&self) -> usize {
        self.indexes.len()
    }
}

impl IdRangeBuilder for IdRangeListBuilder {
    type Range = IdRangeList;

    fn push(&mut self, id: u32) {
        self.indexes.push(id);
    }

    fn push_range(&mut self, first: u32, last: u32) {
        self.indexes.extend(first..=last);
    }

    fn push_idrs(&mut self, ranges: impl RankRanges) {
        for (start, end, step) in ranges.rank_ranges() {
            if end != u32::MAX {
                self.indexes.extend((start..end + 1).step_by(step as usize));
            } else {
                // For some reason extending using an iterator built with ..= is
                // much slower so we only use it for u32::MAX
                self.indexes
                    .extend((start..=u32::MAX).step_by(step as usize));
            }
        }
    }

    fn extend(&mut self, range: &Self::Range) {
        self.indexes.extend_from_slice(&range.indexes);
    }

    fn build(mut self) -> Self::Range {
        self.indexes.sort_unstable();
        self.indexes.dedup();

        IdRangeList {
            indexes: self.indexes,
        }
    }
}

impl From<u32> for IdRangeList {
    fn from(index: u32) -> IdRangeList {
        IdRangeList {
            indexes: vec![index],
        }
    }
}

impl From<Vec<u32>> for IdRangeList {
    fn from(indexes: Vec<u32>) -> IdRangeList {
        IdRangeListBuilder { indexes }.build()
    }
}

impl From<IdRangeStep> for IdRangeList {
    fn from(idrs: IdRangeStep) -> IdRangeList {
        let mut builder = IdRangeListBuilder::default();
        builder.push_idrs(idrs);
        builder.build()
    }
}

impl Display for IdRangeList {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if self.is_empty() {
            return fmt::Result::Ok(());
        }

        if self.len() == 1 {
            return f.write_str(&CachedTranslation::new(self.indexes[0]).to_string());
        }

        let ranges = super::fold_into_ranges(
            self.indexes
                .iter()
                .chain(iter::once(&self.indexes[self.indexes.len() - 1])),
            self.indexes[0],
        );

        if f.alternate() {
            write!(f, "{}", ranges)
        } else {
            write!(f, "[{}]", ranges)
        }
    }
}

impl IdRangeList {
    /// Returns the set of indexes that `keep` selects depending on whether
    /// they belong to `self` and to `other`
    fn combine(&self, other: &Self, keep: impl Fn(bool, bool) -> bool) -> Self {
        let (keep_self, keep_other, keep_both) =
            (keep(true, false), keep(false, true), keep(true, true));
        let (mut a, mut b) = (&self.indexes[..], &other.indexes[..]);
        let mut indexes = Vec::with_capacity(match (keep_self, keep_other) {
            (true, true) => a.len() + b.len(),
            (true, false) => a.len(),
            (false, true) => b.len(),
            (false, false) => 0,
        });

        while let (Some(&x), Some(&y)) = (a.first(), b.first()) {
            match x.cmp(&y) {
                Ordering::Less => a = take_lower(a, y, keep_self, &mut indexes),
                Ordering::Greater => b = take_lower(b, x, keep_other, &mut indexes),
                Ordering::Equal => {
                    if keep_both {
                        if indexes.capacity() == 0 {
                            indexes.reserve(a.len().min(b.len()));
                        }
                        indexes.push(x);
                    }
                    a = &a[1..];
                    b = &b[1..];
                }
            }
        }
        if keep_self {
            indexes.extend_from_slice(a);
        }
        if keep_other {
            indexes.extend_from_slice(b);
        }

        Self { indexes }
    }
}

/// Removes from the front of `sorted` the indexes which are lower than
/// `bound` and appends them to `kept` if `keep` is true
///
/// The first index of `sorted` must be lower than `bound`. Returns the
/// remaining indexes.
#[inline]
fn take_lower<'a>(sorted: &'a [u32], bound: u32, keep: bool, kept: &mut Vec<u32>) -> &'a [u32] {
    // Searching is only worth it when more than one index is lower
    if sorted.get(1).is_none_or(|&second| second >= bound) {
        if keep {
            kept.push(sorted[0]);
        }
        return &sorted[1..];
    }

    let (lower, rest) = sorted.split_at(exponential_search_idx(sorted, &bound));
    if keep {
        kept.extend_from_slice(lower);
    }

    rest
}

fn exponential_search_idx<T>(v: &[T], x: &T) -> usize
where
    T: Ord,
{
    match exponential_search(v, x) {
        Ok(r) => r,
        Err(r) => r,
    }
}

fn exponential_search<T>(v: &[T], x: &T) -> Result<usize, usize>
where
    T: Ord,
{
    let mut i: usize = 1;
    while i <= v.len() {
        if v[i - 1] == *x {
            return Ok(i - 1);
        }
        if v[i - 1] > *x {
            break;
        }
        i *= 2;
    }

    match v[i / 2..std::cmp::min(i - 1, v.len())].binary_search(x) {
        Ok(result) => Ok(result + i / 2),
        Err(result) => Err(result + i / 2),
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    #[test]
    fn test_exponential_search() {
        assert_eq!(exponential_search(&[], &0), Err(0));
        assert_eq!(exponential_search(&[1, 2, 4, 7], &4), Ok(2));
        assert_eq!(exponential_search(&[1, 2, 4, 7], &0), Err(0));
        assert_eq!(exponential_search(&[1, 2, 4, 7], &8), Err(4));
    }

    fn validate_rangelist_union_result(a: Vec<u32>, b: Vec<u32>, c: Vec<u32>) {
        let rl1 = IdRangeList::from(a);
        let rl2 = IdRangeList::from(b);

        assert_eq!(rl1.union(&rl2).indexes, c);
    }

    fn validate_rangelist_symdiff_result(a: Vec<u32>, b: Vec<u32>, c: Vec<u32>) {
        let rl1 = IdRangeList::from(a);
        let rl2 = IdRangeList::from(b);

        assert_eq!(rl1.symmetric_difference(&rl2).indexes, c);
    }

    fn validate_rangelist_intersection_result(a: Vec<u32>, b: Vec<u32>, c: Vec<u32>) {
        let rl1 = IdRangeList::from(a);
        let rl2 = IdRangeList::from(b);

        assert_eq!(rl1.intersection(&rl2).indexes, c);
    }

    #[test]
    fn rangelist_union() {
        validate_rangelist_union_result(vec![0, 4, 9], vec![1, 2, 5, 7], vec![0, 1, 2, 4, 5, 7, 9]);
        validate_rangelist_union_result(vec![], vec![1, 2, 5, 7], vec![1, 2, 5, 7]);
        validate_rangelist_union_result(vec![0, 4, 9], vec![], vec![0, 4, 9]);
        validate_rangelist_union_result(vec![0, 4, 9], vec![10, 11, 12], vec![0, 4, 9, 10, 11, 12]);
    }

    #[test]
    fn rangelist_symdiff() {
        validate_rangelist_symdiff_result(
            vec![0, 2, 4, 7, 9],
            vec![1, 2, 5, 7],
            vec![0, 1, 4, 5, 9],
        );
        validate_rangelist_symdiff_result(vec![], vec![1, 2, 5, 7], vec![1, 2, 5, 7]);
        validate_rangelist_symdiff_result(vec![0, 4, 9], vec![], vec![0, 4, 9]);
        validate_rangelist_symdiff_result(
            vec![0, 4, 9],
            vec![10, 11, 12],
            vec![0, 4, 9, 10, 11, 12],
        );
    }

    #[test]
    fn rangelist_intersection() {
        validate_rangelist_intersection_result(vec![0, 4, 9], vec![1, 2, 5, 7], vec![]);
        validate_rangelist_intersection_result(vec![], vec![1, 2, 5, 7], vec![]);
        validate_rangelist_intersection_result(vec![0, 4, 9], vec![], vec![]);
        validate_rangelist_intersection_result(
            vec![0, 4, 9, 7, 12, 34, 35],
            vec![4, 11, 12, 37],
            vec![4, 12],
        );
        validate_rangelist_intersection_result(
            vec![4, 11, 12, 37],
            vec![0, 4, 9, 7, 12, 34, 35],
            vec![4, 12],
        );
    }

    #[test]
    fn rangelist_difference() {
        let rl1 = IdRangeList::from(vec![1, 2, 3]);

        let mut rl2 = IdRangeList::from(vec![1, 3]);
        assert_eq!(rl1.difference(&rl2).indexes, vec![2]);

        rl2 = IdRangeList::from(vec![]);
        assert_eq!(rl1.difference(&rl2).indexes, vec![1, 2, 3]);
        assert_eq!(rl2.difference(&rl1).indexes, vec![]);
        rl2 = IdRangeList::from(vec![4, 5, 6]);
        assert_eq!(rl1.difference(&rl2).indexes, vec![1, 2, 3]);
        assert_eq!(rl1.difference(&rl1).indexes, vec![]);
    }
}
