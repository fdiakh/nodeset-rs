use super::{CachedTranslation, IdRange, IdRangeBuilder, RankRanges};
use std::collections::btree_set;
use std::collections::BTreeSet;
use std::fmt::{self, Display};

/// A 1D set of indices stored in a BTreeSet
#[derive(Debug, PartialEq, Eq, Clone, Default, PartialOrd, Ord)]
pub struct IdRangeTree {
    /// Indexes of the set
    indexes: BTreeSet<u32>,
}

/// Accumulates indexes in any order to build an `IdRangeTree`
#[derive(Debug, Clone, Default)]
pub struct IdRangeTreeBuilder {
    /// Indexes in the order they were added
    indexes: Vec<u32>,
}

impl IdRange for IdRangeTree {
    type Iter<'a> = std::iter::Copied<btree_set::Iter<'a, u32>>;
    type Builder = IdRangeTreeBuilder;

    fn new() -> Self {
        Self::default()
    }

    fn union(&self, other: &Self) -> Self {
        IdRangeTree {
            indexes: self.indexes.union(&other.indexes).copied().collect(),
        }
    }

    fn union_with(&mut self, other: &Self) {
        self.indexes.extend(&other.indexes);
    }

    fn intersection(&self, other: &Self) -> Self {
        IdRangeTree {
            indexes: self.indexes.intersection(&other.indexes).copied().collect(),
        }
    }

    fn difference(&self, other: &Self) -> Self {
        IdRangeTree {
            indexes: self.indexes.difference(&other.indexes).copied().collect(),
        }
    }

    fn symmetric_difference(&self, other: &Self) -> Self {
        IdRangeTree {
            indexes: self
                .indexes
                .symmetric_difference(&other.indexes)
                .copied()
                .collect(),
        }
    }

    fn is_disjoint(&self, other: &Self) -> bool {
        self.indexes.is_disjoint(&other.indexes)
    }

    fn is_subset(&self, other: &Self) -> bool {
        self.indexes.is_subset(&other.indexes)
    }

    fn contains(&self, id: u32) -> bool {
        self.indexes.contains(&id)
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

impl IdRangeBuilder for IdRangeTreeBuilder {
    type Range = IdRangeTree;

    fn push(&mut self, id: u32) {
        self.indexes.push(id);
    }

    fn push_range(&mut self, first: u32, last: u32) {
        self.indexes.extend(first..=last);
    }

    fn push_idrs(&mut self, ranges: impl RankRanges) {
        for (start, end, step) in ranges.rank_ranges() {
            self.indexes.extend((start..=end).step_by(step as usize));
        }
    }

    fn extend(&mut self, range: &Self::Range) {
        self.indexes.extend(&range.indexes);
    }

    fn build(self) -> Self::Range {
        IdRangeTree {
            indexes: self.indexes.into_iter().collect(),
        }
    }
}

impl From<u32> for IdRangeTree {
    fn from(index: u32) -> Self {
        IdRangeTree {
            indexes: BTreeSet::from([index]),
        }
    }
}

impl From<Vec<u32>> for IdRangeTree {
    fn from(indexes: Vec<u32>) -> Self {
        IdRangeTreeBuilder { indexes }.build()
    }
}

impl Display for IdRangeTree {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let (Some(&first), Some(last)) = (self.indexes.first(), self.indexes.last()) else {
            return fmt::Result::Ok(());
        };

        if self.len() == 1 {
            return f.write_str(&CachedTranslation::new(first).to_string());
        }

        let ranges = super::fold_into_ranges(self.indexes.iter().chain([last]), first);

        if f.alternate() {
            write!(f, "{}", ranges)
        } else {
            write!(f, "[{}]", ranges)
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    fn validate_rangetree_union_result(a: Vec<u32>, b: Vec<u32>, c: Vec<u32>) {
        let rl1 = IdRangeTree::from(a);
        let rl2 = IdRangeTree::from(b);

        assert_eq!(rl1.union(&rl2).iter().collect::<Vec<u32>>(), c);
    }

    fn validate_rangetree_symdiff_result(a: Vec<u32>, b: Vec<u32>, c: Vec<u32>) {
        let rl1 = IdRangeTree::from(a);
        let rl2 = IdRangeTree::from(b);

        assert_eq!(
            rl1.symmetric_difference(&rl2).iter().collect::<Vec<u32>>(),
            c
        );
    }

    fn validate_rangetree_intersection_result(a: Vec<u32>, b: Vec<u32>, c: Vec<u32>) {
        let rl1 = IdRangeTree::from(a);
        let rl2 = IdRangeTree::from(b);

        assert_eq!(rl1.intersection(&rl2).iter().collect::<Vec<u32>>(), c);
    }

    #[test]
    fn rangetree_union() {
        validate_rangetree_union_result(vec![0, 4, 9], vec![1, 2, 5, 7], vec![0, 1, 2, 4, 5, 7, 9]);
        validate_rangetree_union_result(vec![], vec![1, 2, 5, 7], vec![1, 2, 5, 7]);
        validate_rangetree_union_result(vec![0, 4, 9], vec![], vec![0, 4, 9]);
        validate_rangetree_union_result(vec![0, 4, 9], vec![10, 11, 12], vec![0, 4, 9, 10, 11, 12]);
    }

    #[test]
    fn rangetree_symdiff() {
        validate_rangetree_symdiff_result(
            vec![0, 2, 4, 7, 9],
            vec![1, 2, 5, 7],
            vec![0, 1, 4, 5, 9],
        );
        validate_rangetree_symdiff_result(vec![], vec![1, 2, 5, 7], vec![1, 2, 5, 7]);
        validate_rangetree_symdiff_result(vec![0, 4, 9], vec![], vec![0, 4, 9]);
        validate_rangetree_symdiff_result(
            vec![0, 4, 9],
            vec![10, 11, 12],
            vec![0, 4, 9, 10, 11, 12],
        );
    }

    #[test]
    fn rangetree_intersection() {
        validate_rangetree_intersection_result(vec![0, 4, 9], vec![1, 2, 5, 7], vec![]);
        validate_rangetree_intersection_result(vec![], vec![1, 2, 5, 7], vec![]);
        validate_rangetree_intersection_result(vec![0, 4, 9], vec![], vec![]);
        validate_rangetree_intersection_result(
            vec![0, 4, 9, 7, 12, 34, 35],
            vec![4, 11, 12, 37],
            vec![4, 12],
        );
        validate_rangetree_intersection_result(
            vec![4, 11, 12, 37],
            vec![0, 4, 9, 7, 12, 34, 35],
            vec![4, 12],
        );
    }

    #[test]
    fn rangetree_difference() {
        let rl1 = IdRangeTree::from(vec![1, 2, 3]);

        let mut rl2 = IdRangeTree::from(vec![1, 3]);
        assert_eq!(rl1.difference(&rl2).iter().collect::<Vec<u32>>(), vec![2]);

        rl2 = IdRangeTree::from(vec![]);
        assert_eq!(
            rl1.difference(&rl2).iter().collect::<Vec<u32>>(),
            vec![1, 2, 3]
        );
        assert_eq!(rl2.difference(&rl1).iter().collect::<Vec<u32>>(), vec![]);
        rl2 = IdRangeTree::from(vec![4, 5, 6]);
        assert_eq!(
            rl1.difference(&rl2).iter().collect::<Vec<u32>>(),
            vec![1, 2, 3]
        );
        assert_eq!(rl1.difference(&rl1).iter().collect::<Vec<u32>>(), vec![]);
    }
}
