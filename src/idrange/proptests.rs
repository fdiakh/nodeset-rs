//! Property tests comparing range implementations with a model made of a set
//! of ranks

use super::{IdRange, IdRangeBuilder, IdRangeIntervals, IdRangeList, IdRangeTree, RankRanges};
use proptest::prelude::*;
use std::collections::BTreeSet;

/// Ranks are generated below this bound so that they often collide or touch
const MAX_RANK: u32 = 300;

/// An interval of ranks given by its first rank, last rank and step
#[derive(Debug, Clone)]
struct Ranks(u32, u32, u32);

impl RankRanges for Ranks {
    fn rank_ranges(&self) -> Vec<(u32, u32, u32)> {
        vec![(self.0, self.1, self.2)]
    }
}

impl Ranks {
    /// Returns the ranks of the interval
    fn iter(&self) -> impl Iterator<Item = u32> {
        (self.0..=self.1).step_by(self.2 as usize)
    }
}

/// Generates an interval of ranks which is most often a single rank or a
/// short contiguous interval
fn ranks() -> impl Strategy<Value = Ranks> {
    prop_oneof![
        3 => (0..MAX_RANK).prop_map(|rank| Ranks(rank, rank, 1)),
        3 => (0..MAX_RANK, 0u32..20).prop_map(|(start, len)| Ranks(start, start + len, 1)),
        1 => (0..MAX_RANK, 0u32..40, 1u32..5).prop_map(|(start, len, step)| Ranks(start, start + len, step)),
    ]
}

/// Generates the intervals of ranks a set is built from
fn intervals() -> impl Strategy<Value = Vec<Ranks>> {
    prop::collection::vec(ranks(), 0..12)
}

/// Returns the set of ranks of some intervals
fn model(intervals: &[Ranks]) -> BTreeSet<u32> {
    intervals.iter().flat_map(Ranks::iter).collect()
}

/// Builds a range from intervals of ranks
fn build<T: IdRange>(intervals: &[Ranks]) -> T {
    let mut builder = T::Builder::default();
    for ranks in intervals {
        builder.push_idrs(ranks.clone());
    }
    builder.build()
}

/// Checks that a range holds exactly the ranks of the model
fn check_same_ranks<T: IdRange>(range: &T, model: &BTreeSet<u32>) -> Result<(), TestCaseError> {
    prop_assert_eq!(
        range.iter().collect::<Vec<_>>(),
        model.iter().copied().collect::<Vec<_>>()
    );
    prop_assert_eq!(range.len(), model.len());
    prop_assert_eq!(range.is_empty(), model.is_empty());
    prop_assert_eq!(range.first(), model.first().copied());
    prop_assert_eq!(range.last(), model.last().copied());
    for rank in 0..MAX_RANK + 60 {
        prop_assert_eq!(range.contains(rank), model.contains(&rank), "rank {}", rank);
    }

    Ok(())
}

/// Checks ranges built from intervals of ranks, from a list of ranks and from
/// other ranges
fn check_build<T: IdRange>(intervals: &[Ranks]) -> Result<(), TestCaseError> {
    let model = model(intervals);

    let range = build::<T>(intervals);
    check_same_ranks(&range, &model)?;

    let listed: Vec<u32> = intervals.iter().flat_map(Ranks::iter).collect();
    prop_assert_eq!(&T::from(listed), &range);

    let mut builder = T::Builder::default();
    for ranks in intervals {
        builder.extend(&build::<T>(std::slice::from_ref(ranks)));
    }
    prop_assert_eq!(&builder.build(), &range);

    Ok(())
}

/// Checks that set operations and predicates give the same result as on sets
/// of ranks
fn check_operations<T: IdRange>(a: &[Ranks], b: &[Ranks]) -> Result<(), TestCaseError> {
    let (model_a, model_b) = (model(a), model(b));
    let (range_a, range_b) = (build::<T>(a), build::<T>(b));

    check_same_ranks(
        &range_a.union(&range_b),
        &model_a.union(&model_b).copied().collect(),
    )?;
    let mut extended = range_a.clone();
    extended.union_with(&range_b);
    prop_assert_eq!(&extended, &range_a.union(&range_b));
    for ranks in b {
        let mut extended = range_a.clone();
        extended.union_with(&build::<T>(std::slice::from_ref(ranks)));
        prop_assert_eq!(
            &extended,
            &range_a.union(&build::<T>(std::slice::from_ref(ranks)))
        );
    }
    check_same_ranks(
        &range_a.intersection(&range_b),
        &model_a.intersection(&model_b).copied().collect(),
    )?;
    check_same_ranks(
        &range_a.difference(&range_b),
        &model_a.difference(&model_b).copied().collect(),
    )?;
    check_same_ranks(
        &range_a.symmetric_difference(&range_b),
        &model_a.symmetric_difference(&model_b).copied().collect(),
    )?;

    prop_assert_eq!(range_a.is_disjoint(&range_b), model_a.is_disjoint(&model_b));
    prop_assert_eq!(range_a.is_subset(&range_b), model_a.is_subset(&model_b));

    let common = range_a.intersection(&range_b);
    prop_assert!(common.is_subset(&range_a));
    prop_assert!(range_a.difference(&range_b).is_disjoint(&range_b));

    Ok(())
}

proptest! {
    #[test]
    fn built_ranges_match_model(intervals in intervals()) {
        check_build::<IdRangeList>(&intervals)?;
        check_build::<IdRangeTree>(&intervals)?;
        check_build::<IdRangeIntervals>(&intervals)?;
    }

    #[test]
    fn operations_match_model(a in intervals(), b in intervals()) {
        check_operations::<IdRangeList>(&a, &b)?;
        check_operations::<IdRangeTree>(&a, &b)?;
        check_operations::<IdRangeIntervals>(&a, &b)?;
    }
}
