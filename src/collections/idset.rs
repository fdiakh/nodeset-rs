use crate::idrange::IdRange;
use itertools::Itertools;
use std::fmt::{self, Debug, Display};

use super::fold::{fold_products, fold_rows, Row};
use super::nodeset::NodeSetDimensions;

/// A product of IdRanges over multiple dimensions
#[derive(Debug, Clone, Eq, PartialEq, Default)]
pub struct IdRangeProduct<T> {
    pub(crate) ranges: Vec<T>,
}

impl<'a, T> IdRangeProduct<T>
where
    T: IdRange,
{
    fn intersection(&'a self, other: &'a Self) -> Option<IdRangeProduct<T>> {
        let mut ranges = Vec::<T>::new();

        for (sidr, oidr) in self.ranges.iter().zip(other.ranges.iter()) {
            let rng = sidr.intersection(oidr);
            if rng.is_empty() {
                return None;
            }
            ranges.push(rng);
        }

        Some(IdRangeProduct { ranges })
    }

    fn difference(&'a self, other: &'a Self) -> Vec<IdRangeProduct<T>> {
        let mut products = vec![];

        let mut next_ranges = self.ranges.clone();
        for (i, (sidr, oidr)) in self.ranges.iter().zip(other.ranges.iter()).enumerate() {
            let rng = sidr.difference(oidr);
            if rng.is_empty() {
                continue;
            }
            if rng.len() == sidr.len() {
                return vec![self.clone()];
            }

            let mut ranges = next_ranges.clone();
            ranges[i] = rng;
            products.push(IdRangeProduct { ranges });

            next_ranges[i] = oidr.intersection(sidr);
        }

        products
    }

    fn iter(&self) -> std::slice::Iter<'_, T> {
        self.ranges.iter()
    }

    fn len(&self) -> usize {
        self.ranges.iter().map(|r| r.len()).product()
    }
}

impl<T> Display for IdRangeProduct<T>
where
    T: Display,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.ranges.iter().join(""))
    }
}

/// A set of n-dimensional IDs
///
/// Represented internally as a list of products of ranges of ids
#[derive(Debug, Clone)]
pub(crate) struct IdSet<T> {
    /// Products of ranges which hold the ids of the set
    products: Vec<IdRangeProduct<T>>,
    /// Whether `products` are known to be the folded form of the set
    folded: bool,
}

impl<T> PartialEq for IdSet<T>
where
    T: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.products == other.products
    }
}

impl<T> Eq for IdSet<T> where T: Eq {}

impl<T> Default for IdSet<T>
where
    T: IdRange,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Display for IdSet<T>
where
    T: Display,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.products.iter().join(","))
    }
}

impl<T> IdSet<T>
where
    T: IdRange,
{
    pub(crate) fn fmt_dims(&self, f: &mut fmt::Formatter, dims: &NodeSetDimensions) -> fmt::Result {
        let mut first = true;
        for p in &self.products {
            if !first {
                f.write_str(",")?;
            }
            dims.fmt_ranges(f, &p.ranges)?;

            first = false;
        }
        Ok(())
    }

    /// Returns the products of ranges which hold the ids of the set
    pub(crate) fn products(&self) -> &[IdRangeProduct<T>] {
        &self.products
    }

    /// Adds the ids of a product of ranges
    pub(crate) fn push(&mut self, product: IdRangeProduct<T>) {
        self.folded = self.products.is_empty();
        self.products.push(product);
    }

    /// Adds the ids of `other`
    pub fn extend(&mut self, other: &Self) {
        self.folded = if self.products.is_empty() {
            other.folded
        } else {
            self.folded && other.products.is_empty()
        };
        self.products.extend(other.products.iter().cloned());
    }

    pub fn len(&self) -> usize {
        self.products.iter().map(|x| x.len()).sum()
    }

    /// Folds the set into products which hold each of its nodes once
    ///
    /// The resulting products and their order only depend on the nodes of
    /// the set, not on the products they were given as.
    pub fn fold(&mut self) -> &mut Self {
        if !self.folded {
            self.products = fold_products(std::mem::take(&mut self.products));
            self.sort();
            self.folded = true;
        }

        self
    }

    /// Sorts products by their first ids on each axis
    fn sort(&mut self) {
        self.products.sort_unstable_by(|a, b| {
            for (ai, bi) in a.iter().zip(b.iter()) {
                let ai0 = ai.first();
                let bi0 = bi.first();

                match ai0.cmp(&bi0) {
                    std::cmp::Ordering::Less => return std::cmp::Ordering::Less,
                    std::cmp::Ordering::Greater => return std::cmp::Ordering::Greater,
                    _ => continue,
                }
            }

            // Products which start with the same ids are ordered by all
            // their ids so that the result does not depend on their initial
            // order
            a.iter()
                .zip(b.iter())
                .map(|(ai, bi)| ai.iter().cmp(bi.iter()))
                .find(|ordering| ordering.is_ne())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    pub fn difference(&self, other: &Self) -> Option<Self> {
        let mut products = Vec::<IdRangeProduct<T>>::new();
        for sidpr in self.products.iter() {
            let mut nidpr = vec![sidpr.clone()];
            for oidpr in other.products.iter() {
                nidpr = nidpr.iter().flat_map(|pr| pr.difference(oidpr)).collect();
            }
            products.extend(nidpr)
        }
        if products.is_empty() {
            None
        } else {
            Some(Self::from_products(products))
        }
    }

    pub fn intersection(&self, other: &Self) -> Option<Self> {
        let mut products = Vec::<IdRangeProduct<T>>::new();
        for (sidpr, oidpr) in self
            .products
            .iter()
            .cartesian_product(other.products.iter())
        {
            if let Some(idpr) = sidpr.intersection(oidpr) {
                products.push(idpr)
            }
        }
        if products.is_empty() {
            None
        } else {
            Some(Self::from_products(products))
        }
    }

    pub fn symmetric_difference(&self, other: &Self) -> Option<Self> {
        let intersection = self.intersection(other);

        let Some(intersection) = intersection else {
            let mut result = self.products.clone();
            result.extend(other.products.iter().cloned());
            return Some(Self::from_products(result));
        };

        let ns = self.difference(&intersection);
        let no = other.difference(&intersection);

        match (ns, no) {
            (Some(mut ns), Some(no)) => {
                ns.extend(&no);
                Some(ns)
            }
            (None, Some(no)) => Some(no),
            (Some(ns), None) => Some(ns),
            (_, _) => None,
        }
    }

    pub fn new() -> Self {
        Self::from_products(Vec::new())
    }

    /// Returns the folded set of the nodes whose ids have the ranks of
    /// `rows`, one node per row
    ///
    /// `width` is the number of ids of each node. `rows` are sorted and
    /// their duplicates removed; they must not be empty.
    pub(crate) fn from_rows(rows: &mut Vec<Row>, width: usize) -> Self {
        let mut set = IdSet {
            products: fold_rows(rows, width),
            folded: true,
        };
        set.sort();

        set
    }

    /// Returns the set of the ids of products of ranges
    fn from_products(products: Vec<IdRangeProduct<T>>) -> Self {
        IdSet {
            folded: products.len() < 2,
            products,
        }
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::idrange::{IdRangeList, IdRangeStep};

    /// Returns the range of ids from `start` to `end`
    fn range(start: u32, end: u32) -> IdRangeList {
        IdRangeList::from(IdRangeStep {
            start,
            end,
            step: 1,
            pad: 0,
        })
    }

    /// Returns a set made of products given by the bounds of their ranges
    fn idset(products: &[&[(u32, u32)]]) -> IdSet<IdRangeList> {
        IdSet::from_products(
            products
                .iter()
                .map(|ranges| IdRangeProduct {
                    ranges: ranges
                        .iter()
                        .map(|&(start, end)| range(start, end))
                        .collect(),
                })
                .collect(),
        )
    }

    #[test]
    fn test_fold() {
        let mut set = idset(&[&[(0, 5), (0, 5)], &[(3, 9), (3, 9)]]);
        set.fold();
        assert_eq!(
            set,
            idset(&[&[(0, 2), (0, 5)], &[(3, 5), (0, 9)], &[(6, 9), (3, 9)]])
        );

        let mut set = idset(&[&[(0, 5), (0, 5)], &[(3, 9), (7, 9)]]);
        set.fold();
        let mut expected = idset(&[&[(0, 2), (0, 5)], &[(3, 5), (0, 5)], &[(6, 9), (7, 9)]]);
        expected.products[1].ranges[1] = range(0, 5).union(&range(7, 9));
        assert_eq!(set, expected);
    }

    #[test]
    fn test_fold_common_axis() {
        let mut set = idset(&[&[(0, 6), (0, 3), (0, 1)], &[(0, 6), (2, 5), (4, 5)]]);
        set.fold();
        let mut expected = idset(&[
            &[(0, 6), (0, 1), (0, 1)],
            &[(0, 6), (2, 3), (0, 1)],
            &[(0, 6), (4, 5), (4, 5)],
        ]);
        expected.products[1].ranges[2] = range(0, 1).union(&range(4, 5));
        assert_eq!(set, expected);
    }

    #[test]
    fn test_fold_merge() {
        let mut set = idset(&[
            &[(0, 1), (0, 3)],
            &[(4, 5), (0, 3)],
            &[(2, 3), (0, 3)],
            &[(7, 7), (0, 3)],
            &[(7, 7), (4, 5)],
        ]);
        set.fold();
        assert_eq!(set, idset(&[&[(0, 5), (0, 3)], &[(7, 7), (0, 5)]]));
    }

    #[test]
    fn test_from_rows() {
        let mut rows = vec![
            [2, 7, 0, 0],
            [1, 5, 0, 0],
            [1, 6, 0, 0],
            [2, 5, 0, 0],
            [4, 5, 0, 0],
            [1, 5, 0, 0],
            [2, 6, 0, 0],
            [4, 6, 0, 0],
        ];
        let mut expected = idset(&[&[(1, 1), (5, 6)], &[(2, 2), (5, 7)]]);
        expected.products[0].ranges[0] = range(1, 1).union(&range(4, 4));
        assert_eq!(IdSet::from_rows(&mut rows, 2), expected);

        let mut rows = vec![[3, 1, 9, 0], [3, 2, 9, 0], [4, 1, 9, 0], [4, 2, 9, 0]];
        assert_eq!(
            IdSet::from_rows(&mut rows, 3),
            idset(&[&[(3, 4), (1, 2), (9, 9)]])
        );

        let mut rows = vec![[3, 1, 9, 2]];
        assert_eq!(
            IdSet::<IdRangeList>::from_rows(&mut rows, 4),
            idset(&[&[(3, 3), (1, 1), (9, 9), (2, 2)]])
        );
    }
}
