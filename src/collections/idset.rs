use crate::idrange::IdRange;
use itertools::Itertools;
use std::fmt::{self, Debug, Display};

use super::fold::Row;
use super::nodeset::NodeSetDimensions;
use super::products::Products;

/// A product of IdRanges over multiple dimensions
#[derive(Debug, Clone, Eq, PartialEq, Default, Hash)]
pub struct IdRangeProduct {
    pub(crate) ranges: Vec<IdRange>,
}

impl<'a> IdRangeProduct {
    fn intersection(&'a self, other: &'a Self) -> Option<IdRangeProduct> {
        let mut ranges = Vec::new();

        for (sidr, oidr) in self.ranges.iter().zip(other.ranges.iter()) {
            let rng = sidr.intersection(oidr);
            if rng.is_empty() {
                return None;
            }
            ranges.push(rng);
        }

        Some(IdRangeProduct { ranges })
    }

    fn difference(&'a self, other: &'a Self) -> Vec<IdRangeProduct> {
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

    /// Returns the number of nodes of the product, or `None` if it is larger
    /// than `usize::MAX`
    fn checked_len(&self) -> Option<usize> {
        self.ranges
            .iter()
            .try_fold(1, |len: usize, range| len.checked_mul(range.len()))
    }

    /// Returns whether the product holds the node whose ids are `ids`, one
    /// per dimension
    fn contains(&self, ids: &[u32]) -> bool {
        self.ranges.len() == ids.len()
            && self
                .ranges
                .iter()
                .zip(ids)
                .all(|(range, id)| range.contains(*id))
    }
}

impl Display for IdRangeProduct {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.ranges.iter().join(""))
    }
}

/// A set of n-dimensional IDs
///
/// Represented internally as a list of products of ranges of ids
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct IdSet {
    /// Products of ranges which hold the ids of the set
    products: Products,
}

impl Default for IdSet {
    fn default() -> Self {
        Self::new()
    }
}

impl Display for IdSet {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.products.as_slice().iter().join(","))
    }
}

impl IdSet {
    pub(crate) fn fmt_dims(&self, f: &mut fmt::Formatter, dims: &NodeSetDimensions) -> fmt::Result {
        let mut first = true;
        for p in self.products() {
            if !first {
                f.write_str(",")?;
            }
            dims.fmt_ranges(f, &p.ranges)?;

            first = false;
        }
        Ok(())
    }

    /// Returns whether the set holds the node whose ids are `ids`, one per
    /// dimension
    pub(crate) fn contains(&self, ids: &[u32]) -> bool {
        self.products().iter().any(|product| product.contains(ids))
    }

    /// Returns the products of ranges which hold the ids of the set
    pub(crate) fn products(&self) -> &[IdRangeProduct] {
        self.products.as_slice()
    }

    /// Adds the ids of a product of ranges
    pub(crate) fn push(&mut self, product: IdRangeProduct) {
        self.products.push(product);
    }

    /// Adds the ids of `other`
    pub fn extend(&mut self, other: &Self) {
        self.products.extend(&other.products);
    }

    /// Returns the number of nodes of the set, or `None` if it is larger
    /// than `usize::MAX`
    pub fn checked_len(&self) -> Option<usize> {
        self.products().iter().try_fold(0, |len: usize, product| {
            len.checked_add(product.checked_len()?)
        })
    }

    /// Folds the set into products which hold each of its nodes once
    ///
    /// The resulting products and their order only depend on the nodes of
    /// the set, not on the products they were given as.
    pub fn fold(&mut self) -> &mut Self {
        self.products.fold();

        self
    }

    pub fn difference(&self, other: &Self) -> Option<Self> {
        let mut products = Vec::<IdRangeProduct>::new();
        for sidpr in self.products() {
            let mut nidpr = vec![sidpr.clone()];
            for oidpr in other.products() {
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
        let mut products = Vec::<IdRangeProduct>::new();
        for (sidpr, oidpr) in self.products().iter().cartesian_product(other.products()) {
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
            let mut union = self.clone();
            union.extend(other);
            return Some(union);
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
        IdSet {
            products: Products::new(),
        }
    }

    /// Returns the folded set of the nodes whose ids have the ranks of
    /// `rows`, one node per row
    ///
    /// `width` is the number of ids of each node. `rows` are sorted and
    /// their duplicates removed; they must not be empty.
    pub(crate) fn from_rows(rows: &mut Vec<Row>, width: usize) -> Self {
        IdSet {
            products: Products::from_rows(rows, width),
        }
    }

    /// Returns the set of the ids of products of ranges
    fn from_products(products: Vec<IdRangeProduct>) -> Self {
        IdSet {
            products: Products::from_unfolded(products),
        }
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::idrange::{IdRange, IdRangeBuilder};

    /// Returns the range of ids from `start` to `end`
    fn range(start: u32, end: u32) -> IdRange {
        let mut builder = IdRangeBuilder::default();
        builder.push_range(start, end);

        builder.build()
    }

    /// Returns products given by the bounds of their ranges
    fn products(products: &[&[(u32, u32)]]) -> Vec<IdRangeProduct> {
        products
            .iter()
            .map(|ranges| IdRangeProduct {
                ranges: ranges
                    .iter()
                    .map(|&(start, end)| range(start, end))
                    .collect(),
            })
            .collect()
    }

    /// Returns a set made of products given by the bounds of their ranges
    fn idset(bounds: &[&[(u32, u32)]]) -> IdSet {
        IdSet::from_products(products(bounds))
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
        let mut expected = products(&[&[(0, 2), (0, 5)], &[(3, 5), (0, 5)], &[(6, 9), (7, 9)]]);
        expected[1].ranges[1] = range(0, 5).union(&range(7, 9));
        assert_eq!(set.products(), expected);
    }

    #[test]
    fn test_fold_common_axis() {
        let mut set = idset(&[&[(0, 6), (0, 3), (0, 1)], &[(0, 6), (2, 5), (4, 5)]]);
        set.fold();
        let mut expected = products(&[
            &[(0, 6), (0, 1), (0, 1)],
            &[(0, 6), (2, 3), (0, 1)],
            &[(0, 6), (4, 5), (4, 5)],
        ]);
        expected[1].ranges[2] = range(0, 1).union(&range(4, 5));
        assert_eq!(set.products(), expected);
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
        let mut expected = products(&[&[(1, 1), (5, 6)], &[(2, 2), (5, 7)]]);
        expected[0].ranges[0] = range(1, 1).union(&range(4, 4));
        assert_eq!(IdSet::from_rows(&mut rows, 2).products(), expected);

        let mut rows = vec![[3, 1, 9, 0], [3, 2, 9, 0], [4, 1, 9, 0], [4, 2, 9, 0]];
        assert_eq!(
            IdSet::from_rows(&mut rows, 3),
            idset(&[&[(3, 4), (1, 2), (9, 9)]])
        );

        let mut rows = vec![[3, 1, 9, 2]];
        assert_eq!(
            IdSet::from_rows(&mut rows, 4),
            idset(&[&[(3, 3), (1, 1), (9, 9), (2, 2)]])
        );
    }
}
