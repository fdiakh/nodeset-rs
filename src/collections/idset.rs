use crate::idrange::{IdRange, IdRangeBuilder, RankRanges};
use itertools::Itertools;
use log::trace;
use std::fmt::{self, Debug, Display};

use super::nodeset::NodeSetDimensions;

/// A product of IdRanges over multiple dimensions
#[derive(Debug, Clone, Eq, PartialEq, Default)]
pub struct IdRangeProduct<T> {
    pub(crate) ranges: Vec<T>,
}

#[derive(Debug, Clone)]
struct IdRangeProductIter<'a, T>
where
    T: IdRange,
{
    ranges: &'a Vec<T>,
    coords: Vec<u32>,
    iters: Vec<std::iter::Peekable<T::Iter<'a>>>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ProductCoords {
    Pair([u32; 2]),
    Triple([u32; 3]),
    Dynamic(Vec<u32>),
}

impl ProductCoords {
    pub(crate) fn iter(&self) -> ProductCoordsIter<'_> {
        ProductCoordsIter {
            coords: self,
            idx: 0,
        }
    }
}

#[derive(Debug, PartialEq)]
pub(crate) struct ProductCoordsIter<'a> {
    coords: &'a ProductCoords,
    idx: usize,
}

impl Iterator for ProductCoordsIter<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<Self::Item> {
        let idx = self.idx;
        self.idx += 1;
        match self.coords {
            ProductCoords::Pair(ref c) => c.get(idx).copied(),
            ProductCoords::Triple(ref c) => c.get(idx).copied(),
            ProductCoords::Dynamic(ref c) => c.get(idx).copied(),
        }
    }
}

impl<'a, T> Iterator for IdRangeProductIter<'a, T>
where
    T: IdRange,
{
    type Item = ProductCoords;

    fn next(&mut self) -> Option<Self::Item> {
        let coords = &mut self.coords;
        let mut refill = false;

        if let Some(coord) = self.iters.last_mut()?.next() {
            coords[self.ranges.len() - 1] = coord;
        } else {
            *self.iters.last_mut().unwrap() = self.ranges.last()?.iter().peekable();
            coords[self.ranges.len() - 1] = self.iters.last_mut()?.next().unwrap();
            refill = true;
        }

        for i in (0..self.ranges.len() - 1).rev() {
            if refill {
                self.iters[i].next();
            }

            if let Some(&coord) = self.iters[i].peek() {
                coords[i] = coord;
                refill = false
            } else {
                self.iters[i] = self.ranges[i].iter().peekable();
                coords[i] = *self.iters[i].peek().unwrap();
            }
        }

        if refill {
            None
        } else if self.ranges.len() == 2 {
            Some(ProductCoords::Pair([coords[0], coords[1]]))
        } else if self.ranges.len() == 3 {
            Some(ProductCoords::Triple([coords[0], coords[1], coords[2]]))
        } else {
            Some(ProductCoords::Dynamic(coords.clone()))
        }
    }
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

    fn iter_products(&'a self) -> IdRangeProductIter<'a, T> {
        IdRangeProductIter {
            ranges: &self.ranges,
            coords: vec![0; self.ranges.len()],
            iters: self.ranges.iter().map(|r| r.iter().peekable()).collect(),
        }
    }

    fn len(&self) -> usize {
        self.ranges.iter().map(|r| r.len()).product()
    }

    fn num_axis(&self) -> usize {
        self.ranges.len()
    }

    /// Returns the ranges of all axes but the given one
    fn other_axes(&self, axis: usize) -> impl Iterator<Item = &T> {
        self.ranges[..axis].iter().chain(&self.ranges[axis + 1..])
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

#[derive(Debug, Eq, PartialEq, Clone, Default)]
/// A set of n-dimensional IDs
///
/// Represented internally as a list of products of ranges of ids
pub(crate) struct IdSet<T> {
    pub(crate) products: Vec<IdRangeProduct<T>>,
}

impl<T> Display for IdSet<T>
where
    T: Display,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.products.iter().join(","))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct IdSetIter<'a, T>
where
    T: IdRange,
{
    product_iter: std::slice::Iter<'a, IdRangeProduct<T>>,
    range_iter: Option<IdRangeProductIter<'a, T>>,
}

impl<'a, T> Iterator for IdSetIter<'a, T>
where
    T: IdRange,
{
    type Item = ProductCoords;
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(coords) = self.range_iter.as_mut()?.next() {
                return Some(coords);
            }
            self.range_iter = Some(self.product_iter.next()?.iter_products());
        }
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

    pub fn extend(&mut self, other: &Self) {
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
        if self.products.len() < 2 {
            return self;
        }

        // Single nodes are either equal or disjoint: there is nothing to split
        if !self.products.iter().all(|product| product.len() == 1) {
            self.split();
        }
        self.merge();

        self
    }

    /// Splits products so that no node is in two of them and that, on each
    /// axis, the ranges of products which have the same ranges on the
    /// previous axes are either equal or disjoint
    fn split(&mut self) {
        trace!("Splitting products to create common ranges");

        let mut products = std::mem::take(&mut self.products);
        products.sort_unstable_by(|a, b| a.ranges[0].cmp(&b.ranges[0]));

        // Products are only split against the ones they may share ids of the
        // first axis with: products which come after all the previous ones on
        // this axis start a new group
        let mut group: Vec<IdRangeProduct<T>> = Vec::new();
        let mut group_last = None;
        for product in products {
            if group_last < product.ranges[0].first() {
                self.split_group(&mut group);
            }
            group_last = group_last.max(product.ranges[0].last());
            group.push(product);
        }
        self.split_group(&mut group);
    }

    /// Appends to the set the result of splitting a group of products and
    /// empties the group
    fn split_group(&mut self, group: &mut Vec<IdRangeProduct<T>>) {
        if group.len() < 2 {
            self.products.append(group);
            return;
        }

        let axes: Vec<&[T]> = group.iter().map(|p| &p.ranges[..]).collect();
        split_axis(&axes, &mut Vec::new(), &mut self.products);
        group.clear();
    }

    /// Merge products with common ranges.
    fn merge(&mut self) {
        if self.products.len() < 2 {
            return;
        }
        let num_axis = self.products[0].num_axis();

        // Prioritize merging axis per axis from the last to the first
        for merge_axis in (0..num_axis).rev() {
            trace!("Merging products which only differ in axis {merge_axis}");

            // Products which only differ in the merge axis end up next to
            // each other
            self.products
                .sort_unstable_by(|a, b| a.other_axes(merge_axis).cmp(b.other_axes(merge_axis)));

            let mut merged: Vec<IdRangeProduct<T>> = Vec::with_capacity(self.products.len());
            let mut union: Option<T::Builder> = None;
            for product in std::mem::take(&mut self.products) {
                match merged.last_mut() {
                    Some(last)
                        if last
                            .other_axes(merge_axis)
                            .eq(product.other_axes(merge_axis)) =>
                    {
                        union
                            .get_or_insert_with(|| {
                                let mut builder = T::Builder::default();
                                builder.extend(&last.ranges[merge_axis]);
                                builder
                            })
                            .extend(&product.ranges[merge_axis]);
                    }
                    Some(last) => {
                        if let Some(builder) = union.take() {
                            last.ranges[merge_axis] = builder.build();
                        }
                        merged.push(product);
                    }
                    None => merged.push(product),
                }
            }
            if let (Some(builder), Some(last)) = (union, merged.last_mut()) {
                last.ranges[merge_axis] = builder.build();
            }

            self.products = merged;
        }

        self.sort();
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
            Some(IdSet { products })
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
            Some(IdSet { products })
        }
    }

    pub fn symmetric_difference(&self, other: &Self) -> Option<Self> {
        let intersection = self.intersection(other);

        let Some(intersection) = intersection else {
            let mut result = self.products.clone();
            result.extend(other.products.iter().cloned());
            return Some(IdSet { products: result });
        };

        let ns = self.difference(&intersection);
        let no = other.difference(&intersection);

        match (ns, no) {
            (Some(mut ns), Some(no)) => {
                ns.extend(&no);
                ns.fold();
                Some(ns)
            }
            (None, Some(no)) => Some(no),
            (Some(ns), None) => Some(ns),
            (_, _) => None,
        }
    }

    pub fn new() -> Self {
        IdSet {
            products: Vec::new(),
        }
    }

    pub fn iter(&self) -> IdSetIter<'_, T> {
        let mut product_iter = self.products.iter();
        let range_iter = product_iter.next().map(|p| p.iter_products());
        IdSetIter {
            product_iter,
            range_iter,
        }
    }
}

/// Splits products which have the ranges of `prefix` on their first axes
///
/// `products` holds the ranges of their following axes and must not be
/// empty. The resulting products are appended to `split`: no node is in two
/// of them and, on each axis, the ranges of products which have the same
/// ranges on the previous axes are either equal or disjoint.
fn split_axis<T>(products: &[&[T]], prefix: &mut Vec<T>, split: &mut Vec<IdRangeProduct<T>>)
where
    T: IdRange,
{
    let complete = |prefix: &[T], axes: &[T]| IdRangeProduct {
        ranges: prefix.iter().chain(axes).cloned().collect(),
    };

    if let [product] = products {
        split.push(complete(prefix, product));
        return;
    }

    // Products are merged on the last axis
    if products[0].len() == 1 {
        if products.iter().all(|product| product[0] == products[0][0]) {
            split.push(complete(prefix, products[0]));
        } else {
            let mut union = T::Builder::default();
            for product in products {
                union.extend(&product[0]);
            }
            split.push(complete(prefix, &[union.build()]));
        }
        return;
    }

    // Nothing to split on an axis where the ranges of products are either
    // equal or one after the other
    let mut sorted = products.to_vec();
    sorted.sort_unstable_by(|a, b| a[0].cmp(&b[0]));
    let mut following: Vec<&[T]> = Vec::with_capacity(products.len());
    if sorted
        .windows(2)
        .all(|pair| pair[0][0] == pair[1][0] || pair[0][0].last() < pair[1][0].first())
    {
        for same_range in sorted.chunk_by(|a, b| a[0] == b[0]) {
            following.clear();
            following.extend(same_range.iter().map(|product| &product[1..]));
            prefix.push(same_range[0][0].clone());
            split_axis(&following, prefix, split);
            prefix.pop();
        }
        return;
    }

    // Ranks from which a product starts or stops covering the axis
    let mut bounds: Vec<(u32, bool, usize)> = Vec::new();
    for (index, product) in products.iter().enumerate() {
        product[0].for_each_interval(|first, last| {
            let end = last
                .checked_add(1)
                .expect("ranks should be lower than u32::MAX");
            bounds.push((first, true, index));
            bounds.push((end, false, index));
        });
    }
    bounds.sort_unstable();

    // Products which cover the current rank, and their position in this
    // list for each product
    let mut covering: Vec<usize> = Vec::new();
    let mut positions = vec![usize::MAX; products.len()];

    let mut next = 0;
    while next < bounds.len() {
        let rank = bounds[next].0;
        while next < bounds.len() && bounds[next].0 == rank {
            let (_, starts, index) = bounds[next];
            if starts {
                positions[index] = covering.len();
                covering.push(index);
            } else {
                let position = std::mem::replace(&mut positions[index], usize::MAX);
                covering.swap_remove(position);
                if let Some(&moved) = covering.get(position) {
                    positions[moved] = position;
                }
            }
            next += 1;
        }
        if covering.is_empty() || next == bounds.len() {
            continue;
        }

        // The same products cover the axis up to the next bound
        let last = bounds[next].0 - 1;
        let mut segment = T::Builder::default();
        segment.push_idrs(RankInterval(rank, last));

        following.clear();
        following.extend(covering.iter().map(|&index| &products[index][1..]));
        prefix.push(segment.build());
        split_axis(&following, prefix, split);
        prefix.pop();
    }
}

/// An interval of ranks given by its first and last ranks
struct RankInterval(u32, u32);

impl RankRanges for RankInterval {
    fn rank_ranges(&self) -> Vec<(u32, u32, u32)> {
        vec![(self.0, self.1, 1)]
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
        IdSet {
            products: products
                .iter()
                .map(|ranges| IdRangeProduct {
                    ranges: ranges
                        .iter()
                        .map(|&(start, end)| range(start, end))
                        .collect(),
                })
                .collect(),
        }
    }

    #[test]
    fn test_split() {
        let mut split = idset(&[&[(0, 5), (0, 5)], &[(3, 9), (3, 9)]]);
        split.split();
        assert_eq!(
            split,
            idset(&[&[(0, 2), (0, 5)], &[(3, 5), (0, 9)], &[(6, 9), (3, 9)]])
        );

        let mut split = idset(&[&[(0, 5), (0, 5)], &[(3, 9), (7, 9)]]);
        split.split();
        let mut expected = idset(&[&[(0, 2), (0, 5)], &[(3, 5), (0, 5)], &[(6, 9), (7, 9)]]);
        expected.products[1].ranges[1] = range(0, 5).union(&range(7, 9));
        assert_eq!(split, expected);
    }

    #[test]
    fn test_split_common_axis() {
        let mut split = idset(&[&[(0, 6), (0, 3), (0, 1)], &[(0, 6), (2, 5), (4, 5)]]);
        split.split();
        let mut expected = idset(&[
            &[(0, 6), (0, 1), (0, 1)],
            &[(0, 6), (2, 3), (0, 1)],
            &[(0, 6), (4, 5), (4, 5)],
        ]);
        expected.products[1].ranges[2] = range(0, 1).union(&range(4, 5));
        assert_eq!(split, expected);
    }

    #[test]
    fn test_idrangeproduct_iter() {
        /* Empty rangeproduct */
        let mut idpr = IdRangeProduct::<IdRangeList> { ranges: vec![] };

        assert_eq!(
            idpr.iter_products().collect::<Vec<_>>(),
            Vec::<ProductCoords>::new()
        );

        /* 2D */
        idpr = IdRangeProduct::<IdRangeList> {
            ranges: vec![IdRangeList::from(vec![0, 1]), IdRangeList::from(vec![2, 3])],
        };

        assert_eq!(
            idpr.iter_products().collect::<Vec<_>>(),
            vec![
                ProductCoords::Pair([0, 2]),
                ProductCoords::Pair([0, 3]),
                ProductCoords::Pair([1, 2]),
                ProductCoords::Pair([1, 3])
            ]
        );

        /* 3D */
        idpr = IdRangeProduct::<IdRangeList> {
            ranges: vec![
                IdRangeList::from(vec![0, 1]),
                IdRangeList::from(vec![2, 3]),
                IdRangeList::from(vec![5, 6]),
            ],
        };

        assert_eq!(
            idpr.iter_products().collect::<Vec<_>>(),
            vec![
                ProductCoords::Triple([0, 2, 5]),
                ProductCoords::Triple([0, 2, 6]),
                ProductCoords::Triple([0, 3, 5]),
                ProductCoords::Triple([0, 3, 6]),
                ProductCoords::Triple([1, 2, 5]),
                ProductCoords::Triple([1, 2, 6]),
                ProductCoords::Triple([1, 3, 5]),
                ProductCoords::Triple([1, 3, 6])
            ]
        );

        /* ND */
        idpr = IdRangeProduct::<IdRangeList> {
            ranges: vec![
                IdRangeList::from(vec![0, 1]),
                IdRangeList::from(vec![2, 3]),
                IdRangeList::from(vec![5, 6]),
                IdRangeList::from(vec![7, 8]),
            ],
        };

        assert_eq!(
            idpr.iter_products().collect::<Vec<_>>(),
            vec![
                ProductCoords::Dynamic(vec![0, 2, 5, 7]),
                ProductCoords::Dynamic(vec![0, 2, 5, 8]),
                ProductCoords::Dynamic(vec![0, 2, 6, 7]),
                ProductCoords::Dynamic(vec![0, 2, 6, 8]),
                ProductCoords::Dynamic(vec![0, 3, 5, 7]),
                ProductCoords::Dynamic(vec![0, 3, 5, 8]),
                ProductCoords::Dynamic(vec![0, 3, 6, 7]),
                ProductCoords::Dynamic(vec![0, 3, 6, 8]),
                ProductCoords::Dynamic(vec![1, 2, 5, 7]),
                ProductCoords::Dynamic(vec![1, 2, 5, 8]),
                ProductCoords::Dynamic(vec![1, 2, 6, 7]),
                ProductCoords::Dynamic(vec![1, 2, 6, 8]),
                ProductCoords::Dynamic(vec![1, 3, 5, 7]),
                ProductCoords::Dynamic(vec![1, 3, 5, 8]),
                ProductCoords::Dynamic(vec![1, 3, 6, 7]),
                ProductCoords::Dynamic(vec![1, 3, 6, 8])
            ]
        );
    }
}
