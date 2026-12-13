use super::fold::{fold_products, fold_rows, Row};
use super::idset::IdRangeProduct;
use crate::idrange::IdRange;
use std::cmp::Ordering;

/// Products of ranges which hold the ids of a set, along with whether they
/// are the folded form of these ids
///
/// Products are folded when they hold each id once and are the same,
/// in the same order, for the same ids.
#[derive(Debug, Clone)]
pub(super) struct Products<T> {
    /// Products of ranges
    items: Vec<IdRangeProduct<T>>,
    /// Whether `items` are known to be folded
    folded: bool,
}

impl<T> Products<T> {
    /// Returns the products
    pub(super) fn as_slice(&self) -> &[IdRangeProduct<T>] {
        &self.items
    }
}

impl<T> Products<T>
where
    T: IdRange,
{
    /// Returns no product
    pub(super) fn new() -> Self {
        Self::from_unfolded(Vec::new())
    }

    /// Returns the given products, which may hold an id several times
    pub(super) fn from_unfolded(items: Vec<IdRangeProduct<T>>) -> Self {
        Self {
            folded: items.len() < 2,
            items,
        }
    }

    /// Returns the folded products of the nodes whose ids have the ranks of
    /// `rows`, one node per row
    ///
    /// `width` is the number of ids of each node. `rows` are sorted and
    /// their duplicates removed; they must not be empty.
    pub(super) fn from_rows(rows: &mut Vec<Row>, width: usize) -> Self {
        let mut products = Self {
            items: fold_rows(rows, width),
            folded: true,
        };
        products.sort();

        products
    }

    /// Adds a product
    pub(super) fn push(&mut self, product: IdRangeProduct<T>) {
        self.folded = self.items.is_empty();
        self.items.push(product);
    }

    /// Adds the products of `other`
    pub(super) fn extend(&mut self, other: &Self) {
        self.folded = if self.items.is_empty() {
            other.folded
        } else {
            self.folded && other.items.is_empty()
        };
        self.items.extend(other.items.iter().cloned());
    }

    /// Folds the products
    pub(super) fn fold(&mut self) {
        if !self.folded {
            self.items = fold_products(std::mem::take(&mut self.items));
            self.sort();
            self.folded = true;
        }
    }

    /// Sorts products by their first ids on each axis
    fn sort(&mut self) {
        self.items.sort_unstable_by(|a, b| {
            for (range, other) in a.ranges.iter().zip(&b.ranges) {
                match range.first().cmp(&other.first()) {
                    Ordering::Equal => continue,
                    ordering => return ordering,
                }
            }

            // Products which start with the same ids are ordered by all
            // their ids so that the result does not depend on their initial
            // order
            a.ranges
                .iter()
                .zip(&b.ranges)
                .map(|(range, other)| range.iter().cmp(other.iter()))
                .find(|ordering| ordering.is_ne())
                .unwrap_or(Ordering::Equal)
        });
    }
}

impl<T> PartialEq for Products<T>
where
    T: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.items == other.items
    }
}

impl<T> Eq for Products<T> where T: Eq {}
