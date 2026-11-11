//! Property tests comparing node sets with a model made of a set of names

use crate::idrange::IdRange;
use crate::{IdRangeIntervals, IdRangeList, IdRangeTree, NodeSet, NodeSetBuilder};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

/// Set operations along with their operator in nodeset expressions
const OPERATIONS: [(&str, Operation); 4] = [
    (",", Operation::Union),
    ("&", Operation::Intersection),
    ("!", Operation::Difference),
    ("^", Operation::SymmetricDifference),
];

/// A set operation between two node sets
#[derive(Debug, Clone, Copy)]
enum Operation {
    Union,
    Intersection,
    Difference,
    SymmetricDifference,
}

impl Operation {
    /// Applies the operation to node sets
    fn apply<T>(self, a: &NodeSet<T>, b: &NodeSet<T>) -> NodeSet<T>
    where
        T: IdRange,
    {
        match self {
            Operation::Union => a.union(b),
            Operation::Intersection => a.intersection(b),
            Operation::Difference => a.difference(b),
            Operation::SymmetricDifference => a.symmetric_difference(b),
        }
    }

    /// Applies the operation to sets of names
    fn apply_to_model(self, a: &BTreeSet<String>, b: &BTreeSet<String>) -> BTreeSet<String> {
        match self {
            Operation::Union => a.union(b).cloned().collect(),
            Operation::Intersection => a.intersection(b).cloned().collect(),
            Operation::Difference => a.difference(b).cloned().collect(),
            Operation::SymmetricDifference => a.symmetric_difference(b).cloned().collect(),
        }
    }
}

/// Generates an id which is likely to be next to another generated id or to a
/// change in the number of digits, with or without zero padding
fn id() -> impl Strategy<Value = String> {
    let value = prop_oneof![
        4 => 0u32..25,
        2 => 95u32..105,
        1 => 995u32..1005,
        1 => Just(999_999_999u32),
    ];
    let pad =
        prop_oneof![3 => Just(0usize), 1 => Just(2), 1 => Just(3), 1 => Just(4), 1 => Just(10)];

    (value, pad).prop_map(|(value, pad)| format!("{value:0>pad$}"))
}

/// Generates the name of a node with one or two dimensions
fn name() -> impl Strategy<Value = String> {
    let prefix = prop_oneof![Just("a"), Just("b"), Just("node")];
    let suffix = prop_oneof![4 => Just(""), 1 => Just("-ib")];

    prop_oneof![
        3 => (prefix, id(), suffix).prop_map(|(prefix, id, suffix)| format!("{prefix}{id}{suffix}")),
        1 => (0u32..5, 0u32..5).prop_map(|(x, y)| format!("r{x}c{y}")),
        1 => (8u32..12, 0u32..3, 0u32..3).prop_map(|(x, y, z)| format!("x{x:02}y{y}z{z}")),
    ]
}

/// Generates a list of node names which may contain duplicates
fn names() -> impl Strategy<Value = Vec<String>> {
    prop::collection::vec(name(), 0..40)
}

/// Parses a list of names into a node set
fn parse<T>(names: &[String]) -> NodeSet<T>
where
    T: IdRange,
{
    names
        .join(",")
        .parse()
        .expect("generated names should be a valid nodeset")
}

/// Checks that a node set holds exactly the names of the model
fn check_same_names<T>(ns: &NodeSet<T>, model: &BTreeSet<String>) -> Result<(), TestCaseError>
where
    T: IdRange,
{
    let listed: Vec<String> = ns.iter().collect();

    let mut nodes = ns.iter();
    let mut names = Vec::new();
    while let Some(name) = nodes.next_bytes() {
        names.push(String::from_utf8_lossy(name).into_owned());
    }
    prop_assert_eq!(&names, &listed);

    prop_assert_eq!(ns.len(), model.len());
    prop_assert_eq!(listed.len(), model.len());
    prop_assert_eq!(&listed.into_iter().collect::<BTreeSet<_>>(), model);
    prop_assert_eq!(ns.is_empty(), model.is_empty());

    Ok(())
}

/// Checks that parsing names and parsing the result of their folding give the
/// same set
fn check_round_trip<T>(names: &[String]) -> Result<(), TestCaseError>
where
    T: IdRange,
{
    let model: BTreeSet<String> = names.iter().cloned().collect();

    let ns = parse::<T>(names);
    check_same_names(&ns, &model)?;

    let folded = ns.to_string();
    let reparsed = folded.parse::<NodeSet<T>>();
    prop_assert!(reparsed.is_ok(), "cannot parse {}", folded);
    let reparsed = reparsed.expect("result should have been checked");
    check_same_names(&reparsed, &model)?;
    prop_assert_eq!(reparsed.to_string(), folded);

    Ok(())
}

/// Checks that set operations give the same result as on sets of names, both
/// through methods and through operators in an expression
fn check_operations<T>(a: &[String], b: &[String]) -> Result<(), TestCaseError>
where
    T: IdRange,
{
    let (model_a, model_b): (BTreeSet<String>, BTreeSet<String>) =
        (a.iter().cloned().collect(), b.iter().cloned().collect());
    let (ns_a, ns_b) = (parse::<T>(a), parse::<T>(b));

    for (operator, operation) in OPERATIONS {
        let model = operation.apply_to_model(&model_a, &model_b);

        check_same_names(&operation.apply(&ns_a, &ns_b), &model)?;

        let expression = format!("({}) {operator} ({})", a.join(","), b.join(" "));
        let ns = expression.parse::<NodeSet<T>>();
        prop_assert!(ns.is_ok(), "cannot parse {}", expression);
        check_same_names(&ns.expect("result should have been checked"), &model)?;
    }

    Ok(())
}

/// Checks that adding names in batches, to a builder or to a set, gives the
/// same set as parsing them all at once
fn check_batches<T>(names: &[String], batch_size: usize) -> Result<(), TestCaseError>
where
    T: IdRange,
{
    let model: BTreeSet<String> = names.iter().cloned().collect();
    let expected = parse::<T>(names);

    let mut builder = NodeSetBuilder::<T>::default();
    let mut inserted = NodeSet::<T>::default();
    for (i, batch) in names.chunks(batch_size).enumerate() {
        if i % 2 == 0 {
            prop_assert!(builder.push(&batch.join(",")).is_ok());
        } else {
            builder.extend(&parse::<T>(batch));
        }
        if i % 3 == 2 {
            builder = builder.into_nodeset().into_builder();
        }

        for name in batch {
            prop_assert!(inserted.insert(name).is_ok());
        }
    }

    let built = builder.into_nodeset();
    check_same_names(&built, &model)?;
    prop_assert_eq!(built.to_string(), expected.to_string());
    prop_assert_eq!(&built, &expected);
    prop_assert_eq!(&built.clone().into_builder().into_nodeset(), &built);

    check_same_names(&inserted, &model)?;
    prop_assert_eq!(inserted.to_string(), expected.to_string());
    prop_assert_eq!(&inserted, &expected);

    Ok(())
}

/// Names of the axes of generated boxes
const AXES: [&str; 4] = ["x", "y", "z", "w"];

/// A box of nodes given by the first and last ids of its range on each axis
type NodeBox = Vec<(u32, u32)>;

/// A product of sets of ids, one per axis
type Product = Vec<BTreeSet<u32>>;

/// Generates boxes with the same number of axes which often overlap
fn boxes() -> impl Strategy<Value = Vec<NodeBox>> {
    (2usize..=4).prop_flat_map(|axes| {
        // Boxes with more axes are smaller to bound their number of nodes
        let space = [20u32, 12, 6][axes - 2];
        let range = (0..=space, 0..=space / 2).prop_map(|(start, len)| (start, start + len));
        prop::collection::vec(prop::collection::vec(range, axes), 1..7)
    })
}

/// Returns the ids on each axis of the nodes of boxes
fn nodes_of(boxes: &[NodeBox]) -> BTreeSet<Vec<u32>> {
    let mut nodes = BTreeSet::new();
    for ranges in boxes {
        let mut ids = vec![vec![]];
        for &(start, end) in ranges {
            ids = ids
                .iter()
                .flat_map(|node| (start..=end).map(move |id| [&node[..], &[id]].concat()))
                .collect();
        }
        nodes.extend(ids);
    }
    nodes
}

/// Folds nodes one by one: nodes are grouped by their id on the first axis,
/// what follows each of these ids is folded, and each distinct result is
/// given the set of first ids it follows
fn fold_nodes(nodes: &BTreeSet<Vec<u32>>) -> BTreeSet<Product> {
    if nodes.iter().all(|node| node.len() == 1) {
        return BTreeSet::from([vec![nodes.iter().map(|node| node[0]).collect()]]);
    }

    let mut following: BTreeMap<u32, BTreeSet<Vec<u32>>> = BTreeMap::new();
    for node in nodes {
        following
            .entry(node[0])
            .or_default()
            .insert(node[1..].to_vec());
    }

    let mut first_ids: BTreeMap<Product, BTreeSet<u32>> = BTreeMap::new();
    for (first, nodes) in &following {
        for product in fold_nodes(nodes) {
            first_ids.entry(product).or_default().insert(*first);
        }
    }

    first_ids
        .into_iter()
        .map(|(product, ids)| [vec![ids], product].concat())
        .collect()
}

/// Displays products of ids without padding the way node sets are folded
fn display_products(products: &BTreeSet<Product>) -> String {
    let display_ids = |ids: &BTreeSet<u32>| {
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        for &id in ids {
            match ranges.last_mut() {
                Some((_, last)) if *last + 1 == id => *last = id,
                _ => ranges.push((id, id)),
            }
        }
        let folded = ranges
            .iter()
            .map(|&(first, last)| {
                if first == last {
                    first.to_string()
                } else {
                    format!("{first}-{last}")
                }
            })
            .collect::<Vec<_>>()
            .join(",");
        if ids.len() > 1 {
            format!("[{folded}]")
        } else {
            folded
        }
    };

    // Products are ordered by their first id on each axis
    let mut products: Vec<&Product> = products.iter().collect();
    products.sort_by_key(|product| {
        product
            .iter()
            .map(|ids| ids.first().copied())
            .collect::<Vec<_>>()
    });

    products
        .iter()
        .map(|product| {
            product
                .iter()
                .zip(AXES)
                .map(|(ids, axis)| format!("{axis}{}", display_ids(ids)))
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Checks that boxes are folded as their nodes folded one by one, whether
/// they are given as boxes or as names of nodes in a random order
fn check_fold<T>(boxes: &[NodeBox], seed: u64) -> Result<(), TestCaseError>
where
    T: IdRange,
{
    let nodes = nodes_of(boxes);
    let expected = display_products(&fold_nodes(&nodes));

    let expression = boxes
        .iter()
        .map(|ranges| {
            ranges
                .iter()
                .zip(AXES)
                .map(|(&(start, end), axis)| format!("{axis}[{start}-{end}]"))
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join(",");
    let from_boxes = expression.parse::<NodeSet<T>>();
    prop_assert!(from_boxes.is_ok(), "cannot parse {}", expression);
    let from_boxes = from_boxes.expect("result should have been checked");
    prop_assert_eq!(&from_boxes.to_string(), &expected);

    let mut names: Vec<String> = nodes
        .iter()
        .map(|node| {
            node.iter()
                .zip(AXES)
                .map(|(id, axis)| format!("{axis}{id}"))
                .collect()
        })
        .collect();
    let mut state = seed | 1;
    for i in (1..names.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        names.swap(i, (state % (i as u64 + 1)) as usize);
    }
    let from_names = parse::<T>(&names);
    prop_assert_eq!(&from_names.to_string(), &expected);
    prop_assert_eq!(&from_names, &from_boxes);

    Ok(())
}

/// Returns the folded string and the list of nodes of a set of names
fn describe<T>(names: &[String]) -> (String, Vec<String>)
where
    T: IdRange,
{
    let ns = parse::<T>(names);

    (ns.to_string(), ns.iter().collect())
}

proptest! {
    #[test]
    fn folding_round_trips(names in names()) {
        check_round_trip::<IdRangeList>(&names)?;
        check_round_trip::<IdRangeTree>(&names)?;
        check_round_trip::<IdRangeIntervals>(&names)?;
    }

    #[test]
    fn operations_match_model(a in names(), b in names()) {
        check_operations::<IdRangeList>(&a, &b)?;
        check_operations::<IdRangeTree>(&a, &b)?;
        check_operations::<IdRangeIntervals>(&a, &b)?;
    }

    #[test]
    fn batches_match_model(names in names(), batch_size in 1usize..8) {
        check_batches::<IdRangeList>(&names, batch_size)?;
        check_batches::<IdRangeTree>(&names, batch_size)?;
        check_batches::<IdRangeIntervals>(&names, batch_size)?;
    }

    #[test]
    fn boxes_fold_as_their_nodes(boxes in boxes(), seed in any::<u64>()) {
        check_fold::<IdRangeList>(&boxes, seed)?;
        check_fold::<IdRangeTree>(&boxes, seed)?;
        check_fold::<IdRangeIntervals>(&boxes, seed)?;
    }

    #[test]
    fn implementations_agree(names in names()) {
        let reference = describe::<IdRangeList>(&names);

        prop_assert_eq!(&describe::<IdRangeTree>(&names), &reference);
        prop_assert_eq!(&describe::<IdRangeIntervals>(&names), &reference);
    }
}
