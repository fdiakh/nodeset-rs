use criterion::{
    criterion_group, criterion_main, measurement::Measurement, BenchmarkGroup, BenchmarkId,
    Criterion,
};
use nodeset::{IdRangeIntervals, IdRangeList, IdRangeTree, NodeSet};
use std::hint::black_box;
use std::time::Duration;

fn set_group_parameters<'a, M>(group: &mut BenchmarkGroup<'a, M>)
where
    M: Measurement,
{
    group.sample_size(30);
    group.measurement_time(Duration::new(2, 0));
    group.warm_up_time(Duration::from_millis(500));
}

/// Nodeset expressions shared by most benchmarks along with their names
fn expressions() -> Vec<(&'static str, String)> {
    [
        ("single", "node1"),
        ("small_range (1K)", "node[1-1000]"),
        ("large_range (1M)", "node[1-1000000]"),
        ("padded_range (1M)", "node[0000001-1000000]"),
        ("stepped_range (500K over 1M)", "node[1-1000000/2]"),
        ("multi_dim (3d - 48K)", "r[1-100]sw[1-10]-port[1-48]"),
        (
            "multi_dim_stepped_range (4d - 69.7K)",
            "r[1-100/3]sw[1-10/2]-port[1-48/5]-vlan[2-42]",
        ),
        ("comma_list (9)", "node[1,3,5,7,11,13,17,19,23]"),
    ]
    .into_iter()
    .map(|(name, expression)| (name, expression.to_string()))
    .collect()
}

/// Lists of individual node names along with their names
fn name_lists() -> Vec<(&'static str, String)> {
    let names: Vec<String> = (0..20000).map(|i| format!("node{i}")).collect();
    let names_3d: Vec<String> = (0..8000)
        .map(|i| format!("r{}c{}n{}", i / 400, i / 10 % 40, i % 10))
        .collect();

    vec![
        ("name_list (20K)", names.join(",")),
        ("shuffled_name_list (20K)", shuffled(names).join(",")),
        ("shuffled_name_list (3d - 8K)", shuffled(names_3d).join(",")),
    ]
}

/// Unions of products which overlap along with their names
fn overlapping_products() -> Vec<(&'static str, String)> {
    let mut state = 0x9E3779B97F4A7C15u64;
    let mut random = |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % bound
    };

    let boxes: Vec<String> = (0..300)
        .map(|_| {
            ["r", "c", "n"]
                .iter()
                .map(|axis| {
                    let start = random(300);
                    format!("{axis}[{start}-{}]", start + 1 + random(40))
                })
                .collect()
        })
        .collect();

    vec![("overlapping_products (3d - 300)", boxes.join(","))]
}

/// Pairs of nodeset expressions used as operands of set operations along with
/// their names
fn operands() -> [(&'static str, &'static str, &'static str); 4] {
    [
        (
            "overlapping (10K, 10K)",
            "node[1-10000]",
            "node[5000-15000]",
        ),
        ("disjoint (10K, 10K)", "node[1-10000]", "node[20000-30000]"),
        (
            "stepped (100K, 100K)",
            "node[1-200000/2]",
            "node[1-300000/3]",
        ),
        (
            "multi_dim (3d - 8K, 8K)",
            "r[0-19]c[0-39]n[0-9]",
            "r[10-29]c[20-59]n[0-9]",
        ),
    ]
}

/// Returns the items in a random order which is the same for every run
fn shuffled<T>(mut items: Vec<T>) -> Vec<T> {
    let mut state = 0x9E3779B97F4A7C15u64;
    for i in (1..items.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        items.swap(i, (state % (i as u64 + 1)) as usize);
    }
    items
}

/// Defines a module holding the benchmarks of a range implementation
macro_rules! range_benches {
    ($module:ident, $range:ty) => {
        mod $module {
            use super::*;

            type Set = NodeSet<$range>;

            const IMPLEMENTATION: &str = stringify!($module);

            fn parse_set(expression: &str) -> Set {
                expression
                    .parse()
                    .expect("benchmark inputs should be valid nodesets")
            }

            fn bench_parse(c: &mut Criterion) {
                let mut group = c.benchmark_group("parse");
                set_group_parameters(&mut group);

                let inputs = expressions()
                    .into_iter()
                    .chain(name_lists())
                    .chain(overlapping_products());
                for (name, input) in inputs {
                    group.bench_with_input(
                        BenchmarkId::new(IMPLEMENTATION, name),
                        &input,
                        |b, s| b.iter(|| black_box(parse_set(s))),
                    );
                }

                group.finish();
            }

            fn bench_display(c: &mut Criterion) {
                let mut group = c.benchmark_group("display");
                set_group_parameters(&mut group);

                for (name, input) in expressions() {
                    let ns = parse_set(&input);
                    group.bench_with_input(BenchmarkId::new(IMPLEMENTATION, name), &ns, |b, ns| {
                        b.iter(|| black_box(ns.to_string()))
                    });
                }

                group.finish();
            }

            fn bench_operations(c: &mut Criterion) {
                let mut group = c.benchmark_group("operations");
                set_group_parameters(&mut group);

                for (name, a, b) in operands() {
                    let (ns_a, ns_b) = (parse_set(a), parse_set(b));
                    let operations: [(&str, fn(&Set, &Set) -> Set); 4] = [
                        ("union", Set::union),
                        ("intersection", Set::intersection),
                        ("difference", Set::difference),
                        ("symmetric_difference", Set::symmetric_difference),
                    ];

                    for (operation, apply) in operations {
                        group.bench_function(
                            BenchmarkId::new(format!("{IMPLEMENTATION}/{operation}"), name),
                            |b| b.iter(|| black_box(apply(&ns_a, &ns_b))),
                        );
                    }
                }

                group.finish();
            }

            fn bench_iter(c: &mut Criterion) {
                let mut group = c.benchmark_group("iter");
                set_group_parameters(&mut group);

                for (name, input) in expressions() {
                    let ns = parse_set(&input);
                    group.bench_with_input(
                        BenchmarkId::new(format!("{IMPLEMENTATION}/collect"), name),
                        &ns,
                        |b, ns| b.iter(|| black_box(ns.iter().collect::<Vec<_>>())),
                    );
                    group.bench_with_input(
                        BenchmarkId::new(format!("{IMPLEMENTATION}/visit"), name),
                        &ns,
                        |b, ns| {
                            b.iter(|| black_box(ns.iter().map(|node| node.len()).sum::<usize>()))
                        },
                    );
                    group.bench_with_input(
                        BenchmarkId::new(format!("{IMPLEMENTATION}/bytes"), name),
                        &ns,
                        |b, ns| {
                            b.iter(|| {
                                let mut nodes = ns.iter();
                                let mut len = 0;
                                while let Some(node) = nodes.next_bytes() {
                                    len += node.len();
                                }
                                black_box(len)
                            })
                        },
                    );
                }

                group.finish();
            }

            fn bench_count(c: &mut Criterion) {
                let mut group = c.benchmark_group("count");
                set_group_parameters(&mut group);

                for (name, input) in expressions() {
                    let ns = parse_set(&input);
                    group.bench_with_input(BenchmarkId::new(IMPLEMENTATION, name), &ns, |b, ns| {
                        b.iter(|| black_box(ns.len()))
                    });
                }

                group.finish();
            }

            /// Nodes are added in random order to a set which is folded each
            /// time a batch of them has been added
            fn bench_arrivals(c: &mut Criterion) {
                let mut group = c.benchmark_group("arrivals");
                set_group_parameters(&mut group);

                let arrivals = [
                    (
                        "5K nodes, 50 folds",
                        shuffled((0..5000).map(|i| format!("node{i}")).collect()),
                    ),
                    (
                        "5K nodes, 50 folds (2d)",
                        shuffled(
                            (0..5000)
                                .map(|i| format!("rack{}node{}", i / 50, i % 50))
                                .collect(),
                        ),
                    ),
                ];

                for (name, names) in &arrivals {
                    group.bench_function(
                        BenchmarkId::new(format!("{IMPLEMENTATION}/insert"), name),
                        |b| {
                            b.iter(|| {
                                let mut done = Set::default();
                                let mut folded = 0;
                                for batch in names.chunks(100) {
                                    for node in batch {
                                        done.insert(node)
                                            .expect("benchmark inputs should be valid nodesets");
                                    }
                                    folded += done.to_string().len();
                                }
                                black_box(folded)
                            })
                        },
                    );

                    group.bench_function(
                        BenchmarkId::new(format!("{IMPLEMENTATION}/builder"), name),
                        |b| {
                            b.iter(|| {
                                let mut done = Set::default();
                                let mut folded = 0;
                                for batch in names.chunks(100) {
                                    let mut builder = done.into_builder();
                                    for node in batch {
                                        builder
                                            .push(node)
                                            .expect("benchmark inputs should be valid nodesets");
                                    }
                                    done = builder.into_nodeset();
                                    folded += done.to_string().len();
                                }
                                black_box(folded)
                            })
                        },
                    );
                }

                group.finish();
            }

            pub fn bench_all(c: &mut Criterion) {
                bench_parse(c);
                bench_display(c);
                bench_operations(c);
                bench_iter(c);
                bench_count(c);
                bench_arrivals(c);
            }
        }
    };
}

range_benches!(list, IdRangeList);
range_benches!(tree, IdRangeTree);
range_benches!(intervals, IdRangeIntervals);

criterion_group!(
    benches,
    list::bench_all,
    tree::bench_all,
    intervals::bench_all
);
criterion_main!(benches);
