# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.0](https://github.com/fdiakh/nodeset-rs/compare/v0.6.0...v0.7.0) - 2026-12-23

### Added

- `NodeSet::insert` to add nodes to a set in place
- `NodeSetBuilder` and `NodeSet::into_builder` to make incremental updates to a set, folding it only when needed
- `NodeSet::contains` to look up a node by its name
- the `|`, `&`, `-` and `^` operators on `&NodeSet`
- `IntoIterator` for `&NodeSet`, `Hash`, and `FromIterator` and `Extend` to compute the union of several sets
- `NodeSet::checked_len` and `NodeSet::iter_exact` for sets which may hold more than `usize::MAX` nodes
- `NodeSetIter::next_bytes` to read node names without allocating a string for each of them
- a default `cli` feature for the dependencies of the `ns` utility, which libraries can disable
- `ConfigurationError` and `RangeStepError` are exported

### Changed

- [**breaking**] `NodeSet`, `NodeSetIter`, `Parser::parse` and the methods of `Resolver` have no range type parameter, and `IdRangeList` and `IdRangeTree` are removed. Code which only references `NodeSet` compiles unchanged
- [**breaking**] the minimum supported Rust version is 1.88 instead of 1.82, and the crate uses edition 2024
- [**breaking**] `Resolver::list_groups` returns a `Result` and `Resolver::list_all_groups` yields a `Result` per source
- [**breaking**] `NodeSetParseError` has two new variants, `Nesting` and `NodeName`, and `RangeStepError` has a new `ZeroStep` variant
- [**breaking**] an expression which ends with a separator or an operator, such as `a1,` or `a1 &`, is a parse error, as in ClusterShell
- [**breaking**] an expression nested in more than 32 parentheses or group definitions is a parse error
- the folded form of a multi-dimensional set is deterministic: the same nodes are always displayed and iterated the same way. The folded output can differ from previous nodeset versions
- `ns` ends gracefully when its output is closed by its reader, as in `ns list ... | head`
- the release build of `ns` is stripped to reduce binary size

### Performance

Measured with `ns` against 0.6.0:

- ids are stored as intervals: the memory of a set and the cost of its operations depend on its number of ranges, not on its number of nodes. `ns count 'node[1-100000000]'` uses 120 times less memory
- folding names given in any order is no longer quadratic: 100 000 shuffled names are folded 7 000 times faster
- folding one million names given in order is 8 times faster
- folding the union of 300 overlapping 3D sets is 20 times faster
- `ns list` writes one million nodes 2.7 times faster, and 50 times faster when they are separated by newlines
- a set of scattered ids such as `node[1-1000000/2]` holds one interval per id: the intersection of two such sets is 1.5 times slower

### Fixed

- a range with a step of zero such as `a[1-5/0]` is a parse error instead of a panic
- deeply nested parentheses and a group defined from itself are parse errors instead of stack overflows
- ids were sometimes incorrectly displayed as a consecutive range even though they had incompatible padding
- a bracketed range followed by digits which make its ids too large, such as `a[3183856-3183857]184`, is now clearly reported as a parse error
- plain node names with no ids are correctly handled in intersection operations
- `NodeSet::len` returns `usize::MAX` for a set which holds more nodes instead of overflowing, and `ns count` fails on such a set
- listing the groups of a source whose `list` command fails returns an error instead of panicking
- writing to a writer which fails, such as a closed pipe or socket, returns the error instead of panicking
- `ns groups -a` keeps printing from other sources when one source fails
- C API: fix undefined behaviour when the same nodeset is used as both operands of an operation
- C API: the functions which free accept `NULL`

## [0.6.0](https://github.com/fdiakh/nodeset-rs/compare/v0.5.0...v0.6.0) - 2025-11-09

### Added

- add a basic C API to handle nodesets

### Fixed

- remove unnecessary debug log
- make NodeSetIter pub
- replace unmaintained dependency

