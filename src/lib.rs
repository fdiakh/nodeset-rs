#![doc = include_str!("../README.md")]
mod collections;
mod idrange;

pub use collections::ConfigurationError;
pub use collections::ExactNodeSetIter;
pub(crate) use collections::IdSet;
pub use collections::NodeSet;
pub use collections::NodeSetBuilder;
pub use collections::NodeSetIter;
pub use collections::NodeSetParseError;
pub use collections::Parser;
pub use collections::Resolver;
pub use idrange::RangeStepError;
