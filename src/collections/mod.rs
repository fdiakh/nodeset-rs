mod config;
mod fold;
mod idset;
mod nodeset;
mod parsers;
mod products;
#[cfg(test)]
mod proptests;

pub use config::Resolver;
pub(crate) use idset::IdSet;
pub use nodeset::ConfigurationError;
pub use nodeset::ExactNodeSetIter;
pub use nodeset::NodeSet;
pub use nodeset::NodeSetBuilder;
pub use nodeset::NodeSetIter;
pub use nodeset::NodeSetParseError;
pub use parsers::Parser;
