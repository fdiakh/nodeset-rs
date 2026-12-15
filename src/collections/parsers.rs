use super::config::Resolver;
use super::fold::{ROW_WIDTH, Row};
use crate::collections::nodeset::Dimensions;
use crate::collections::nodeset::NodeSetBuilder;
use crate::idrange::{AffixIdRangeStep, IdRangeBuilder, IdRangeOffset, IdRangeStep, SingleId};
use crate::{NodeSet, NodeSetParseError};
use auto_enums::auto_enum;
use nom::Parser as NomParser;
use nom::bytes::complete::is_a;
use nom::combinator::{cut, eof, peek};
use nom::error::ErrorKind;
use nom::error::FromExternalError;
use nom::error::ParseError;

use nom::{
    IResult,
    branch::alt,
    bytes::complete::{tag, take_while1},
    character::complete::{char, digit1, multispace0, multispace1},
    combinator::{all_consuming, map, map_res, opt, verify},
    multi::{many0, separated_list1},
    sequence::{delimited, pair, separated_pair},
};
use std::convert::TryInto;

fn is_nodeset_char(c: char) -> bool {
    is_source_char(c) || c == ':'
}

fn is_source_char(c: char) -> bool {
    char::is_alphabetic(c) || ['-', '_', '.', '/', '+'].contains(&c)
}

/// Maximum number of parentheses and group definitions an expression may be
/// nested in
pub(crate) const MAX_NESTING: usize = 32;

/// Parse strings into nodesets
#[derive(Debug, Copy, Clone, Default)]
pub struct Parser<'a> {
    /// Resolver of the groups of expressions
    resolver: Option<&'a Resolver>,
    /// Source of the groups which are given without a source
    default_source: Option<&'a str>,
    /// Number of parentheses and group definitions parsed expressions are
    /// nested in
    depth: usize,
}

impl<'a> Parser<'a> {
    /// Create a new parser from a resolver
    pub fn with_resolver(resolver: &'a Resolver, default_source: Option<&'a str>) -> Self {
        Self {
            resolver: Some(resolver),
            default_source,
            depth: 0,
        }
    }

    /// Returns a parser of the definition of a group of `source` which an
    /// expression parsed by this parser refers to
    ///
    /// Fails if there are too many levels of nesting.
    pub(crate) fn for_group(self, source: &'a str) -> Result<Self, NodeSetParseError> {
        Ok(Self {
            default_source: Some(source),
            ..self.nested()?
        })
    }

    /// Returns a parser of expressions nested in the ones this parser is for
    ///
    /// Fails if there are too many levels of nesting.
    fn nested(self) -> Result<Self, NodeSetParseError> {
        if self.depth >= MAX_NESTING {
            return Err(NodeSetParseError::Nesting);
        }

        Ok(Self {
            depth: self.depth + 1,
            ..self
        })
    }

    /// Parse a string into a nodeset
    pub fn parse(self, i: &str) -> Result<NodeSet, NodeSetParseError> {
        all_consuming(|i| self.expr(i))
            .parse(i)
            .map(|r| r.1)
            .map_err(|e| match e {
                nom::Err::Error(e) => NodeSetParseError::from(e),
                nom::Err::Failure(e) => NodeSetParseError::from(e),
                _ => panic!("unreachable"),
            })
    }

    fn expr(self, i: &str) -> IResult<&str, NodeSet, CustomError<&str>> {
        let (mut rest, _) = multispace0(i)?;
        let mut union: Option<NodeSetBuilder> = None;
        let mut op = None;
        let mut missing_op = false;

        let missing_term = loop {
            if let (Some(union), Some(',' | ' ')) = (&mut union, op)
                && let Some(after_name) = Self::add_plain_name(rest, union, false)
            {
                (rest, op) = opt(Self::op).parse(after_name)?;
                continue;
            }

            let (after_term, term) = match self.term(rest) {
                Ok(parsed) => parsed,
                Err(nom::Err::Error(_)) => {
                    let ends = rest.is_empty() || rest.starts_with(')');
                    break ends && op.is_some_and(|operator| operator != ' ');
                }
                Err(e) => return Err(e),
            };
            let (after_op, next_op) = opt(Self::op).parse(after_term)?;
            rest = after_op;

            if missing_op {
                continue;
            }
            match op {
                _ if union.is_none() => union = Some(term.into_builder()),
                None => missing_op = true,
                Some(',' | ' ') => {
                    if let Some(union) = &mut union {
                        term.add_to(union);
                    }
                }
                Some(operator) => {
                    union = union.take().map(|left| {
                        let (left, right) = (left.into_nodeset(), term.into_nodeset());
                        match operator {
                            '!' | '-' => left.difference(&right),
                            '^' => left.symmetric_difference(&right),
                            '&' => left.intersection(&right),
                            _ => unreachable!(),
                        }
                        .into()
                    });
                }
            }
            op = next_op;
        };

        if missing_op || missing_term {
            return Err(nom::Err::Error(CustomError::NodeSetError(
                NodeSetParseError::Generic(i.to_string()),
            )));
        }

        let (rest, _) = multispace0(rest)?;
        Ok((
            rest,
            union.map(NodeSetBuilder::into_nodeset).unwrap_or_default(),
        ))
    }

    /// Parses an expression which is between parentheses
    fn nested_expr(self, i: &str) -> IResult<&str, NodeSet, CustomError<&str>> {
        match self.nested() {
            Ok(parser) => parser.expr(i),
            Err(e) => Err(nom::Err::Failure(CustomError::NodeSetError(e))),
        }
    }

    fn term<'i>(self, i: &'i str) -> IResult<&'i str, Term<'i>, CustomError<&'i str>> {
        alt((
            map(Self::plain_name, Term::Names),
            map(Self::rangeset, Term::Names),
            map(Self::nodeset, Term::Names),
            map(|i| self.group(i), Term::Set),
            map(
                delimited(char('('), |i| self.nested_expr(i), char(')')),
                Term::Set,
            ),
        ))
        .parse(i)
    }

    fn op(i: &str) -> IResult<&str, char, CustomError<&str>> {
        const SPACES: &[u8] = b" \t\r\n";

        // A single separator followed by a term is the most common case
        match i.as_bytes() {
            [b',', next, ..] if !SPACES.contains(next) => return Ok((&i[1..], ',')),
            [space, next, ..]
                if SPACES.contains(space) && !SPACES.contains(next) && !b",&!^-".contains(next) =>
            {
                return Ok((&i[1..], ' '));
            }
            _ => {}
        }

        let (rest, spaces) = multispace0(i)?;
        let mut chars = rest.chars();

        match chars.next() {
            Some(op @ (',' | '&' | '!' | '^')) => {
                let (rest, _) = multispace0(chars.as_str())?;
                Ok((rest, op))
            }
            // A dash is only an operator between spaces
            Some('-') if !spaces.is_empty() => {
                match multispace1::<_, CustomError<&str>>(chars.as_str()) {
                    Ok((rest, _)) => Ok((rest, '-')),
                    Err(_) => Ok((rest, ' ')),
                }
            }
            _ if !spaces.is_empty() => Ok((rest, ' ')),
            _ => Err(nom::Err::Error(CustomError::from_error_kind(
                i,
                ErrorKind::OneOf,
            ))),
        }
    }

    /// Parses a name which has a single id and no bracket such as `node12`
    /// or `node12-ib`
    fn plain_name(i: &str) -> IResult<&str, Names<'_>, CustomError<&str>> {
        let (rest, (prefix, digits, suffix)) =
            (Self::node_component, digit1, opt(Self::node_component)).parse(i)?;

        // What follows would make it another kind of name
        if rest.starts_with(|c: char| c == '[' || c.is_ascii_digit()) {
            return Err(nom::Err::Error(CustomError::from_error_kind(
                i,
                ErrorKind::Not,
            )));
        }

        let id = digits
            .parse::<u32>()
            .map_err(NodeSetParseError::from)
            .and_then(|id| Ok(SingleId::new(id, digits.len() as u32)?))
            .map_err(|e| nom::Err::Error(CustomError::NodeSetError(e)))?;

        Ok((rest, Names::Plain { prefix, id, suffix }))
    }

    /// Adds to `builder` the node whose name is at the start of `i`, if this
    /// name has no bracket and from 1 to `ROW_WIDTH` ids such as `node12-ib`
    /// or `r1c2n3`
    ///
    /// With `whole`, the name must also be all of `i`. Returns what follows
    /// the name, or `None` if no node was added.
    pub(crate) fn add_plain_name<'i>(
        i: &'i str,
        builder: &mut NodeSetBuilder,
        whole: bool,
    ) -> Option<&'i str> {
        let mut names = [""; ROW_WIDTH];
        let mut ranks = [0; ROW_WIDTH];
        let mut len = 0;
        let mut suffix = None;
        let mut rest = i;

        while let Ok((after_name, name)) = Self::node_component(rest) {
            let digits: IResult<&str, &str, CustomError<&str>> = digit1(after_name);
            let Ok((after_digits, digits)) = digits else {
                suffix = Some(name);
                rest = after_name;
                break;
            };
            if len == ROW_WIDTH {
                return None;
            }

            let id = digits.parse::<u32>().ok()?;
            names[len] = name;
            ranks[len] = SingleId::new(id, digits.len() as u32).ok()?.rank;
            len += 1;
            rest = after_digits;
        }

        let base = PlainNames {
            names: &names[..len],
            suffix,
        };
        match len {
            _ if rest.starts_with('[') || (whole && !rest.is_empty()) => return None,
            0 => return None,
            1 => builder.range_builder(&base).push(ranks[0]),
            _ => builder.push_row(&base, ranks),
        }

        Some(rest)
    }

    /// Returns the set of the node which `node` designates, or `None` if it
    /// is anything but names and ids which designate one node
    ///
    /// The ranges of `node` are not expanded: the cost of this function only
    /// depends on the length of `node`.
    pub(crate) fn single_node(node: &str) -> Option<NodeSet> {
        let (_, names) = all_consuming(alt((Self::plain_name, Self::rangeset, Self::nodeset)))
            .parse(node)
            .ok()?;

        names.is_single().then(|| names.into_nodeset())
    }

    /// Splits a node name into its base name and the ranks of its ids, if
    /// this name has no bracket, starts with a letter or a symbol and has at
    /// most `ROW_WIDTH` ids
    pub(crate) fn split_plain_name(node: &str) -> Option<PlainName<'_>> {
        let mut names = [""; ROW_WIDTH];
        let mut ranks = [0; ROW_WIDTH];
        let mut len = 0;
        let mut suffix = None;
        let mut rest = node;

        while !rest.is_empty() {
            let (name, after_name) = split_while(rest, is_nodeset_char);
            let (digits, after_digits) = split_while(after_name, |c| c.is_ascii_digit());
            if name.is_empty() {
                return None;
            }
            if digits.is_empty() {
                suffix = Some(name);
                rest = after_name;
                break;
            }
            if len == ROW_WIDTH {
                return None;
            }

            let id = digits.parse::<u32>().ok()?;
            names[len] = name;
            ranks[len] = SingleId::new(id, digits.len() as u32).ok()?.rank;
            len += 1;
            rest = after_digits;
        }

        if !rest.is_empty() || (len == 0 && suffix.is_none()) {
            return None;
        }

        Some(PlainName {
            names,
            ranks,
            len,
            suffix,
        })
    }

    fn nodeset_or_rangeset(i: &str) -> IResult<&str, NodeSet, CustomError<&str>> {
        map(alt((Self::nodeset, Self::rangeset)), Names::into_nodeset).parse(i)
    }

    fn rangeset(i: &str) -> IResult<&str, Names<'_>, CustomError<&str>> {
        map_res(
            pair(
                alt((Self::id_range_bracketed_affix, Self::id_range_step_rangeset)),
                peek(alt((is_a(",&!^()"), multispace1, eof))),
            ),
            |(ids, _)| -> Result<Names, NodeSetParseError> {
                Ok(Names::Pattern {
                    components: vec![("", ids.try_into()?)],
                    suffix: None,
                })
            },
        )
        .parse(i)
    }

    fn nodeset(i: &str) -> IResult<&str, Names<'_>, CustomError<&str>> {
        Self::set(i, false)
    }

    fn sourceset(i: &str) -> IResult<&str, NodeSet, CustomError<&str>> {
        map(|i| Self::set(i, true), Names::into_nodeset).parse(i)
    }

    fn set(i: &str, source: bool) -> IResult<&str, Names<'_>, CustomError<&str>> {
        let parser = if source {
            Self::source_component
        } else {
            Self::node_component
        };

        map_res(
            verify(
                (
                    opt(alt((Self::id_range_bracketed_affix, Self::id_standalone))),
                    many0(pair(
                        parser,
                        alt((Self::id_range_bracketed_affix, Self::id_standalone)),
                    )),
                    opt(parser),
                ),
                |(_, components, suffix)| !components.is_empty() || suffix.is_some(),
            ),
            |(prefix, components, suffix)| -> Result<Names, NodeSetParseError> {
                let components = prefix
                    .into_iter()
                    .map(|prefix| ("", prefix))
                    .chain(components)
                    .map(|(name, ids)| Ok((name, ids.try_into()?)))
                    .collect::<Result<_, NodeSetParseError>>()?;

                Ok(Names::Pattern { components, suffix })
            },
        )
        .parse(i)
    }

    #[auto_enum]
    fn group(self, i: &str) -> IResult<&str, NodeSet, CustomError<&str>> {
        map(
            pair(
                char('@'),
                cut(map_res(
                    // Match either 'sources:groups' or 'groups'
                    // Both sources and groups can be sets i.e: @source[1-4]:group[1,5]
                    alt((
                        map(tag("*"), |_| (None, None)),
                        |s| self.group_with_source(s),
                        map(Self::nodeset_or_rangeset, |s: NodeSet| (None, Some(s))),
                    )),
                    |(sources, groups)| -> Result<NodeSet, NodeSetParseError> {
                        let Some(resolver) = self.resolver else {
                            return Ok(NodeSet::default());
                        };

                        let mut union = NodeSetBuilder::default();

                        #[auto_enum(Iterator)]
                        let sources = match &sources {
                            Some(sources) => sources.iter().map(Some),
                            None => std::iter::once(self.default_source.map(|s| s.to_string())),
                        };

                        // Iterate over the sources or use an iterator
                        // which yields the default source once
                        for source in sources {
                            let all_groups;
                            let groups = match &groups {
                                Some(groups) => groups,
                                None => {
                                    all_groups = resolver.list_groups(source.as_deref())?;
                                    &all_groups
                                }
                            };

                            for group in groups.iter() {
                                let nodeset =
                                    resolver.resolve_from(self, source.as_deref(), &group)?;
                                union.extend(&nodeset);
                            }
                        }

                        Ok(union.into_nodeset())
                    },
                )),
            ),
            |r| r.1,
        )
        .parse(i)
    }

    #[allow(clippy::type_complexity)]
    fn group_with_source(
        self,
        i: &str,
    ) -> IResult<&str, (Option<NodeSet>, Option<NodeSet>), CustomError<&str>> {
        alt((
            map(pair(Self::sourceset, tag(":*")), |source| {
                (Some(source.0), None)
            }),
            map(
                separated_pair(Self::sourceset, char(':'), opt(Self::nodeset_or_rangeset)),
                |source| (Some(source.0), Some(source.1.unwrap_or_default())),
            ),
        ))
        .parse(i)
    }

    fn node_component(i: &str) -> IResult<&str, &str, CustomError<&str>> {
        take_while1(is_nodeset_char)(i)
    }

    fn source_component(i: &str) -> IResult<&str, &str, CustomError<&str>> {
        take_while1(is_source_char)(i)
    }

    #[allow(clippy::type_complexity)]
    fn id_range_bracketed_affix(i: &str) -> IResult<&str, IdRangeComponent, CustomError<&str>> {
        map_res(
            (
                opt(digit1),
                delimited(
                    char('['),
                    cut(separated_list1(tag(","), Self::id_range_step)),
                    char(']'),
                ),
                opt(digit1),
            ),
            |(high, ranges, low)| {
                let low = low
                    .map(|s| s.parse::<u32>().map(|value| (s.len(), value)))
                    .transpose()?
                    .map(|(len, value)| IdRangeOffset::new(value, len as u32))
                    .transpose()?;

                let high = high
                    .map(|s| s.parse::<u32>().map(|value| (s.len(), value)))
                    .transpose()?
                    .map(|(len, value)| IdRangeOffset::new(value, len as u32))
                    .transpose()?;

                Ok(IdRangeComponent::IdRange((high, ranges, low)))
            },
        )
        .parse(i)
    }

    #[allow(clippy::type_complexity)]
    fn id_standalone(i: &str) -> IResult<&str, IdRangeComponent, CustomError<&str>> {
        map_res(
            digit1,
            |d: &str| -> Result<IdRangeComponent, NodeSetParseError> {
                let start = d.parse::<u32>()?;
                Ok(IdRangeComponent::Single(SingleId::new(
                    start,
                    d.len() as u32,
                )?))
            },
        )
        .parse(i)
    }

    fn id_range_step_rangeset(i: &str) -> IResult<&str, IdRangeComponent, CustomError<&str>> {
        map_res(
            Self::id_range_step,
            |idrs| -> Result<IdRangeComponent, NodeSetParseError> {
                Ok(IdRangeComponent::IdRange((None, vec![idrs], None)))
            },
        )
        .parse(i)
    }

    #[allow(clippy::type_complexity)]
    fn id_range_step(i: &str) -> IResult<&str, IdRangeStep, CustomError<&str>> {
        map_res(pair(digit1,
                         opt((
                                 tag("-"),
                                digit1,
                                opt(
                                    pair(
                                        tag("/"),
                                        digit1))))),

                        |s: (&str, Option<(&str, &str, Option<(&str, &str)>)>) | -> Result<IdRangeStep, NodeSetParseError> {
                            let start = s.0.parse::<u32>()?;
                            let mut padded = Self::is_padded(s.0);

                            let (end, step) = match s.1 {
                                None => {(start, 1)},
                                Some(s1) => {

                                    padded |= Self::is_padded(s1.1);
                                    if padded && s1.1.len() != s.0.len() {
                                        return Err(NodeSetParseError::Padding(i.to_string()));
                                    }

                                    let end = s1.1.parse::<u32>() ?;
                                    match s1.2 {
                                        None => {(end, 1)},
                                        Some((_, step)) => {(end, step.parse::<u32>()?)}
                                    }
                                }
                            };


                            Ok(IdRangeStep::new(start, end, step,  s.0.len().try_into()?)?)
                        }
                        ).parse(i)
    }

    fn is_padded(s: &str) -> bool {
        s.starts_with('0') && s != "0"
    }
}

/// What a term of an expression designates
enum Term<'a> {
    /// Nodes which share a base name
    Names(Names<'a>),
    /// The nodes of a group or of an expression between parentheses
    Set(NodeSet),
}

impl Term<'_> {
    /// Adds the nodes of the term to a builder
    fn add_to(self, builder: &mut NodeSetBuilder) {
        match self {
            Term::Names(names) => names.add_to(builder),
            Term::Set(set) => builder.extend(&set),
        }
    }

    /// Returns a builder which holds the nodes of the term
    fn into_builder(self) -> NodeSetBuilder {
        match self {
            Term::Names(names) => {
                let mut builder = NodeSetBuilder::default();
                names.add_to(&mut builder);
                builder
            }
            Term::Set(set) => set.into(),
        }
    }

    /// Returns the nodes of the term
    fn into_nodeset(self) -> NodeSet {
        match self {
            Term::Names(names) => names.into_nodeset(),
            Term::Set(set) => set,
        }
    }
}

/// Nodes which share a base name, as written in an expression
#[derive(Debug)]
enum Names<'a> {
    /// A name with a single id: `node12-ib`
    Plain {
        /// Name which comes before the id
        prefix: &'a str,
        /// Id of the node
        id: SingleId,
        /// Name which follows the id
        suffix: Option<&'a str>,
    },
    /// Names with any number of dimensions: `node[1-5]-ib`
    Pattern {
        /// Name and ids of each dimension. The name of the first dimension
        /// is empty when the nodes start with an id.
        components: Vec<(&'a str, Ids)>,
        /// Name which follows the ids of the last dimension
        suffix: Option<&'a str>,
    },
}

impl Names<'_> {
    /// Returns whether the names are those of one node, which only takes
    /// ranges of one id
    fn is_single(&self) -> bool {
        match self {
            Names::Plain { .. } => true,
            Names::Pattern { components, .. } => components.iter().all(|(_, ids)| match ids {
                Ids::Single(_) => true,
                Ids::Ranges(ranges) => matches!(&ranges[..], [range] if range.is_single()),
            }),
        }
    }

    /// Adds the nodes to a builder
    fn add_to(self, builder: &mut NodeSetBuilder) {
        match &self {
            Names::Plain { id, .. } => builder.range_builder(&self).push(id.rank),
            Names::Pattern { components, .. } => match &components[..] {
                [] => builder.push_name(&self),
                [(_, ids)] => ids.add_to(builder.range_builder(&self)),
                components => {
                    if let Some(row) = Self::row(components) {
                        return builder.push_row(&self, row);
                    }

                    let ranges = components
                        .iter()
                        .map(|(_, ids)| {
                            let mut range = IdRangeBuilder::default();
                            ids.add_to(&mut range);
                            range.build()
                        })
                        .collect();
                    builder.push_product(&self, ranges);
                }
            },
        }
    }

    /// Returns the ranks of the ids of the node that the given dimensions
    /// designate, if they designate a single node which has at most
    /// `ROW_WIDTH` ids
    fn row(components: &[(&str, Ids)]) -> Option<Row> {
        let mut row = [0; ROW_WIDTH];
        if components.len() > ROW_WIDTH {
            return None;
        }

        for (rank, (_, ids)) in row.iter_mut().zip(components) {
            let Ids::Single(id) = ids else {
                return None;
            };
            *rank = id.rank;
        }

        Some(row)
    }

    /// Returns the nodes
    fn into_nodeset(self) -> NodeSet {
        let mut builder = NodeSetBuilder::default();
        self.add_to(&mut builder);
        builder.into_nodeset()
    }
}

impl Dimensions for Names<'_> {
    fn name(&self, index: usize) -> Option<&str> {
        match self {
            Names::Plain { prefix, suffix, .. } => match index {
                0 => Some(prefix),
                1 => *suffix,
                _ => None,
            },
            Names::Pattern { components, suffix } => match components.get(index) {
                Some((name, _)) => Some(name),
                None if index == components.len() => *suffix,
                None => None,
            },
        }
    }

    fn has_suffix(&self) -> bool {
        match self {
            Names::Plain { suffix, .. } | Names::Pattern { suffix, .. } => suffix.is_some(),
        }
    }
}

/// Splits `i` after its longest prefix whose characters all satisfy `keep`
fn split_while(i: &str, keep: impl Fn(char) -> bool) -> (&str, &str) {
    i.split_at(i.find(|c| !keep(c)).unwrap_or(i.len()))
}

/// A node name without bracket, split into its base name and its ids
pub(crate) struct PlainName<'i> {
    /// Name which comes before each id, for the first `len` entries
    names: [&'i str; ROW_WIDTH],
    /// Rank of each id, for the first `len` entries
    ranks: Row,
    /// Number of ids
    len: usize,
    /// Name which follows the last id
    suffix: Option<&'i str>,
}

impl PlainName<'_> {
    /// Returns the base name of the node
    pub(crate) fn base(&self) -> impl Dimensions + '_ {
        PlainNames {
            names: &self.names[..self.len],
            suffix: self.suffix,
        }
    }

    /// Returns the rank of each id of the node
    pub(crate) fn ranks(&self) -> &[u32] {
        &self.ranks[..self.len]
    }
}

/// Base name of a node whose name has no bracket
struct PlainNames<'a> {
    /// Name which comes before each id
    names: &'a [&'a str],
    /// Name which follows the last id
    suffix: Option<&'a str>,
}

impl Dimensions for PlainNames<'_> {
    fn name(&self, index: usize) -> Option<&str> {
        match self.names.get(index) {
            Some(name) => Some(name),
            None if index == self.names.len() => self.suffix,
            None => None,
        }
    }

    fn has_suffix(&self) -> bool {
        self.suffix.is_some()
    }
}

/// The ids of a dimension of some nodes
#[derive(Debug)]
enum Ids {
    /// A single id
    Single(SingleId),
    /// Ranges of ids
    Ranges(Vec<AffixIdRangeStep>),
}

impl Ids {
    /// Adds the ids to the builder of a range
    fn add_to(&self, range: &mut IdRangeBuilder) {
        match self {
            Ids::Single(id) => range.push(id.rank),
            Ids::Ranges(ranges) => {
                for ids in ranges {
                    range.push_idrs(ids.clone());
                }
            }
        }
    }
}

impl TryFrom<IdRangeComponent> for Ids {
    type Error = NodeSetParseError;

    fn try_from(component: IdRangeComponent) -> Result<Self, Self::Error> {
        Ok(match component {
            IdRangeComponent::Single(id) => Ids::Single(id),
            IdRangeComponent::IdRange((high, ranges, low)) => Ids::Ranges(
                ranges
                    .into_iter()
                    .map(|ids| AffixIdRangeStep::new(ids, low, high))
                    .collect::<Result<_, _>>()?,
            ),
        })
    }
}

#[derive(Debug, PartialEq)]
enum IdRangeComponent {
    Single(SingleId),
    IdRange(
        (
            Option<IdRangeOffset>,
            Vec<IdRangeStep>,
            Option<IdRangeOffset>,
        ),
    ),
}

#[derive(Debug)]
pub enum CustomError<I> {
    NodeSetError(NodeSetParseError),
    Nom(I, ErrorKind),
}

impl<I> ParseError<I> for CustomError<I> {
    fn from_error_kind(input: I, kind: ErrorKind) -> Self {
        CustomError::Nom(input, kind)
    }

    fn append(_: I, _: ErrorKind, other: Self) -> Self {
        other
    }
}
impl<I> FromExternalError<I, NodeSetParseError> for CustomError<I> {
    fn from_external_error(_: I, _: ErrorKind, e: NodeSetParseError) -> Self {
        CustomError::NodeSetError(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collections::config::DummySource;
    use itertools::Itertools;

    #[test]
    fn test_id_range_step() {
        assert_eq!(
            Parser::id_range_step("2").unwrap(),
            (
                "",
                IdRangeStep {
                    start: 2,
                    end: 2,
                    step: 1,
                    pad: 1
                }
            )
        );
        assert_eq!(
            Parser::id_range_step("2-34").unwrap(),
            (
                "",
                IdRangeStep {
                    start: 2,
                    end: 34,
                    step: 1,
                    pad: 1
                }
            )
        );
        assert_eq!(
            Parser::id_range_step("2-34/8").unwrap(),
            (
                "",
                IdRangeStep {
                    start: 2,
                    end: 34,
                    step: 8,
                    pad: 1
                }
            )
        );

        assert!(Parser::id_range_step("-34/8").is_err());
        assert!(Parser::id_range_step("/8").is_err());
        assert_eq!(
            Parser::id_range_step("34/8").unwrap(),
            (
                "/8",
                IdRangeStep {
                    start: 34,
                    end: 34,
                    step: 1,
                    pad: 2
                }
            )
        );
    }

    #[test]
    fn test_id_range_bracketed_affix() {
        assert_eq!(
            Parser::id_range_bracketed_affix("[2]").unwrap(),
            (
                "",
                IdRangeComponent::IdRange((
                    None,
                    vec![IdRangeStep {
                        start: 2,
                        end: 2,
                        step: 1,
                        pad: 1
                    }],
                    None
                ))
            )
        );

        assert_eq!(
            Parser::id_range_bracketed_affix("[2,3-4,5-67/8]").unwrap(),
            (
                "",
                IdRangeComponent::IdRange((
                    None,
                    vec![
                        IdRangeStep {
                            start: 2,
                            end: 2,
                            step: 1,
                            pad: 1
                        },
                        IdRangeStep {
                            start: 3,
                            end: 4,
                            step: 1,
                            pad: 1
                        },
                        IdRangeStep {
                            start: 5,
                            end: 67,
                            step: 8,
                            pad: 1
                        }
                    ],
                    None
                ))
            )
        );

        assert_eq!(
            Parser::id_range_bracketed_affix("12[2-9]").unwrap(),
            (
                "",
                (IdRangeComponent::IdRange((
                    Some(IdRangeOffset { value: 12, pad: 2 }),
                    vec![IdRangeStep {
                        start: 2,
                        end: 9,
                        step: 1,
                        pad: 1
                    },],
                    None
                )))
            )
        );

        assert_eq!(
            Parser::id_range_bracketed_affix("05[2-3]").unwrap(),
            (
                "",
                (IdRangeComponent::IdRange((
                    Some(IdRangeOffset { value: 5, pad: 2 }),
                    vec![IdRangeStep {
                        start: 2,
                        end: 3,
                        step: 1,
                        pad: 1
                    },],
                    None
                )))
            )
        );

        assert_eq!(
            Parser::id_range_bracketed_affix("[2-3]5").unwrap(),
            (
                "",
                (IdRangeComponent::IdRange((
                    None,
                    vec![IdRangeStep {
                        start: 2,
                        end: 3,
                        step: 1,
                        pad: 1
                    },],
                    Some(IdRangeOffset { value: 5, pad: 1 }),
                )))
            )
        );

        assert_eq!(
            Parser::id_range_bracketed_affix("[2-3]05").unwrap(),
            (
                "",
                (IdRangeComponent::IdRange((
                    None,
                    vec![IdRangeStep {
                        start: 2,
                        end: 3,
                        step: 1,
                        pad: 1
                    },],
                    Some(IdRangeOffset { value: 5, pad: 2 }),
                )))
            )
        );

        assert!(Parser::id_range_bracketed_affix("[2,]").is_err());
        assert!(Parser::id_range_bracketed_affix("[/8]").is_err());
        assert!(Parser::id_range_bracketed_affix("[34-]").is_err());
    }

    #[test]
    fn test_id_range_bracketed() {
        assert_eq!(
            Parser::id_range_bracketed_affix("[2]").unwrap(),
            (
                "",
                (IdRangeComponent::IdRange((
                    None,
                    vec![IdRangeStep {
                        start: 2,
                        end: 2,
                        step: 1,
                        pad: 1
                    }],
                    None
                )))
            )
        );
        assert_eq!(
            Parser::id_range_bracketed_affix("[2,3-4,5-67/8]").unwrap(),
            (
                "",
                (IdRangeComponent::IdRange((
                    None,
                    vec![
                        IdRangeStep {
                            start: 2,
                            end: 2,
                            step: 1,
                            pad: 1
                        },
                        IdRangeStep {
                            start: 3,
                            end: 4,
                            step: 1,
                            pad: 1
                        },
                        IdRangeStep {
                            start: 5,
                            end: 67,
                            step: 8,
                            pad: 1
                        }
                    ],
                    None
                )))
            )
        );

        assert!(Parser::id_range_bracketed_affix("[2,]").is_err());
        assert!(Parser::id_range_bracketed_affix("[/8]").is_err());
        assert!(Parser::id_range_bracketed_affix("[34-]").is_err());
    }

    #[test]
    fn test_node_component() {
        test_component(Parser::node_component);
        assert_eq!(
            Parser::node_component("http://a1a").unwrap(),
            ("1a", "http://a")
        );
    }

    #[test]
    fn test_source_component() {
        test_component(Parser::source_component);
        assert_eq!(
            Parser::source_component("http://a1a").unwrap(),
            ("://a1a", "http")
        );
    }

    fn test_component(parser: impl Fn(&str) -> IResult<&str, &str, CustomError<&str>>) {
        assert_eq!(parser("abcd efg").unwrap(), (" efg", "abcd"));
        assert!(parser(" abcdefg").is_err());
        assert_eq!(parser("a_b-c.d+j/2efg").unwrap(), ("2efg", "a_b-c.d+j/"));
        assert!(parser("0ef").is_err());
    }

    #[test]
    fn test_single_node() {
        for node in ["3", "a1", "1a", "a1b2c3d4e5", "5-1"] {
            assert_eq!(
                Parser::single_node(node).map(|set| set.to_string()),
                Some(node.to_string()),
                "'{node}' should designate one node"
            );
        }
        for expression in [
            "1-5",
            "0-9/3",
            "a[1-2]",
            "a[1]b[1-2]",
            "a1,a2",
            "@g",
            "(a1)",
        ] {
            assert!(
                Parser::single_node(expression).is_none(),
                "'{expression}' should not designate one node"
            );
        }
    }

    #[test]
    fn test_nested_parentheses() {
        let nested = |depth: usize| format!("{}a1{}", "(".repeat(depth), ")".repeat(depth));
        let parser = Parser::default();

        assert_eq!(
            parser.parse(&nested(MAX_NESTING)).unwrap().to_string(),
            "a1"
        );
        for depth in [MAX_NESTING + 1, 10_000] {
            assert!(matches!(
                parser.parse(&nested(depth)),
                Err(NodeSetParseError::Nesting)
            ));
        }
    }

    #[test]
    fn test_nested_groups() {
        let mut resolver = Resolver::default();
        let mut source = DummySource::new();
        source.add("rack1", "a1, a2");
        source.add("rack2", "a3, a4");
        source.add("racks", "@rack1,@rack2");
        source.add("all", "(@racks),b1");
        source.add("loop", "@loop");
        source.add("ping", "@pong");
        source.add("pong", "a1,@ping");
        resolver.add_sources(vec![("source".to_string(), source)]);

        let parser = Parser::with_resolver(&resolver, Some("source"));

        assert_eq!(parser.parse("@all").unwrap().to_string(), "a[1-4],b1");
        for expression in ["@loop", "@ping", "a1,(@pong)"] {
            assert!(matches!(
                parser.parse(expression),
                Err(NodeSetParseError::Nesting)
            ));
        }
    }

    #[test]
    fn test_group() {
        let mut resolver = Resolver::default();
        let mut source = DummySource::new();
        source.add("group1", "a1, a2");
        source.add("group2", "a3, a4");
        source.add("group:1", "a4, a5");
        source.add("group:2", "a5, a6");
        source.add("group:suffix", "a7,a8");
        source.add("2", "a10,a11");
        source.add("3", "a12,a13");
        source.add("04", "a14,a15");
        resolver.add_sources(vec![("source".to_string(), source)]);

        let parser = Parser::with_resolver(&resolver, None);

        assert_eq!(
            parser.group("@source:group1").unwrap().1.iter().join(","),
            "a1,a2"
        );

        assert_eq!(
            parser
                .group("@source:group[1,2]")
                .unwrap()
                .1
                .iter()
                .join(","),
            "a1,a2,a3,a4"
        );

        assert_eq!(
            parser.group("@source:group:1").unwrap().1.iter().join(","),
            "a4,a5"
        );

        assert_eq!(
            parser
                .group("@source:group:[1,2]")
                .unwrap()
                .1
                .iter()
                .join(","),
            "a4,a5,a6"
        );

        assert_eq!(
            parser
                .group("@source:group:suffix")
                .unwrap()
                .1
                .iter()
                .join(","),
            "a7,a8"
        );

        assert_eq!(
            parser.group("@source:[2-3]").unwrap().1.iter().join(","),
            "a10,a11,a12,a13"
        );

        assert_eq!(
            parser.group("@source:04").unwrap().1.iter().join(","),
            "a14,a15"
        );
    }
}
