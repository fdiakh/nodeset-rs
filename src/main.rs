use clap::{Parser, Subcommand};
use eyre::{Context, Result};
use nodeset::{NodeSet, Resolver};
use std::io;
use std::io::BufWriter;
use std::io::Read;
use std::io::Write;

/// Size in bytes of the buffer through which lists of nodes are written to
/// standard output
const LIST_BUFFER_SIZE: usize = 64 * 1024;

#[derive(Parser)]
#[command(about = "Operations on set of nodes")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Fold nodesets or individual nodes into a nodeset
    Fold {
        /// Nodesets to fold
        nodeset: Option<Vec<String>>,
    },
    /// List individual nodes in nodesets
    List {
        /// Nodesets to expand into a list
        nodeset: Option<Vec<String>>,
        /// Separator between nodes
        #[arg(short, default_value = " ")]
        separator: String,
    },
    /// Count nodes in nodesets
    Count {
        /// Nodesets to count
        nodeset: Option<Vec<String>>,
    },
    /// List groups of nodes
    Groups {
        /// List groups from all sources
        #[arg(short)]
        all_sources: bool,
        /// List groups from the specified source
        #[arg(short, conflicts_with("all_sources"))]
        source: Option<String>,
        /// Display group members
        #[arg(short)]
        members: bool,
        /// Display groups intersecting with provided nodesets
        nodeset: Option<Vec<String>>,
    },
    /// List group sources
    Sources {},
}

fn main() -> Result<()> {
    match run() {
        Err(error) if is_closed_output(&error) => Ok(()),
        result => result,
    }
}

/// Runs the command given on the command line
fn run() -> Result<()> {
    env_logger::init();
    Resolver::set_global(Resolver::from_config()?)
        .expect("the global resolver should not be set before the command runs");
    let args = Cli::parse();
    match args.command {
        Commands::Fold { nodeset } => {
            let nodeset = nodeset_argument(nodeset)?;
            writeln!(io::stdout(), "{}", nodeset)?;
        }
        Commands::List { nodeset, separator } => {
            let nodeset = nodeset_argument(nodeset)?;
            let mut it = nodeset.iter();

            let mut out = BufWriter::with_capacity(LIST_BUFFER_SIZE, io::stdout().lock());

            if let Some(first) = it.next_bytes() {
                out.write_all(first)?;
            }
            while let Some(node) = it.next_bytes() {
                out.write_all(separator.as_bytes())?;
                out.write_all(node)?;
            }
            out.write_all(b"\n")?;
            out.flush()?;
        }
        Commands::Count { nodeset } => {
            let nodeset = nodeset_argument(nodeset)?;
            let count = nodeset
                .checked_len()
                .ok_or_else(|| eyre::eyre!("the nodeset has more than {} nodes", usize::MAX))?;
            writeln!(io::stdout(), "{count}")?;
        }
        Commands::Groups {
            all_sources,
            members,
            source,
            nodeset,
        } => {
            let nodeset = if nodeset.is_some() {
                Some(nodeset_argument(nodeset)?)
            } else {
                None
            };
            group_cmd(all_sources, source, members, nodeset)?;
        }
        Commands::Sources {} => {
            let resolver = Resolver::get_global();
            for source in resolver.sources() {
                writeln!(
                    io::stdout(),
                    "{}{}",
                    source,
                    if source == resolver.default_source() {
                        " (default)"
                    } else {
                        ""
                    }
                )?;
            }
        }
    }

    Ok(())
}

/// Prints the groups of all sources, or of `default_source` otherwise
///
/// With `filter`, only the groups which have nodes in it are printed. Members
/// are restricted to these nodes when they are displayed.
///
/// A source which cannot list its groups and a group which cannot be
/// resolved are reported on standard error. The other groups are printed and
/// an error is returned.
fn group_cmd(
    all: bool,
    default_source: Option<String>,
    display_members: bool,
    filter: Option<NodeSet>,
) -> Result<()> {
    let resolver = Resolver::get_global();
    let sources: Vec<Option<&str>> = if all {
        resolver
            .sources()
            .map(|source| Some(source.as_str()).filter(|name| *name != resolver.default_source()))
            .collect()
    } else {
        vec![default_source.as_deref()]
    };

    let mut lines = Vec::new();
    let mut failed = false;
    for source in sources {
        let groups = match resolver.list_groups(source) {
            Ok(groups) => groups,
            Err(error) => {
                let source = source.unwrap_or(resolver.default_source());
                report(
                    eyre::Report::new(error)
                        .wrap_err(format!("failed to list the groups of source '{source}'")),
                );
                failed = true;
                continue;
            }
        };

        for group in &groups {
            let name = match source {
                Some(source) => format!("@{source}:{group}"),
                None => format!("@{group}"),
            };
            if !display_members && filter.is_none() {
                lines.push(name);
                continue;
            }

            let mut members = match resolver.resolve(source, &group) {
                Ok(members) => members,
                Err(error) => {
                    report(
                        eyre::Report::new(error)
                            .wrap_err(format!("failed to resolve group '{name}'")),
                    );
                    failed = true;
                    continue;
                }
            };
            if let Some(filter) = &filter {
                members = members.intersection(filter);
                if members.is_empty() {
                    continue;
                }
            }

            if display_members {
                lines.push(format!("{name} {members}"));
            } else {
                lines.push(name);
            }
        }
    }

    lines.sort();
    if !lines.is_empty() {
        writeln!(io::stdout(), "{}", lines.join("\n"))?;
    }

    if failed {
        eyre::bail!("some groups could not be listed");
    }
    Ok(())
}

/// Writes an error and its causes on standard error, on one line
fn report(error: eyre::Report) {
    // Nothing can be done if standard error cannot be written either.
    let _ = writeln!(io::stderr(), "ns: {error:#}");
}

/// Returns whether an error comes from writing to an output which its reader
/// has closed
fn is_closed_output(error: &eyre::Report) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<io::Error>()
            .is_some_and(|error| error.kind() == io::ErrorKind::BrokenPipe)
    })
}

fn nodeset_argument(ns: Option<Vec<String>>) -> Result<NodeSet> {
    let nodeset: NodeSet = match ns {
        Some(v) if v == vec!["-".to_string()] => read_stdin()?,
        Some(v) => v.join(" "),
        None => read_stdin()?,
    }
    .parse()
    .context("failed to parse nodeset")?;

    Ok(nodeset)
}

fn read_stdin() -> Result<String> {
    let mut s = String::new();
    io::stdin()
        .lock()
        .read_to_string(&mut s)
        .context("failed to read standard input")?;
    Ok(s)
}
