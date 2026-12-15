//! Tests of the `ns` command

use std::fs;
use std::process::{Command, Output};
use tempfile::TempDir;

/// Group configuration with a source which cannot list its groups
const FAILING_SOURCE: &str = "
[Main]
default: good

[good]
map: echo node[1-2]
list: echo g1 g2

[bad]
map: echo node[3-4]
list: exit 3

[other]
map: echo node[5-6]
list: echo h1
";

/// Group configuration with a group, `g2`, which cannot be resolved
const FAILING_GROUP: &str = "
[Main]
default: source

[source]
map: [ $GROUP = g2 ] && exit 4; echo node[1-2]
list: echo g1 g2 g3
";

#[test]
fn test_count() {
    let output = ns(&["count", "a[1-3],b"]);
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(text(&output.stdout), "4\n");

    let output = ns(&["count", "x[0-400000000]y[0-400000000]z[0-400000000]"]);
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(text(&output.stdout), "");
    assert!(text(&output.stderr).contains("more than"), "{output:?}");
}

#[test]
fn test_groups_failing_source() {
    let output = ns_with_groups(FAILING_SOURCE, &["groups", "-a"]);

    assert_eq!(output.status.code(), Some(1));
    assert_eq!(text(&output.stdout), "@g1\n@g2\n@other:h1\n");
    assert!(
        text(&output.stderr).contains("failed to list the groups of source 'bad'"),
        "{output:?}"
    );
}

#[test]
fn test_groups_unresolved() {
    let output = ns_with_groups(FAILING_GROUP, &["groups"]);

    assert_eq!(output.status.code(), Some(0));
    assert_eq!(text(&output.stdout), "@g1\n@g2\n@g3\n");
    assert_eq!(text(&output.stderr), "");
}

#[test]
fn test_groups_failing_group() {
    let output = ns_with_groups(FAILING_GROUP, &["groups", "-m"]);

    assert_eq!(output.status.code(), Some(1));
    assert_eq!(text(&output.stdout), "@g1 node[1-2]\n@g3 node[1-2]\n");
    assert!(
        text(&output.stderr).contains("failed to resolve group '@g2'"),
        "{output:?}"
    );
}

/// Runs `ns` with `args`, without any group configuration of the user
fn ns(args: &[&str]) -> Output {
    run(&home(), args)
}

/// Runs `ns` with `args`, with `groups` as the group configuration of the
/// user
fn ns_with_groups(groups: &str, args: &[&str]) -> Output {
    let home = home();
    let directory = home.path().join("clustershell");
    fs::create_dir(&directory).expect("the configuration directory should be created");
    fs::write(directory.join("groups.conf"), groups)
        .expect("the group configuration should be written");

    run(&home, args)
}

/// Runs `ns` with `args` for a user whose home and configuration directory
/// are `home`
fn run(home: &TempDir, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ns"))
        .args(args)
        .env("HOME", home.path())
        .env("XDG_CONFIG_HOME", home.path())
        .output()
        .expect("ns should be built along with its tests")
}

/// Returns an empty directory to be the home of a user
fn home() -> TempDir {
    tempfile::tempdir().expect("a temporary directory should be available")
}

/// Returns what `ns` wrote on one of its outputs
fn text(output: &[u8]) -> &str {
    str::from_utf8(output).expect("ns should write valid UTF-8")
}
