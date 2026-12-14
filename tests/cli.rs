//! Tests of the `ns` command

use std::process::{Command, Output};

#[test]
fn test_count() {
    let output = ns(&["count", "a[1-3],b"]);
    assert!(output.status.success());
    assert_eq!(output.stdout, b"4\n");

    let output = ns(&["count", "x[0-400000000]y[0-400000000]z[0-400000000]"]);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(message.contains("more than"), "{message}");
}

/// Runs `ns` with `args`, without the group configuration of the user
fn ns(args: &[&str]) -> Output {
    let home = tempfile::tempdir().expect("a temporary directory should be available");

    Command::new(env!("CARGO_BIN_EXE_ns"))
        .args(args)
        .env("HOME", home.path())
        .env("XDG_CONFIG_HOME", home.path())
        .output()
        .expect("ns should be built along with its tests")
}
