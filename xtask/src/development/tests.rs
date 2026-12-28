use super::*;

const ROOT: &str = "/home/op/scratch";

fn lines(served: &str, configured: &str) -> Vec<String> {
    archive_lines(
        Path::new("/home/op/scratch/archive"),
        Path::new(served),
        Path::new("/home/op/scratch/config/polylogue/polylogue.toml"),
        configured,
    )
}

#[test]
fn the_banner_names_the_archive_the_daemon_serves() {
    let runtime = Path::new("/home/op/scratch/runtime");
    assert_eq!(
        served_paths(
            "<6>polylogue: serving /home/op/scratch/archive on /home/op/scratch/runtime/polylogue/772d631d1ff2/daemon.sock",
            runtime
        ),
        Some((
            PathBuf::from("/home/op/scratch/archive"),
            PathBuf::from("/home/op/scratch/runtime/polylogue/772d631d1ff2/daemon.sock")
        ))
    );
    // A path that holds " on ", and the suffix of a daemon that reads no sources.
    assert_eq!(
        served_paths(
            "<6>polylogue: serving /home/op/notes on archives/data on /home/op/scratch/runtime/polylogue/1/daemon.sock, reading no sources",
            runtime
        ),
        Some((
            PathBuf::from("/home/op/notes on archives/data"),
            PathBuf::from("/home/op/scratch/runtime/polylogue/1/daemon.sock")
        ))
    );
    assert_eq!(
        served_paths("<6>polylogue: opening took 0.4 s", runtime),
        None
    );
    // The root's own archive needs no note.
    assert_eq!(
        lines(
            "/home/op/scratch/archive",
            "archive = \"/home/op/scratch/archive\"\n\n[day]\nzone = \"UTC\"\n"
        ),
        [format!("archive: {ROOT}/archive")]
    );
}

#[test]
fn a_root_whose_deployment_sends_the_daemon_elsewhere_says_which_archive_and_why() {
    // The file was rewritten with only a day: the daemon falls back to its
    // default location under the root's data directory.
    assert_eq!(
        lines(
            "/home/op/scratch/data/polylogue",
            "[day]\nzone = \"Europe/Warsaw\"\n"
        ),
        [
            "archive: /home/op/scratch/data/polylogue".to_owned(),
            concat!(
                "note: this is not the root's own archive, /home/op/scratch/archive. ",
                "/home/op/scratch/config/polylogue/polylogue.toml was already there, is kept as written, ",
                "and names no archive, so the daemon uses its default location. ",
                "To serve the root's archive, set `archive = \"/home/op/scratch/archive\"` in that file."
            )
            .to_owned(),
        ]
    );
    // The file names another archive.
    let named = lines(
        "/home/op/other",
        "archive = \"/home/op/other\"\n[day]\nzone = \"UTC\"\n",
    );
    assert_eq!(named[0], "archive: /home/op/other");
    assert!(
        named[1].contains("is kept as written, and names \"/home/op/other\" as its archive."),
        "{}",
        named[1]
    );
    // A key of that name inside a table is not the deployment's archive.
    assert_eq!(named_archive("[day]\narchive = \"x\"\n"), None);
    assert_eq!(named_archive("archive=\"/a\"\n"), Some("\"/a\""));
}
