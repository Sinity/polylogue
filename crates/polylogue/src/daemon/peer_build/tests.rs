use super::*;
use polylogue_model::Reason;

fn running(file: u64, path: &str, started: u64) -> Running {
    Running {
        file: (1, file),
        path: path.into(),
        started,
    }
}

#[test]
fn only_another_build_of_polylogue_is_refused_naming_the_older_side() {
    let daemon = running(10, "/nix/store/b-polylogue/bin/polylogue", 500);
    let older = running(11, "/nix/store/a-polylogue/bin/polylogue", 100);
    let newer = running(12, "/nix/store/c-polylogue/bin/polylogue", 900);
    // A file replaced on disk since its process started.
    let replaced = running(13, "/home/op/target/debug/polylogue (deleted)", 100);
    let same = running(10, "/nix/store/b-polylogue/bin/polylogue", 900);
    let python = running(14, "/usr/bin/python3", 100);
    let refused = |client: &str, older_client: bool| {
        let (client, daemon) = (client.to_owned(), daemon.path.display().to_string());
        Some(if older_client {
            Reason::ClientOlderThanDaemon { client, daemon }
        } else {
            Reason::DaemonOlderThanClient { client, daemon }
        })
    };
    assert_eq!(
        refusal(&daemon, &older),
        refused("/nix/store/a-polylogue/bin/polylogue", true)
    );
    assert_eq!(
        refusal(&daemon, &newer),
        refused("/nix/store/c-polylogue/bin/polylogue", false)
    );
    assert_eq!(
        refusal(&daemon, &replaced),
        refused("/home/op/target/debug/polylogue (deleted)", true)
    );
    assert_eq!(refusal(&daemon, &same), None);
    assert_eq!(refusal(&daemon, &python), None);
}

#[test]
fn a_process_reads_as_its_executable_and_start_time() {
    let this = Running::of("self").unwrap();
    let exe = std::fs::metadata(std::env::current_exe().unwrap()).unwrap();
    assert_eq!(this.file, (exe.dev(), exe.ino()));
    assert!(this.started > 0);
    assert_eq!(Running::of(&std::process::id().to_string()).unwrap(), this);
}
