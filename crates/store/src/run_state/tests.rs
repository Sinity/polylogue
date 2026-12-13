use super::*;
use crate::StoreError;
use polylogue_model::{
    Timestamp,
    capture::{Accessibility, RootFileCounts},
};

#[test]
fn completed_walks_replace_all_roots_regardless_of_source_time() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run-state.json");
    let root = |path: &[u8], status| RootFileCounts {
        path_bytes: path.to_vec(),
        status,
        entries: Vec::new(),
        unavailable_paths: Vec::new(),
    };
    let mut fact = FileWalk {
        version: 1,
        machine: "synthetic".into(),
        observed_at: Timestamp::from_unix_ms(2000).unwrap(),
        roots: vec![
            root(b"/tool", Accessibility::Accessible),
            root(b"/other", Accessibility::Accessible),
        ],
    };
    record_walk(&path, &fact).unwrap();
    // A later walk with an older time and fewer roots replaces the whole
    // payload; nothing of the earlier walk's roots is kept.
    fact.observed_at = Timestamp::from_unix_ms(1000).unwrap();
    fact.roots = vec![root(b"/tool", Accessibility::Unavailable)];
    fact.roots[0].unavailable_paths.push(b"/tool".to_vec());
    record_walk(&path, &fact).unwrap();
    assert_eq!(walks(&path).unwrap(), [fact.clone()]);
    let mut rejected = fact.clone();
    rejected.roots.push(rejected.roots[0].clone());
    assert!(matches!(
        record_walk(&path, &rejected),
        Err(StoreError::Refused(polylogue_model::Reason::BadFileWalk { problem })) if problem == "coverage roots must be nonempty and unique"
    ));
    assert_eq!(
        walks(&path).unwrap(),
        [fact],
        "a rejected walk leaves the stored one"
    );
}

/// A count read back is the previous run's: its counts as stored, without
/// the bytes measured then, and marked so; none stored reads as empty and
/// not from a previous run.
#[test]
fn stored_file_counts_read_back_as_the_previous_runs() {
    use crate::read::{FileCount, FileState};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run-state.json");
    assert_eq!(stored_counts(&path).unwrap(), FileCounts::default());
    let state = FileState::ALL[0];
    let counts = FileCounts {
        counts: vec![FileCount {
            origin: "claude-code".into(),
            state,
            count: 3,
            bytes: 300,
        }],
        from_previous_run: false,
    };
    record_counts(&path, &counts).unwrap();
    assert_eq!(
        stored_counts(&path).unwrap(),
        FileCounts {
            counts: vec![FileCount {
                origin: "claude-code".into(),
                state,
                count: 3,
                bytes: 0,
            }],
            from_previous_run: true,
        }
    );
}

/// A run state file that is not one (damaged, or another build's) reads as
/// empty and is replaced by the next write: it never stops a reply.
#[test]
fn a_damaged_run_state_reads_as_empty_and_the_next_write_replaces_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run-state.json");
    std::fs::write(&path, b"{not json").unwrap();
    assert_eq!(stored_counts(&path).unwrap(), FileCounts::default());
    assert!(walks(&path).unwrap().is_empty());
    record_counts(&path, &FileCounts::default()).unwrap();
    assert_eq!(stored_counts(&path).unwrap(), FileCounts::default());
    assert!(serde_json::from_slice::<serde_json::Value>(&std::fs::read(&path).unwrap()).is_ok());
}
