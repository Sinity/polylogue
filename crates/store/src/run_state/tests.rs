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
        origins: Vec::new(),
        watch_errors: Vec::new(),
        path_bytes: path.to_vec(),
        status,
        entries: Vec::new(),
        unrecognized_paths: Vec::new(),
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

/// A run state file that is not one (damaged) reads as empty and is replaced
/// by the next write: it never stops a reply. Anything else an earlier build
/// kept in it is passed over.
#[test]
fn a_damaged_run_state_reads_as_empty_and_the_next_write_replaces_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run-state.json");
    let walk = FileWalk {
        version: 1,
        machine: "synthetic".into(),
        observed_at: Timestamp::from_unix_ms(2000).unwrap(),
        roots: vec![RootFileCounts {
            origins: Vec::new(),
            watch_errors: Vec::new(),
            path_bytes: b"/tool".to_vec(),
            status: Accessibility::Accessible,
            entries: Vec::new(),
            unrecognized_paths: Vec::new(),
            unavailable_paths: Vec::new(),
        }],
    };
    std::fs::write(&path, b"{not json").unwrap();
    assert!(walks(&path).unwrap().is_empty());
    record_walk(&path, &walk).unwrap();
    assert_eq!(walks(&path).unwrap(), std::slice::from_ref(&walk));

    let mut other: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    other["counts"] = serde_json::json!({"counts": []});
    std::fs::write(&path, other.to_string()).unwrap();
    assert_eq!(walks(&path).unwrap(), [walk]);
}

#[test]
fn a_kept_fill_and_the_walks_do_not_replace_each_other() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run-state.json");
    assert_eq!(last_fill(&path).unwrap(), None);
    let fill = Fill {
        seconds: 200.,
        bytes: 1000,
        reached: (1..=100).map(f64::from).collect(),
    };
    record_fill(&path, &fill).unwrap();
    let walk = FileWalk {
        version: 1,
        machine: "synthetic".into(),
        observed_at: Timestamp::from_unix_ms(2000).unwrap(),
        roots: vec![RootFileCounts {
            origins: Vec::new(),
            watch_errors: Vec::new(),
            path_bytes: b"/tool".to_vec(),
            status: Accessibility::Accessible,
            entries: Vec::new(),
            unrecognized_paths: Vec::new(),
            unavailable_paths: Vec::new(),
        }],
    };
    record_walk(&path, &walk).unwrap();
    assert_eq!(last_fill(&path).unwrap(), Some(fill.clone()));
    assert_eq!(walks(&path).unwrap(), [walk]);
    assert_eq!(fill.seconds_at(0.), Some(0.));
    assert_eq!(fill.seconds_at(0.125), Some(12.5));
    assert_eq!(fill.seconds_at(1.), Some(100.));
}
