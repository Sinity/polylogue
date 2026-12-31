use super::*;
use std::path::Path;

fn replay(target: &str, property: fn(&[u8])) -> usize {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("seeds")
        .join(target);
    let mut seeds: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|error| panic!("{}: {error}", dir.display()))
        .map(|entry| entry.unwrap().path())
        .collect();
    seeds.sort();
    for seed in &seeds {
        let bytes = std::fs::read(seed).unwrap();
        if std::panic::catch_unwind(|| property(&bytes)).is_err() {
            panic!("{} panics", seed.display());
        }
    }
    seeds.len()
}

#[test]
fn seeds_replay_without_panic() {
    #[cfg(feature = "import_bytes")]
    assert!(replay("import_bytes", import_bytes) > 0);
    #[cfg(feature = "reference")]
    assert!(replay("reference", reference) > 0);
    #[cfg(feature = "line")]
    assert!(replay("line", line) > 0);
}

#[cfg(feature = "import_bytes")]
/// Each golden seed names the place its case's input lives, so the seeds
/// reach every origin's recognition.
#[test]
fn import_seeds_name_their_golden_paths() {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/sources");
    for entry in
        std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("seeds/import_bytes")).unwrap()
    {
        let seed = entry.unwrap().path();
        let bytes = std::fs::read(&seed).unwrap();
        let name = NAMES[usize::from(bytes[0])];
        let case = seed.file_name().unwrap().to_str().unwrap();
        let found = std::fs::read_dir(&examples).unwrap().any(|origin| {
            let origin = origin.unwrap();
            let origin_name = origin.file_name().into_string().unwrap();
            case.strip_prefix(&format!("{origin_name}-"))
                .is_some_and(|case| {
                    let dir = origin.path().join(case);
                    std::fs::read_to_string(dir.join("path"))
                        .is_ok_and(|path| path.trim().trim_start_matches('/') == name)
                })
        });
        assert!(found, "{case} names {name}");
    }
}
