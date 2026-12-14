use std::collections::BTreeSet;
use std::path::Path;

/// The points some `check("point", …)` in the workspace's sources reaches.
fn checked_points(directory: &Path, points: &mut BTreeSet<String>) {
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            checked_points(&path, points);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            let text = std::fs::read_to_string(&path).unwrap();
            for (at, _) in text.match_indices("fault::check(") {
                let rest = text[at + "fault::check(".len()..].trim_start();
                if let Some(literal) = rest.strip_prefix('"')
                    && let Some(end) = literal.find('"')
                {
                    points.insert(literal[..end].to_owned());
                }
            }
        }
    }
}

/// A declared point that no code checks could be armed by a test that then
/// waits for, or relies on, a step that never happens.
#[test]
fn every_declared_point_is_checked_somewhere() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut checked = BTreeSet::new();
    checked_points(crates, &mut checked);
    let unchecked = super::DECLARED_POINTS
        .iter()
        .filter(|point| !checked.contains(**point))
        .collect::<Vec<_>>();
    assert!(
        unchecked.is_empty(),
        "declared but never checked: {unchecked:?}"
    );
}
