use super::*;

#[test]
fn an_incomplete_set_of_warm_requests_has_no_percentile() {
    let arm = json!({
        "corpus": "small", "surface": "cli", "startupMs": 40.5,
        "cases": [
            {"name": "recent", "warmP50Ms": 12.0, "warmP95Ms": 15.0},
            {"name": "search", "warmP50Ms": null, "warmP95Ms": null},
        ],
    });
    let figures = figures(&[&arm]);
    assert_eq!(figures.get("small.cli.startup_ms"), Some(40.5));
    assert_eq!(figures.get("small.cli.recent.warm_p95_ms"), Some(15.0));
    let missing = figures
        .0
        .iter()
        .find(|(name, ..)| name == "small.cli.search.warm_p50_ms");
    assert!(matches!(missing, Some((_, results::Kind::Time, None))));
}
