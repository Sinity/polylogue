use super::*;

fn left(mut item: Missing, left: [u64; 2]) -> Missing {
    item.left_seconds = Some(left);
    item
}

#[test]
fn every_kind_has_one_plain_sentence() {
    use MissingKind::*;
    let cases = [
        (
            left(Missing::files(FilesNotRead, "codex", 21), [540, 540]),
            "21 codex files are stored but not parsed yet; they are being parsed now, newest first (about 9 min left)",
        ),
        (
            Missing::files(FilesNotRead, "codex", 1),
            "1 codex file is stored but not parsed yet; it is being parsed now, newest first",
        ),
        (
            left(
                Missing::files(FilesReadAgain, "claude-code", 1204),
                [300, 720],
            ),
            "1,204 claude-code files are being parsed again by the updated claude-code reader; until then they show what the earlier reader found (5 to 12 min left)",
        ),
        (
            Missing::files(NewLinesNotRead, "hook-spool", 2),
            "2 hook event logs have new lines not parsed yet; they are parsed within seconds",
        ),
        (
            Missing::new(FoldersBeingChecked),
            "watched folders are still being checked for new files since the start; files not reached yet are not in this reply",
        ),
        (
            Missing::new(CountFromPreviousRun),
            "the file counts are from before the restart; this run's count is still being made",
        ),
        (
            left(Missing::counted(SessionDetails, 9_400, false), [300, 420]),
            "titles and message counts of 9,400 sessions are still being computed (5 to 7 min left)",
        ),
        (
            Missing::counted(SearchText, 10_000, true),
            "more than 10,000 texts are not in the search index yet, so a search can miss matches in them; search fills newest first",
        ),
        (
            Missing::new(LiveStates),
            "live session states are being replayed after the upgrade; a running session can show as finished for a few seconds",
        ),
        (
            left(Missing::new(IndexBuilding), [3_900, 4_500]),
            "the index is being filled from the stored files, newest first: this reply covers only the part indexed so far (1 h 5 min to 1 h 15 min left)",
        ),
        (
            Missing {
                reached: crate::Timestamp::parse_rfc3339("2026-12-02T11:53:18Z"),
                ..left(
                    Missing::counted(IndexBuilding, 118_733, false),
                    [6_424, 9_259],
                )
            },
            "the index is being filled from the stored files, newest first: sessions last active before 2 Dec 2026 11:53 UTC are not all in it yet (118,733 files left to parse; 1 h 48 min to 2 h 35 min left)",
        ),
    ];
    for (item, sentence) in cases {
        assert_eq!(item.sentence(), sentence);
    }
    let words = MissingKind::ALL
        .iter()
        .map(|kind| Missing::new(*kind).sentence())
        .collect::<String>();
    for jargon in [
        "chain",
        "input",
        "coverage",
        "derivation",
        "raw-only",
        "kept",
        "stream",
    ] {
        assert!(!words.contains(jargon), "{jargon} in {words}");
    }
}

#[test]
fn only_the_previous_run_count_is_a_note() {
    let note = Missing::new(MissingKind::CountFromPreviousRun);
    let gap = Missing::files(MissingKind::FilesNotRead, "codex", 3);
    assert!(!degrades(std::slice::from_ref(&note)));
    assert!(degrades(&[note.clone(), gap.clone()]));
    let (missing, notes) = sentences(&[note.clone(), gap.clone()]);
    assert_eq!(missing, vec![gap.sentence()]);
    assert_eq!(notes, vec![note.sentence()]);
}

#[test]
fn a_current_reply_serializes_nothing_and_an_item_only_what_it_has() {
    let item = Missing::counted(MissingKind::SearchText, 10_000, true);
    assert_eq!(
        serde_json::to_string(&item).unwrap(),
        r#"{"kind":"search_text","count":10000,"at_least":true}"#
    );
}

#[test]
fn time_left_reads_as_words() {
    assert_eq!(time_left([59, 59]), "about 1 min left");
    assert_eq!(time_left([3_700, 3_700]), "about 1 h 2 min left");
    assert_eq!(time_left([3_134, 9_400]), "53 min to 2 h 37 min left");
    assert_eq!(time_left([1_200, 2_700]), "20 to 45 min left");
}

/// A reply carries one item for the stored files not parsed yet, and one
/// for those with new lines, whatever their origins, each with the latest
/// time left of those it stands for; status keeps them by origin
/// (docs/query.md, Replies).
#[test]
fn a_reply_folds_the_files_of_every_origin_into_one_item() {
    use MissingKind::*;
    let by_origin = vec![
        Missing::new(FoldersBeingChecked),
        left(
            Missing::files(FilesNotRead, "claude-code", 25_818),
            [6_424, 9_259],
        ),
        left(Missing::files(NewLinesNotRead, "codex", 3), [6_424, 9_259]),
        left(
            Missing::files(FilesNotRead, "codex", 10_813),
            [6_424, 9_259],
        ),
        left(
            Missing::files(FilesNotRead, "hook-spool", 5_589),
            [6_641, 15_438],
        ),
        left(Missing::files(FilesReadAgain, "gemini-cli", 26), [60, 120]),
        Missing::counted(SessionDetails, 4_311, false),
        Missing::counted(SearchText, 10_000, true),
    ];
    let said: Vec<String> = folded(by_origin.clone(), None)
        .iter()
        .map(Missing::sentence)
        .collect();
    assert_eq!(
        said,
        [
            "watched folders are still being checked for new files since the start; files not reached yet are not in this reply",
            "42,220 files are stored but not parsed yet; they are being parsed now, newest first (1 h 51 min to 4 h 18 min left)",
            "3 files have new lines not parsed yet; they are being parsed (1 h 48 min to 2 h 35 min left)",
            "26 gemini-cli files are being parsed again by the updated gemini-cli reader; until then they show what the earlier reader found (1 to 2 min left)",
            "titles and message counts of 4,311 sessions are still being computed",
            "more than 10,000 texts are not in the search index yet, so a search can miss matches in them; search fills newest first",
        ]
    );

    // While the index is filled from empty, one sentence stands for both
    // kinds and says how far back the walk has reached.
    let reached = crate::Timestamp::parse_rfc3339("2026-12-02T11:53:18Z");
    let said: Vec<String> = folded(by_origin, Some(reached))
        .iter()
        .map(Missing::sentence)
        .collect();
    assert_eq!(
        said,
        [
            "watched folders are still being checked for new files since the start; files not reached yet are not in this reply",
            "the index is being filled from the stored files, newest first: sessions last active before 2 Dec 2026 11:53 UTC are not all in it yet (42,223 files left to parse; 1 h 51 min to 4 h 18 min left)",
            "26 gemini-cli files are being parsed again by the updated gemini-cli reader; until then they show what the earlier reader found (1 to 2 min left)",
            "titles and message counts of 4,311 sessions are still being computed",
            "more than 10,000 texts are not in the search index yet, so a search can miss matches in them; search fills newest first",
        ]
    );

    // Before this run has counted the files, and before the walk has read
    // a page, the fill is still said.
    let said: Vec<String> = folded(vec![Missing::new(CountFromPreviousRun)], Some(None))
        .iter()
        .map(Missing::sentence)
        .collect();
    assert_eq!(
        said,
        [
            "the index is being filled from the stored files, newest first: this reply covers only the part indexed so far",
            "the file counts are from before the restart; this run's count is still being made",
        ]
    );
    assert!(folded(Vec::new(), None).is_empty());
}

#[test]
fn a_count_of_one_reads_in_the_singular() {
    use MissingKind::*;
    assert_eq!(
        Missing::counted(SessionDetails, 1, false).sentence(),
        "titles and message counts of 1 session are still being computed"
    );
    assert_eq!(
        Missing::counted(SearchText, 1, false).sentence(),
        "1 text is not in the search index yet, so a search can miss matches in it; search fills newest first"
    );
    assert_eq!(
        Missing::files(FilesNotRead, "codex", 1).sentence(),
        "1 codex file is stored but not parsed yet; it is being parsed now, newest first"
    );
    assert_eq!(
        Missing::counted(SearchText, 2, false).sentence(),
        "2 texts are not in the search index yet, so a search can miss matches in them; search fills newest first"
    );
}

#[test]
fn leaving_out_one_unit_lowers_the_count_and_drops_an_emptied_item() {
    use MissingKind::*;
    let mut missing = vec![
        Missing::counted(SessionDetails, 2, false),
        Missing::counted(SearchText, 5, false),
    ];
    leave_out_one(&mut missing, SessionDetails);
    assert_eq!(missing[0].count, Some(1));
    leave_out_one(&mut missing, SessionDetails);
    assert_eq!(missing, vec![Missing::counted(SearchText, 5, false)]);
    let mut bounded = vec![Missing::counted(SessionDetails, 1_000, true)];
    leave_out_one(&mut bounded, SessionDetails);
    assert_eq!(bounded, vec![Missing::counted(SessionDetails, 1_000, true)]);
}
