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
            "titles, message counts and transcript lines of 9,400 sessions are still being computed; those sessions show without them (5 to 7 min left)",
        ),
        (
            Missing::counted(SearchText, 10_000, true),
            "more than 10,000 texts are not in the search index yet, so a search can miss matches in them; search fills newest first",
        ),
        (
            Missing::counted(SessionsToCompose, 4_100, false),
            "4,100 sessions have newly parsed parts not put together yet; until then they show what was put together before, or nothing if they are new",
        ),
        (
            Missing::new(LiveStates),
            "live session states are being replayed after the upgrade; a running session can show as finished for a few seconds",
        ),
        (
            left(Missing::new(IndexBuilding), [3_900, 4_500]),
            "there is no index to read yet: an empty one is being filled from the stored files, newest first (1 h 5 min to 1 h 15 min left)",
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
