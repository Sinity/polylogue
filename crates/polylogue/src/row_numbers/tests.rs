use super::*;
#[test]
fn row_number_ranges_and_hits_resolve() {
    let shown = ShownRows {
        selection: "clock".into(),
        shown_at: 0,
        rows: vec![
            Some(Row {
                reference: "session:codex:first".into(),
                hits: vec![
                    "message:codex:first#1".into(),
                    "message:codex:first#2".into(),
                ],
                title: None,
            }),
            Some(Row {
                reference: "session:codex:second".into(),
                hits: vec![],
                title: None,
            }),
            Some(Row {
                reference: "session:codex:third".into(),
                hits: vec![],
                title: None,
            }),
        ],
    };
    assert_eq!(
        select("@1-2,3", &shown).unwrap(),
        [
            "session:codex:first",
            "session:codex:second",
            "session:codex:third"
        ]
    );
    assert_eq!(select("@1.2", &shown).unwrap(), ["message:codex:first#2"]);
    assert_eq!(
        select("@all", &shown).unwrap(),
        [
            "session:codex:first",
            "session:codex:second",
            "session:codex:third"
        ]
    );
    assert_eq!(
        select("@1,", &shown).unwrap_err(),
        "@1,: a row number is missing between commas"
    );
    assert_eq!(
        select("@2.1", &shown).unwrap_err(),
        "row @2 has no hit 1; use @2"
    );
    assert_eq!(select("@0", &shown).unwrap_err(), "@0: rows start at 1");
    assert_eq!(
        select("@1-2.1", &shown).unwrap_err(),
        "@1-2.1: a row range has no hit; use @1-2 or @2.1"
    );
    assert_eq!(
        select("@3-2", &shown).unwrap_err(),
        "@3-2 is not a row range"
    );
    assert_eq!(
        select("@2-4", &shown).unwrap_err(),
        "@2-4: the last list has 3 rows"
    );
}

#[test]
fn row_selection_words_are_recognised() {
    for word in ["@all", "@1", "@12", "@1,3", "@1-3", "@2.1", "@1-2,4.1"] {
        assert!(is_selection(word), "{word}");
    }
    for word in [
        "@", "@a", "all", "@0x", "@,1", "@-1", "1", "@all1", "user@1",
    ] {
        assert!(!is_selection(word), "{word}");
    }
}

#[test]
fn all_of_an_empty_list_is_refused() {
    let shown = ShownRows {
        selection: "clock".into(),
        shown_at: 0,
        rows: vec![],
    };
    assert_eq!(
        select("@all", &shown).unwrap_err(),
        "@all: the last list has 0 rows"
    );
}

#[test]
fn failed_row_write_leaves_no_stale_listing() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("rows-pts-3");
    let listing = |reference: &str| ShownRows {
        selection: "clock".into(),
        shown_at: 0,
        rows: vec![Some(Row {
            reference: reference.into(),
            hits: vec![],
            title: Some("Back off on 429".into()),
        })],
    };
    let session = Some("4242:100".to_owned());
    replace_listing(
        &path,
        session.clone(),
        &listing("session:codex:older"),
        |path, bytes| polylogue_engine::atomic_write::write_atomic(path, bytes, None),
    );
    let stored = read_listing(&path, session.clone()).unwrap();
    assert_eq!(
        select("@1", &stored).unwrap(),
        ["session:codex:older".to_owned()]
    );
    replace_listing(&path, session, &listing("session:codex:newer"), |_, _| {
        Err(std::io::Error::from_raw_os_error(28))
    });
    assert_eq!(
        fs::read(&path).unwrap_err().kind(),
        std::io::ErrorKind::NotFound
    );
}

#[test]
fn at_completes_the_rows_of_the_last_list_with_their_titles() {
    let row = |reference: &str, title: Option<&str>| {
        Some(Row {
            reference: reference.into(),
            hits: vec![],
            title: title.map(str::to_owned),
        })
    };
    let shown = ShownRows {
        selection: "repo:sinex since:7d".into(),
        shown_at: 0,
        rows: vec![
            row("session:codex:a", Some("Back off on 429")),
            row("session:codex:b", None),
        ],
    };
    assert_eq!(
        offered(&shown, "@"),
        [
            ("@1".to_owned(), "Back off on 429".to_owned()),
            ("@2".to_owned(), "session:codex:b".to_owned()),
            (
                "@all".to_owned(),
                "every row of 'repo:sinex since:7d'".to_owned()
            ),
        ]
    );
    assert_eq!(offered(&shown, "@2").len(), 1);
    let empty = ShownRows {
        selection: "nothing".into(),
        shown_at: 0,
        rows: vec![],
    };
    assert!(offered(&empty, "@").is_empty());
}

#[test]
fn unaddressable_rows_keep_their_place_and_refuse_whole_ranges() {
    let row = |hit: &str| {
        Some(Row {
            reference: "session:codex:a".into(),
            hits: vec![hit.into()],
            title: None,
        })
    };
    let shown = ShownRows {
        selection: "sessions".into(),
        shown_at: 0,
        rows: vec![
            row("message:codex:first"),
            None,
            row("message:codex:second"),
        ],
    };
    assert_eq!(
        select("@3.1,1.1,3.1", &shown).unwrap(),
        [
            "message:codex:second",
            "message:codex:first",
            "message:codex:second"
        ]
    );
    for word in ["@all", "@2", "@1-3", "@1,2", "@2.1"] {
        assert!(select(word, &shown).is_err(), "{word}");
    }
    assert_eq!(
        offered(&shown, "@")
            .into_iter()
            .map(|(word, _)| word)
            .collect::<Vec<_>>(),
        ["@1", "@3"]
    );
}

/// A terminal device is given to later logins: a list an earlier login's
/// session printed on it is not this session's last list.
#[test]
fn a_list_from_an_earlier_session_on_the_same_terminal_is_not_read() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("rows-pts-3");
    let shown = ShownRows {
        selection: "clock".into(),
        shown_at: 0,
        rows: vec![Some(Row {
            reference: "session:codex:earlier".into(),
            hits: vec![],
            title: None,
        })],
    };
    replace_listing(&path, Some("4242:100".into()), &shown, |path, bytes| {
        polylogue_engine::atomic_write::write_atomic(path, bytes, None)
    });
    assert!(read_listing(&path, Some("4242:100".into())).is_ok());
    assert_eq!(
        read_listing(&path, Some("5151:900".into())).unwrap_err(),
        "no list has been printed in this terminal yet"
    );
    assert!(read_listing(&path, None).is_err());
}
