use super::*;
use crate::fixture::writer::{WriterArchive, event, message_in};

/// An archive whose session `session` (a full ID) holds a prompt and the
/// events `events` (kind and time in ms, `None` untimed).
fn with_events(session: &str, events: &[(&str, Option<i64>)]) -> WriterArchive {
    let mut f = WriterArchive::new();
    f.events = events
        .iter()
        .map(|&(kind, at)| {
            let mut e = event(session, kind, at.unwrap_or(0), None);
            if at.is_none() {
                e.at = None;
                e.at_quality = polylogue_model::TimeQuality::Unknown;
                e.at_precision = None;
            }
            e
        })
        .collect();
    f.write_session(
        polylogue_model::Session::new(
            polylogue_model::SessionId::parse(session).unwrap(),
            polylogue_model::SessionKind::Main,
        ),
        vec![message_in(
            session,
            &format!("{session}:p"),
            polylogue_model::Role::User,
            1,
            vec![polylogue_model::Block::Text {
                text: "a prompt".into(),
            }],
        )],
    );
    f
}

/// The event kinds of `f` in the order of their IDs, which the writer
/// derives from their content.
fn kinds_by_id(f: &WriterArchive) -> Vec<String> {
    f.rows("SELECT kind FROM event ORDER BY id")
        .into_iter()
        .map(|row| row["kind"].as_str().unwrap().to_owned())
        .collect()
}

/// `pair` in the order of their IDs, reversed when `!ascending`.
fn tie(order: &[String], pair: [&'static str; 2], ascending: bool) -> [&'static str; 2] {
    let at = |kind: &str| order.iter().position(|k| k == kind).unwrap();
    let mut pair = pair;
    pair.sort_by_key(|kind| at(kind));
    if !ascending {
        pair.reverse();
    }
    pair
}

fn kinds_from(
    reader: &Reader<'_>,
    selection: &PreparedSelection<'_>,
    from: Option<&OrderPosition>,
) -> Vec<String> {
    let mut out = vec![];
    reader
        .visit_selection::<StoreError>(
            selection,
            from.map_or(crate::read::VisitFrom::First, crate::read::VisitFrom::At),
            None,
            |row| {
                out.push(row.values["kind"].as_str().unwrap().to_owned());
                Ok(ControlFlow::Continue(()))
            },
        )
        .unwrap();
    out
}

fn positions(reader: &Reader<'_>, selection: &PreparedSelection<'_>) -> Vec<OrderPosition> {
    let mut out = vec![];
    reader
        .visit_selection::<StoreError>(selection, crate::read::VisitFrom::First, None, |row| {
            out.push(row.position);
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    out
}

fn poison_first_event(conn: &rusqlite::Connection) {
    assert_eq!(
        crate::content::poison_data(
            conn,
            "event_parse",
            "pk = (SELECT statement_pk FROM event ORDER BY id LIMIT 1)",
            [],
        )
        .unwrap(),
        1,
    );
}

#[test]
fn row_continuation_resumes_at_its_start_key() {
    let fixture = with_events(
        "test:session",
        &[
            ("synthetic-a", None),
            ("synthetic-b", None),
            ("synthetic-c", None),
        ],
    );
    let order = kinds_by_id(&fixture);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let selection = reader
        .prepare_query_selection("events | sort by id", &options())
        .unwrap();
    let keys = positions(&reader, &selection);
    drop(reader);
    drop(pool);
    // An earlier body that cannot decode is never read by a continuation.
    let conn = crate::archive::open_write(&fixture.archive.index_db(), 1).unwrap();
    poison_first_event(&conn);
    drop(conn);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let selection = reader
        .prepare_query_selection("events | sort by id", &options())
        .unwrap();
    assert_eq!(kinds_from(&reader, &selection, Some(&keys[1])), order[1..]);
    assert_eq!(kinds_from(&reader, &selection, Some(&keys[2])), order[2..]);
}

fn options() -> Options {
    Options {
        page_size: Some(1),
        random_seed: Some(7),
        ..crate::fixture::options::query_options("2026-10-29T12:00:00Z", "Etc/UTC", 0, &["test"])
    }
}

#[test]
fn reverse_selection_mirrors_nulls_ties_and_selection_stages() {
    let fixture = with_events(
        "test:session",
        &[
            ("unknown-a", None),
            ("early", Some(1000)),
            ("late-a", Some(2000)),
            ("late-b", Some(2000)),
            ("unknown-b", None),
        ],
    );
    let order = kinds_by_id(&fixture);
    let late = |ascending| tie(&order, ["late-a", "late-b"], ascending);
    let unknown = |ascending| tie(&order, ["unknown-a", "unknown-b"], ascending);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let options = options();
    for (query, expected) in [
        (
            "events | sort by at desc, id asc",
            [&late(true)[..], &["early"][..], &unknown(true)[..]].concat(),
        ),
        (
            "events | sort by at asc, id desc",
            [&["early"][..], &late(false)[..], &unknown(false)[..]].concat(),
        ),
        (
            "events | sort by at desc, id asc | offset 1 | limit 3",
            vec![late(true)[1], "early", unknown(true)[0]],
        ),
    ] {
        let selection = reader.prepare_query_selection(query, &options).unwrap();
        let keys = positions(&reader, &selection);
        assert_eq!(kinds_from(&reader, &selection, None), expected, "{query}");
        for (end, key) in keys.iter().enumerate() {
            let mut reverse = vec![];
            reader
                .visit_selection::<StoreError>(
                    &selection,
                    crate::read::VisitFrom::Before(key),
                    None,
                    |row| {
                        reverse.push(row.values["kind"].as_str().unwrap().to_owned());
                        Ok(ControlFlow::Continue(()))
                    },
                )
                .unwrap();
            let before: Vec<String> = expected[..end]
                .iter()
                .rev()
                .map(|kind| (*kind).to_owned())
                .collect();
            assert_eq!(reverse, before, "{query}, before row {end}");
            let after: Vec<String> = expected[end..]
                .iter()
                .map(|kind| (*kind).to_owned())
                .collect();
            assert_eq!(
                kinds_from(&reader, &selection, Some(key)),
                after,
                "{query}, from row {end}"
            );
        }
    }
}

#[test]
fn reverse_callback_stops_before_poisoned_earlier_body() {
    let fixture = with_events(
        "test:session",
        &[("first", None), ("second", None), ("third", None)],
    );
    // In ID order: the poisoned body, the row before the start, the start.
    let order = kinds_by_id(&fixture);
    let starts: Vec<(String, OrderPosition)> = {
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        ["events | sort by id", "events | sort by id | limit 3"]
            .into_iter()
            .map(|query| {
                let selection = reader.prepare_query_selection(query, &options()).unwrap();
                (query.to_owned(), positions(&reader, &selection)[2].clone())
            })
            .collect()
    };
    let conn = crate::archive::open_write(&fixture.archive.index_db(), 1).unwrap();
    poison_first_event(&conn);
    drop(conn);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    for (query, start) in starts {
        let selection = reader.prepare_query_selection(&query, &options()).unwrap();
        let mut found = vec![];
        reader
            .visit_selection::<StoreError>(
                &selection,
                crate::read::VisitFrom::Before(&start),
                None,
                |row| {
                    found.push(row.values["kind"].clone());
                    Ok(ControlFlow::Break(()))
                },
            )
            .unwrap();
        assert_eq!(found, vec![Value::String(order[1].clone())]);
        assert!(
            reader
                .visit_selection::<StoreError>(
                    &selection,
                    crate::read::VisitFrom::Before(&start),
                    None,
                    |_| Ok(ControlFlow::Continue(()))
                )
                .is_err()
        );
    }
}

#[test]
fn last_selection_visit_reverses_the_complete_forward_order() {
    let fixture = with_events(
        "test:reverse",
        &[
            ("unknown", None),
            ("early", Some(1000)),
            ("late-a", Some(2000)),
            ("late-b", Some(2000)),
        ],
    );
    let late = tie(&kinds_by_id(&fixture), ["late-a", "late-b"], true);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    for (query, expected) in [
        (
            "events | sort by at desc, id asc",
            vec![late[0], late[1], "early", "unknown"],
        ),
        (
            "events | sort by at desc, id asc | offset 1 | limit 2",
            vec![late[1], "early"],
        ),
    ] {
        let selection = reader.prepare_query_selection(query, &options()).unwrap();
        let forward = kinds_from(&reader, &selection, None);
        assert_eq!(forward, expected, "{query}");
        let mut reverse = Vec::new();
        reader
            .visit_selection::<StoreError>(&selection, crate::read::VisitFrom::Last, None, |row| {
                reverse.push(row.values["kind"].as_str().unwrap().to_owned());
                Ok(ControlFlow::Continue(()))
            })
            .unwrap();
        assert_eq!(
            reverse,
            forward.into_iter().rev().collect::<Vec<_>>(),
            "{query}"
        );
    }
}
