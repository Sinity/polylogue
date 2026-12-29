use super::*;
use serde_json::json;

fn identity(text: &str, options: &Options) -> Result<QueryId, Failure> {
    Ok(polylogue_query::compile(text, options)?.query_id())
}

fn options() -> Options {
    Options {
        clock: query_language::time::Clock::new(
            jiff::Timestamp::from_millisecond(1_791_367_200_000).unwrap(),
            query_language::time::DaySetting::new(
                jiff::tz::TimeZone::get("Europe/Warsaw").unwrap(),
                jiff::civil::Time::constant(4, 0, 0, 0),
            )
            .unwrap(),
        ),
        origins: vec!["claude-code".into()],
        page_size: Some(1),
        random_seed: Some(9),
        embeddings: false,
        self_session: None,
        here: None,
        seen_marks_of: None,
        fields: vec![],
        conversation_session: None,
    }
}
fn position() -> ReadPosition {
    ReadPosition {
        index_instance: "synthetic-generation".into(),
        index: 3,
        inputs: 2,
        authored: 2,
        queries: 2,
    }
}

#[test]
fn continuation_authenticates_question_clock_seed_and_read_context() {
    let options = options();
    let text = "since:7d | sort by id";
    let program = polylogue_store::query::compile(text, &options).unwrap();
    assert_eq!(program.resolved_times.len(), 1);
    let query_id = identity(text, &options).unwrap();
    let seal = CursorSeal::new([7; 32]);
    let context = context(query_id, &position(), (1, 2), &options, &program, 9, false).unwrap();
    let row: serde_json::Map<String, Value> = program
        .order
        .iter()
        .enumerate()
        .map(|(i, key)| (key.column.clone(), json!(i)))
        .collect();
    let row_values = Value::Object(row);
    let paging = Paging {
        seal: &seal,
        context,
    };
    let token = beside_row(&program, &row_values, &paging, false, 40).unwrap();
    let opened = open(&token, &seal, query_id, &position(), (1, 2), &options).unwrap();
    assert_eq!(opened.context.clock, options.clock);
    assert_eq!(opened.context.random_seed, 9);
    assert!(opened.context.resolved_times.is_empty());
    polylogue_store::query::continuation::check_resolved_times(
        &opened.context,
        &program.resolved_times,
    )
    .unwrap();
    let expected_after: Vec<Value> = program
        .order
        .iter()
        .map(|key| row_values[&key.column].clone())
        .collect();
    assert_eq!(
        place(&opened, &program, &options, false).unwrap(),
        Place {
            position: Some(expected_after.clone()),
            before: false,
            offset: 40,
        }
    );
    // The cursor of the page before the row is sealed with its side.
    let back = beside_row(&program, &row_values, &paging, true, 40).unwrap();
    let back = open(&back, &seal, query_id, &position(), (1, 2), &options).unwrap();
    assert_eq!(
        place(&back, &program, &options, false).unwrap(),
        Place {
            position: Some(expected_after),
            before: true,
            offset: 40,
        }
    );
    // The cursor was read at index 3, archive 2 and index file (1, 2): a
    // reader that has advanced still honours it; one behind it, or on a
    // different index file, does not.
    let mut ahead = position();
    ahead.index = 4;
    ahead.inputs = 3;
    ahead.authored = 3;
    ahead.queries = 3;
    open(&token, &seal, query_id, &ahead, (1, 2), &options).unwrap();
    let mut behind_index = position();
    behind_index.index = 2;
    let mut behind_archive = position();
    behind_archive.authored = 1;
    for (read_position, index_file, reason) in [
        (behind_index, (1, 2), "index position is unavailable"),
        (behind_archive, (1, 2), "authored position is unavailable"),
        (position(), (1, 3), "index was replaced"),
    ] {
        let failure = open(
            &token,
            &seal,
            query_id,
            &read_position,
            index_file,
            &options,
        )
        .unwrap_err();
        assert_eq!(failure.code(), "stale_cursor");
        assert!(failure.message.contains(reason), "{failure:?}");
    }
    let other = identity("since:3d | sort by id", &options).unwrap();
    assert_eq!(
        open(&token, &seal, other, &position(), (1, 2), &options)
            .unwrap_err()
            .code(),
        "invalid_query"
    );
    let mut tampered = token.into_bytes();
    let last = tampered.len() - 1;
    tampered[last] = if tampered[last] == b'0' { b'1' } else { b'0' };
    assert_eq!(
        open(
            std::str::from_utf8(&tampered).unwrap(),
            &seal,
            query_id,
            &position(),
            (1, 2),
            &options
        )
        .unwrap_err()
        .code(),
        "invalid_query"
    );
}

#[test]
fn authenticated_retired_context_and_changed_definitions_refuse_continuation() {
    let options = options();
    let program = polylogue_store::query::compile("sessions", &options).unwrap();
    let query_id = identity("sessions", &options).unwrap();
    let seal = CursorSeal::new([8; 32]);
    let context = context(query_id, &position(), (1, 2), &options, &program, 9, false).unwrap();
    let continuation = Continuation {
        context,
        after: OrderPosition {
            values: vec![Value::Null; program.order.len()],
            row_identity: "row-a".into(),
        },
    };
    let token = seal.seal(&continuation).unwrap();
    let mut newer = position();
    newer.index_instance = "rebuilt-generation".into();
    assert_eq!(
        open(token.as_str(), &seal, query_id, &newer, (1, 2), &options)
            .unwrap_err()
            .code(),
        "stale_cursor"
    );
    // Generation only matters after authentication by this archive's key.
    let rebuilt_seal = CursorSeal::new([9; 32]);
    assert_eq!(
        open(
            token.as_str(),
            &rebuilt_seal,
            query_id,
            &newer,
            (1, 2),
            &options
        )
        .unwrap_err()
        .code(),
        "invalid_query"
    );
    assert_eq!(
        open(
            token.as_str(),
            &rebuilt_seal,
            query_id,
            &position(),
            (1, 2),
            &options
        )
        .unwrap_err()
        .code(),
        "invalid_query",
        "a cursor naming the current generation that does not authenticate was never sealed here"
    );
    assert_eq!(
        open("broken", &rebuilt_seal, query_id, &newer, (1, 2), &options)
            .unwrap_err()
            .code(),
        "invalid_query"
    );
    for compiler in ["shared-query-v1", "shared-query-v2", "shared-query-v6"] {
        let mut retired = continuation.clone();
        if compiler == "shared-query-v6" {
            retired.after.values.pop().unwrap();
        }
        retired
            .context
            .versions
            .insert("compiler".into(), compiler.into());
        assert_eq!(
            place(&retired, &program, &options, false)
                .unwrap_err()
                .code(),
            "stale_cursor"
        );
    }
    let mut changed = program.clone();
    changed.definitions.push(polylogue_query::Definition {
        name: "saved".into(),
        revision: "new-revision".into(),
    });
    assert_eq!(
        place(&continuation, &changed, &options, false)
            .unwrap_err()
            .code(),
        "stale_cursor"
    );
    let mut changed = options.clone();
    changed.fields = vec!["title".into()];
    assert_eq!(
        place(&continuation, &program, &changed, false)
            .unwrap_err()
            .code(),
        "invalid_query"
    );
}

#[test]
fn definition_order_does_not_retire_the_same_question() {
    let options = options();
    let mut program = polylogue_store::query::compile("sessions", &options).unwrap();
    program.definitions = ["a", "b"]
        .map(|name| polylogue_query::Definition {
            name: name.into(),
            revision: format!("{name}-revision"),
        })
        .to_vec();
    let mut continuation = Continuation {
        context: context(
            identity("sessions", &options).unwrap(),
            &position(),
            (1, 2),
            &options,
            &program,
            9,
            false,
        )
        .unwrap(),
        after: OrderPosition {
            values: vec![Value::Null; program.order.len()],
            row_identity: "row-a".into(),
        },
    };
    continuation
        .context
        .versions
        .insert(OFFSET.into(), "0".into());
    program.definitions.reverse();
    place(&continuation, &program, &options, false).unwrap();
}

#[test]
fn resolution_vector_size_does_not_grow_the_authenticated_continuation() {
    let options = options();
    let mut program = polylogue_store::query::compile("since:7d | sort by id", &options).unwrap();
    let time = program.resolved_times[0].clone();
    program.resolved_times = vec![time; 2000];
    let query_id = identity("since:7d | sort by id", &options).unwrap();
    let mut context = context(query_id, &position(), (1, 2), &options, &program, 9, false).unwrap();
    context.versions.insert(OFFSET.into(), "0".into());
    let continuation = Continuation {
        context,
        after: OrderPosition {
            values: vec![Value::Null; program.order.len()],
            row_identity: "synthetic-row".into(),
        },
    };
    let seal = CursorSeal::new([7; 32]);
    let token = seal.seal(&continuation).unwrap();
    assert!(token.as_str().len() < 4096);
    place(&continuation, &program, &options, false).unwrap();
    program.resolved_times[1].expression = "another expression".into();
    assert_eq!(
        place(&continuation, &program, &options, false)
            .unwrap_err()
            .code(),
        "stale_cursor"
    );
}

/// Every way a listing can be refused, each with its own reason, and what
/// may change without refusing it.
#[test]
fn a_listing_goes_on_or_is_refused_with_the_reason() {
    const PRICES: &str = polylogue_store::selection::PRICES_VERSION;
    let options = options();
    type Change = fn(&mut CursorContext, &mut BTreeMap<String, String>, &mut Option<&'static str>);
    let settings = Some("the settings or data used by this query changed");
    let ranking = Some("the full-text ranking changed since the first page");
    let ranked = "messages where walrus";
    let measured = "sessions | measure facets:deep";
    // (what changes, query, refusal of a cursor, refusal of a waiting listing)
    type Case = (
        &'static str,
        &'static str,
        Change,
        Option<&'static str>,
        Option<&'static str>,
    );
    let cases: [Case; 12] = [
        ("nothing", ranked, |_, _, _| {}, None, None),
        (
            "the settings",
            "sessions",
            |_, operation, _| {
                operation.insert("operation_context".into(), "b".into());
            },
            settings,
            settings,
        ),
        (
            "the ranking provider",
            "sessions",
            |_, operation, _| {
                operation.insert("ranking_identity".into(), "b".into());
            },
            settings,
            settings,
        ),
        (
            "the prices",
            "sessions",
            |now, _, _| {
                now.versions.insert(PRICES.into(), "b".into());
            },
            Some("the price catalog changed"),
            Some("the price catalog changed"),
        ),
        (
            "rows written since",
            "sessions",
            |now, _, _| {
                now.read_positions.insert("index".into(), "4".into());
            },
            None,
            None,
        ),
        (
            "rows written since, measured",
            measured,
            |now, _, _| {
                now.read_positions.insert("index".into(), "4".into());
            },
            Some("the measurement population changed"),
            None,
        ),
        (
            "authored records since, measured",
            measured,
            |now, _, _| {
                now.read_positions.insert("authored".into(), "3".into());
            },
            Some("the measurement population changed"),
            None,
        ),
        (
            "saved queries since, measured",
            measured,
            |now, _, _| {
                now.read_positions.insert("queries".into(), "3".into());
            },
            None,
            None,
        ),
        (
            "search text, ranked by relevance",
            ranked,
            |_, _, search| *search = Some("later"),
            ranking,
            None,
        ),
        (
            "search text, in a stated order",
            "messages where walrus | sort by id",
            |_, _, search| *search = Some("later"),
            None,
            None,
        ),
        (
            "search text gone, ranked by relevance",
            ranked,
            |_, _, search| *search = None,
            ranking,
            None,
        ),
        (
            "search text, not read",
            "sessions",
            |_, _, search| *search = Some("later"),
            None,
            None,
        ),
    ];
    for (change, text, apply, of_cursor, of_waiting) in cases {
        let program = polylogue_store::query::compile(text, &options).unwrap();
        let query_id = identity(text, &options).unwrap();
        let mut first =
            context(query_id, &position(), (1, 2), &options, &program, 9, false).unwrap();
        let mut operation = BTreeMap::from([("operation_context".to_owned(), "a".to_owned())]);
        first.versions.extend(operation.clone());
        first.versions.insert(PRICES.into(), "a".into());
        first.versions.insert(OFFSET.into(), "40".into());
        let mut prepared = first.clone();
        seal_search_position(&mut first, Some("first".into()));
        let arity = match &program.measure {
            Some(measure) => crate::daemon::measure::find_checked(&measure.what)
                .unwrap()
                .0
                .paging()
                .map_or(0, |paging| paging.arity()),
            None => program.order.len(),
        };
        let cursor = Continuation {
            context: first,
            after: OrderPosition {
                values: vec![Value::Null; arity],
                row_identity: "row-a".into(),
            },
        };
        let mut search = Some("first");
        apply(&mut prepared, &mut operation, &mut search);
        let now = Now {
            operation: &operation,
            prepared: &prepared,
            search,
            program: &program,
            options: &options,
            why: false,
        };
        for (began, refusal, offset) in [
            (Began::Cursor(&cursor), of_cursor, 40),
            (Began::Waiting(&cursor.context.versions), of_waiting, 0),
        ] {
            match (go_on(began, &now), refusal) {
                (Ok(place), None) => assert_eq!(place.offset, offset, "{change}"),
                (Err(failure), Some(reason)) => {
                    assert_eq!(failure.code(), "stale_cursor", "{change}");
                    assert_eq!(failure.message, reason, "{change}");
                }
                (outcome, _) => panic!("{change}: {outcome:?}, expected {refusal:?}"),
            }
        }
        let mut earlier = cursor.context.versions.clone();
        earlier.remove(PRICES);
        let operation = BTreeMap::from([("operation_context".to_owned(), "a".to_owned())]);
        let now = Now {
            operation: &operation,
            ..now
        };
        assert_eq!(
            go_on(Began::Waiting(&earlier), &now).unwrap_err().message,
            "the index generation changed"
        );
    }
}
