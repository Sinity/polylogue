use super::*;
use crate::{StoreError, measure, read::ParentIssue};

fn usage(f: &WriterArchive, id: &str) -> crate::Result<measure::Totals> {
    let pool = f.reads()?;
    let reader = pool.reader()?;
    let selection = measure::Selection {
        sessions: Some(vec![f.session_pk(id)]),
        ..Default::default()
    };
    let mut sessions = measure::sessions(&reader, &selection)?;
    assert_eq!(sessions.len(), 1);
    Ok(sessions.pop().unwrap().with_parents)
}

fn listing(reader: &crate::Reader<'_>, query: &str, expected: &[&str]) {
    let mut opts = options();
    opts.fields = vec!["id".into()];
    opts.page_size = Some(10);
    let program = crate::query::compile(query, &opts).unwrap();
    let page = reader.query_page(&program, None).unwrap();
    assert_eq!(
        page.rows
            .iter()
            .map(|r| r["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        expected,
        "{query}"
    );
    assert_eq!(
        reader.query_count(&program).unwrap(),
        Some((expected.len() as u64, 0)),
        "{query}"
    );
}

fn response(session: &str, id: &str, dollars: i64) -> Message {
    priced(session, id, 1000, dollars * 1_000_000_000)
}

fn fork(parent: &str, child: &str, point: &str) -> polylogue_model::Link {
    polylogue_model::Link {
        branch_point: Some(MessageId::parse(point).unwrap()),
        ..link(LinkKind::Fork, parent, child)
    }
}

fn check_population(f: &WriterArchive, id: &str, expected: &[&str], dollars: i64) {
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let messages = reader.messages(&session_of(id).id, true).unwrap();
    assert_eq!(
        messages
            .iter()
            .map(|m| m.id.to_string())
            .collect::<Vec<_>>(),
        expected
    );
    let usage = usage(f, id).unwrap();
    assert_eq!(usage.messages, Some(expected.len() as u64));
    assert_eq!(usage.tokens.input.tokens, dollars as u64 * 4_000_000);
    assert_eq!(
        usage.api_cost.known.unwrap().nusd(),
        dollars * 1_000_000_000
    );
    assert_eq!(
        rows(
            f,
            &format!("sessions where id:{id}"),
            &["cost_with_parents"]
        )[0]["cost_with_parents"],
        dollars,
        "{id}"
    );
}

#[test]
fn cost_with_parents_counts_both_sides_of_a_branch() {
    let mut f = WriterArchive::new();
    f.events
        .push(event("test:p", "active_leaf", 2000, Some("test:b")));
    f.write_session(
        session_of("test:p"),
        vec![
            response("test:p", "test:a", 2),
            response("test:p", "test:b", 5),
        ],
    );
    f.links.push(fork("test:p", "test:c", "test:b"));
    f.write_session(
        session_of("test:c"),
        vec![response("test:c", "test:own", 7)],
    );
    let parent = &rows(&f, "sessions where id:test:p", &["cost", "messages"])[0];
    assert_eq!(parent["messages"], 1);
    assert_eq!(parent["cost"], 7);
    check_population(&f, "test:c", &["test:a", "test:b", "test:own"], 14);
    check_population(&f, "test:p", &["test:a", "test:b"], 7);

    // A replacement parse changes only the fork point. Each read, including
    // its count, must use the links in its own snapshot, even before summary.
    let pool = f.reads().unwrap();
    let old = pool.reader().unwrap();
    let query = "sessions where physical:true cost_with_parents > 10usd";
    listing(&old, query, &["test:c"]);
    f.links.push(fork("test:p", "test:c", "test:a"));
    f.reparse_session_underived(
        "input-c",
        session_of("test:c"),
        vec![response("test:c", "test:own", 7)],
    );
    listing(&old, query, &["test:c"]);
    listing(&pool.reader().unwrap(), query, &[]);
    check_population(&f, "test:c", &["test:a", "test:own"], 9);
}

#[test]
fn cost_with_parents_cuts_in_copy_order() {
    let mut f = WriterArchive::new();
    let a = response("test:source", "test:a", 2);
    let b = response("test:source", "test:b", 3);
    f.write_session(session_of("test:source"), vec![a.clone(), b.clone()]);
    f.write_session(
        session_of("test:copy"),
        vec![b, a, response("test:copy", "test:tail", 20)],
    );
    for (id, point) in [("test:left", "test:b"), ("test:right", "test:a")] {
        f.links.push(fork("test:copy", id, point));
        f.write_session(session_of(id), vec![response(id, &format!("{id}-own"), 7)]);
    }
    check_population(&f, "test:source", &["test:a", "test:b"], 5);
    check_population(&f, "test:copy", &["test:b", "test:a", "test:tail"], 25);
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    listing(
        &reader,
        "sessions where physical:true cost_with_parents >= 10usd | sort by cost_with_parents desc",
        &["test:copy", "test:right", "test:left"],
    );
    check_population(&f, "test:left", &["test:b", "test:left-own"], 10);
    check_population(
        &f,
        "test:right",
        &["test:b", "test:a", "test:right-own"],
        12,
    );
}

#[test]
fn cost_with_parents_cuts_before_classifying_responses() {
    let mut f = WriterArchive::new();
    let mut unpriced = response("test:p", "test:unpriced", 3);
    unpriced.model = Some("unknown-model".into());
    let mut unknown = response("test:p", "test:unknown", 5);
    unknown.production.response_boundary_unknown = Some(true);
    f.write_session(
        session_of("test:p"),
        vec![
            unpriced,
            response("test:p", "test:priced", 2),
            unknown,
            prompt("test:p", "test:point", 1000),
            response("test:p", "test:tail", 20),
        ],
    );
    f.links.push(fork("test:p", "test:c", "test:point"));
    f.write_session(
        session_of("test:c"),
        vec![response("test:c", "test:own", 7)],
    );
    f.links.push(fork("test:p", "test:d", "test:unpriced"));
    f.write_session(
        session_of("test:d"),
        vec![prompt("test:d", "test:question", 1000)],
    );
    let d = usage(&f, "test:d").unwrap();
    assert_eq!(d.messages, Some(1));
    assert_eq!(d.tokens.input.tokens, 12_000_000);
    assert_eq!(d.api_cost.unpriced_messages, 1);
    assert_eq!(d.api_cost.known, None);
    assert!(
        rows(&f, "sessions where id:test:d", &["cost_with_parents"])[0]["cost_with_parents"]
            .is_null()
    );

    let c = usage(&f, "test:c").unwrap();
    assert_eq!(c.messages, None);
    assert_eq!(c.known_response_messages, 3);
    assert_eq!(c.tokens.input.tokens, 48_000_000);
    assert!(c.tokens.input.response_total_unknown);
    assert_eq!(
        (c.api_cost.priced_messages, c.api_cost.unpriced_messages),
        (2, 1)
    );
    assert!(c.api_cost.partial() && c.api_cost.response_total_unknown);
    assert_eq!(c.api_cost.known.unwrap().nusd(), 9_000_000_000);
    assert_eq!(
        rows(&f, "sessions where id:test:c", &["cost_with_parents"])[0]["cost_with_parents"],
        9
    );
}

#[test]
fn repeated_copies_count_once_and_conflicting_orders_make_cost_unknown() {
    let mut f = WriterArchive::new();
    let a = response("test:p", "test:a", 2);
    let b = response("test:p", "test:b", 3);
    let own = response("test:c", "test:own", 7);
    f.write_session(session_of("test:p"), vec![a.clone(), b.clone()]);
    for input in ["first", "second"] {
        f.write_from(
            input,
            session_of("test:c"),
            vec![a.clone(), b.clone(), own.clone()],
        );
    }
    check_population(&f, "test:c", &["test:a", "test:b", "test:own"], 12);
    f.write_from("third", session_of("test:c"), vec![b, a, own]);
    assert!(
        matches!(usage(&f, "test:c"), Err(StoreError::IncompleteParents(issue)) if matches!(*issue, ParentIssue::ConflictingOrder { .. }))
    );
    let c = &rows(
        &f,
        "sessions where id:test:c",
        &["cost", "cost_with_parents"],
    )[0];
    assert_eq!(c["cost"], 7);
    assert!(c["cost_with_parents"].is_null());
}

#[test]
fn unresolved_parent_populations_are_unknown_in_filters_and_counts() {
    let mut f = WriterArchive::new();
    for (id, links) in [
        ("test:a", vec![fork("test:b", "test:a", "test:b-msg")]),
        ("test:b", vec![fork("test:a", "test:b", "test:a-msg")]),
        (
            "test:c",
            vec![
                fork("test:a", "test:c", "test:a-msg"),
                fork("test:b", "test:c", "test:b-msg"),
            ],
        ),
        (
            "test:d",
            vec![fork("test:absent", "test:d", "test:missing")],
        ),
        ("test:e", vec![]),
    ] {
        f.links = links;
        f.write_session(session_of(id), vec![response(id, &format!("{id}-msg"), 1)]);
    }
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    listing(
        &reader,
        "sessions where physical:true cost_with_parents:unknown | sort by id",
        &["test:a", "test:b", "test:c", "test:d"],
    );
    listing(
        &reader,
        "sessions where physical:true cost_with_parents > 0usd",
        &["test:e"],
    );
    for id in ["test:a", "test:b", "test:c", "test:d"] {
        let Err(StoreError::IncompleteParents(issue)) = reader.messages(&session_of(id).id, true)
        else {
            panic!("strict read accepted {id}")
        };
        assert!(
            matches!(usage(&f, id), Err(StoreError::IncompleteParents(other)) if issue == other)
        );
    }
}

#[test]
fn a_fork_inherits_shared_chatgpt_nodes_held_in_another_conversation() {
    let mut f = WriterArchive::new();
    // Both conversations state the same first response, with no link or
    // explicit prefix. One owns it and the other composes it from its source.
    for id in ["chatgpt:a", "chatgpt:b"] {
        f.write_session(
            session_of(id),
            vec![
                response(id, "chatgpt:shared", 2),
                response(id, &format!("{id}-own"), 5),
            ],
        );
    }
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let owner = reader
        .message_session(&MessageId::parse("chatgpt:shared").unwrap())
        .unwrap()
        .unwrap();
    let parent = if owner.to_string() == "chatgpt:a" {
        "chatgpt:b"
    } else {
        "chatgpt:a"
    };
    let point = format!("{parent}-own");
    f.links.push(fork(parent, "chatgpt:c", &point));
    f.write_session(
        session_of("chatgpt:c"),
        vec![response("chatgpt:c", "chatgpt:c-own", 7)],
    );
    assert_eq!(
        rows(&f, &format!("sessions where id:{parent}"), &["cost"])[0]["cost"],
        5
    );
    check_population(&f, parent, &["chatgpt:shared", &point], 7);
    check_population(
        &f,
        "chatgpt:c",
        &["chatgpt:shared", &point, "chatgpt:c-own"],
        14,
    );
}

#[test]
fn a_deadline_in_the_parent_walk_interrupts_the_calling_query() {
    let mut f = WriterArchive::new();
    f.write_session(
        session_of("test:p"),
        (0..100)
            .map(|i| response("test:p", &format!("test:m{i}"), 1))
            .collect(),
    );
    f.links.push(fork("test:p", "test:c", "test:m99"));
    f.write_session(
        session_of("test:c"),
        vec![response("test:c", "test:own", 7)],
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let sql = format!(
        "SELECT {} AS cost FROM session s WHERE s.id='test:c'",
        crate::session_sql::cost_with_parents("s")
    );
    crate::cancellation::interrupt_on(reader.conn().unwrap(), || {
        Err(StoreError::ReadDeadlineExceeded)
    })
    .unwrap();
    let error = reader.query(&sql, &[]).unwrap_err();
    assert!(
        matches!(error, StoreError::ReadDeadlineExceeded),
        "{error:?}"
    );
}
