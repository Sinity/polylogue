//! A copy's rows are shown in the session that alone records the copy's ID;
//! a message name moves with it only when its parser typed it as carrying
//! its session (docs/sessions.md, names and references).
use super::*;
use polylogue_model::IdKind;
use serde_json::json;

const NAME: &str = "c~user-0123456789abcdef-0";
const SCOPED: &str = "1:c#id:1:x";

fn copy_rows(named: IdKind, scoped: IdKind) -> Vec<MessageRow> {
    let first = text_message(NAME, "c", Role::User, "first", None);
    let mut second = text_message(SCOPED, "c", Role::Assistant, "", Some("end_turn"));
    second.parent = Some(first.id.clone());
    second.blocks = vec![Block::ToolCall {
        written_text: None,
        run_by_script: false,
        call_id: Some(format!("{SCOPED}:code1")),
        tool: Some("code_execution".into()),
        action: polylogue_model::ToolAction::Code,
        input: Json::Null,
        command: Some("print(1)".into()),
        path: None,
    }];
    vec![
        MessageRow {
            id_kind: named,
            ..row(0, first)
        },
        MessageRow {
            id_kind: scoped,
            ..row(10, second)
        },
    ]
}

fn claim(input: &str, session: &str, copy: Option<&str>) -> Batch {
    let mut b = batch(input, Route::Live, 0, vec![], &[session]);
    b.parse[0].output.sessions[0].aliases = copy.map(sid).into_iter().collect();
    b
}

fn store(w: &TestArchive, b: Batch) {
    w.store_reading(b, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
}

fn replace(w: &TestArchive, mut b: Batch) {
    let mut parse = Replacement::new().unwrap();
    parse.push(b.parse.remove(0)).unwrap();
    w.writer.replace_chain(b.input, 1, b.length, parse).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
}

fn shown(w: &TestArchive) -> Vec<Json> {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader()
        .unwrap()
        .query(
            "SELECT m.id, s.id AS session, m.parent_id AS parent,
                    (SELECT group_concat(b.call_id) FROM block b WHERE b.message_pk=m.pk) AS call
             FROM message m JOIN session s ON s.pk=m.session_pk ORDER BY m.id",
            &[],
        )
        .unwrap()
}

fn expected(session: &str, name: &str, scoped: &str) -> Vec<Json> {
    let mut rows = vec![
        json!({"id": format!("claude-code:{name}"), "session": format!("claude-code:{session}"),
               "parent": null, "call": null}),
        json!({"id": format!("claude-code:{scoped}"), "session": format!("claude-code:{session}"),
               "parent": format!("claude-code:{name}"), "call": format!("{scoped}:code1")}),
    ];
    rows.sort_by_key(|row| row["id"].as_str().unwrap().to_owned());
    rows
}

/// A provider's own ID is kept as written even when it is spelled like a
/// content name or a scoped ID of a session another session records: the
/// rows move to the recording session, their names do not.
#[test]
fn a_native_id_spelled_like_a_copys_name_is_kept() {
    for claim_first in [false, true] {
        let w = test_archive();
        let copy = batch(
            "copy",
            Route::Live,
            0,
            copy_rows(IdKind::Native, IdKind::Native),
            &["c"],
        );
        if claim_first {
            store(&w, claim("names", "h", Some("c")));
            store(&w, copy);
        } else {
            store(&w, copy);
            store(&w, claim("names", "h", Some("c")));
        }
        assert_eq!(
            shown(&w),
            expected("h", NAME, SCOPED),
            "claim first: {claim_first}"
        );
    }
}

/// A content-named and a scoped message of a copy, the parent naming one
/// and the call named after the other, are shown under the recording
/// session's names whichever arrives first.
#[test]
fn a_copys_typed_names_follow_the_recording_session_in_either_order() {
    for claim_first in [false, true] {
        let w = test_archive();
        let copy = batch(
            "copy",
            Route::Live,
            0,
            copy_rows(IdKind::Content, IdKind::Scoped),
            &["c"],
        );
        if claim_first {
            store(&w, claim("names", "h", Some("c")));
            store(&w, copy);
        } else {
            store(&w, copy);
            store(&w, claim("names", "h", Some("c")));
        }
        assert_eq!(
            shown(&w),
            expected("h", "h~user-0123456789abcdef-0", "1:h#id:1:x"),
            "claim first: {claim_first}"
        );
    }
}

/// Two sessions recording the same copy leave it naming itself; when one
/// withdraws its claim, the copy's rows and names move to the other.
#[test]
fn a_contested_copy_names_itself_until_one_claim_remains() {
    let w = test_archive();
    store(&w, claim("names-h", "h", Some("c")));
    store(&w, claim("names-k", "k", Some("c")));
    store(
        &w,
        batch(
            "copy",
            Route::Live,
            0,
            copy_rows(IdKind::Content, IdKind::Scoped),
            &["c"],
        ),
    );
    assert_eq!(shown(&w), expected("c", NAME, SCOPED));
    replace(&w, claim("names-k", "k", None));
    assert_eq!(
        shown(&w),
        expected("h", "h~user-0123456789abcdef-0", "1:h#id:1:x")
    );
    // A second claim contests it again: the rows return to the copy.
    replace(&w, claim("names-k", "k", Some("c")));
    assert_eq!(shown(&w), expected("c", NAME, SCOPED));
}

#[test]
fn replacing_aliases_keeps_only_the_last_target_and_range_of_each_name() {
    let w = test_archive();
    let alias = |name: &str, target: Option<&str>, offset| polylogue_model::Alias {
        name: MessageId::parse(name).unwrap(),
        target: target.map(|id| MessageId::parse(id).unwrap()),
        offset,
        end: offset + 2,
    };
    let reading = |aliases| {
        let mut b = claim("a", "s", None);
        b.parse[0].output.aliases = aliases;
        b
    };
    let keep = || alias("claude-code:keep", None, 1);
    let old = || alias("claude-code:change", Some("claude-code:old"), 3);
    store(
        &w,
        reading(vec![keep(), old(), alias("claude-code:gone", None, 5)]),
    );
    replace(
        &w,
        reading(vec![
            keep(),
            old(),
            alias("claude-code:change", None, 7),
            alias("claude-code:new", Some("claude-code:next"), 9),
        ]),
    );
    let pool = ReadPool::open(&w.archive).unwrap();
    let aliases = || {
        pool.reader()
            .unwrap()
            .query(
                "SELECT name,target,source_start AS start,source_length AS len
                 FROM message_alias ORDER BY name",
                &[],
            )
            .unwrap()
    };
    assert_eq!(
        aliases(),
        [
            json!({"name":"claude-code:change","target":null,"start":7,"len":2}),
            json!({"name":"claude-code:keep","target":null,"start":1,"len":2}),
            json!({"name":"claude-code:new","target":"claude-code:next","start":9,"len":2}),
        ]
    );
    replace(&w, reading(vec![]));
    assert!(aliases().is_empty());
}

#[test]
fn three_claimants_leave_a_copy_ambiguous_across_batches_and_rebuilds() {
    for together in [true, false] {
        for order in [["h", "k", "j"], ["j", "h", "k"]] {
            let w = test_archive();
            let mut inputs = vec![batch(
                "copy",
                Route::Live,
                0,
                copy_rows(IdKind::Content, IdKind::Scoped),
                &["c"],
            )];
            if together {
                let mut names = batch("names", Route::Live, 0, vec![], &order);
                for session in &mut names.parse[0].output.sessions {
                    session.aliases.push(sid("c"));
                }
                inputs.push(names);
            } else {
                inputs.extend(order.map(|name| claim(name, name, Some("c"))));
            }
            inputs.push(claim("unique", "u", Some("d")));
            inputs.push(batch(
                "other",
                Route::Live,
                0,
                vec![row(
                    0,
                    text_message("other", "d", Role::User, "unique copy", None),
                )],
                &["d"],
            ));
            let check = |w: &TestArchive| {
                let mut want = expected("c", NAME, SCOPED);
                want.push(json!({"id":"claude-code:other","session":"claude-code:u","parent":null,"call":null}));
                assert_eq!(shown(w), want);
                let pool = ReadPool::open(&w.archive).unwrap();
                assert_eq!(pool.reader().unwrap().query(
                    "SELECT count(DISTINCT claimant) AS claims FROM session_binding WHERE alias='claude-code:c' AND session_id=alias", &[]).unwrap(),
                    vec![json!({"claims":3})]);
            };
            let mut replay = Vec::new();
            for mut input in inputs {
                let chain = w
                    .store_reading(input.clone(), Some(&SOURCE_RECORD))
                    .unwrap()
                    .chain;
                assert!(w.writer.flush().unwrap().errors.is_empty());
                input.change = Change::Reparse { chain };
                input.observation = None;
                replay.push(PreparedBatch::new(input, Vec::new()));
            }
            check(&w);
            let w = w.reopened_without_index();
            replay.reverse();
            let results = w.writer.store_group(replay).unwrap();
            assert!(results.iter().all(Result::is_ok), "{results:?}");
            w.writer.summarize().unwrap();
            check(&w);
        }
    }
}
