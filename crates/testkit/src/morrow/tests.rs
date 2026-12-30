//! The Morrow archive built through the real loop and import path holds
//! the sessions `FACTS.md` lists, with their kinds and own message counts.

use crate::{Morrow, MorrowSet, session};
use polylogue_model::SessionKind;
use polylogue_store::{Reader, SqlValue};

/// `FACTS.md`, "Sessions": own messages and human prompts per session.
/// #7 counts every node of its tree (6 on the active path, 2 on the
/// abandoned branch). Codex is stored one message per item, so #5 and #6
/// are checked by prompts only (`examples/morrow/README.md`).
/// Human prose prompts on the session's active path (a branched chat's
/// abandoned branch is off it).
fn prompts_on_active_path(r: &Reader, id: &str) -> usize {
    let rows = r
        .query(
            "SELECT count(*) AS n FROM message m JOIN session s ON s.pk = m.session_pk
             WHERE s.id = ?1 AND m.written_by = 'human' AND m.prompt_kind = 'prose'
               AND COALESCE(m.on_active_path, 1) = 1",
            &[SqlValue::Text(id.to_owned())],
        )
        .unwrap();
    rows[0]["n"].as_u64().unwrap() as usize
}

const FACTS: [(u8, Option<usize>, usize); 8] = [
    (1, Some(12), 3),
    (2, Some(18), 3),
    (3, Some(6), 0),
    (4, Some(11), 3),
    (5, None, 2),
    (6, None, 1),
    (7, Some(8), 3),
    (8, Some(4), 2),
];

#[test]
fn every_session_in_facts_is_built_with_its_own_messages() {
    let w = Morrow::build(MorrowSet::Main);
    let pool = w.reads();
    let r = pool.reader().unwrap();
    let mut wrong = Vec::new();
    for (n, messages, prompts) in FACTS {
        let id = session(n);
        let Some(s) = r.session(&id).unwrap() else {
            wrong.push(format!("#{n} {id} missing"));
            continue;
        };
        let want_kind = if n == 3 {
            SessionKind::Subagent
        } else {
            SessionKind::Main
        };
        if s.kind != want_kind {
            wrong.push(format!("#{n} kind {:?}, want {want_kind:?}", s.kind));
        }
        let own = r.messages(&id, false).unwrap();
        if let Some(want) = messages
            && own.len() != want
        {
            wrong.push(format!("#{n} {} own messages, want {want}", own.len()));
        }
        let human = prompts_on_active_path(&r, &id.to_string());
        if human != prompts {
            wrong.push(format!("#{n} {human} human prompts, want {prompts}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_continuation_reads_its_inherited_prefix_logically() {
    let w = Morrow::build(MorrowSet::Main);
    let pool = w.reads();
    let r = pool.reader().unwrap();
    // #4 copies #2's prefix: 18 inherited messages, then its 10 own turns
    // and the explicit isCompactSummary harness message (sessions.md compaction).
    // History copied into the file needs no invented provider resume link.
    let ids = |n: u8, logical: bool| {
        r.messages(&session(n), logical)
            .unwrap()
            .into_iter()
            .map(|message| message.id)
            .collect::<Vec<_>>()
    };
    let mut expected = ids(2, false)[..18].to_vec();
    expected.extend(ids(4, false));
    assert_eq!(expected.len(), 29);
    assert_eq!(ids(4, true), expected);
}

#[test]
fn evidence_units_on_the_demo_archive() {
    use crate::authored::Authored;
    use polylogue_store::{fixture::options::query_options, query::compile};

    let demo = Morrow::lay_out(MorrowSet::Main);
    super::copy(
        &super::morrow_dir().join("evidence"),
        &demo.home.join(".claude"),
    )
    .unwrap();
    let (mut engine, _lock) = demo.engine();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    demo.import_exports(&mut engine).unwrap();
    Authored::Translation {
        message: "claude-code:c1000000-0000-4000-8000-000000000001".into(),
        original: "Set up a new Rust library crate called morrow for parsing human-written dates."
            .into(),
        from: "en".into(),
        to: "pl".into(),
        text: "Utwórz bibliotekę morrow do rozpoznawania dat zapisanych przez ludzi.".into(),
    }
    .write(&engine, 1);
    let pool = demo.reads();
    let reader = pool.reader().unwrap();
    let options = query_options("2026-10-08T12:00:00Z", "Etc/UTC", 0, &["claude-code"]);
    let query = |text| {
        let mut rows = Vec::new();
        reader
            .visit_query_values(&compile(text, &options).unwrap(), |row| {
                rows.push(row);
                Ok::<_, polylogue_store::StoreError>(std::ops::ControlFlow::Continue(()))
            })
            .unwrap();
        rows
    };
    let groups = query("pastes | group by hash");
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0]["count"], 2);
    let images = query("attachments where size = 8");
    assert_eq!(images.len(), 1);
    assert_eq!(images[0]["availability"], "present");
    let changes = reader.unexpected_fields(Some("claude-code")).unwrap();
    assert!(
        changes
            .drift
            .iter()
            .any(|d| d.field.path.contains("calendarFormat"))
    );
    assert_eq!(
        query("drift where origin:claude-code").len(),
        changes.drift.len()
    );
    assert_eq!(query("alternates where to_lang:pl").len(), 1);
    assert!(query("alternates where withdrawn:true to_lang:pl").is_empty());
}
