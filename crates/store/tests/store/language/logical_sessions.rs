//! Logical sessions: related sessions in other directories and on other
//! days fold into the root where their work began.

use super::*;

#[test]
fn subagent_in_other_directory_folds_into_its_session() {
    let w = logical_work();
    let v = q(
        &w,
        "sessions where cwd:/w/b since:2026-10-02 until:2026-10-02",
    );
    assert_eq!(ids(&v), ["codex:work-root"]);
    assert_eq!(v["count"], 1);
}

#[test]
fn continuation_folds_into_its_root() {
    let w = logical_work();
    for derived in [false, true] {
        if derived {
            w.writer.derive().unwrap();
        }
        for cwd in ["/w/c", "/w/d", "/w/e"] {
            assert_eq!(
                ids(&q(&w, &format!("sessions where cwd:{cwd}"))),
                ["codex:work-root"]
            );
        }
        // A reference is evidence of a relation, not structural ownership.
        assert_eq!(
            ids(&q(&w, "sessions where cwd:/w/f")),
            ["codex:work-reference"]
        );
    }
}

#[test]
fn physical_true_lists_each_session() {
    let w = logical_work();
    assert_eq!(q(&w, "sessions where physical:true")["count"], 6);
    assert_eq!(q(&w, "sessions")["count"], 2);
    assert_eq!(
        ids(&q(&w, "sessions where physical:true cwd:/w/c")),
        ["codex:work-continuation"]
    );
    assert_eq!(
        ids(&q(&w, "sessions where id:codex:work-continuation")),
        ["codex:work-continuation"]
    );
    assert_eq!(q(&w, "sessions where kind:main")["count"], 4);
    // Naming kind under OR does not lift the source's logical default.
    assert_eq!(
        q(&w, "sessions where (kind:main OR kind:subagent)")["count"],
        2
    );
}

#[test]
fn physical_false_refused() {
    let w = logical_work();
    let failure = run_q(&w, ask("sessions where physical:false")).unwrap_err();
    assert!(
        failure
            .message
            .contains("physical:false is the default listing"),
        "{failure:?}"
    );
}

#[test]
fn physical_complements_can_share_a_logical_root() {
    let w = logical_work();
    for condition in ["cwd:/w/a", "NOT cwd:/w/a"] {
        assert!(
            ids(&q(&w, &format!("sessions where {condition}")))
                .contains(&"codex:work-root".to_owned()),
            "{condition}"
        );
    }
}

#[test]
fn matching_fork_work_keeps_its_root_rank_and_source_snippet() {
    let w = logical_work();
    let answer = q(&w, "sessions where cwd:/w/e forkneedle");
    assert_eq!(ids(&answer), ["codex:work-root"]);
    assert!(answer["rows"][0]["rank"].is_number());
    assert!(
        answer["rows"][0]["snippet"]["text"]
            .as_str()
            .unwrap()
            .contains("forkneedle")
    );
    assert_eq!(
        ids(&q(&w, "sessions where physical:true cwd:/w/e forkneedle")),
        ["codex:work-fork"]
    );
}

/// A later record of the session `child`, restating its facts, that also
/// states `link`: an append to the child's input with no new message.
fn restate_with_link(w: &mut WriterArchive, child: Session, link: polylogue_model::Link) {
    w.links.push(link);
    w.write_session(child, vec![]);
}

#[test]
fn unresolved_ancestry_stays_separate_and_does_not_use_a_stale_root() {
    let mut w = logical_work();
    w.writer.derive().unwrap();
    // A second recorded parent makes the old, previously derived root invalid.
    restate_with_link(
        &mut w,
        session_with(
            "codex:work-continuation",
            SessionKind::Main,
            Some("/w/c"),
            None,
            at(3, 9),
        ),
        link(
            LinkKind::Spawn,
            "codex:work-reference",
            "codex:work-continuation",
        ),
    );
    assert_eq!(
        ids(&q(&w, "sessions where cwd:/w/c")),
        ["codex:work-continuation"]
    );
    assert_eq!(
        ids(&q(&w, "sessions where cwd:/w/d")),
        ["codex:work-resume"]
    );
    // A cycle likewise never chooses an arbitrary logical root.
    restate_with_link(
        &mut w,
        session_with(
            "codex:work-root",
            SessionKind::Main,
            Some("/w/a"),
            None,
            at(1, 9),
        ),
        link(LinkKind::Resume, "codex:work-child", "codex:work-root"),
    );
    assert_eq!(ids(&q(&w, "sessions where cwd:/w/b")), ["codex:work-child"]);
}

#[test]
fn saved_sessions_fold_their_own_matches() {
    let mut w = logical_work();
    save_definition(&mut w, "other_directory", "sessions where cwd:/w/c");
    assert_eq!(
        ids(&q(&w, "sessions where query:other_directory")),
        ["codex:work-root"]
    );
    save_definition(
        &mut w,
        "physical_directory",
        "sessions where physical:true cwd:/w/c",
    );
    assert_eq!(
        ids(&q(&w, "sessions where query:physical_directory")),
        ["codex:work-continuation"]
    );
}

#[test]
fn hidden_logical_root_hides_its_listing() {
    let w = logical_work();
    w.note(
        "hidden",
        None,
        Some("hidden work"),
        "session:codex:work-root",
    );
    let bare = ids(&q(&w, "sessions"));
    let matched = ids(&q(&w, "sessions where (kind:main OR kind:subagent)"));
    assert_eq!(bare, ["codex:work-reference"]);
    assert_eq!(
        matched, bare,
        "outer root visibility applies to both access paths"
    );
    assert!(ids(&q(&w, "sessions where cwd:/w/c")).is_empty());
}
