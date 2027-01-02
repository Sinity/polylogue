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
            w.writer.summarize().unwrap();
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
    w.writer.summarize().unwrap();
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
    let w = logical_work();
    save_definition(&w, "other_directory", "sessions where cwd:/w/c");
    assert_eq!(
        ids(&q(&w, "sessions where query:other_directory")),
        ["codex:work-root"]
    );
    save_definition(
        &w,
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

/// The fork of the logical session rooted at `codex:work-root` continues
/// on day 7, after the unrelated `codex:work-reference` (day 6).
fn fork_continues_later(w: &mut WriterArchive) {
    w.write_session(
        session_with(
            "codex:work-fork",
            SessionKind::Subagent,
            Some("/w/e"),
            None,
            at(5, 9),
        ),
        vec![msg(
            "codex:work-fork",
            "codex:work-fork:late",
            Role::Assistant,
            "late fork work",
            at(7, 10),
        )],
    );
}

#[test]
fn logical_listing_orders_shows_and_cuts_by_the_whole_logical_session() {
    let mut w = logical_work();
    fork_continues_later(&mut w);
    w.writer.summarize().unwrap();
    let physical = q(&w, "sessions where physical:true");
    let own = |id: &str| {
        physical["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["id"] == id)
            .unwrap()["last_active"]
            .clone()
    };
    let listing = q(&w, "sessions");
    assert_eq!(q(&w, "query:recent")["rows"], listing["rows"]);
    // The root's own activity is day 1, the reference's day 6; its fork's day 7.
    assert_eq!(ids(&listing), ["codex:work-root", "codex:work-reference"]);
    assert_eq!(listing["rows"][0]["last_active"], own("codex:work-fork"));
    assert_ne!(own("codex:work-root"), own("codex:work-fork"));
    // A physical listing keeps each session's own activity and order.
    assert_eq!(
        ids(&physical)[..2],
        ["codex:work-fork", "codex:work-reference"]
    );
    // An explicit sort by last_active agrees with the default order.
    assert_eq!(
        ids(&q(&w, "sessions | sort by last_active desc")),
        ["codex:work-root", "codex:work-reference"]
    );
    assert_eq!(
        ids(&q(&w, "sessions | sort by last_active")),
        ["codex:work-reference", "codex:work-root"]
    );
    // A cutoff after the reference's activity keeps the logical session
    // whose fork continued, and one before the root's start keeps neither.
    assert_eq!(
        ids(&q(&w, "sessions where since:2026-10-07")),
        ["codex:work-root"]
    );
    assert!(ids(&q(&w, "sessions where until:2026-09-30")).is_empty());
}

#[test]
fn logical_activity_is_independent_of_summary_order() {
    // Summarizing before and after the late fork write gives the same
    // stored logical activity as summarizing once at the end.
    let mut stepwise = logical_work();
    stepwise.writer.summarize().unwrap();
    fork_continues_later(&mut stepwise);
    stepwise.writer.summarize().unwrap();
    let mut once = logical_work();
    fork_continues_later(&mut once);
    once.writer.summarize().unwrap();
    let rows = |w: &WriterArchive| q(w, "sessions")["rows"].clone();
    assert_eq!(rows(&stepwise), rows(&once));
}

#[test]
fn every_member_names_the_listing_s_logical_session() {
    // Exclusion of a caller's own work and resume read the membership the
    // listing merges by: from any member, spawned and forked ones included.
    let w = logical_work();
    for derived in [false, true] {
        if derived {
            w.writer.summarize().unwrap();
        }
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        for member in ["codex:work-child", "codex:work-fork", "codex:work-resume"] {
            let id = polylogue_model::SessionId::parse(member).unwrap();
            assert_eq!(
                reader.logical_root(&id).unwrap().to_string(),
                "codex:work-root"
            );
            let members: Vec<String> = reader
                .logical_sessions(&id)
                .unwrap()
                .iter()
                .map(ToString::to_string)
                .collect();
            assert!(members.contains(&member.to_owned()), "{member}");
            assert!(!members.contains(&"codex:work-reference".to_owned()));
            if derived {
                assert_eq!(members.len(), 5, "{member}: {members:?}");
            }
        }
    }
}
