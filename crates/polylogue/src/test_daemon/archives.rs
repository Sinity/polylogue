//! Inputs for daemon tests. Morrow comes from native files. Separate
//! scenarios exercise changes and relationships absent from those files.
use polylogue_model::{LinkKind, Role, SessionKind};
pub(crate) use polylogue_store::fixture::query_archives::*;
pub(crate) use polylogue_store::fixture::writer::{
    WriterArchive, bash, checkout, checkout_of, event, link, message_in, prompt_in, result_block,
    shell_block, sid,
};
pub(crate) use polylogue_testkit::short;
use polylogue_testkit::{Morrow, MorrowSet, session as example};
use serde_json::Value;

pub fn morrow() -> WriterArchive {
    let archive = Morrow::build(MorrowSet::Main);
    let decision = archive.reads().reader().unwrap().messages(&example(2),false).unwrap().into_iter()
      .find(|message| message.blocks.iter().any(|block| matches!(block,polylogue_model::Block::Text{text} if text=="let's use chrono, not time"))).unwrap().id;
    let w = archive.into_writer();
    w.note(
        "tag",
        Some("project:morrow"),
        None,
        &format!("session:{}", example(2)),
    );
    w.note(
        "tag",
        Some("research"),
        None,
        &format!("session:{}", example(7)),
    );
    w.note(
        "decision",
        None,
        Some("decided: chrono, not time"),
        &format!("message:{decision}"),
    );
    w
}

/// A session that claims a Bead, fails then passes its tests, commits and
/// closes the Bead; derived into its task and commit links.
pub fn worked() -> WriterArchive {
    let mut fx = WriterArchive::new();
    let s = "claude-code:w1";
    let calls: [(&str, Option<i64>, &str, i64); 5] = [
        ("bd update demo-7 --claim", None, "", 0),
        ("cargo test -p store", Some(1), "FAILED", 1),
        ("cargo test -p store", None, "ok", 2),
        ("git commit -m fix", None, "[main 0123abcd] fix", 3),
        ("bd close demo-7", None, "", 4),
    ];
    let mut messages = vec![];
    for (n, (command, exit, output, minute)) in calls.into_iter().enumerate() {
        messages.extend(call_turn(
            s,
            &format!("claude-code:w1a{n}"),
            at(2, 12).map(|t| t + minute * 60_000),
            ("Bash", Some(command), None),
            exit,
            output,
        ));
    }
    fx.write_session(session(s), messages);
    fx
}

/// Related sessions have different directories and dates. Logical listings must
/// find the work where it occurred, not just where the root began.
pub fn logical_work() -> WriterArchive {
    let mut fx = WriterArchive::new();
    let links = [
        ("codex:work-root", "codex:work-child", LinkKind::Spawn),
        (
            "codex:work-child",
            "codex:work-continuation",
            LinkKind::Continuation,
        ),
        (
            "codex:work-continuation",
            "codex:work-resume",
            LinkKind::Resume,
        ),
        ("codex:work-resume", "codex:work-fork", LinkKind::Fork),
        (
            "codex:work-root",
            "codex:work-reference",
            LinkKind::Reference,
        ),
    ];
    for (id, kind, cwd, day) in [
        ("codex:work-root", SessionKind::Main, "/w/a", 1),
        ("codex:work-child", SessionKind::Subagent, "/w/b", 2),
        ("codex:work-continuation", SessionKind::Main, "/w/c", 3),
        ("codex:work-resume", SessionKind::Main, "/w/d", 4),
        ("codex:work-fork", SessionKind::Subagent, "/w/e", 5),
        ("codex:work-reference", SessionKind::Main, "/w/f", 6),
    ] {
        // Each child's write states its link to its parent.
        fx.links
            .extend(links.iter().filter(|(_, child, _)| *child == id).map(
                |(parent, child, kind)| {
                    let mut link = link(*kind, parent, child);
                    // A reference states why: here a mention.
                    if *kind == LinkKind::Reference {
                        link.reason = Some(polylogue_model::ReferenceReason::Mention);
                    }
                    link
                },
            ));
        // A known cost: one input token of a priced model.
        let response = priced(
            msg(
                id,
                &scoped(id, &format!("response-{day}")),
                Role::Assistant,
                if day == 5 {
                    "forkneedle completed"
                } else {
                    "work completed"
                },
                at(day, 10),
            ),
            HAIKU,
            250,
        );
        fx.write_session(
            session_with(id, kind, Some(cwd), None, at(day, 9)),
            vec![response],
        );
    }
    fx
}

/// Similarities for `similar:` computed from stored vectors: the texts of the
/// sessions whose ID is `LIKE like` lie along the query, every other text
/// across it.
pub fn similarity(
    w: &WriterArchive,
    like: &str,
) -> std::sync::Arc<polylogue_store::vectors::Similarity> {
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let rows = reader
        .query(
            "SELECT hex(t.hash) AS h, EXISTS (SELECT 1 FROM block b JOIN session s ON s.pk = b.session_pk
                 WHERE b.text_id = t.id AND s.id LIKE ?1) AS near FROM text t",
            &[polylogue_store::SqlValue::Text(like.into())],
        )
        .unwrap();
    let vectors: Vec<polylogue_store::vectors::Vector> = rows
        .iter()
        .map(|r| {
            let hex = r["h"].as_str().unwrap();
            let text_hash = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect();
            let near = r["near"].as_i64() == Some(1);
            polylogue_store::vectors::Vector {
                text_hash,
                chunk: 0,
                values: if near { vec![1.0, 0.0] } else { vec![0.0, 1.0] },
            }
        })
        .collect();
    let key = "local/test/2/document/unit";
    reader
        .vectors_writer()
        .unwrap()
        .put(
            key,
            &vectors,
            &polylogue_model::WallClock::new(jiff::Timestamp::now),
        )
        .unwrap();
    let loaded = std::sync::Arc::new(reader.vectors().unwrap().load(key).unwrap());
    std::sync::Arc::new(loaded.similarity(&[1.0, 0.0]).unwrap())
}

/// Similarities for `similar:` from vectors stored for the prose of the
/// sessions `has_vector` accepts (by session ID); other texts have none.
pub fn vectors_for(
    w: &WriterArchive,
    has_vector: impl Fn(&str) -> bool,
) -> std::sync::Arc<polylogue_store::vectors::Similarity> {
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let texts = reader
        .query(
            "SELECT DISTINCT hex(t.hash) AS h, s.id AS session FROM text t \
             JOIN block b ON b.text_id = t.id JOIN session s ON s.pk = b.session_pk \
             WHERE b.kind = 'text'",
            &[],
        )
        .unwrap();
    let mut vectors: Vec<polylogue_store::vectors::Vector> = vec![];
    for row in &texts {
        if !has_vector(row["session"].as_str().unwrap_or_default()) {
            continue;
        }
        let hex = row["h"].as_str().unwrap();
        let text_hash: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        if vectors.iter().any(|v| v.text_hash == text_hash) {
            continue;
        }
        // A text's vector depends on the text alone, so storing it again for
        // another selection stores the same vector.
        let angle = f32::from(u16::from_le_bytes([text_hash[0], text_hash[1]])) / 64.0;
        vectors.push(polylogue_store::vectors::Vector {
            text_hash,
            chunk: 0,
            values: vec![angle.cos(), angle.sin()],
        });
    }
    let key = "local/test/2/document/unit";
    reader
        .vectors_writer()
        .unwrap()
        .put(
            key,
            &vectors,
            &polylogue_model::WallClock::new(jiff::Timestamp::now),
        )
        .unwrap();
    let loaded = std::sync::Arc::new(reader.vectors().unwrap().load(key).unwrap());
    std::sync::Arc::new(loaded.similarity(&[1.0, 0.0]).unwrap())
}

/// The `id` column of each row, shortened to the session's number.
pub fn ids(v: &Value) -> Vec<String> {
    v["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let id = r["session"].as_str().or(r["id"].as_str()).unwrap_or("");
            short(id)
        })
        .collect()
}
