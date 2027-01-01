//! Rows a query selects: matches of `exists` and `seq`, turns, text and
//! semantic ranking with snippets, attached rows and references by ID.

use super::*;

pub(super) fn matches_return_the_rows_that_matched(w: &WriterArchive) {
    // A sequence exposes each selected step with its parent and match.
    let v = q(
        w,
        "sessions where id:claude-code:7f3a2c10-0002 AND seq(command:\"cargo test\" AND outcome:error -> command:\"cargo test\" AND outcome:ok) | matches",
    );
    assert_eq!(v["unit"], "matches");
    assert_eq!(v["shape"], "matches");
    let rows = v["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert!(
        rows.iter()
            .all(|r| r["parent"] == "session:claude-code:7f3a2c10-0002-4000-8000-000000000002")
    );
    assert_eq!(rows[0]["match"], 1);
    assert_eq!(rows[1]["match"], 1);
    assert_eq!(rows[0]["position"], 1);
    assert_eq!(rows[1]["position"], 2);
    assert_eq!(rows[0]["step.outcome"], "error");
    assert_eq!(rows[1]["step.outcome"], "ok");
    let time = |row: &Value| {
        row["step.at"]
            .as_str()
            .unwrap()
            .parse::<jiff::Timestamp>()
            .unwrap()
            .as_millisecond()
    };
    // Calls recorded at 08:37:42 and 08:45:09 UTC.
    assert_eq!(time(&rows[1]) - time(&rows[0]), 447_000);
    // Aggregation after Matches counts the selected steps.
    let v = q(
        w,
        "sessions where id:claude-code:7f3a2c10-0002 AND seq(command:\"cargo test\" AND outcome:error -> command:\"cargo test\" AND outcome:ok) | matches | agg count()",
    );
    assert_eq!(v["shape"], "summary");
    assert_eq!(v["rows"][0]["count"], 2);
    // exists: one row per parent row and matching child.
    let v = q(
        w,
        "sessions where exists tool_calls(action:shell AND outcome:error) | matches",
    );
    assert_eq!(v["unit"], "matches");
    let rows = v["rows"].as_array().unwrap();
    assert!(!rows.is_empty());
    assert!(
        rows.iter()
            .all(|r| r["step.outcome"] == "error" && r["match"].as_u64() >= Some(1))
    );
    // Without one exists or seq, there is nothing to return as matches.
    let err = run_q(w, ask("sessions where repo:morrow | matches")).unwrap_err();
    assert_eq!(err.code(), "invalid_query");
}

#[test]
fn seq_matches_are_earliest_first_and_never_overlap() {
    let w = worked();
    // Five shell calls: (1, 2), then (3, 4); the fifth starts no match.
    let v = q(
        &w,
        "sessions where seq(action:shell -> action:shell) | matches",
    );
    let rows = v["rows"].as_array().unwrap();
    let steps: Vec<(u64, u64, &str)> = rows
        .iter()
        .map(|r| {
            (
                r["match"].as_u64().unwrap(),
                r["position"].as_u64().unwrap(),
                r["step.command"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        steps,
        [
            (1, 1, "bd update demo-7 --claim"),
            (1, 2, "cargo test -p store"),
            (2, 1, "cargo test -p store"),
            (2, 2, "git commit -m fix"),
        ]
    );
    let identities: std::collections::BTreeSet<_> =
        rows.iter().map(|r| r["step"].as_str().unwrap()).collect();
    assert_eq!(identities.len(), 4, "matches never reuse a step");
    // `[next]` with a condition that no later call meets: no match.
    let v = q(
        &w,
        "sessions where id:claude-code:7f3a2c10-0002 AND seq(command:\"git commit -m fix\" -> [next] outcome:error) | matches",
    );
    assert_eq!(v["outcome"], "empty");
}

#[test]
fn turns_list_their_prompts_and_whether_their_answer_was_corrected() {
    let w = morrow();
    let v = q(&w, "turns | limit 100");
    let turns = v["rows"].as_array().unwrap().clone();
    assert!(!turns.is_empty());
    for t in &turns {
        let prompts: Vec<String> =
            serde_json::from_str(t["prompts"].as_str().unwrap_or("[]")).unwrap();
        assert_eq!(
            prompts.len() as u64,
            t["burst"].as_u64().unwrap_or(0),
            "{t}"
        );
    }
    let answered = turns
        .iter()
        .find(|t| t["answer"].as_str().is_some_and(|a| !a.is_empty()))
        .expect("a turn with an answer");
    let answer = answered["answer"].as_str().unwrap().to_owned();
    assert_eq!(q(&w, "turns where corrected:true")["outcome"], "empty");
    w.note(
        "correction",
        None,
        Some("that is wrong"),
        &format!("message:{answer}"),
    );
    let v = q(&w, "turns where corrected:true");
    let rows = v["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 1, "{v}");
    assert_eq!(rows[0]["answer"], answer.as_str());
    let first = serde_json::from_str::<Vec<String>>(answered["prompts"].as_str().unwrap())
        .unwrap()
        .into_iter()
        .next();
    if let Some(p) = first {
        let v = q(&w, &format!("turns where prompts:{p}"));
        assert!(!v["rows"].as_array().unwrap().is_empty(), "{v}");
    }
}

pub(super) fn text_search_ranks_and_cuts_snippets(w: &WriterArchive) {
    let v = q(w, "chrono");
    assert_eq!(v["ranked"], true);
    // #3's hit makes its root #2 match; subagents are not their own rows.
    let mut got = ids(&v);
    got.sort();
    assert_eq!(got, ["#2", "#4", "#7", "#8"]);
    let snippet = &v["rows"][0]["snippet"];
    let text = snippet["text"].as_str().unwrap();
    let (s, e) = (
        snippet["marks"][0][0].as_u64().unwrap() as usize,
        snippet["marks"][0][1].as_u64().unwrap() as usize,
    );
    let shown: String = text.chars().skip(s).take(e - s).collect();
    assert_eq!(shown.to_lowercase(), "chrono");
    // Parentheses after a word are punctuation, not part of the word.
    assert_eq!(q(w, "messages where chrono()")["count"], 9);
    let v = q(
        w,
        "tool_calls where session:claude-code:7f3a2c10-0002 output:tomorrow_at_noon",
    );
    assert_eq!(v["count"], 1);
    // Trigram substring on commands.
    assert_eq!(
        q(
            w,
            "tool_calls where session:claude-code:7f3a2c10-0002 command:\"go te\""
        )["count"],
        3
    );
}

/// A column of `id` holds what names each row, so it can be cited, and the
/// same text as a condition finds that row again.
pub(super) fn tool_calls_and_blocks_are_named_by_their_own_references(w: &WriterArchive) {
    for (unit, kind) in [("tool_calls", "tool:"), ("blocks", "block:")] {
        let v = q(w, &format!("{unit} | fields id, session | limit 5"));
        let rows = v["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 5, "{v}");
        let mut seen = std::collections::BTreeSet::new();
        for row in rows {
            let id = row["id"].as_str().unwrap();
            assert!(id.starts_with(kind), "{row}");
            assert!(seen.insert(id.to_owned()), "{id} names two rows");
            let found = q(w, &format!("{unit} where id:\"{id}\" | fields id"));
            assert_eq!(found["count"], 1, "{found}");
            assert_eq!(found["rows"][0]["id"], id);
        }
    }
}

pub(super) fn id_condition_finds_subagent_or_names_filter(w: &WriterArchive) {
    // An exact id names its physical row: the logical default does not fold
    // subagent #3.
    let v = q(w, "sessions where id:claude-code:agent-a7f3a2c1000000003");
    assert_eq!(ids(&v), ["#3"]);
    assert_eq!(v["rows"][0]["kind"], "subagent");
}

#[test]
fn near_ranks_every_row_by_similarity() {
    let w = morrow();
    let s = similarity(&w, "%0008-4000%");
    let near = |q: &str, _| {
        assert_eq!(q, "ambiguous date formats");
        Ok(std::sync::Arc::clone(&s))
    };
    let mut a = ask("similar:\"ambiguous date formats\"");
    a.embeddings = true;
    a.near = Some(&near);
    let v = run_q(&w, a).unwrap();
    assert_eq!(v["outcome"], "rows", "{v}");
    assert_eq!(v["ranked"], true);
    // Ranking keeps every row; the nearest comes first.
    assert_eq!(v["count"], 6);
    assert_eq!(ids(&v)[0], "#8");
}

#[test]
fn near_applies_its_conditions_before_ranking() {
    let w = morrow();
    // Every text of #2 is nearer than any other, yet a condition that
    // excludes #2 still ranks what it keeps instead of finding nothing.
    let s = similarity(&w, "%0002-4000%");
    let near = |_: &str, _| Ok(std::sync::Arc::clone(&s));
    let mut a = ask("physical:true similar:x -id:claude-code:7f3a2c10-0002");
    a.embeddings = true;
    a.near = Some(&near);
    let v = run_q(&w, a).unwrap();
    assert_eq!(v["count"], 7, "{v}");
    assert!(!ids(&v).contains(&"#2".to_owned()));
    assert!(
        v["rows"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["rank"].is_number()),
        "the rows kept have similarities: {v}"
    );
}

#[test]
fn text_and_similarity_rank_together() {
    let w = morrow();
    let s = similarity(&w, "%0002-4000%");
    let near = |_: &str, _| Ok(std::sync::Arc::clone(&s));
    let mut text_only = ask("messages where chrono");
    text_only.page_size = Some(100);
    let lexical = run_q(&w, text_only).unwrap();
    let mut both = ask("messages where chrono similar:x");
    both.page_size = Some(100);
    both.embeddings = true;
    both.near = Some(&near);
    let fused = run_q(&w, both).unwrap();
    // The same rows: words filter, similarity only reorders.
    assert_eq!(fused["count"], lexical["count"], "{fused}");
    assert_eq!(fused["ranked"], true);
    let ranks: Vec<f64> = fused["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["rank"].as_f64().unwrap())
        .collect();
    assert!(ranks.windows(2).all(|p| p[0] <= p[1]), "{ranks:?}");
}

pub(super) fn prose_words_rank_a_query_that_also_searches_output(w: &WriterArchive) {
    // Session #2 has the prose word and the output term; its relevance is
    // the prose word's, whatever else the conditions search.
    let ranks = |text: &str| -> std::collections::BTreeMap<String, f64> {
        let v = q(w, text);
        assert_eq!(v["ranked"], true, "{v}");
        v["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                (
                    r["id"].as_str().unwrap().to_owned(),
                    r["rank"].as_f64().unwrap(),
                )
            })
            .collect()
    };
    let mixed = ranks("sessions where output:tomorrow_at_noon chrono");
    let prose = ranks("sessions where chrono");
    assert!(!mixed.is_empty());
    for (id, rank) in &mixed {
        assert_eq!(Some(rank), prose.get(id), "{id}");
    }
    let output = ranks("sessions where output:ok");
    assert!(mixed.iter().any(|(id, rank)| output.get(id) != Some(rank)));
}

pub(super) fn attached_rows_follow_each_session(w: &WriterArchive) {
    let v = q(
        w,
        "origin:claude-code with messages(id, role)[role:assistant, last:1]",
    );
    for row in v["rows"].as_array().unwrap() {
        let m = row["messages"].as_array().unwrap();
        assert_eq!(m.len(), 1, "{row}");
        assert_eq!(m[0]["role"], "assistant");
    }
    assert_eq!(
        v["rows"][0]["messages"][0]["id"],
        "claude-code:c4000000-0000-4000-8000-000000000009"
    );
}

/// A join that repeats a parent row gives each repeated row the same
/// children, in the same order, as the parent has without the join.
pub(super) fn attached_rows_repeat_with_a_repeated_parent(w: &WriterArchive) {
    let alone = q(w, "origin:claude-code with messages(id)[last:2]");
    let mut want = std::collections::BTreeMap::new();
    for row in alone["rows"].as_array().unwrap() {
        want.insert(row["id"].to_string(), row["messages"].clone());
    }
    let joined = q(
        w,
        // Every claude-code session joins every other on its origin, so
        // each parent repeats (Morrow's sessions name no repository).
        "origin:claude-code with messages(id)[last:2] | join (origin:claude-code | fields origin) on origin = origin",
    );
    let rows = joined["rows"].as_array().unwrap();
    let mut repeated = std::collections::BTreeMap::<String, usize>::new();
    for row in rows {
        *repeated.entry(row["id"].to_string()).or_default() += 1;
        assert_eq!(&row["messages"], &want[&row["id"].to_string()], "{row}");
    }
    assert!(
        repeated.values().any(|n| *n > 1),
        "no parent repeats: {joined}"
    );
}

/// A projected column named like an attached list is refused, rather than
/// one of the two disappearing from the output.
pub(super) fn a_column_named_like_an_attached_list_is_refused(w: &WriterArchive) {
    let error = run_q(
        w,
        ask("origin:claude-code with messages(id) | fields id, title as messages"),
    )
    .unwrap_err();
    assert_eq!(error.code(), query_language::ErrorKind::InvalidQuery.code());
    assert_eq!(error.position.map(|span| span.offset), Some(0));
    assert!(
        error.message.lines().next().unwrap().contains("attached"),
        "{error:?}"
    );
}

/// `[first:n, last:k]` keeps the last k of each parent's first n children,
/// for every parent on the page at once; no field list attaches the child
/// unit's own columns. The expectation reads each session's messages through
/// a plain messages query (docs/query.md: Attached rows).
pub(super) fn attachment_windows_apply_per_parent_across_the_page(w: &WriterArchive) {
    let v = q(w, "origin:claude-code with messages(id)[first:2, last:1]");
    let rows = v["rows"].as_array().unwrap();
    assert!(rows.len() > 1, "{v}");
    let mut windowed = 0;
    for row in rows {
        let session = row["id"].as_str().unwrap();
        let own = q(w, &format!("messages where session:{session}"));
        let ids: Vec<&Value> = own["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|message| &message["id"])
            .collect();
        let want: Vec<Value> = ids[..ids.len().min(2)]
            .iter()
            .rev()
            .take(1)
            .map(|id| json!({ "id": id }))
            .collect();
        windowed += usize::from(ids.len() > 1);
        assert_eq!(row["messages"].as_array().unwrap(), &want, "{session}");
    }
    assert!(windowed > 0, "no session has two messages: {v}");
    let plain = q(w, "messages | limit 1");
    let columns: Vec<&str> = plain["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|column| column["name"].as_str().unwrap())
        .collect();
    let v = q(w, "origin:claude-code with messages()[last:1]");
    let child = &v["rows"][0]["messages"][0];
    let mut keys: Vec<&str> = child
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let mut want = columns.clone();
    keys.sort_unstable();
    want.sort_unstable();
    assert_eq!(keys, want, "{child}");
}

#[test]
fn a_short_commit_hash_the_command_printed_answers_a_full_hash_query() {
    let w = worked();
    // The short hash the commit command printed answers a full-hash query.
    assert_eq!(
        ids(&q(&w, "commit:0123abcd00112233445566778899aabbccddeeff")),
        ["claude-code:w1"]
    );
}

#[test]
fn empty_catalogs_remain_valid_and_unknown_result_names_are_not_found() {
    let fixture = WriterArchive::new();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let saved = reader.selection_definitions("query:none", &[]).unwrap();
    assert!(saved.saved.is_empty());
    let saved_result = reader.selection_definitions("sessions", &[]).unwrap();
    assert!(saved_result.saved_results.is_empty());
    let missing = reader
        .selection_definitions("result:none", &[])
        .unwrap_err();
    assert!(
        matches!(missing, polylogue_store::StoreError::Selection {code: polylogue_model::Code::NotFound, ref message} if message == "no saved result named none")
    );
    assert_eq!(run(&reader, ask("sessions")).unwrap()["count"], 0);
}
#[test]
fn blocks_of_one_message_page_in_position_order() {
    // Twelve blocks of one response: a sentence and a shell call, six
    // times. The calls have no results here, so every block is this
    // message's.
    let s = "claude-code:positions";
    let id = "claude-code:positions-answer";
    let mut answer = msg(s, id, Role::Assistant, "", at(1, 9));
    answer.blocks = (0..6)
        .flat_map(|n| {
            [
                Block::Text {
                    text: format!("running {n}"),
                },
                call_block(&format!("{id}-{n}"), "Bash", Some("true"), None),
            ]
        })
        .collect();
    let w = written(vec![(
        session_with(s, SessionKind::Main, None, None, at(1, 9)),
        vec![answer],
    )]);
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut request = ask("blocks");
    request.page_size = Some(5);
    let positions: Vec<i64> = every_page(&reader, request)
        .0
        .iter()
        .map(|row| row["idx"].as_i64().unwrap())
        .collect();
    assert_eq!(positions, (0..12).collect::<Vec<_>>());
}

#[test]
fn a_sorted_word_search_pages_every_match_in_the_sort_order() {
    // The latest block repeats the word most, so ranks best: the best
    // ranked texts are the last in time order.
    const S: &str = "claude-code:sorted-search";
    let w = written(vec![(
        session(S),
        (1..=5)
            .map(|i| {
                msg(
                    S,
                    &format!("claude-code:m{i}"),
                    Role::User,
                    &format!("{} filler text", "orchid ".repeat(i)),
                    at(1, 12 + i as i64),
                )
            })
            .collect(),
    )]);
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    for (text, descending) in [
        ("blocks where orchid | sort by at", false),
        ("blocks where orchid | sort by at desc", true),
    ] {
        let (rows, count) = every_page(
            &reader,
            QueryRequest {
                page_size: Some(2),
                ..ask(text)
            },
        );
        assert_eq!(count, 5, "{text}");
        let mut times: Vec<&str> = rows.iter().map(|r| r["at"].as_str().unwrap()).collect();
        assert_eq!(times.len(), 5, "{text}: {rows:?}");
        let mut expected = times.clone();
        expected.sort();
        if descending {
            expected.reverse();
        }
        expected.dedup();
        times.dedup();
        assert_eq!(times, expected, "{text}");
    }
}

#[test]
fn a_time_sort_picks_the_same_row_before_or_after_a_projection() {
    // Two messages at one instant, in session order a then b.
    const S: &str = "claude-code:same-instant";
    let w = written(vec![(
        session(S),
        vec![
            msg(S, "claude-code:a", Role::User, "first", at(1, 13)),
            msg(S, "claude-code:b", Role::User, "second", at(1, 13)),
        ],
    )]);
    for descending in [false, true] {
        let direction = if descending { " desc" } else { "" };
        let native = q(
            &w,
            &format!("messages | sort by at{direction} | first 1 | fields id"),
        );
        let projected = q(
            &w,
            &format!("messages | fields id, at | sort by at{direction} | first 1"),
        );
        assert_eq!(
            native["rows"][0]["id"], projected["rows"][0]["id"],
            "{direction}"
        );
        assert_eq!(
            native["rows"][0]["id"],
            if descending {
                "claude-code:b"
            } else {
                "claude-code:a"
            }
        );
    }
}

/// Similarities for `similar:` from a vector for each text `angle` gives
/// one: the text's similarity to the query is the angle's cosine.
fn vectors_by_text(
    w: &WriterArchive,
    texts: &[String],
    angle: impl Fn(&str) -> Option<f32>,
) -> std::sync::Arc<polylogue_store::vectors::Similarity> {
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let vectors: Vec<_> = texts
        .iter()
        .filter_map(|text| {
            let angle = angle(text)?;
            Some(polylogue_store::vectors::Vector {
                text_hash: blake3::hash(text.as_bytes()).as_bytes().to_vec(),
                chunk: 0,
                values: vec![angle.cos(), angle.sin()],
            })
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

fn ranked(
    w: &WriterArchive,
    text: &str,
    near: std::sync::Arc<polylogue_store::vectors::Similarity>,
) -> Value {
    let near = move |_: &str, _| Ok(std::sync::Arc::clone(&near));
    let mut request = ask(text);
    request.page_size = Some(100);
    request.embeddings = true;
    request.near = Some(&near);
    run_q(w, request).unwrap_or_else(|f| panic!("{text}: {} {}", f.code(), f.message))
}

#[test]
fn hybrid_ties_rank_by_recency_whatever_the_insertion_order() {
    // Two messages with one text, so equal word and similarity scores.
    const TEXT: &str = "orchid garden";
    let older = ("claude-code:tie-older", at(1, 12));
    let newer = ("claude-code:tie-newer", at(2, 12));
    let written_in = |order: [(&str, Option<i64>); 2]| {
        written(
            order
                .into_iter()
                .map(|(id, at)| {
                    (
                        session(id),
                        vec![msg(id, &format!("{id}-m"), Role::User, TEXT, at)],
                    )
                })
                .collect(),
        )
    };
    for w in [written_in([older, newer]), written_in([newer, older])] {
        let near = vectors_by_text(&w, &[TEXT.to_owned()], |_| Some(0.0));
        let v = ranked(
            &w,
            "messages where orchid similar:\"garden\" | limit 1",
            near,
        );
        assert_eq!(v["rows"][0]["session"], newer.0, "{v}");
    }
}

#[test]
fn a_hybrid_count_counts_a_selected_row_without_a_vector() {
    // 63 word matches: more repetitions rank better. The best has no
    // vector; the rest rank alike by similarity, so the last of them
    // fuses below the vectorless best and a cut of 62 keeps it.
    const S: &str = "claude-code:hybrid-count";
    let texts: Vec<String> = (1..=63)
        .map(|i| format!("{}n{i}", "orchid ".repeat(i)))
        .collect();
    let w = written(vec![(
        session(S),
        texts
            .iter()
            .enumerate()
            .map(|(i, text)| msg(S, &format!("claude-code:h{i}"), Role::User, text, at(1, 12)))
            .collect(),
    )]);
    let near = vectors_by_text(&w, &texts, |text| {
        let i = text.matches("orchid").count();
        (i < 63).then(|| (63 - i) as f32 * 0.01)
    });
    let v = ranked(
        &w,
        "messages where orchid similar:\"garden\" | limit 62",
        near,
    );
    assert_eq!(v["rows"].as_array().unwrap().len(), 62);
    assert_eq!(v["unknown"]["similar"], 1, "{}", v["unknown"]);
}

#[test]
fn pages_listed_a_row_at_a_time_include_every_current_revision() {
    let w = morrow();
    // Two current revisions of one page (a conflict) and another page.
    let root = polylogue_store::user_writes::new_request_id();
    w.restore_page(&root, "shared", "first revision");
    w.restore_page(&root, "shared", "second revision");
    w.restore_page(
        &polylogue_store::user_writes::new_request_id(),
        "other",
        "other page",
    );
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let whole = q(&w, "pages | fields title")["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["title"].clone())
        .collect::<Vec<_>>();
    assert_eq!(whole.len(), 3, "{whole:?}");
    let (rows, count) = every_page(
        &reader,
        QueryRequest {
            page_size: Some(1),
            ..ask("pages | fields title")
        },
    );
    assert_eq!(count, 3);
    let paged: Vec<_> = rows.iter().map(|row| row["title"].clone()).collect();
    assert_eq!(paged, whole);
}
