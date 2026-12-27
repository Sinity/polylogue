//! A query's count is the number of rows it selects, computed without
//! the answer's presentation order.

use super::*;
use polylogue_store::selection::values;

pub(in crate::daemon::query::tests) fn counting_ranked_rows_does_not_sort_the_answer(
    pool: &polylogue_store::ReadPool,
) {
    let reader = pool.reader().unwrap();
    let request = ask("messages where chrono");
    let opts = crate::daemon::query::execution_options(&reader, &request, 0).unwrap();
    let program = polylogue_store::query::compile(request.text, &opts).unwrap();
    let params = values(&program.params);
    let count_sql = program.statements.count(program.counts_near);
    let (count, without) = reader.query_counts(&count_sql, &params).unwrap();
    assert!(count > 0);
    assert_eq!(without, 0);
    // A row count needs selection, never the answer's presentation order.
    // Inspect SQLite's executable operations rather than timing a tiny fixture.
    let operations = reader
        .query(&format!("EXPLAIN {count_sql}"), &params)
        .unwrap();
    assert!(operations.iter().all(|op| op["opcode"] != "SorterOpen"));
}

pub(in crate::daemon::query::tests) fn counting_fused_rows_does_not_sort_the_answer(
    pool: &polylogue_store::ReadPool,
) {
    let reader = pool.reader().unwrap();
    let text = "messages where chrono | union (messages where done) | fuse (messages where cwd:/home/op/morrow) | fields id | sort by id";
    let request = ask(text);
    let opts = crate::daemon::query::execution_options(&reader, &request, 0).unwrap();
    let program = polylogue_store::query::compile(request.text, &opts).unwrap();
    let params = values(&program.params);
    let count_sql = program.statements.count(program.counts_near);
    let (count, without) = reader.query_counts(&count_sql, &params).unwrap();
    let rows = reader.query_rows(&program).unwrap();
    assert!(!rows.is_empty());
    assert_eq!(count, rows.len() as u64);
    assert_eq!(without, 0);
    let operations = reader
        .query(&format!("EXPLAIN {count_sql}"), &params)
        .unwrap();
    assert!(
        operations.iter().all(|op| op["opcode"] != "SorterOpen"),
        "{text}\ncount SQL: {count_sql}\noperations: {operations:#?}"
    );
}

pub(in crate::daemon::query::tests) fn counts_preserve_selected_rows_across_limits_offsets_and_shapes(
    pool: &polylogue_store::ReadPool,
) {
    let reader = pool.reader().unwrap();
    for query in [
        "messages where chrono",
        "messages where chrono | limit 2",
        "messages where chrono | offset 1",
        "messages where chrono | sort by id | limit 2 | offset 1",
        "messages | sort by id | limit 2 | where written_by:human",
        "messages where chrono | distinct",
        "messages where chrono | group by written_by | count",
        "sessions where exists tool_calls(action:shell) | matches | limit 2",
        "messages where chrono | union (messages where done)",
        "messages where chrono | union (messages where done) | limit 2",
        "messages where chrono | union (messages where done | limit 2)",
        "messages where chrono | union (messages where done | union (messages where crate))",
        "messages where chrono | union (messages where done) | fuse (messages where cwd:/home/op/morrow)",
        "messages where chrono | union (messages where done) | fuse (messages where cwd:/home/op/morrow) | limit 2",
    ] {
        let request = ask(query);
        let opts = crate::daemon::query::execution_options(&reader, &request, 0).unwrap();
        let program = polylogue_store::query::compile(query, &opts).unwrap();
        let params = values(&program.params);
        let rows = reader.query_rows(&program).unwrap();
        let (count, without) = reader
            .query_counts(&program.statements.count(program.counts_near), &params)
            .unwrap();
        assert_eq!(count, rows.len() as u64, "{query}");
        assert_eq!(without, 0, "{query}");
    }
}
