//! `sum_<field>`, `unknown_<field>` and `pending_<field>`
//! (docs/transforms.md, `agg`): the sum counts every selected session's
//! rows whether its summary is computed or not, a message count is never
//! unknown, and `pending_<field>` counts the sessions whose summary is not
//! computed yet.

use crate::rows;
use polylogue_testkit::{Morrow, MorrowSet};
use serde_json::json;

const SUM: &str = "kind:* | agg sum(messages)";

/// A session is pending from the commit of its rows until the summary
/// worker's pass over it is applied. Importing Morrow's two exports into an
/// archive of its other six sessions commits #7's and #8's rows, then asks
/// for their summaries; the summary thread is held once it has computed
/// them and before the writer applies anything, and the reply then counts
/// both sessions' rows and names them pending.
#[test]
fn pending_counts_the_sessions_stored_before_their_summary_and_none_after() {
    let morrow = Morrow::lay_out(MorrowSet::Main);
    let (mut engine, _lock) = morrow.engine();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let pool = morrow.reads();
    // Sessions #1-#6 (FACTS.md): 12 + 18 + 6 + 11 + 13 + 10 own messages.
    assert_eq!(
        rows(&pool.reader().unwrap(), SUM, &[]),
        [json!({"sum_messages": 70, "unknown_messages": 0, "pending_messages": 0})]
    );

    std::thread::scope(|scope| {
        // Either the background pass or the import receipt's explicit
        // request can compute the unordered summaries. Hold both paths so
        // the query observes committed rows before any summary is applied.
        let background = engine.writer().pause_summary_for_test();
        let requested = engine.writer().pause_requested_summary_for_test();
        let import = scope.spawn(|| morrow.import_exports(&mut engine));
        // #8's 4 messages and all 8 of #7's, once both exports are in:
        // which of them are on the active path is itself a summary, and a
        // message whose path is not known yet counts (docs/query.md,
        // defaults). Once computed, #7's abandoned branch of 2 leaves the
        // count.
        let expected = [json!({"sum_messages": 82, "unknown_messages": 0, "pending_messages": 2})];
        let started = std::time::Instant::now();
        loop {
            let found = rows(&pool.reader().unwrap(), SUM, &[]);
            if found == expected {
                break;
            }
            assert!(
                started.elapsed() < std::time::Duration::from_secs(30),
                "both exports did not commit while summaries were held: {found:?}"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        background.release();
        requested.release();
        let report = import.join().unwrap().expect("the main set imports");
        assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    });
    assert_eq!(
        rows(&pool.reader().unwrap(), SUM, &[]),
        [json!({"sum_messages": 80, "unknown_messages": 0, "pending_messages": 0})]
    );
}

/// The whole main set, built and summarized: all eight sessions' own
/// messages (FACTS.md: 12 + 18 + 6 + 11 + 13 + 10 + 6 + 4), none pending.
#[test]
fn a_summarized_archive_has_nothing_pending() {
    let morrow = Morrow::build(MorrowSet::Main);
    let pool = morrow.reads();
    assert_eq!(
        rows(&pool.reader().unwrap(), SUM, &[]),
        [json!({"sum_messages": 80, "unknown_messages": 0, "pending_messages": 0})]
    );
}
