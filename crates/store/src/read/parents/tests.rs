//! The statements of a copying session's messages are read from their rows
//! and the table beside them, each by the session's rows.
use super::*;
use crate::read::tests::statement_plans::{plan, scans};

#[test]
fn the_statements_of_copied_messages_are_found_by_their_sessions_rows() {
    let plan = plan(
        &CopiedMessage::OF_COPY
            .sql()
            .replace("?1", "1")
            .replace("?2", "'c'")
            .replace("?3", "'p'"),
    );
    assert_eq!(scans(&plan), Vec::<String>::new(), "{plan:#?}");
}
