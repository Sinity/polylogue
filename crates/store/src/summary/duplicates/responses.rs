//! A cloud transcript or a parent’s agent progress may hold only part of a response.
//!
//! A transcript has a record for each part of a response, and the message
//! they make has the name of the first. A copy that begins inside a response
//! names it by a later record. A copy that has more of it says of that
//! record which message it belongs to (`message_alias`), and that message is
//! the one shown. Where neither copy holds all of the other, both stay.

use super::Mark;
use crate::Result;
use polylogue_model::Block;
use rusqlite::Connection;
use std::collections::{BTreeMap, HashMap};

const LONGER: &str = "another copy of the session holds more of the response";

/// A message that holds the response a part is of.
struct Whole {
    pk: i64,
    id: String,
}

pub(super) fn parts(
    conn: &Connection,
    session_pk: i64,
    child: Option<&str>,
) -> Result<HashMap<i64, Mark>> {
    let mut statement = conn.prepare_cached(
        "SELECT DISTINCT part.pk, whole.pk, whole.id
         FROM message part
         CROSS JOIN message_alias a ON a.name = part.id
         CROSS JOIN message whole ON whole.id = a.target AND whole.session_pk = part.session_pk
         CROSS JOIN message_parse p ON p.pk = part.statement_pk
         CROSS JOIN message_parse w ON w.pk = whole.statement_pk
         WHERE part.session_pk = ?1 AND p.response_key = w.response_key
           AND (?2 IS NULL OR ((p.input_pk, p.chain) <> (a.input_pk, a.chain)
           AND EXISTS (
               SELECT 1 FROM message_parse witness
               WHERE witness.message_id = a.target AND witness.input_pk = a.input_pk
                 AND witness.chain = a.chain AND witness.session_id = ?2
                 AND witness.response_key = p.response_key
           )))
         ORDER BY part.pk, whole.id",
    )?;
    let mut candidates = BTreeMap::<i64, Vec<Whole>>::new();
    let mut rows = statement.query(rusqlite::params![session_pk, child])?;
    while let Some(row) = rows.next()? {
        candidates.entry(row.get(0)?).or_default().push(Whole {
            pk: row.get(1)?,
            id: row.get(2)?,
        });
    }
    let mut within = BTreeMap::<i64, Whole>::new();
    for (part, wholes) in candidates {
        let blocks = crate::ordered_blocks::of_message(conn, part, true)?;
        for whole in wholes {
            if holds(
                &crate::ordered_blocks::of_message(conn, whole.pk, true)?,
                &blocks,
            ) {
                within.insert(part, whole);
                break;
            }
        }
    }
    Ok(within
        .keys()
        .filter_map(|&part| {
            // A part of a part is a part of the whole. Files that disagree
            // about which record is the first leave all of them shown.
            let mut whole = &within[&part];
            for _ in 0..within.len() {
                match within.get(&whole.pk) {
                    Some(larger) => whole = larger,
                    None => return Some((part, (whole.id.clone(), LONGER))),
                }
            }
            None
        })
        .collect())
}

fn holds(whole: &[Block], part: &[Block]) -> bool {
    part.is_empty() || whole.windows(part.len()).any(|run| run == part)
}
