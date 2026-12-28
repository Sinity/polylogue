//! Why one session is not current: each step between its files and what a
//! reader is shown, with the positions compared. Asked for by name
//! (`--explain`); no ordinary read does any of this.
use super::{FileState, ParserContract, Reader};
use crate::Result;
use crate::row::{Rows as _, row};
use crate::stored_chains::ChainTotal;
use polylogue_model::{SessionId, Timestamp};
use serde::{Deserialize, Serialize};

polylogue_model::stored_names! {
    /// The steps a session's new text passes, in order.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    pub enum SessionStep {
        /// The archive holds every byte its files had when asked.
        Stored => "stored",
        /// The index holds what every stored byte says; the messages are
        /// shown in the same commit.
        Parsed => "parsed",
        /// Its title and counts are computed from those messages.
        Summary => "summary",
        /// Its texts can be found by a search.
        SearchText => "search_text",
        /// Its place in a listing follows the latest session of its family.
        Place => "place",
    }
}

/// One file that states the session, at its latest contents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SessionFile {
    pub path: String,
    /// Its length now, when it is a file on this machine whose bytes are
    /// the stored ones: not a database, a compressed file or an import.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_disk: Option<u64>,
    pub stored: u64,
    /// How far the parser has looked.
    pub seen_to: u64,
    /// How far whole records reach; the rest is one still being written.
    pub parsed_to: u64,
    pub state: FileState,
}

/// Where a listing by activity puts the session's family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SessionPlace {
    /// The session the family is listed as.
    pub root: String,
    /// The time the listing orders it by.
    pub listed_at: Option<Timestamp>,
    /// The session of the family that was active last, and when.
    pub latest: String,
    pub latest_at: Option<Timestamp>,
}

/// The steps of one session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SessionSteps {
    pub session: String,
    /// The steps that have not caught up with the one before; none when the
    /// session is current.
    pub behind: Vec<SessionStep>,
    pub files: Vec<SessionFile>,
    /// Whether its summary waits to be computed again.
    pub summary_waits: bool,
    /// Its texts a search cannot find yet.
    pub texts_waiting: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place: Option<SessionPlace>,
}

row! {
    /// The latest chain of one input that states the session.
    struct StatedChain {
        /// The machine whose file has these bytes as they are stored.
        machine: Option<String>,
        path: Option<Vec<u8>>,
        format: String,
        reads: bool,
        refused: bool,
        finished: bool,
        stored: u64,
        parsed: bool,
        parser_version: String,
        failure: String,
        parsed_to: u64,
        seen_to: u64,
    }
    statements {
        // The archive's own length, so a commit the index has not followed
        // yet counts as stored.
        const OF_SESSION = concat!(
            "SELECT CASE WHEN o.kind <> 'deleted' AND o.details_json IS NULL
                     AND i.route IN ('live', 'recorded')
                     AND NOT EXISTS (SELECT 1 FROM inputs.container_member WHERE input = i.id)
                     THEN o.machine END AS machine,
                 o.path_bytes AS path, reading.format,
                 coalesce(c.reads, 1) AS reads, reading.not_expanded IS NOT NULL AS refused,
                 coalesce(c.finished, 0) AS finished, r.length AS stored,
                 p.chain IS NOT NULL AS parsed, coalesce(", crate::parse_state::checkpoint_version!(), ", '') AS parser_version,
                 coalesce(p.failure_kind, '') AS failure, coalesce(p.parsed_length, 0) AS parsed_to,
                 coalesce(p.parsed_length + p.waiting, 0) AS seen_to
             FROM (SELECT DISTINCT k.id, k.pk, k.route FROM main.session_parse s
                   JOIN main.input_key k ON k.pk = s.input_pk WHERE s.session_id = ?1) i
             CROSS JOIN inputs.revision r ON r.input = i.id
                 AND r.number = (SELECT max(number) FROM inputs.revision WHERE input = i.id)
             CROSS JOIN inputs.input_reading reading ON reading.id = i.id
             LEFT JOIN main.stored_chain c ON c.input = i.id AND c.chain = r.chain
             LEFT JOIN main.parse_state p ON p.input_pk = i.pk AND p.chain = r.chain
             LEFT JOIN inputs.observation o ON o.id = (
                 SELECT id FROM inputs.observation WHERE input = i.id
                 ORDER BY id DESC LIMIT 1)
             ORDER BY i.id");
    }
}

row! {
    struct Family {
        listed_at: Option<Timestamp>,
        latest: String,
        latest_at: Option<Timestamp>,
    }
    statements {
        // The order `lineage::refresh_logical_activity` takes the latest in.
        const OF_ROOT = "SELECT root.logical_active_at AS listed_at, m.id AS latest,
                m.last_active_at AS latest_at
            FROM main.session root JOIN main.session m ON m.pk = root.pk
                OR m.pk IN (SELECT v.session_pk FROM main.session_lineage v WHERE v.root = root.id)
            WHERE root.id = ?1
            ORDER BY m.last_active_at IS NULL, m.last_active_at DESC,
                m.last_active_until IS NULL, m.last_active_until DESC, m.pk
            LIMIT 1";
    }
}

/// The rows this module declares statements for, for the every-statement test.
#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<StatedChain>();
    check.row::<Family>();
}

impl Reader<'_> {
    /// The steps of `session` in this read's snapshot, or `None` for one the
    /// index does not hold. `length_of` looks at a file by its machine and
    /// path bytes, and answers nothing for one it cannot look at.
    pub fn session_steps(
        &self,
        contracts: &[ParserContract],
        session: &SessionId,
        length_of: impl Fn(&str, &[u8]) -> Option<u64>,
    ) -> Result<Option<SessionSteps>> {
        let Some(pk) = self.session_pk(session)? else {
            return Ok(None);
        };
        let conn = self.conn()?;
        let mut files = Vec::new();
        for chain in conn.all(&StatedChain::OF_SESSION, [session.to_string()])? {
            let path = chain.path.unwrap_or_default();
            let on_disk = chain.machine.and_then(|machine| length_of(&machine, &path));
            // The model's rule for this one chain, as for a total of it.
            let total = ChainTotal {
                reads: chain.reads,
                refused: chain.refused,
                finished: chain.finished,
                parsed: chain.parsed,
                parser_version: chain.parser_version,
                failure: chain.failure,
                grew: chain.seen_to < chain.stored,
                waits: chain.parsed_to < chain.seen_to,
                chains: 1,
                stored: chain.stored,
                unread: chain.stored.saturating_sub(chain.parsed_to),
                format: chain.format,
            };
            let contract = contracts
                .iter()
                .find(|contract| contract.origin() == total.format);
            files.push(SessionFile {
                path: String::from_utf8_lossy(&path).into_owned(),
                on_disk,
                stored: chain.stored,
                seen_to: chain.seen_to,
                parsed_to: chain.parsed_to,
                state: total.state(contract)?,
            });
        }
        let summary_waits = conn
            .value(
                "SELECT EXISTS (SELECT 1 FROM main.summary_pending WHERE session_pk = ?1)",
                [pk],
            )?
            .unwrap_or(false);
        let texts_waiting = conn
            .value(
                "SELECT count(*) FROM main.message m JOIN main.block b ON b.message_pk = m.pk
                 WHERE m.session_pk = ?1 AND (
                     EXISTS (SELECT 1 FROM main.prose_pending p WHERE p.owner = b.pk * 2)
                     OR EXISTS (SELECT 1 FROM main.output_pending o WHERE o.text_id = b.text_id))",
                [pk],
            )?
            .unwrap_or(0);
        let root = self.logical_root(session)?.to_string();
        let place = conn
            .maybe(&Family::OF_ROOT, [&root])?
            .map(|family| SessionPlace {
                root,
                listed_at: family.listed_at,
                latest: family.latest,
                latest_at: family.latest_at,
            });
        let behind = [
            (
                SessionStep::Stored,
                files
                    .iter()
                    .any(|file| file.on_disk.is_some_and(|length| length > file.stored)),
            ),
            (
                SessionStep::Parsed,
                files.iter().any(|file| file.state.missing().is_some()),
            ),
            (SessionStep::Summary, summary_waits),
            (SessionStep::SearchText, texts_waiting > 0),
            (
                SessionStep::Place,
                place
                    .as_ref()
                    .is_some_and(|place| place.listed_at != place.latest_at),
            ),
        ];
        Ok(Some(SessionSteps {
            session: session.to_string(),
            behind: behind
                .into_iter()
                .filter_map(|(step, waits)| waits.then_some(step))
                .collect(),
            files,
            summary_waits,
            texts_waiting,
            place,
        }))
    }
}

#[cfg(test)]
mod tests;
