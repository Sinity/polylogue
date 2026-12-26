//! Counts of indexed objects attributed to a selected package's inputs.
use super::*;
use polylogue_model::chain::Outcomes;
use std::collections::BTreeSet;

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct ImportCounts {
    pub sessions: u64,
    pub documents: u64,
}

/// The selected chain checkpoint's record counts and recorded reasons.
#[derive(
    Debug, Default, Clone, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema,
)]
pub struct ImportRecordOutcomes {
    #[serde(flatten)]
    pub counts: Outcomes,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub skipped_reasons: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub unreadable_reasons: BTreeMap<String, u64>,
}

/// The effective reading of a committed import and its index checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedInput {
    pub origin: String,
    pub not_expanded: Option<String>,
    pub chain: LatestChain,
}

impl Reader<'_> {
    pub fn import_record_outcomes(
        &self,
        input: &str,
        chain: i64,
        counts: Outcomes,
    ) -> Result<ImportRecordOutcomes> {
        let mut outcomes = ImportRecordOutcomes {
            counts,
            ..Default::default()
        };
        if counts.skipped == 0 && counts.unreadable == 0 {
            return Ok(outcomes);
        }
        let mut statement = self.conn()?.prepare_cached(
            "SELECT u.item, u.count FROM input_key i JOIN parse_unused u ON u.input_pk=i.pk
             WHERE i.id=?1 AND u.chain=?2 AND (u.item GLOB 'skipped:*' OR u.item GLOB 'unreadable:*')",
        )?;
        for row in statement.query_map(params![input, chain], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, u64>(1)?))
        })? {
            let (item, count) = row?;
            if let Some(reason) = item.strip_prefix("skipped:") {
                outcomes.skipped_reasons.insert(reason.to_owned(), count);
            } else if let Some(reason) = item.strip_prefix("unreadable:") {
                outcomes.unreadable_reasons.insert(reason.to_owned(), count);
            }
        }
        Ok(outcomes)
    }

    /// The current interpretation, including a refusal to expand an opaque
    /// member, and the checkpoint of a confirmed immutable import.
    pub fn imported_input(&self, input: &str) -> Result<Option<ImportedInput>> {
        let Some(chain) = self.latest_chain(input)? else {
            return Ok(None);
        };
        let (origin, not_expanded, imported): (_, _, bool) = self
            .conn()?
            .prepare_cached(
                "SELECT format, not_expanded, (SELECT kind = 'imported' FROM inputs.revision
                     WHERE input = ?1 ORDER BY number DESC LIMIT 1)
                 FROM inputs.input_reading WHERE id = ?1",
            )?
            .query_row([input], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
        if !imported {
            return Ok(None);
        }
        Ok(Some(ImportedInput {
            origin,
            not_expanded,
            chain,
        }))
    }

    pub fn import_counts(&self, inputs: &[String]) -> Result<ImportCounts> {
        let ids = serde_json::to_string(inputs)?;
        let sessions: u64 = self.conn()?.scalar("SELECT COUNT(DISTINCT x.session_pk) FROM session_parse s JOIN session_name x ON x.stated_id=s.session_id JOIN input_key i ON i.pk=s.input_pk WHERE i.id IN (SELECT value FROM json_each(?1))",[&ids])?;
        let documents: u64 = self.conn()?.scalar("SELECT COUNT(DISTINCT s.document_id) FROM document_parse s JOIN input_key i ON i.pk=s.input_pk WHERE i.id IN (SELECT value FROM json_each(?1))",[&ids])?;
        Ok(ImportCounts {
            sessions,
            documents,
        })
    }

    /// Asks for summaries for the sessions this import read.
    /// The reader's next access starts a fresh read after those answers.
    pub fn summarize_import(&self, inputs: &[String]) -> Result<u64> {
        let sessions = self
            .pending_import_summaries(inputs)?
            .into_iter()
            .map(|(_, session)| SessionId::parse(&session).map_err(StoreError::stored_data))
            .collect::<Result<BTreeSet<_>>>()?;
        if sessions.is_empty() {
            return Ok(0);
        }
        let files = self.index_files()?;
        self.restart()?;
        let mut derived = 0;
        // Submit one session at a time so other results can make progress.
        for answer in sessions
            .into_iter()
            .filter_map(|session| files.summaries.ask(session))
        {
            derived += u64::from(answer.wait(self.limit(), self.archive().stop())?);
        }
        Ok(derived)
    }

    /// Inputs that state a transcript session whose figures are still pending.
    pub fn import_inputs_with_pending_summaries(
        &self,
        inputs: &[String],
    ) -> Result<BTreeSet<String>> {
        Ok(self
            .pending_import_summaries(inputs)?
            .into_iter()
            .map(|(input, _)| input)
            .collect())
    }

    fn pending_import_summaries(&self, inputs: &[String]) -> Result<Vec<(String, String)>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let ids = serde_json::to_string(inputs)?;
        let conn = self.conn()?;
        let mut statement = conn.prepare_cached(&pending_import_summaries())?;
        Ok(statement
            .query_map([ids], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?)
    }
}

/// The sessions with a summary pending that the inputs listed in `?1`
/// state: every column of a table of chain rows that names a session is
/// read by the input's key ([`crate::writer::statements`]).
pub(crate) fn pending_import_summaries() -> String {
    format!(
        "WITH selected AS (
    SELECT DISTINCT i.pk, i.id FROM json_each(?1) j JOIN input_key i ON i.id=j.value
), related(input, session_id) AS (
{}
)
SELECT DISTINCT r.input, s.id FROM related r
JOIN session_name x ON x.stated_id=r.session_id
JOIN summary_pending d ON d.session_pk=x.session_pk
JOIN session s ON s.pk=x.session_pk WHERE s.has_transcript=1",
        crate::writer::statements::sessions_of_selected_inputs()
    )
}
