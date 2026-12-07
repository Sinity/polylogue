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

    /// The declared origin and checkpoint of a confirmed immutable import.
    pub fn imported_input(&self, input: &str) -> Result<Option<(String, LatestChain)>> {
        let Some(chain) = self.latest_chain(input)?.filter(|chain| chain.imported) else {
            return Ok(None);
        };
        let origin = self
            .conn()?
            .scalar("SELECT origin FROM inputs.input WHERE id=?1", [input])?;
        Ok(Some((origin, chain)))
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

    /// Asks the ordinary summary worker for the sessions this import read.
    /// The reader's next access starts a fresh read after those answers.
    pub fn derive_import_summaries(&self, inputs: &[String]) -> Result<u64> {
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
        let answers = sessions
            .into_iter()
            .filter_map(|session| files.summaries.ask(session))
            .collect::<Vec<_>>();
        let mut derived = 0;
        for answer in answers {
            derived += u64::from(answer.wait(self.limit(), self.archive().stop())?);
        }
        Ok(derived)
    }

    /// The import inputs with transcript summaries still pending in this read.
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
        let mut statement = conn.prepare_cached(PENDING_IMPORT_SUMMARIES)?;
        Ok(statement
            .query_map([ids], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?)
    }
}

/// The sessions with a summary pending that the inputs listed in `?1`
/// state. Statements a message or event row carries are read from the row
/// and the others from the table beside it, each by the input's key.
pub(crate) const PENDING_IMPORT_SUMMARIES: &str = "WITH selected AS (
    SELECT DISTINCT i.pk, i.id FROM json_each(?1) j JOIN input_key i ON i.id=j.value
), related(input, session_id) AS (
    SELECT i.id, s.session_id FROM selected i JOIN session_parse s ON s.input_pk=i.pk
    UNION
    SELECT i.id, coalesce(m.stated_session, s.id) FROM selected i CROSS JOIN message m ON m.input_pk=i.pk
        JOIN session s ON s.pk=m.session_pk
    UNION
    SELECT i.id, m.session_id FROM selected i CROSS JOIN message_other_parse m ON m.input_pk=i.pk
    UNION
    SELECT i.id, coalesce(e.stated_session, s.id) FROM selected i CROSS JOIN event e ON e.input_pk=i.pk
        LEFT JOIN session s ON s.pk=e.session_pk
    UNION
    SELECT i.id, e.session_id FROM selected i CROSS JOIN event_other_parse e ON e.input_pk=i.pk
    UNION
    SELECT i.id, l.parent_id FROM selected i JOIN link_parse l ON l.input_pk=i.pk
    UNION
    SELECT i.id, l.child_id FROM selected i JOIN link_parse l ON l.input_pk=i.pk
    UNION
    SELECT i.id, a.session_id FROM selected i JOIN session_alias a ON a.input_pk=i.pk
    UNION
    SELECT i.id, a.alias FROM selected i JOIN session_alias a ON a.input_pk=i.pk
    UNION
    SELECT i.id, o.session_id FROM selected i JOIN background_outcome o ON o.input_pk=i.pk
)
SELECT DISTINCT r.input, s.id FROM related r
JOIN session_name x ON x.stated_id=r.session_id
JOIN summary_pending d ON d.session_pk=x.session_pk
JOIN session s ON s.pk=x.session_pk WHERE s.has_transcript=1";
