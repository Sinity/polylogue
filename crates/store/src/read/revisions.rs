//! Recorded revision points used to confirm source copies and aliases.
use super::*;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RevisionPoint {
    pub number: i64,
    pub chain: i64,
    pub length: u64,
}

row! {
    struct LatestRevision {
        number: i64,
        chain: i64,
        length: u64,
    }
    statements {
        const OF_INPUT = "SELECT number, chain, length FROM inputs.revision
            WHERE input = ?1 ORDER BY number DESC LIMIT 1";
    }
}

impl RevisionPoint {
    /// The newest revision of an input, including returns to an earlier
    /// chain.
    pub(crate) fn latest(conn: &Connection, input: &str) -> Result<Option<Self>> {
        let latest = conn.maybe(&LatestRevision::OF_INPUT, [input])?;
        Ok(latest.map(|row| Self {
            number: row.number,
            chain: row.chain,
            length: row.length,
        }))
    }
}

row! {
    /// A chain's latest revision at a given length.
    struct ChainAtLength {
        number: i64,
        chain: i64,
    }
    statements {
        const LATEST = "SELECT max(number) AS number, chain FROM inputs.revision
            WHERE input=?1 AND length=?2 GROUP BY chain ORDER BY max(number) DESC";
        // Probe observations for this input. The machine/path index would
        // scan every file on the machine for each new path.
        const WATCHED_ALIAS = "SELECT r.number, r.chain FROM inputs.revision r
            JOIN inputs.input i ON i.id = r.input
            WHERE r.input = ?1 AND i.origin = ?2
              AND r.number = (SELECT max(number) FROM inputs.revision WHERE input = ?1)
              AND r.kind <> 'imported' AND r.length = ?7
              AND EXISTS (
                  SELECT 1 FROM inputs.observation o INDEXED BY observation_input
                  WHERE o.input = r.input AND o.revision = r.number
                    AND o.machine = ?3 AND o.path_bytes <> ?4
                    AND o.file_device = ?5 AND o.file_inode = ?6 AND o.file_length = ?7
                    AND o.file_mtime_ns = ?8 AND o.file_ctime_ns = ?9
              )";
    }
}

impl Reader<'_> {
    /// The current stored revision, if observed through another spelling of
    /// this location with all of the same file facts. The caller supplies the
    /// input ID resolved from the machine and real path.
    pub fn unchanged_watched_alias(
        &self,
        input: &str,
        origin: &str,
        machine: &str,
        path: &[u8],
        facts: FileFacts,
    ) -> Result<Option<RevisionPoint>> {
        let point = self.conn()?.maybe(
            &ChainAtLength::WATCHED_ALIAS,
            params![
                input,
                origin,
                machine,
                path,
                facts.device as i64,
                facts.inode as i64,
                facts.size as i64,
                facts.mtime_ns as i64,
                facts.ctime_ns as i64,
            ],
        )?;
        Ok(point.map(|point| RevisionPoint {
            number: point.number,
            chain: point.chain,
            length: facts.size,
        }))
    }

    /// Visits known points at exactly this length, at most once per byte chain.
    /// Returning true stops the stream once the caller confirms a byte-for-byte copy.
    pub fn visit_revisions_at_length(
        &self,
        input: &str,
        length: u64,
        mut visit: impl FnMut(RevisionPoint) -> Result<bool>,
    ) -> Result<()> {
        let sql_length = crate::ResultExt::or_stored(
            i64::try_from(length),
            "revision length exceeds archive address space",
        )?;
        let _flow = self.conn()?.each(
            &ChainAtLength::LATEST,
            params![input, sql_length],
            |point| {
                Ok(
                    if visit(RevisionPoint {
                        number: point.number,
                        chain: point.chain,
                        length,
                    })? {
                        std::ops::ControlFlow::Break(())
                    } else {
                        std::ops::ControlFlow::Continue(())
                    },
                )
            },
        )?;
        Ok(())
    }
}

/// The rows this module declares statements for, for the every-statement test.
#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<LatestRevision>();
    check.row::<ChainAtLength>();
}
