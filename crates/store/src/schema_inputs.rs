//! Read-only selection of exact input revisions for offline inspection.
use crate::ConnExt as _;
use crate::{Reader, Result};
use rusqlite::{OptionalExtension, params};

#[derive(Debug, Clone)]
pub struct InputRevision {
    pub input: String,
    pub format: String,
    pub revision: i64,
    pub chain: i64,
    pub length: u64,
    /// Used only to choose the origin's framing, never emitted in a schema.
    pub path: String,
}

impl Reader<'_> {
    /// `None` selects the latest revision of this exact input, never another input.
    pub fn schema_input(
        &self,
        input: &str,
        revision: Option<i64>,
    ) -> Result<Option<InputRevision>> {
        let conn = self.conn()?;
        let row = conn.query_row(
            "SELECT i.origin,r.number,r.chain,r.length,
             coalesce((SELECT o.path_bytes FROM inputs.observation o WHERE o.input=i.id AND o.commit_number<=r.commit_number ORDER BY o.id DESC LIMIT 1),X'')
             FROM inputs.input i JOIN inputs.revision r ON r.input=i.id
             WHERE i.id=?1 AND (?2 IS NULL OR r.number=?2) ORDER BY r.number DESC LIMIT 1",
            params![input, revision], |r| <(String, i64, i64, i64, Vec<u8>)>::try_from(r)
        ).optional()?;
        row.map(|(format, revision, chain, length, path)| {
            Ok(InputRevision {
                input: input.into(),
                format,
                revision,
                chain,
                length: u64::try_from(length).map_err(|error| {
                    crate::StoreError::stored(0, format!("negative input length: {error}"))
                })?,
                path: String::from_utf8_lossy(&path).into_owned(),
            })
        })
        .transpose()
    }
}

/// One internal scan page. Pass `next` as `after` unchanged. Pages bound
/// transfers; callers continue until `next` is absent.
#[derive(Debug, Clone)]
pub struct SchemaInputsPage {
    pub inputs: Vec<InputRevision>,
    /// Inputs present in the origin whose requested revision is absent,
    /// kept even when a time bound cannot be evaluated for that revision.
    pub missing_revisions: Vec<String>,
    pub next: Option<String>,
    /// Whole-selection count on the initial page, absent on continuation.
    /// With `since_ms`, these inputs cannot establish time-bound membership.
    pub unknown_time_inputs: Option<u64>,
}
impl Reader<'_> {
    /// Select all inputs, or one origin, by the time each was observed.
    /// Missing times are excluded only when a time bound is requested.
    pub fn schema_inputs_page(
        &self,
        origin: Option<&str>,
        revision: Option<i64>,
        since_ms: Option<i64>,
        after: Option<&str>,
        page_size: usize,
    ) -> Result<SchemaInputsPage> {
        if page_size == 0 {
            return Err(polylogue_model::Reason::NotPositive {
                field: "a schema input page".into(),
            }
            .into());
        }
        let conn = self.conn()?;
        let base = "WITH selected AS (
          SELECT i.id,i.origin,r.number,r.chain,r.length,
            coalesce((SELECT o.path_bytes FROM inputs.observation o WHERE o.input=i.id AND o.commit_number<=r.commit_number ORDER BY o.id DESC LIMIT 1),X'') AS path,
            (SELECT o.seen_at FROM inputs.observation o WHERE o.input=i.id AND o.commit_number<=r.commit_number ORDER BY o.id DESC LIMIT 1) AS observed_at
          FROM inputs.input i LEFT JOIN inputs.revision r ON r.input=i.id
            AND r.number=coalesce(?2,(SELECT max(newer.number) FROM inputs.revision newer WHERE newer.input=i.id))
          WHERE (?1 IS NULL OR i.origin=?1))";
        let unknown_time_inputs = if after.is_none() {
            let count: i64 = conn.scalar(&format!("{base} SELECT count(*) FROM selected WHERE number IS NOT NULL AND observed_at IS NULL"), params![origin, revision])?;
            Some(u64::try_from(count).map_err(|error| {
                crate::StoreError::stored(0, format!("negative unknown-time input count: {error}"))
            })?)
        } else {
            None
        };
        let limit = i64::try_from(page_size.saturating_add(1)).unwrap_or(i64::MAX);
        let mut statement = conn.prepare_cached(&format!(
            "{base}
          SELECT id,origin,number,chain,length,path FROM selected
          WHERE (?3 IS NULL OR observed_at>=?3 OR number IS NULL) AND (?4 IS NULL OR id>?4)
          ORDER BY id LIMIT ?5"
        ))?;
        let mut rows = statement.query(params![origin, revision, since_ms, after, limit])?;
        let mut inputs = Vec::new();
        let mut missing_revisions = Vec::new();
        let mut last = None;
        let mut count = 0;
        let mut next = None;
        while let Some(row) = rows.next()? {
            if count == page_size {
                next = last;
                break;
            }
            let input: String = row.get(0)?;
            last = Some(input.clone());
            count += 1;
            if let Some(number) = row.get::<_, Option<i64>>(2)? {
                let length: i64 = row.get(4)?;
                inputs.push(InputRevision {
                    input,
                    format: row.get(1)?,
                    revision: number,
                    chain: row.get(3)?,
                    length: u64::try_from(length).map_err(|error| {
                        crate::StoreError::stored(0, format!("negative input length: {error}"))
                    })?,
                    path: String::from_utf8_lossy(&row.get::<_, Vec<u8>>(5)?).into_owned(),
                });
            } else {
                missing_revisions.push(input);
            }
        }
        Ok(SchemaInputsPage {
            inputs,
            missing_revisions,
            next,
            unknown_time_inputs,
        })
    }
}

#[cfg(test)]
mod tests;
