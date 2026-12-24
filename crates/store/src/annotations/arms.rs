//! What an experiment's outline says of rows dealt to arms: how they were
//! dealt, when their work began, and what was answered of them.
use crate::{Result, StoreError};
use polylogue_model::Reference;
use polylogue_model::annotation::fields::FieldType;
use polylogue_model::saved_result::{ARM, ASSIGNMENT};
use rusqlite::{OptionalExtension as _, params};

/// How the rows of a saved result were dealt to arms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assignment {
    /// The arms, the seed and the block, as the result's basis states them.
    pub how: String,
    /// When the result was kept, in milliseconds since the epoch.
    pub at: i64,
    pub arms: Vec<String>,
}

/// How many units were assigned before their work began. Both ends of the
/// comparison are recorded times; without one the order is unknown.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Exposure {
    pub before: u64,
    pub after: u64,
    pub unknown: u64,
}

impl crate::Reader<'_> {
    /// The assignment a saved result holds, if its rows were dealt to arms.
    pub fn assignment(&self, result: &str) -> Result<Option<Assignment>> {
        let conn = self.conn()?;
        let found: Option<(i64, String)> = conn
            .prepare_cached("SELECT ran_at,output_json FROM authored.saved_result WHERE id=?1")?
            .query_row([result], |row| Ok((row.get(0)?, row.get(1)?)))
            .optional()?;
        let Some((at, output)) = found else {
            return Ok(None);
        };
        let output: polylogue_model::saved_result::OutputMetadata = serde_json::from_str(&output)
            .map_err(|error| {
            StoreError::stored_data(format!("a saved result's output: {error}"))
        })?;
        let Some(how) = output.basis.get(ASSIGNMENT) else {
            return Ok(None);
        };
        let arms = conn
            .prepare_cached(
                "SELECT DISTINCT json_extract(values_json,'$.'||?2) AS arm
                 FROM authored.saved_result_row WHERE result=?1 AND part='rows' ORDER BY arm",
            )?
            .query_map([result, ARM], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(Some(Assignment {
            how: how.clone(),
            at,
            arms,
        }))
    }

    /// When the work on each unit began, against `assigned`. Where one of
    /// `fields` names the session that did the work, that is its start;
    /// otherwise the unit is itself the work.
    pub fn exposure(
        &self,
        units: &[Reference],
        fields: &[String],
        assigned: i64,
    ) -> Result<Exposure> {
        let mut naming = Vec::new();
        for name in fields {
            if self
                .field(name)?
                .is_some_and(|field| field.value_type == FieldType::Ref)
            {
                naming.push(name);
            }
        }
        let mut answer = self.conn()?.prepare_cached(&format!(
            "SELECT {}",
            super::fields::settled("c.field=?1 AND c.target=?2")
        ))?;
        let mut exposure = Exposure::default();
        for unit in units {
            self.check()?;
            let mut began = None;
            for name in &naming {
                let named: Option<String> =
                    answer.query_row(params![name, unit.to_string()], |row| row.get(0))?;
                if let Some(work) = named.and_then(|text| Reference::parse(&text).ok()) {
                    began = began.into_iter().chain(self.began(&work)?).min();
                }
            }
            if naming.is_empty() {
                began = self.began(unit)?;
            }
            *match began {
                Some(began) if began >= assigned => &mut exposure.before,
                Some(_) => &mut exposure.after,
                None => &mut exposure.unknown,
            } += 1;
        }
        Ok(exposure)
    }

    /// When a session started or a message was sent.
    fn began(&self, work: &Reference) -> Result<Option<i64>> {
        let (sql, id) = match work {
            Reference::Session(id) => {
                ("SELECT started_at FROM session WHERE id=?1", id.to_string())
            }
            Reference::Message(id) | Reference::Block { message: id, .. } => {
                ("SELECT min(at) FROM message WHERE id=?1", id.to_string())
            }
            _ => return Ok(None),
        };
        Ok(self
            .conn()?
            .prepare_cached(sql)?
            .query_row([id], |row| row.get(0))
            .optional()?
            .flatten())
    }

    /// How many of `units` have each settled answer to a field with a fixed
    /// choice of answers; none for a field of another type.
    pub fn answer_counts(
        &self,
        field: &str,
        units: &[Reference],
    ) -> Result<Option<Vec<(String, u64)>>> {
        let truth = match self.field(field)?.map(|field| field.value_type) {
            Some(FieldType::Bool) => true,
            Some(FieldType::Enum) => false,
            _ => return Ok(None),
        };
        let units = serde_json::to_string(units)?;
        let counts = self
            .conn()?
            .prepare_cached(&format!(
                "SELECT CAST(value AS TEXT),count(*) FROM (SELECT {} AS value FROM json_each(?2) t)
                 WHERE value IS NOT NULL GROUP BY 1 ORDER BY 1",
                super::fields::settled("c.field=?1 AND c.target=t.value")
            ))?
            .query_map(params![field, units], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?.unsigned_abs(),
                ))
            })?
            .map(|counted| {
                let (value, count) = counted?;
                Ok(match (truth, value.as_str()) {
                    (true, "1") => ("true".into(), count),
                    (true, _) => ("false".into(), count),
                    _ => (value, count),
                })
            })
            .collect::<rusqlite::Result<_>>()?;
        Ok(Some(counts))
    }
}
