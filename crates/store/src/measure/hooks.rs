//! Coverage of the hooks the harness installer declares, in the chosen sessions.
use super::Selection;
use crate::{Reader, Result, SqlValue};
use polylogue_model::live::{HOOK_PREFIX, channel::HARNESSES};
use std::collections::BTreeMap;

#[derive(Debug, serde::Serialize, schemars::JsonSchema)]
pub struct Hooks {
    pub since: i64,
    pub until: i64,
    pub events: Vec<Hook>,
}

#[derive(Debug, serde::Serialize, schemars::JsonSchema)]
pub struct Hook {
    pub harness: String,
    pub event: String,
    pub declared: bool,
    pub seen: u64,
    pub seen_recently: u64,
    pub last_seen: Option<i64>,
    pub sessions: u64,
    pub sessions_with_event: u64,
}

pub fn hooks(reader: &Reader<'_>, selection: &Selection, now: i64) -> Result<Hooks> {
    let since = now.saturating_sub(7 * 86_400_000);
    let mut events = BTreeMap::new();
    let mut totals = BTreeMap::new();
    let (condition, mut params) = selection.member_condition("s.pk")?;
    let n = params.len();
    params.to_mut().push(SqlValue::Text(HOOK_PREFIX.to_owned()));
    params.to_mut().push(SqlValue::Int(since));
    params.to_mut().push(SqlValue::Int(now));
    let sql=format!("WITH chosen AS (SELECT s.pk,s.origin FROM session s WHERE {condition})
        SELECT origin,NULL,count(*),0,NULL,0 FROM chosen GROUP BY origin
        UNION ALL
        SELECT s.origin,substr(e.kind,length(?{prefix})+1),count(*),
            count(*) FILTER(WHERE e.at>=?{start} AND e.at<=?{end}),max(e.at),count(DISTINCT e.session_pk)
        FROM chosen s JOIN event e ON e.session_pk=s.pk
        WHERE substr(e.kind,1,length(?{prefix}))=?{prefix}
        GROUP BY s.origin,e.kind",prefix=n+1,start=n+2,end=n+3);
    let mut statement = reader.conn()?.prepare(&sql)?;
    let mut rows = statement.query(rusqlite::params_from_iter(params.iter()))?;
    while let Some(row) = rows.next()? {
        let harness: String = row.get(0)?;
        if let Some(event) = row.get::<_, Option<String>>(1)? {
            events.insert(
                (harness, event),
                (row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?),
            );
        } else {
            totals.insert(harness, row.get::<_, u64>(2)?);
        }
    }
    for harness in HARNESSES {
        for event in harness.hook_events {
            events
                .entry((harness.name.to_owned(), event.name.to_owned()))
                .or_default();
        }
    }
    let events = events
        .into_iter()
        .map(
            |((harness, event), (seen, seen_recently, last_seen, sessions_with_event))| Hook {
                declared: HARNESSES
                    .iter()
                    .any(|h| h.name == harness && h.hook_event(&event).is_some()),
                sessions: totals.get(&harness).copied().unwrap_or_default(),
                harness,
                event,
                seen,
                seen_recently,
                last_seen,
                sessions_with_event,
            },
        )
        .collect();
    Ok(Hooks {
        since,
        until: now,
        events,
    })
}
