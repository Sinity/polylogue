//! Read-time grouped session counts. No separate facet rows are stored.

use crate::session_sql;
use crate::{Reader, Result};
use serde::Serialize;
use serde_json::Value;

const BASIC: &[&str] = &[
    "origins",
    "models",
    "repositories",
    "tags",
    "months",
    "ends_with",
];
const DEEP: &[&str] = &["roles", "written_by", "block_kinds", "actions", "flags"];

pub(super) fn tags_sql() -> String {
    format!("SELECT DISTINCT s.pk,lower(CASE WHEN json_extract(n.value,'$.value') IS NULL THEN n.key ELSE n.key||':'||json_extract(n.value,'$.value') END) AS value
        FROM session s JOIN authored.annotation_link nt ON nt.ref='session:'||s.id AND nt.role='about' JOIN authored.annotation n ON n.id=nt.annotation
        WHERE n.kind='tag' AND {}",crate::annotations::sql::current_annotation("n"))
}

/// Each repository a session recorded or worked in; a session without one
/// counts as unknown.
pub(crate) fn repositories() -> String {
    format!(
        "WITH found AS MATERIALIZED ({})
         SELECT pk, value FROM found
         UNION ALL SELECT pk, NULL FROM session WHERE pk NOT IN (SELECT pk FROM found)",
        crate::places::attribution::sessions_and("repo", "recorded")
    )
}

pub fn families(options: &str) -> Result<Vec<&'static str>> {
    match options {
        "" | "basic" => Ok(BASIC.to_vec()),
        "deep" => Ok(BASIC.iter().chain(DEEP).copied().collect()),
        name if BASIC.contains(&name) || DEEP.contains(&name) => Ok(BASIC
            .iter()
            .chain(DEEP)
            .copied()
            .filter(|f| *f == name)
            .collect()),
        name => Err(polylogue_model::Reason::UnknownChoice {
            field: "facets".into(),
            value: name.into(),
            known: ["basic", "deep"]
                .into_iter()
                .chain(BASIC.iter().chain(DEEP).copied())
                .collect(),
        }
        .into()),
    }
}

/// Token groups cover nonduplicate model-authored assistant messages,
/// including abandoned branches. With one distinct model, a single active
/// assistant response proves that model belongs. With several, read the
/// messages directly. A NULL decision also covers stale token groups.
///
/// On an unmarked path message_told contains exactly human prompts, human
/// commands and model delegations (WrittenBy::of). Subtracting both human
/// counts proves whether a delegation exists. If all user rows have the
/// same model, even NULL, this also proves its value. Compare the encoded
/// [role, model] pairs so NULL and an empty string remain distinct. Only
/// amortize the extra summary probes over long prompt lists.
fn models(own: &str) -> String {
    format!(
        "WITH source AS MATERIALIZED (
           SELECT s.pk, CASE
             WHEN NOT ({}) THEN NULL
             WHEN {} THEN 'all'
             ELSE CASE (SELECT count(*) FROM (
                 SELECT DISTINCT t.model FROM session_tokens t WHERE t.session_pk=s.pk LIMIT 2))
               WHEN 0 THEN 'none'
               WHEN 1 THEN 'single'
             END
           END AS assistants FROM session s),
         prompts AS (
           SELECT session_pk, count(*) AS n FROM message INDEXED BY message_told
           WHERE role='user' AND written_by IN ('human','model') AND duplicate_of IS NULL
           GROUP BY session_pk HAVING count(*)>=16),
         resolved AS MATERIALIZED (
           SELECT s.pk, p.n > s.human_prompt_count+s.human_command_count AS delegated,
                  json_extract(min(v.value),'$[1]') AS model
           FROM prompts p CROSS JOIN session s ON s.pk=p.session_pk
           CROSS JOIN session_field_count v ON v.session_pk=s.pk
           WHERE {} AND {} AND {} AND s.human_prompt_count+s.human_command_count<=p.n
             AND v.field IN ('own','own_undated') AND json_extract(v.value,'$[0]')='user'
           GROUP BY s.pk HAVING min(v.value)=max(v.value))
         SELECT s.pk, t.model AS value FROM source s
           CROSS JOIN session_tokens t ON t.session_pk=s.pk WHERE s.assistants='all'
         UNION SELECT s.pk, witness.model FROM source s
           CROSS JOIN message witness ON witness.pk=(
             SELECT m.pk FROM message m INDEXED BY message_session
             WHERE m.session_pk=s.pk AND {own} AND m.role='assistant' AND m.written_by='model'
             LIMIT 1)
           WHERE s.assistants='single'
         UNION SELECT pk, model FROM resolved WHERE delegated
         UNION SELECT s.pk, m.model FROM source s
           CROSS JOIN message m INDEXED BY message_told ON m.session_pk=s.pk
           WHERE s.assistants IS NOT NULL AND s.pk NOT IN (SELECT pk FROM resolved)
             AND m.role='user' AND m.written_by IN ('human','model')
             AND {own} AND m.written_by='model'
         UNION SELECT s.pk, m.model FROM source s
           CROSS JOIN message m INDEXED BY message_session ON m.session_pk=s.pk
           WHERE s.assistants IS NULL AND {own} AND m.written_by='model'",
        session_sql::current("s", "tokens"),
        session_sql::unmarked("s.pk"),
        session_sql::current("s", "values"),
        session_sql::current("s", "counts"),
        session_sql::unmarked("s.pk"),
    )
}

// The writer parses each shown ID at its first colon to insert origin
// (writer/session_rows.rs, insert_session). Session identity is immutable.
// Reading that same prefix lets the ID index cover the whole population,
// including sessions without transcripts.
const ORIGINS: &str = "SELECT pk,substr(id,1,instr(id,':')-1) AS value FROM session";

fn values(family: &str, own: &str) -> String {
    match family {
        "origins" => ORIGINS.into(),
        "models" => models(own),
        "repositories" => repositories(),
        "tags" => tags_sql(),
        "months" => "SELECT pk,pl_month(started_at) AS value FROM session".into(),
        "ends_with" => format!(
            "SELECT s.pk,{} AS value FROM session s",
            session_sql::span("s", "ends_with")
        ),
        "roles" => format!(
            "WITH source AS MATERIALIZED (SELECT s.pk, {} AS ready FROM session s)
                 SELECT s.pk,json_extract(v.value,'$[0]') AS value FROM source s
                   CROSS JOIN session_field_count v ON v.session_pk=s.pk
                   WHERE s.ready AND v.field IN ('own','own_undated')
                 UNION SELECT s.pk,m.role FROM source s
                   CROSS JOIN message m INDEXED BY message_session ON m.session_pk=s.pk
                   WHERE NOT s.ready AND {own}",
            session_sql::current("s", "values")
        ),
        "written_by" => format!(
            "SELECT DISTINCT m.session_pk AS pk,m.written_by AS value FROM message m WHERE {own}"
        ),
        "block_kinds" => format!(
            "SELECT DISTINCT m.session_pk AS pk,b.kind AS value FROM message m JOIN block b ON b.message_pk=m.pk WHERE {own}"
        ),
        "actions" => format!(
            "SELECT DISTINCT m.session_pk AS pk,t.action AS value FROM message m JOIN block b ON b.message_pk=m.pk JOIN tool_call t ON t.call_block_pk=b.pk WHERE {own} AND {}",
            session_sql::counts_as_action("t")
        ),
        "flags" => format!(
            "SELECT DISTINCT m.session_pk AS pk,CASE WHEN b.kind='thinking' THEN 'thinking' WHEN b.kind='tool_call' THEN 'tool_call' ELSE 'attachment' END AS value FROM message m JOIN block b ON b.message_pk=m.pk WHERE {own} AND b.kind IN ('thinking','tool_call','image','file')"
        ),
        _ => unreachable!("checked family"),
    }
}

/// Group the selection and the unit's defaults in one read transaction. A
/// session outside both sets is a physical part of a logical session and
/// counts for the logical session's root; a session the selection or the
/// defaults hold (a root, or any session of a `physical:true` listing)
/// counts for itself (docs/measures.md).
fn members(shared: bool) -> String {
    let root = crate::query::fields::logical_root("s");
    let materialize = if shared {
        "MATERIALIZED"
    } else {
        "NOT MATERIALIZED"
    };
    format!(
        "WITH roots AS {materialize} (
           SELECT s.pk AS physical, CASE WHEN s.pk IN (SELECT pk FROM temp.measure_member)
               OR s.pk IN (SELECT pk FROM temp.measure_default) THEN s.pk ELSE {root} END AS owner
           FROM session s)
           SELECT r.physical,m.pk AS selected,d.pk AS population FROM roots r
           LEFT JOIN temp.measure_member m ON m.pk=r.owner
           LEFT JOIN temp.measure_default d ON d.pk=r.owner
           WHERE m.pk IS NOT NULL OR d.pk IS NOT NULL"
    )
}

/// The measurement savepoint owns the temporary table, including on a
/// failed projection. A single sparse family can join from its own hits.
pub(super) fn query(conn: &rusqlite::Connection, options: &str) -> Result<String> {
    let families = families(options)?;
    let (mut query, join) = if families.len() > 1 {
        if !conn.table_exists(Some("temp"), "facet_member")? {
            conn.execute_batch(
                "CREATE TEMP TABLE facet_member(
                physical INTEGER PRIMARY KEY, selected INTEGER, population INTEGER) STRICT",
            )?;
            conn.execute(
                &format!("INSERT INTO temp.facet_member {}", members(true)),
                [],
            )?;
        }
        // Keep the family's covering scan outside the physical-key lookup.
        (String::new(), "CROSS JOIN temp.facet_member")
    } else {
        (
            format!("WITH members AS NOT MATERIALIZED ({}) ", members(false)),
            "JOIN members",
        )
    };
    // Finish each family before combining them. This avoids sorting a
    // family label and a pair of session keys for the entire union.
    let own = session_sql::own_messages("m", None);
    let mut parts = Vec::new();
    for family in families {
        let sql = values(family, &own);
        parts.push(format!(
            "SELECT '{family}' AS family, CAST(f.value AS TEXT) AS value,
               count(DISTINCT r.selected) AS selected_count,
               count(DISTINCT r.population) AS global_count
             FROM ({sql}) f {join} r ON r.physical=f.pk
             GROUP BY CAST(f.value AS TEXT)"
        ));
    }
    query.push_str(&parts.join(" UNION ALL "));
    Ok(query)
}

#[derive(schemars::JsonSchema, Debug, Serialize)]
pub struct Summary {
    pub outcome: &'static str,
    pub selected_sessions: u64,
    pub global_sessions: u64,
    pub pending: u64,
}

pub fn summary(reader: &Reader<'_>) -> Result<Summary> {
    let (selected_sessions, global_sessions, pending) = reader.conn()?.query_row(
        &format!(
            "SELECT count(*),(SELECT count(*) FROM temp.measure_default),coalesce(sum(NOT ({})),0)
             FROM temp.measure_member m",
            session_sql::current("m", "session_span")
        ),
        [],
        |r| <(u64, u64, u64)>::try_from(r),
    )?;
    Ok(Summary {
        outcome: if selected_sessions == 0 {
            "empty"
        } else {
            "ok"
        },
        selected_sessions,
        global_sessions,
        pending,
    })
}

/// Convert grouped counts into weights after paging; every value uses full counts.
pub fn weights(rows: &mut [Value], summary: &Summary) {
    for row in rows {
        let selected = row["selected_count"].as_u64().unwrap_or(0);
        let global = row["global_count"].as_u64().unwrap_or(0);
        row["idf"] = if global > 0 && summary.global_sessions > 0 {
            Value::from((summary.global_sessions as f64 / global as f64).ln())
        } else {
            Value::Null
        };
        row["lift"] = if global > 0 && summary.global_sessions > 0 && summary.selected_sessions > 0
        {
            Value::from(
                (selected as f64 / summary.selected_sessions as f64)
                    / (global as f64 / summary.global_sessions as f64),
            )
        } else {
            Value::Null
        };
        row.as_object_mut()
            .unwrap()
            .retain(|k, _| !k.starts_with('_'));
    }
}

#[cfg(test)]
mod tests;
