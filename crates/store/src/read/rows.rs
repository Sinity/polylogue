//! Read-only row iteration inside one read transaction, one decoded row at a time.
use super::{Reader, SqlValue};
use crate::{Result, StoreError};

impl Reader<'_> {
    /// Two aggregate counts from one statement, read by column position.
    pub fn query_counts(&self, sql: &str, params: &[SqlValue]) -> Result<(u64, u64)> {
        crate::fault::check("read.query", sql)?;
        let conn = self.conn()?;
        let mut stmt = conn.prepare_cached(sql)?;
        require_readonly(&stmt)?;
        for (i, p) in params.iter().take(stmt.parameter_count()).enumerate() {
            stmt.raw_bind_parameter(i + 1, p)?;
        }
        let (total, without) = stmt
            .raw_query()
            .next()?
            .map(<(i64, i64)>::try_from)
            .transpose()?
            .ok_or_else(|| StoreError::internal("count query returned no row"))?;
        let count = |value| crate::to_u64(value, "query returned a negative count");
        Ok((count(total)?, count(without)?))
    }

    /// Collect a read-only query. Parameters past the statement's highest
    /// number are ignored, so one list serves several compiled statements.
    pub fn query(&self, sql: &str, params: &[SqlValue]) -> Result<Vec<serde_json::Value>> {
        let mut out = Vec::new();
        self.query_each(sql, params, |row| {
            out.push(row);
            Ok::<_, StoreError>(())
        })?;
        Ok(out)
    }

    /// Visit rows without holding the complete answer. The callback may
    /// stop on an output or validation error; no later row is then visited.
    /// A single decoded row and SQLite's ordering work remain separate costs.
    pub fn query_each<E>(
        &self,
        sql: &str,
        params: &[SqlValue],
        mut visit: impl FnMut(serde_json::Value) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E>
    where
        E: From<StoreError>,
    {
        crate::fault::check("read.query", sql).map_err(E::from)?;
        let conn = self.conn().map_err(E::from)?;
        let mut stmt = conn.prepare_cached(sql).map_err(StoreError::from)?;
        require_readonly(&stmt)?;
        visit_rows(&mut stmt, params, |row| {
            visit(serde_json::Value::Object(row))
        })
    }

    /// Collect a statement written by a caller. It may only read: the
    /// statement is compiled under an authorizer that allows reads, selects,
    /// recursive queries and functions and refuses everything else, so it
    /// cannot create temporary objects, attach databases or set pragmas on
    /// the shared reader connection that later reads would see.
    pub fn query_untrusted(
        &mut self,
        sql: &str,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>> {
        use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
        crate::fault::check("read.query", sql)?;
        let conn = self.conn_mut()?;
        conn.authorizer(Some(|context: AuthContext<'_>| match context.action {
            AuthAction::Read { .. }
            | AuthAction::Select
            | AuthAction::Recursive
            | AuthAction::Function { .. } => Authorization::Allow,
            _ => Authorization::Deny,
        }))?;
        let result = conn
            .prepare(sql)
            .map_err(StoreError::from)
            .and_then(|mut stmt| {
                let mut out = Vec::new();
                visit_rows(&mut stmt, &[], |row| {
                    out.push(row);
                    Ok::<_, StoreError>(())
                })?;
                Ok(out)
            });
        conn.authorizer(None::<fn(AuthContext<'_>) -> Authorization>)?;
        result
    }
}

fn require_readonly(stmt: &rusqlite::Statement<'_>) -> Result<()> {
    if !stmt.readonly() {
        return Err(StoreError::internal("reader queries may only read"));
    }
    Ok(())
}

/// Decode a prepared statement's rows as JSON objects keyed by column name.
fn visit_rows<E>(
    stmt: &mut rusqlite::Statement<'_>,
    params: &[SqlValue],
    mut visit: impl FnMut(serde_json::Map<String, serde_json::Value>) -> std::result::Result<(), E>,
) -> std::result::Result<(), E>
where
    E: From<StoreError>,
{
    let names: Vec<String> = stmt.column_names().map(str::to_owned).collect();
    for (i, p) in params.iter().take(stmt.parameter_count()).enumerate() {
        stmt.raw_bind_parameter(i + 1, p)
            .map_err(StoreError::from)?;
    }
    let mut rows = stmt.raw_query();
    while let Some(r) = rows.next().map_err(StoreError::from)? {
        let mut obj = serde_json::Map::new();
        for (i, name) in names.iter().enumerate() {
            use rusqlite::types::ValueRef;
            let v = match r.get_ref(i).map_err(StoreError::from)? {
                ValueRef::Null => serde_json::Value::Null,
                ValueRef::Integer(n) => n.into(),
                ValueRef::Real(f) => serde_json::Number::from_f64(f)
                    .ok_or_else(|| StoreError::stored(i, "non-finite SQL number"))?
                    .into(),
                ValueRef::Text(t) => std::str::from_utf8(t)
                    .map_err(|error| {
                        StoreError::stored(i, format!("invalid UTF-8 in SQL text: {error}"))
                    })?
                    .into(),
                ValueRef::Blob(b) => hex::encode(b).into(),
            };
            obj.insert(name.clone(), v);
        }
        visit(obj)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
