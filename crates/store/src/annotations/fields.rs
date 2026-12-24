//! Fields and the answers to them. `value_cell` holds every current answer
//! by field and row: the lookup a query reads. It is derived from the
//! annotations and written in the transaction that writes them
//! (docs/studies.md, Fields and values).
use super::*;
use polylogue_model::Reason;
use polylogue_model::annotation::{
    NewAnnotation, NewAnnotationLink,
    fields::{Field, FieldType, FieldValue, Meaning, Shape, shipped},
    values,
};
use polylogue_query::asked::AskedFields;
use rusqlite::OptionalExtension as _;
use rusqlite::types::Value as Sql;
use std::collections::{HashMap, HashSet};

polylogue_model::stored_names! {
    /// What a current answer is worth to a query, as `value_cell.state`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum CellState {
        Answer => "answer",
        /// The author looked and cannot say.
        Abstained => "abstained",
        /// Made under a wording whose meaning has changed since.
        Earlier => "earlier",
    }
}

/// The definition a stored field annotation holds.
pub(crate) fn definition(fact: &AnnotationFact) -> Result<Field> {
    match fact.validate().map_err(StoreError::stored_data)? {
        values::Value::Field(field) => Ok(*field),
        _ => Err(StoreError::stored_data(format!(
            "annotation {} is not a field",
            fact.id
        ))),
    }
}

/// The current wording of `name`: the stored one, else the one the program
/// ships.
fn current(conn: &Connection, name: &str) -> Result<Option<Field>> {
    match single_named_current(conn, AnnotationKind::Field, name)? {
        Some(row) => definition(&row.fact).map(Some),
        None => Ok(shipped().get(name).cloned()),
    }
}

/// The current wording of `name`, by the hash of its definition.
pub(crate) fn wording(conn: &Connection, name: &str) -> Result<Option<String>> {
    current(conn, name)?
        .map(|field| {
            let text = serde_json::to_vec(&field)?;
            Ok(polylogue_model::BlobHash::of(&text).to_string())
        })
        .transpose()
}

/// What a query has to know of the field `name`.
pub(crate) fn shape(conn: &Connection, name: &str) -> Result<Option<Shape>> {
    Ok(current(conn, name)?.as_ref().map(Shape::from))
}

/// The fields `text` names, of the words in it shaped like a field name.
pub(crate) fn named_in(conn: &Connection, text: &str) -> Result<AskedFields> {
    let mut named = AskedFields::new();
    for name in polylogue_query::asked::names_in(text) {
        if let Some(shape) = shape(conn, name)? {
            named.insert(name.to_owned(), shape);
        }
    }
    Ok(named)
}

/// The fields one request answers, each read once.
#[derive(Default)]
pub(super) struct Fields {
    named: HashMap<String, (Reference, Field)>,
}

impl Fields {
    /// Forgets `name`, which this request writes.
    pub(super) fn wrote(&mut self, name: Option<&str>) {
        if let Some(name) = name {
            self.named.remove(name);
        }
    }

    /// The current wording of `name`.
    fn current(&mut self, conn: &Connection, name: &str) -> Result<&(Reference, Field)> {
        if !self.named.contains_key(name) {
            let row = single_named_current(conn, AnnotationKind::Field, name)?
                .ok_or_else(|| Reason::UnknownAnswerField { name: name.into() })?;
            let field = definition(&row.fact)?;
            self.named
                .insert(name.to_owned(), (row.fact.reference(), field));
        }
        Ok(&self.named[name])
    }

    /// Checks an answer against the wording it links, or links the current
    /// one, and stores the answer in the one form its field gives it.
    pub(super) fn fit(
        &mut self,
        conn: &Connection,
        statement: &mut NewAnnotation,
        value: FieldValue,
    ) -> Result<FieldValue> {
        let name = statement.key.clone().expect("a value's key is checked");
        let mut linked = None;
        for link in &statement.links {
            if link.role == LinkRole::DerivedFrom
                && let Reference::Annotation(RevisionReference {
                    root,
                    revision: Some(id),
                }) = &link.reference
                && let Some(row) = get(conn, id)?
                && row.fact.root == *root
                && row.fact.kind == AnnotationKind::Field
            {
                if row.fact.key.as_deref() != Some(name.as_str()) {
                    return Err(Reason::WrongKind {
                        reference: link.reference.to_string(),
                        expected: format!("field {name}"),
                    }
                    .into());
                }
                linked = Some(definition(&row.fact)?);
            }
        }
        let field = match &linked {
            Some(field) => field,
            None => {
                let (reference, field) = self.current(conn, &name)?;
                statement.links.push(NewAnnotationLink {
                    role: LinkRole::DerivedFrom,
                    reference: reference.clone(),
                });
                field
            }
        };
        let target = statement
            .links
            .iter()
            .find(|link| link.role == LinkRole::About)
            .map(|link| &link.reference)
            .expect("a value's one target is checked");
        if !field.on.iter().any(|unit| answers_for(unit, target)) {
            return Err(Reason::AnswerForOtherUnit {
                name,
                units: field.on.join(", "),
                target: target.to_string(),
            }
            .into());
        }
        let value = match value {
            FieldValue::Answer { value, rationale } => {
                if field.evidence
                    && !statement
                        .links
                        .iter()
                        .any(|link| link.role == LinkRole::Evidence)
                {
                    return Err(Reason::AnswerNeedsEvidence { name }.into());
                }
                let value = field
                    .read(&value)
                    .map_err(|problem| Reason::AnswerDoesNotFit {
                        name: name.clone(),
                        problem,
                    })?;
                FieldValue::Answer { value, rationale }
            }
            abstained => abstained,
        };
        statement.value = Some(serde_json::to_value(&value)?);
        Ok(value)
    }
}

/// Whether `target` is a row of `unit`. An order is the message that gave it.
fn answers_for(unit: &str, target: &Reference) -> bool {
    match target {
        Reference::Session(_) => unit == "sessions",
        Reference::Message(_) => matches!(unit, "messages" | "orders"),
        Reference::Block { .. } => matches!(unit, "blocks" | "tool_calls"),
        Reference::Document(_) => unit == "documents",
        Reference::Delivery(_) => unit == "deliveries",
        Reference::Annotation(_) => unit == "annotations",
        _ => false,
    }
}

/// `statements` with the shipped fields they are the first to answer
/// recorded before them, so that an answer always links a stored wording.
pub(super) fn with_shipped_fields(
    conn: &Connection,
    statements: Vec<NewAnnotation>,
) -> Result<Vec<NewAnnotation>> {
    let mut seen = HashSet::new();
    let mut first = Vec::new();
    for statement in &statements {
        let Some(name) = statement.key.as_deref() else {
            continue;
        };
        match statement.kind {
            AnnotationKind::Field => {
                seen.insert(name);
            }
            AnnotationKind::Value if seen.insert(name) => {
                if let Some(field) = shipped().get(name)
                    && named_current(conn, AnnotationKind::Field, name)?.is_empty()
                {
                    first.push(NewAnnotation {
                        kind: AnnotationKind::Field,
                        key: Some(name.into()),
                        value: Some(serde_json::to_value(field)?),
                        valid_until: None,
                        links: Vec::new(),
                    });
                }
            }
            _ => {}
        }
    }
    first.extend(statements);
    Ok(first)
}

/// Checks what a new wording says about the answers given so far.
/// `revises` are the revisions it replaces.
pub(super) fn check_wording<'a>(
    conn: &Connection,
    name: &str,
    field: &Field,
    revises: impl Iterator<Item = &'a str>,
) -> Result<()> {
    for id in revises {
        let Some(row) = get(conn, id)? else {
            continue;
        };
        let earlier = definition(&row.fact)?;
        match field.meaning {
            None => return Err(Reason::FieldRevisionNeedsMeaning { name: name.into() }.into()),
            Some(Meaning::Same) if !field.reads_answers_of(&earlier) => {
                return Err(Reason::FieldTypeChangesMeaning { name: name.into() }.into());
            }
            Some(_) => {}
        }
    }
    Ok(())
}

row! {
    struct FamilyRow { id: String, kind: String, key: Option<String>, author: String, value: Option<String>, target: Option<String>, field: Option<String>, current: bool, }
    statements {
        const OF_ROOT = "SELECT a.id, a.kind, a.key, a.author, a.value,
              (SELECT l.ref FROM authored.annotation_link l
               WHERE l.annotation=a.id AND l.role='about' LIMIT 1) AS target,
              (SELECT l.ref FROM authored.annotation_link l
               WHERE l.annotation=a.id AND l.role='derived_from'
                 AND l.ref LIKE 'annotation:%' ORDER BY l.ref LIMIT 1) AS field,
              coalesce(s.state='current',0) AS current
            FROM authored.annotation a
            LEFT JOIN authored.revision_standing s ON s.kind='annotation' AND s.id=a.id
            WHERE a.root=?1 AND a.kind IN ('field','value')";
    }
}

row! {
    struct CellRow { target: String, annotation: String, value: Option<String>, field: Option<String>, }
    statements {
        const OF_FIELD = "SELECT c.target, c.annotation, a.value,
              (SELECT l.ref FROM authored.annotation_link l
               WHERE l.annotation=a.id AND l.role='derived_from'
                 AND l.ref LIKE 'annotation:%' ORDER BY l.ref LIMIT 1) AS field
            FROM authored.value_cell c JOIN authored.annotation a ON a.id=c.annotation
            WHERE c.field=?1";
    }
}

#[cfg(test)]
pub(super) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<FamilyRow>();
    check.row::<CellRow>();
}

/// The wordings of each field whose answers count, and its type.
#[derive(Default)]
struct Counting(HashMap<String, (HashSet<String>, Option<FieldType>)>);

impl Counting {
    /// From each current wording back to the last one that changed the
    /// meaning, that one included.
    fn of(
        &mut self,
        conn: &Connection,
        name: &str,
    ) -> Result<&(HashSet<String>, Option<FieldType>)> {
        if !self.0.contains_key(name) {
            let mut counting = HashSet::new();
            let mut value_type = None;
            let mut pending = named_current(conn, AnnotationKind::Field, name)?;
            while let Some(row) = pending.pop() {
                let field = definition(&row.fact)?;
                if !counting.insert(row.fact.reference().to_string()) {
                    continue;
                }
                value_type.get_or_insert(field.value_type);
                if field.meaning == Some(Meaning::Same) {
                    for link in &row.fact.links {
                        if link.role == LinkRole::Revises
                            && let Reference::Annotation(RevisionReference {
                                revision: Some(id),
                                ..
                            }) = &link.reference
                            && let Some(earlier) = get(conn, id)?
                        {
                            pending.push(earlier);
                        }
                    }
                }
            }
            self.0.insert(name.to_owned(), (counting, value_type));
        }
        Ok(&self.0[name])
    }

    /// The cell of one current answer: its state and its value.
    fn cell(
        &mut self,
        conn: &Connection,
        name: &str,
        value: Option<&str>,
        wording: Option<&str>,
    ) -> Result<(CellState, Sql)> {
        let (counting, value_type) = self.of(conn, name)?;
        let value: FieldValue = serde_json::from_str(value.unwrap_or("null")).map_err(|error| {
            StoreError::stored_data(format!("a value annotation holds no answer: {error}"))
        })?;
        let counts = wording.is_some_and(|wording| counting.contains(wording));
        Ok(match value {
            _ if !counts => (CellState::Earlier, Sql::Null),
            FieldValue::Abstained { .. } => (CellState::Abstained, Sql::Null),
            FieldValue::Answer { value, .. } => (CellState::Answer, sql_value(&value, *value_type)),
        })
    }
}

/// An answer as SQL compares it: a truth value as 0 or 1, a time in
/// milliseconds, several choices as their JSON list.
pub(crate) fn sql_value(value: &polylogue_model::Json, value_type: Option<FieldType>) -> Sql {
    use polylogue_model::Json;
    match (value_type, value) {
        (Some(FieldType::Time), Json::String(text)) => text
            .parse::<jiff::Timestamp>()
            .map_or(Sql::Null, |time| Sql::Integer(time.as_millisecond())),
        // Amounts compare in nano-dollars, as every stored cost does.
        (Some(FieldType::Money), Json::Number(number)) => {
            number.as_f64().map_or(Sql::Null, |dollars| {
                Sql::Integer((dollars * 1e9).round() as i64)
            })
        }
        (_, Json::Bool(value)) => Sql::Integer((*value).into()),
        (Some(FieldType::Integer), Json::Number(number)) if number.as_i64().is_some() => {
            Sql::Integer(number.as_i64().expect("checked"))
        }
        (_, Json::Number(number)) => number.as_f64().map_or(Sql::Null, Sql::Real),
        (_, Json::String(text)) => Sql::Text(text.clone()),
        (_, value) => Sql::Text(values::canonical(value)),
    }
}

/// Brings the cells of these annotation families to their current
/// revisions. A new wording of a field reconsiders every answer to it.
pub(super) fn refresh(conn: &Connection, roots: &[String]) -> Result<()> {
    // An older archive is upgraded through here before it has the table;
    // only alternates are recomputed then.
    if roots.is_empty() {
        return Ok(());
    }
    let mut counting = Counting::default();
    let mut renewed = BTreeSet::new();
    let mut remove = conn.prepare_cached(
        "DELETE FROM authored.value_cell WHERE field=?1 AND target=?2 AND annotation=?3",
    )?;
    let mut write = conn.prepare_cached(
        "INSERT INTO authored.value_cell(field,target,annotation,author,state,value)
         VALUES(?1,?2,?3,?4,?5,?6)
         ON CONFLICT(field,target,annotation) DO UPDATE SET state=excluded.state,value=excluded.value
         WHERE value_cell.state<>excluded.state OR value_cell.value IS NOT excluded.value",
    )?;
    for root in roots {
        for row in conn.all(&FamilyRow::OF_ROOT, [root])? {
            let Some(name) = row.key else { continue };
            if row.kind == AnnotationKind::Field.as_str() {
                renewed.insert(name);
                continue;
            }
            let Some(target) = row.target else { continue };
            if row.current {
                let (state, value) =
                    counting.cell(conn, &name, row.value.as_deref(), row.field.as_deref())?;
                write.execute(params![
                    name,
                    target,
                    row.id,
                    row.author,
                    state.as_str(),
                    value
                ])?;
            } else {
                remove.execute(params![name, target, row.id])?;
            }
        }
    }
    let mut change = conn.prepare_cached(
        "UPDATE authored.value_cell SET state=?4,value=?5
         WHERE field=?1 AND target=?2 AND annotation=?3
           AND (state<>?4 OR value IS NOT ?5)",
    )?;
    for name in renewed {
        for row in conn.all(&CellRow::OF_FIELD, [&name])? {
            let (state, value) =
                counting.cell(conn, &name, row.value.as_deref(), row.field.as_deref())?;
            change.execute(params![
                name,
                row.target,
                row.annotation,
                state.as_str(),
                value
            ])?;
        }
    }
    Ok(())
}

/// One settled answer from the cells of one field and row: the operator's;
/// else the one all authors who answered share; else unknown. An SQL
/// expression over `cells`, the condition that selects them.
pub(crate) fn settled(cells: &str) -> String {
    format!(
        "(SELECT CASE
            WHEN count(DISTINCT CASE WHEN c.author='operator' AND c.state='answer' THEN c.value END)=1
              THEN max(CASE WHEN c.author='operator' AND c.state='answer' THEN c.value END)
            WHEN max(c.author='operator' AND c.state<>'earlier') THEN NULL
            WHEN count(DISTINCT CASE WHEN c.state='answer' THEN c.value END)=1
              THEN max(CASE WHEN c.state='answer' THEN c.value END)
          END FROM authored.value_cell c WHERE {cells})"
    )
}

/// Why [`settled`] is unknown, or `answered`.
pub(crate) fn standing(cells: &str) -> String {
    format!(
        "(SELECT CASE
            WHEN count(*)=0 THEN 'not_asked'
            WHEN count(DISTINCT CASE WHEN c.author='operator' AND c.state='answer' THEN c.value END)=1
              THEN 'answered'
            WHEN count(DISTINCT CASE WHEN c.author='operator' AND c.state='answer' THEN c.value END)>1
              THEN 'disagree'
            WHEN max(c.author='operator' AND c.state='abstained') THEN 'cannot_say'
            WHEN count(DISTINCT CASE WHEN c.state='answer' THEN c.value END)=1 THEN 'answered'
            WHEN count(DISTINCT CASE WHEN c.state='answer' THEN c.value END)>1 THEN 'disagree'
            WHEN max(c.state='abstained') THEN 'cannot_say'
            ELSE 'earlier_wording'
          END FROM authored.value_cell c WHERE {cells})"
    )
}

/// One author's answer to a field, as its annotation holds it.
pub struct GivenAnswer {
    pub field: String,
    pub author: String,
    pub value: polylogue_model::Json,
}

/// How many rows of a population one author has answered for one field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorCoverage {
    pub author: String,
    pub answered: u64,
    pub cannot_say: u64,
    /// Answers to an earlier wording, which no longer count.
    pub earlier: u64,
}

/// How far a population is answered for one field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldCoverage {
    pub field: String,
    /// Rows with an answer of any author, `cannot say` included.
    pub rows: u64,
    pub authors: Vec<AuthorCoverage>,
}

impl crate::Reader<'_> {
    /// How far `targets` are answered for each of `fields`, by author.
    pub fn coverage(&self, fields: &[String], targets: &[Reference]) -> Result<Vec<FieldCoverage>> {
        let conn = self.conn()?;
        let targets = serde_json::to_string(targets)?;
        let mut by_author = conn.prepare_cached(
            "SELECT c.author, count(DISTINCT CASE WHEN c.state='answer' THEN c.target END),
                    count(DISTINCT CASE WHEN c.state='abstained' THEN c.target END),
                    count(DISTINCT CASE WHEN c.state='earlier' THEN c.target END)
             FROM json_each(?2) t CROSS JOIN authored.value_cell c
               ON c.field=?1 AND c.target=t.value
             GROUP BY c.author ORDER BY c.author",
        )?;
        let mut rows = conn.prepare_cached(
            "SELECT count(DISTINCT t.value) FROM json_each(?2) t WHERE EXISTS(
               SELECT 1 FROM authored.value_cell c
               WHERE c.field=?1 AND c.target=t.value AND c.state<>'earlier')",
        )?;
        fields
            .iter()
            .map(|field| {
                self.check()?;
                Ok(FieldCoverage {
                    field: field.clone(),
                    rows: rows
                        .query_row(params![field, targets], |row| row.get::<_, i64>(0))?
                        .unsigned_abs(),
                    authors: by_author
                        .query_map(params![field, targets], |row| {
                            Ok(AuthorCoverage {
                                author: row.get(0)?,
                                answered: row.get::<_, i64>(1)?.unsigned_abs(),
                                cannot_say: row.get::<_, i64>(2)?.unsigned_abs(),
                                earlier: row.get::<_, i64>(3)?.unsigned_abs(),
                            })
                        })?
                        .collect::<rusqlite::Result<_>>()?,
                })
            })
            .collect()
    }

    /// The current wording of a field: the stored one, else the one the
    /// program ships.
    pub fn field(&self, name: &str) -> Result<Option<Field>> {
        current(self.conn()?, name)
    }

    /// The row a reference names, as answers name it: a tool call by the
    /// block that made it, and an annotation without its revision, since an
    /// answer about it stays when it is worded anew.
    pub fn answered_row(&self, reference: Reference) -> Result<Reference> {
        if let Reference::Annotation(named) = &reference {
            let root: Option<String> = self
                .conn()?
                .prepare_cached("SELECT root FROM authored.annotation WHERE id=?1")?
                .query_row([&named.root], |row| row.get(0))
                .optional()?;
            return Ok(Reference::Annotation(polylogue_model::RevisionReference {
                root: root.unwrap_or_else(|| named.root.clone()),
                revision: None,
            }));
        }
        let Reference::ToolCall(session, call) = &reference else {
            return Ok(reference);
        };
        let called = crate::session_sql::tool_call_membership(
            "?1",
            "?2",
            session.origin().as_str() == "chatgpt",
        );
        let found: Option<(String, u64)> = self
            .conn()?
            .prepare_cached(&format!(
                "SELECT m.id, b.position FROM tool_call t JOIN block b ON b.pk=t.call_block_pk
                 JOIN message m ON m.pk=b.message_pk WHERE t.pk IN ({called})"
            ))?
            .query_row(params![session.to_string(), call], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .optional()?;
        let (message, n) = found.ok_or_else(|| StoreError::NotFound(reference.to_string()))?;
        Ok(Reference::Block {
            message: polylogue_model::MessageId::parse(&message)
                .map_err(|error| StoreError::stored_data(error.to_string()))?,
            n,
        })
    }

    /// The fields of `asked` that `author` has not answered for `target`,
    /// or answered under words that meant something else.
    pub fn unanswered(
        &self,
        asked: &[(String, Field)],
        target: &Reference,
        author: &str,
    ) -> Result<Vec<String>> {
        let mut held = self.conn()?.prepare_cached(
            "SELECT EXISTS(SELECT 1 FROM authored.value_cell
             WHERE field=?1 AND target=?2 AND author=?3 AND state<>'earlier')",
        )?;
        let mut missing = Vec::new();
        for (name, field) in asked {
            if !field.on.iter().any(|unit| answers_for(unit, target)) {
                return Err(Reason::AnswerForOtherUnit {
                    name: name.clone(),
                    units: field.on.join(", "),
                    target: target.to_string(),
                }
                .into());
            }
            if !held.query_row(params![name, target.to_string(), author], |row| row.get(0))? {
                missing.push(name.clone());
            }
        }
        Ok(missing)
    }

    /// Every counting answer to these fields for `target`.
    pub fn answers(&self, fields: &[String], target: &Reference) -> Result<Vec<GivenAnswer>> {
        let mut read = self.conn()?.prepare_cached(
            "SELECT c.author, a.value FROM authored.value_cell c
             JOIN authored.annotation a ON a.id=c.annotation
             WHERE c.field=?1 AND c.target=?2 AND c.state<>'earlier' ORDER BY c.annotation",
        )?;
        let mut found = Vec::new();
        for field in fields {
            let mut rows = read.query(params![field, target.to_string()])?;
            while let Some(row) = rows.next()? {
                found.push(GivenAnswer {
                    field: field.clone(),
                    author: row.get(0)?,
                    value: serde_json::from_str(&row.get::<_, String>(1)?)?,
                });
            }
        }
        Ok(found)
    }

    /// Checks an answer before its batch is submitted, so that a wrong one
    /// is named on its own line.
    pub fn check_answer(&self, statement: &NewAnnotation) -> Result<()> {
        let conn = self.conn()?;
        let mut fields = Fields::default();
        if let Some(name) = statement.key.as_deref()
            && named_current(conn, AnnotationKind::Field, name)?.is_empty()
            && let Some(field) = shipped().get(name)
        {
            let unsaved = Reference::Annotation(RevisionReference::exact(
                "shipped".to_owned(),
                "shipped".to_owned(),
            ));
            fields
                .named
                .insert(name.to_owned(), (unsaved, field.clone()));
        }
        let mut statement = statement.clone();
        let decoded = values::decode(
            statement.kind,
            statement.key.as_deref(),
            statement.value.as_ref(),
        )
        .map_err(|error| Reason::BadAnnotationValue {
            kind: statement.kind.as_str().into(),
            problem: error.message,
        })?;
        let values::Value::FieldValue(value) = decoded else {
            return Err(StoreError::internal("check_answer was given another kind"));
        };
        fields.fit(conn, &mut statement, *value).map(drop)
    }
}

#[cfg(test)]
mod tests;
