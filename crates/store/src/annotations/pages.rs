//! Pages in authored.db. A page is its `page` record and the `slot`
//! annotations linked `slot_of` it, so these are reads over the annotation
//! tables: which page a `page:` reference names, and the slots a page
//! places now.
use super::*;
use crate::Reader;

/// The page a reference names.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredPage {
    /// The first revision of the page record, which stored references hold.
    pub root: String,
    /// The record revision the reference names: the one it states, else
    /// the current one, else the newest of a withdrawn page.
    pub record: Annotation,
    /// The current record; none while the page is withdrawn.
    pub current: Option<Annotation>,
    /// The name the reference used, when the page carried it before a
    /// rename.
    pub earlier_name: Option<String>,
}

impl StoredPage {
    /// The page's name now, or its last one once withdrawn.
    pub fn name(&self) -> &str {
        self.current
            .as_ref()
            .unwrap_or(&self.record)
            .fact
            .key
            .as_deref()
            .unwrap_or_default()
    }
}

fn texts(conn: &Connection, sql: &str, value: &str) -> Result<Vec<String>> {
    let mut statement = conn.prepare_cached(sql)?;
    let rows = statement.query_map([value], |row| row.get(0))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

fn ambiguous(reference: &RevisionReference, roots: Vec<String>) -> StoreError {
    StoreError::Ambiguous {
        reference: Reference::Page(reference.clone()).to_string(),
        candidates: roots
            .iter()
            .map(|root| polylogue_model::page::page_reference(root).to_string())
            .collect(),
    }
}

/// The page `reference` names, by root or by name. A name resolves to the
/// one current page that carries it, else to the one page that carried it
/// in an earlier revision; a name no page carried names a wanted page.
pub(crate) fn lookup(
    conn: &Connection,
    reference: &RevisionReference,
) -> Result<Option<StoredPage>> {
    let asked = &reference.root;
    let is_root: bool = conn
        .prepare_cached(
            "SELECT EXISTS(SELECT 1 FROM authored.annotation WHERE id=?1 AND root=?1 AND kind='page')",
        )?
        .query_row([asked], |row| row.get(0))?;
    let root = if is_root {
        asked.clone()
    } else {
        let mut named = texts(
            conn,
            "SELECT DISTINCT a.root FROM authored.annotation a
             JOIN authored.annotation_current c ON c.id=a.id AND c.state='current'
             WHERE a.kind='page' AND a.key=?1 ORDER BY a.root",
            asked,
        )?;
        if named.is_empty() {
            named = texts(
                conn,
                "SELECT DISTINCT root FROM authored.annotation WHERE kind='page' AND key=?1 ORDER BY root",
                asked,
            )?;
        }
        match named.len() {
            0 => return Ok(None),
            1 => named.remove(0),
            _ => return Err(ambiguous(reference, named)),
        }
    };
    let heads = texts(
        conn,
        "SELECT a.id FROM authored.annotation a
         JOIN authored.annotation_current c ON c.id=a.id AND c.state='current'
         WHERE a.root=?1 ORDER BY a.id",
        &root,
    )?;
    // Two current revisions of the record are a conflict; neither is chosen.
    if heads.len() > 1 {
        return Err(StoreError::Ambiguous {
            reference: Reference::Page(reference.clone()).to_string(),
            candidates: heads
                .iter()
                .map(|id| {
                    Reference::Page(RevisionReference::exact(root.clone(), id.clone())).to_string()
                })
                .collect(),
        });
    }
    let stored = |id: &str| -> Result<Annotation> {
        get(conn, id)?
            .filter(|found| found.fact.root == root && found.fact.kind == AnnotationKind::Page)
            .ok_or_else(|| {
                StoreError::NotFound(
                    Reference::Page(RevisionReference::exact(root.clone(), id.into())).to_string(),
                )
            })
    };
    let current = heads.first().map(|id| stored(id)).transpose()?;
    let record = match (&reference.revision, &current) {
        (Some(revision), _) => stored(revision)?,
        (None, Some(current)) => current.clone(),
        (None, None) => {
            let newest: String = conn
                .prepare_cached(
                    "SELECT id FROM authored.annotation WHERE root=?1 ORDER BY commit_number DESC,id DESC LIMIT 1",
                )?
                .query_row([&root], |row| row.get(0))?;
            stored(&newest)?
        }
    };
    let earlier_name = (!is_root
        && current
            .as_ref()
            .is_some_and(|current| current.fact.key.as_deref() != Some(asked.as_str())))
    .then(|| asked.clone());
    Ok(Some(StoredPage {
        root,
        record,
        current,
        earlier_name,
    }))
}

/// The slots the page `root` places now: the current revisions linked
/// `slot_of` it, read through the link index.
pub(crate) fn slots(conn: &Connection, root: &str) -> Result<Vec<Annotation>> {
    let page = polylogue_model::page::page_reference(root).to_string();
    texts(
        conn,
        "SELECT l.annotation FROM authored.annotation_link l
         JOIN authored.annotation_current c ON c.id=l.annotation AND c.state='current'
         WHERE l.ref=?1 AND l.role='slot_of' ORDER BY l.annotation",
        &page,
    )?
    .iter()
    .map(|id| {
        get(conn, id)?.ok_or_else(|| StoreError::stored_data("a slot link names no annotation"))
    })
    .collect()
}

impl Reader<'_> {
    /// The page a `page:` reference names; none for a name no page carries
    /// or carried, which is a wanted page.
    pub fn page(&self, reference: &RevisionReference) -> Result<Option<StoredPage>> {
        let found = lookup(self.conn()?, reference)?;
        self.check()?;
        Ok(found)
    }

    /// The slots a page places now, in no particular order.
    pub fn page_slots(&self, root: &str) -> Result<Vec<Annotation>> {
        let found = slots(self.conn()?, root)?;
        self.check()?;
        Ok(found)
    }
}

#[cfg(test)]
mod tests;
