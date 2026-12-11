//! Pages in authored.db. A page is its `page` record and the `slot`
//! annotations linked `slot_of` it, so these are reads over the annotation
//! tables: which page a `page:` reference names, and the slots a page
//! places now.
use super::*;
use crate::Reader;
use polylogue_model::annotation::NewAnnotation;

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

fn is_page_root(conn: &Connection, id: &str) -> Result<bool> {
    Ok(conn
        .prepare_cached(
            "SELECT EXISTS(SELECT 1 FROM authored.annotation WHERE id=?1 AND root=?1 AND kind='page')",
        )?
        .query_row([id], |row| row.get(0))?)
}

fn no_page(reference: &Reference) -> StoreError {
    polylogue_model::Reason::SlotOfNoPage {
        reference: reference.to_string(),
    }
    .into()
}

/// The pages the records of one request are placed on, decided while the
/// request is planned, inside its transaction.
///
/// A request may write a page record and, after it, records that name that
/// record by its planned ID: slots placed on the page, a note about it.
/// Such a record makes the page when no page has the name. When one has
/// (another request made it first), the record is not written, so the page
/// that exists keeps its title and layout, and the later records name that
/// page's root instead. A slot therefore always links to a page's root: one
/// already stored, or one this request starts.
pub(crate) struct PlannedPages {
    ids: Vec<String>,
    /// Per statement: a page record that later statements are placed on.
    makes: Vec<bool>,
    /// The planned ID of each page record placed so far, with its root.
    roots: std::collections::BTreeMap<String, String>,
}

impl PlannedPages {
    pub(crate) fn new(request: &str, statements: &[&NewAnnotation]) -> Self {
        let count = statements.len();
        let ids: Vec<String> = (1..=count)
            .map(|n| authored::write_id(request, n, count))
            .collect();
        let makes = statements
            .iter()
            .enumerate()
            .map(|(index, statement)| {
                let own = polylogue_model::page::page_reference(&ids[index]);
                statement.kind == AnnotationKind::Page
                    && !statement
                        .links
                        .iter()
                        .any(|link| link.role == LinkRole::Revises)
                    && statements[index + 1..]
                        .iter()
                        .any(|later| later.links.iter().any(|link| link.reference == own))
            })
            .collect();
        Self {
            ids,
            makes,
            roots: Default::default(),
        }
    }

    /// Before statement `index` is planned: its links to a page record of
    /// this request name that page's root, and its `slot_of` link must name
    /// a page's root. Says whether the statement makes a page only when no
    /// page has its name.
    pub(crate) fn before(
        &self,
        conn: &Connection,
        index: usize,
        statement: &mut NewAnnotation,
    ) -> Result<bool> {
        for link in &mut statement.links {
            let Reference::Page(RevisionReference {
                root,
                revision: None,
            }) = &link.reference
            else {
                continue;
            };
            if let Some(actual) = self.roots.get(root) {
                link.reference = polylogue_model::page::page_reference(actual);
            }
        }
        for link in &statement.links {
            if link.role != LinkRole::SlotOf {
                continue;
            }
            let on_a_page = match &link.reference {
                Reference::Page(RevisionReference {
                    root,
                    revision: None,
                }) => self.roots.values().any(|made| made == root) || is_page_root(conn, root)?,
                _ => false,
            };
            if !on_a_page {
                return Err(no_page(&link.reference));
            }
        }
        Ok(self.makes[index])
    }

    /// After statement `index` is planned: a page record's root is the
    /// family it starts or revises, or the page that already has its name.
    pub(crate) fn after(
        &mut self,
        index: usize,
        statement: &NewAnnotation,
        placed: &authored::Placed,
    ) -> Result<()> {
        if statement.kind != AnnotationKind::Page {
            return Ok(());
        }
        let roots: BTreeSet<&str> = match placed {
            authored::Placed::Written { revision, .. } => [revision.root.as_str()].into(),
            authored::Placed::Already { heads } => {
                heads.iter().map(|head| head.root.as_str()).collect()
            }
        };
        match roots.into_iter().collect::<Vec<_>>().as_slice() {
            [root] => {
                self.roots
                    .insert(self.ids[index].clone(), (*root).to_owned());
                Ok(())
            }
            // Several pages carry the name: neither is chosen.
            roots => Err(StoreError::Ambiguous {
                reference: format!("page:{}", statement.key.as_deref().unwrap_or_default()),
                candidates: roots
                    .iter()
                    .map(|root| polylogue_model::page::page_reference(root).to_string())
                    .collect(),
            }),
        }
    }
}

/// A record restored from a bundle or the stream was accepted where it was
/// written, so its page exists there; here the page may arrive after its
/// slots. What can be checked is checked when both ends are present: a
/// `slot_of` link never names a stored record that is not a page's root.
pub(crate) fn check_arriving(conn: &Connection, fact: &AnnotationFact) -> Result<()> {
    use rusqlite::OptionalExtension as _;
    for link in &fact.links {
        let (LinkRole::SlotOf, Reference::Page(page)) = (link.role, &link.reference) else {
            continue;
        };
        let stored: Option<(String, String)> = conn
            .prepare_cached("SELECT root,kind FROM authored.annotation WHERE id=?1")?
            .query_row([&page.root], |row| <(String, String)>::try_from(row))
            .optional()?;
        if stored.is_some_and(|(root, kind)| root != page.root || kind != "page") {
            return Err(no_page(&link.reference));
        }
    }
    if fact.kind != AnnotationKind::Page || fact.id != fact.root {
        let own = polylogue_model::page::page_reference(&fact.id);
        let placed_on: bool = conn
            .prepare_cached(
                "SELECT EXISTS(SELECT 1 FROM authored.annotation_link WHERE ref=?1 AND role='slot_of')",
            )?
            .query_row([own.to_string()], |row| row.get(0))?;
        if placed_on {
            return Err(no_page(&own));
        }
    }
    Ok(())
}

/// After a request with withdrawals: no page it made current again (a
/// restored page, or an earlier revision whose name returns) carries a name
/// another current page has. One page is current per name, and a page that
/// is not current holds no name, so its name may have been taken meanwhile.
pub(crate) fn check_restored_names(conn: &Connection, roots: &BTreeSet<String>) -> Result<()> {
    use rusqlite::OptionalExtension as _;
    let mut held = conn.prepare_cached(
        "SELECT a.key,o.root FROM authored.annotation a
         JOIN authored.annotation_current c ON c.id=a.id AND c.state='current'
         JOIN authored.annotation o ON o.kind='page' AND o.key=a.key AND o.root<>a.root
         JOIN authored.annotation_current oc ON oc.id=o.id AND oc.state='current'
         WHERE a.root=?1 AND a.kind='page' ORDER BY o.root LIMIT 1",
    )?;
    for root in roots {
        let taken: Option<(String, String)> = held
            .query_row([root], |row| <(String, String)>::try_from(row))
            .optional()?;
        if let Some((name, holder)) = taken {
            return Err(polylogue_model::Reason::PageNameHeld {
                name,
                holder: polylogue_model::page::page_reference(&holder).to_string(),
            }
            .into());
        }
    }
    Ok(())
}

impl Reader<'_> {
    /// The page a `page:` reference names; none for a name no page carries
    /// or carried, which is a wanted page.
    pub fn page(&self, reference: &RevisionReference) -> Result<Option<StoredPage>> {
        let found = lookup(self.conn()?, reference)?;
        self.check()?;
        Ok(found)
    }

    /// Whether the name's archived editions all identify this exact Page family.
    pub fn page_name_has_unique_root(&self, name: &str, root: &str) -> Result<bool> {
        let roots = texts(
            self.conn()?,
            "SELECT DISTINCT root FROM authored.annotation WHERE kind='page' AND key=?1",
            name,
        )?;
        self.check()?;
        Ok(roots == [root])
    }

    /// All original and revised slot editions for historical placement checks.
    pub fn page_slot_editions(&self, root: &str) -> Result<Vec<Annotation>> {
        let conn = self.conn()?;
        let page = polylogue_model::page::page_reference(root).to_string();
        let editions = texts(
            conn,
            "SELECT annotation FROM authored.annotation_link WHERE ref=?1 AND role='slot_of'",
            &page,
        )?;
        let found = editions
            .iter()
            .map(|id| {
                get(conn, id)?
                    .ok_or_else(|| StoreError::stored_data("a slot link names no annotation"))
            })
            .collect::<Result<_>>()?;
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
