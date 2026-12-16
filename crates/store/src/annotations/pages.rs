//! Pages in authored.db. A page is its `page` record and the `slot`
//! annotations linked `slot_of` it, so these are reads over the annotation
//! tables: which page a `page:` reference names, and the slots a page
//! places now.
use super::standing_at::StandingAt;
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
    /// The current record; none while the page is withdrawn or while
    /// several revisions compete.
    pub current: Option<Annotation>,
    /// The competing current revisions of a forked record, which only an
    /// exact revision reads; empty otherwise.
    pub competing: Vec<String>,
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

fn current_named(conn: &Connection, name: &str) -> Result<Vec<String>> {
    texts(
        conn,
        "SELECT DISTINCT a.root FROM authored.annotation a
         JOIN authored.revision_standing c ON c.kind='annotation' AND c.id=a.id AND c.state='current'
         WHERE a.kind='page' AND a.key=?1 ORDER BY a.root",
        name,
    )
}

/// The page `reference` names, by root or by name. A name resolves to the
/// one current page that carries it, else to the one page that carried it
/// in an earlier revision; a name no page carried names a wanted page.
pub(crate) fn lookup(
    conn: &Connection,
    reference: &RevisionReference,
) -> Result<Option<StoredPage>> {
    lookup_at(conn, reference, &mut StandingAt::new(conn, None)?)
}

/// [`lookup`] as the page stood at `standing`'s position.
pub(crate) fn lookup_at(
    conn: &Connection,
    reference: &RevisionReference,
    standing: &mut StandingAt<'_>,
) -> Result<Option<StoredPage>> {
    let asked = &reference.root;
    let written = |standing: &StandingAt<'_>, id: &str| -> Result<Option<Annotation>> {
        Ok(get(conn, id)?.filter(|found| standing.written(found)))
    };
    let is_root = is_page_root(conn, asked)? && written(standing, asked)?.is_some();
    let root = if is_root {
        asked.clone()
    } else {
        let mut named = if standing.is_now() {
            current_named(conn, asked)?
        } else {
            let mut named = Vec::new();
            for root in carried(conn, standing, asked)? {
                for head in standing.heads(&root)? {
                    if written(standing, &head)?
                        .is_some_and(|head| head.fact.key.as_deref() == Some(asked.as_str()))
                    {
                        named.push(root);
                        break;
                    }
                }
            }
            named
        };
        if named.is_empty() {
            named = carried(conn, standing, asked)?;
        }
        match named.len() {
            0 => return Ok(None),
            1 => named.remove(0),
            _ => return Err(ambiguous(reference, named)),
        }
    };
    let heads = standing.heads(&root)?;
    // Two current revisions of the record are a conflict; neither is
    // chosen, though each remains readable by its exact revision.
    if heads.len() > 1 && reference.revision.is_none() {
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
        written(standing, id)?
            .filter(|found| found.fact.root == root && found.fact.kind == AnnotationKind::Page)
            .ok_or_else(|| {
                StoreError::NotFound(
                    Reference::Page(RevisionReference::exact(root.clone(), id.into())).to_string(),
                )
            })
    };
    let (current, competing) = match heads.len() {
        1 => (Some(stored(&heads[0])?), Vec::new()),
        0 => (None, Vec::new()),
        _ => (None, heads),
    };
    let record = match (&reference.revision, &current) {
        (Some(revision), _) => stored(revision)?,
        (None, Some(current)) => current.clone(),
        (None, None) => {
            let mut newest = None;
            for id in texts(
                conn,
                "SELECT id FROM authored.annotation WHERE root=?1 ORDER BY commit_number DESC,id DESC",
                &root,
            )? {
                if let Some(found) = written(standing, &id)? {
                    newest = Some(found);
                    break;
                }
            }
            newest.ok_or_else(|| StoreError::stored_data("a page family has no revision"))?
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
        competing,
        earlier_name,
    }))
}

/// The pages that carried `name` in any revision written by the position.
fn carried(conn: &Connection, standing: &StandingAt<'_>, name: &str) -> Result<Vec<String>> {
    let mut roots = Vec::new();
    let mut statement = conn.prepare_cached(
        "SELECT id,root FROM authored.annotation WHERE kind='page' AND key=?1 ORDER BY root,id",
    )?;
    let rows = statement
        .query_map([name], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    for (id, root) in rows {
        if roots.last() != Some(&root)
            && get(conn, &id)?.is_some_and(|found| standing.written(&found))
        {
            roots.push(root);
        }
    }
    Ok(roots)
}

/// The slots the page `root` places now: the current revisions linked
/// `slot_of` it, read through the link index.
pub(crate) fn slots(conn: &Connection, root: &str) -> Result<Vec<Annotation>> {
    slots_at(conn, root, &mut StandingAt::new(conn, None)?)
}

/// The slots the page placed at `standing`'s position.
pub(crate) fn slots_at(
    conn: &Connection,
    root: &str,
    standing: &mut StandingAt<'_>,
) -> Result<Vec<Annotation>> {
    let page = polylogue_model::page::page_reference(root).to_string();
    let sql = if standing.is_now() {
        "SELECT l.annotation FROM authored.annotation_link l
         JOIN authored.revision_standing c ON c.kind='annotation' AND c.id=l.annotation AND c.state='current'
         WHERE l.ref=?1 AND l.role='slot_of' ORDER BY l.annotation"
    } else {
        "SELECT annotation FROM authored.annotation_link WHERE ref=?1 AND role='slot_of' ORDER BY annotation"
    };
    let mut placed = Vec::new();
    for id in texts(conn, sql, &page)? {
        let slot = get(conn, &id)?
            .ok_or_else(|| StoreError::stored_data("a slot link names no annotation"))?;
        if standing.is_now()
            || (standing.written(&slot) && standing.is_current(&slot.fact.root, &slot.fact.id)?)
        {
            placed.push(slot);
        }
    }
    Ok(placed)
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

/// A concrete Page child retains the default header's ordinal even if
/// another writer claimed its name first. Only its new facts are effects.
pub(crate) fn append(
    conn: &Connection,
    request: &str,
    append: polylogue_model::page::Append,
) -> Result<(Vec<NewAnnotation>, Option<String>)> {
    use polylogue_model::annotation::values::Heading;
    use polylogue_model::page::{
        Destination, Display, PlacedSlot, SlotBody, default_page, headings_titled, order_suffix,
        page_reference, position_at_end, write_id,
    };
    let (asked, ensure) = match append.destination {
        Destination::Existing(root) => (root, false),
        Destination::Ensure(name) => (name, true),
    };
    let reference = RevisionReference {
        root: asked.clone(),
        revision: None,
    };
    let root = if ensure {
        // Earlier names and withdrawn records hold no name. An Ensure
        // selects only a current claimant, never a historical alias.
        let mut roots = current_named(conn, &asked)?;
        match roots.len() {
            0 => None,
            1 => roots.pop(),
            _ => return Err(ambiguous(&reference, roots)),
        }
    } else {
        Some(asked.clone())
    };
    let found = if let Some(root) = root {
        // An incomplete restored family must not fall through to a
        // different Page that happens to have its root as a name.
        if !is_page_root(conn, &root)? {
            return Err(no_page(&page_reference(&root)));
        }
        lookup(
            conn,
            &RevisionReference {
                root,
                revision: None,
            },
        )?
    } else {
        None
    };
    let mut existing = Vec::new();
    let mut reused = None;
    if let Some(page) = &found {
        let current = page.current.as_ref().ok_or_else(|| StoreError::Selection {
            code: polylogue_model::Code::Refused,
            message: format!(
                "{} is withdrawn and takes no writes",
                page_reference(&page.root)
            ),
        })?;
        if ensure {
            reused = Some(current.fact.id.clone());
        }
        existing = slots(conn, &page.root)?
            .into_iter()
            .filter_map(|slot| PlacedSlot::new(slot).ok())
            .collect();
    }
    let mut parent = None;
    let mut heading = None;
    if let Some(title) = append.section {
        match headings_titled(&existing, &title).as_slice() {
            [] => {
                heading = Some(Heading {
                    text: title,
                    level: 2,
                })
            }
            [slot] => parent = Some(slot.root().to_owned()),
            matches => {
                return Err(StoreError::Ambiguous {
                    reference: format!("section {title:?} of {}", page_reference(&asked)),
                    candidates: matches
                        .iter()
                        .map(|slot| slot.reference().to_string())
                        .collect(),
                });
            }
        }
    }
    if append.items.count() == 0 {
        return Err(polylogue_model::Reason::NoStatements {}.into());
    }
    let total = usize::from(ensure) + usize::from(heading.is_some()) + append.items.count();
    let mut statements = Vec::with_capacity(total);
    if ensure {
        statements.push(default_page(&asked));
    }
    let root = found.map_or_else(|| write_id(request, 1, total), |page| page.root);
    let suffix = order_suffix(request);
    if let Some(heading) = heading {
        statements.push(Display::default().slot(
            &root,
            None,
            position_at_end(&existing, None, None, suffix),
            None,
            SlotBody::Heading(&heading),
        ));
        parent = Some(write_id(request, statements.len(), total));
    }
    let mut last = None;
    let mut own = append.items.statements(
        &root,
        parent.as_deref(),
        &write_id(request, statements.len() + 1, total),
        || {
            // Only the first position needs to consult the existing siblings.
            let siblings = if last.is_none() {
                existing.as_slice()
            } else {
                &[]
            };
            let next = position_at_end(siblings, parent.as_deref(), last.as_ref(), suffix);
            last = Some(next.clone());
            next
        },
    );
    // A marker owns its placement, not a page or an enclosing section
    // that subsequent appends can share.
    if let Some(message) = append.origin {
        for slot in own
            .iter_mut()
            .filter(|statement| statement.kind == AnnotationKind::Slot)
        {
            slot.links
                .push(polylogue_model::annotation::NewAnnotationLink {
                    role: LinkRole::Origin,
                    reference: Reference::Message(message.clone()),
                });
        }
    }
    statements.extend(own);
    Ok((statements, reused))
}

/// An earlier Page edition in this transaction identifies its actual
/// family. A pre-existing edition ID is never a substitute for a root.
pub(super) fn bind_links(
    conn: &Connection,
    statement: &mut NewAnnotation,
    counter: i64,
) -> Result<()> {
    use rusqlite::OptionalExtension as _;
    for link in &mut statement.links {
        let Reference::Page(RevisionReference {
            root,
            revision: None,
        }) = &mut link.reference
        else {
            continue;
        };
        let actual: Option<String> = conn.prepare_cached(
            "SELECT root FROM authored.annotation WHERE id=?1 AND kind='page' AND (root=id OR commit_number=?2)",
        )?.query_row(params![root.as_str(), counter], |row| row.get(0)).optional()?;
        match actual {
            Some(actual) => *root = actual,
            None if link.role == LinkRole::SlotOf => return Err(no_page(&link.reference)),
            None => {}
        }
    }
    Ok(())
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
         JOIN authored.revision_standing c ON c.kind='annotation' AND c.id=a.id AND c.state='current'
         JOIN authored.annotation o ON o.kind='page' AND o.key=a.key AND o.root<>a.root
         JOIN authored.revision_standing oc ON oc.kind='annotation' AND oc.id=o.id AND oc.state='current'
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
        self.page_at(reference, None)
    }

    /// The page as it stood at `at`; now without it.
    pub fn page_at(
        &self,
        reference: &RevisionReference,
        at: Option<polylogue_model::read::AnnotationAt>,
    ) -> Result<Option<StoredPage>> {
        let conn = self.conn()?;
        let found = lookup_at(conn, reference, &mut StandingAt::new(conn, at)?)?;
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
        self.page_slots_at(root, None)
    }

    /// The slots a page placed at `at`; now without it.
    pub fn page_slots_at(
        &self,
        root: &str,
        at: Option<polylogue_model::read::AnnotationAt>,
    ) -> Result<Vec<Annotation>> {
        let conn = self.conn()?;
        let found = slots_at(conn, root, &mut StandingAt::new(conn, at)?)?;
        self.check()?;
        Ok(found)
    }
}

#[cfg(test)]
mod tests;
