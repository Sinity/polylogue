//! A bundle carries the whole history of each selected family, including
//! withdrawn heads. A normal reading only shows its current revisions.
use super::*;

row! {
    struct Revision { root: String, id: String, }
    statements {
        const FAMILY = "SELECT root,id FROM authored.annotation WHERE root=?1
            AND (?2 IS NULL OR commit_number<=?2) AND (?3 IS NULL OR created_at<=?3)
            ORDER BY commit_number,id";
        const ALTERNATES = "SELECT root,id FROM authored.alternate WHERE source=?1
            AND (?2 IS NULL OR commit_number<=?2) AND (?3 IS NULL OR created_at<=?3)
            ORDER BY commit_number,id";
    }
}
row! {
    struct Linked { root: String, target: String, }
    statements {
        const ABOUT = "SELECT DISTINCT a.root,l.ref AS target FROM authored.annotation_link l
            JOIN authored.annotation a ON a.id=l.annotation WHERE l.role='about'
            AND (l.ref=?1 OR (l.ref>=?2 AND l.ref<?3))
            AND (?4 IS NULL OR a.commit_number<=?4) AND (?5 IS NULL OR a.created_at<=?5)
            ORDER BY a.root,target";
    }
}

row! {
    struct Placement { root:String, target:Option<String>, }
    statements {
        const ON_PAGE = "SELECT DISTINCT a.root,t.ref AS target FROM authored.annotation_link p
            JOIN authored.annotation a ON a.id=p.annotation
            LEFT JOIN authored.annotation_link t ON t.annotation=a.id AND t.role='about'
            WHERE p.ref=?1 AND p.role='slot_of'
            AND (?2 IS NULL OR a.commit_number<=?2) AND (?3 IS NULL OR a.created_at<=?3)
            ORDER BY a.root,target";
    }
}

impl Reader<'_> {
    pub fn visit_bundle_revisions(
        &self,
        source: &Reference,
        at: Option<polylogue_model::read::AnnotationAt>,
        mut visit: impl FnMut(Reference) -> Result<ControlFlow<()>>,
    ) -> Result<ControlFlow<()>> {
        let conn = self.conn()?;
        let (through, until) = annotation_bounds(at);
        let mut family = |root: &str| {
            conn.each(&Revision::FAMILY, params![root, through, until], |row| {
                self.check()?;
                visit(Reference::Annotation(RevisionReference::exact(
                    row.root, row.id,
                )))
            })
        };
        if let Reference::Annotation(revision) = source {
            return family(&revision.root);
        }
        if let Reference::Page(page) = source {
            let reference = polylogue_model::page::page_reference(&page.root);
            return conn.each(
                &Placement::ON_PAGE,
                params![reference.to_string(), through, until],
                |slot| {
                    self.check()?;
                    if let Some(target) = slot.target
                        && let Reference::Annotation(note) =
                            Reference::parse(&target).map_err(StoreError::stored_data)?
                        && family(&note.root)?.is_break()
                    {
                        return Ok(ControlFlow::Break(()));
                    }
                    family(&slot.root)
                },
            );
        }
        let name = source.to_string();
        let mut previous = None;
        if conn
            .each(
                &Linked::ABOUT,
                params![
                    name,
                    format!("span:{name}#"),
                    format!("span:{name}$"),
                    through,
                    until
                ],
                |row| {
                    self.check()?;
                    if previous.as_ref() == Some(&row.root) || !within(&row.target, source)? {
                        return Ok(ControlFlow::Continue(()));
                    }
                    previous = Some(row.root.clone());
                    family(&row.root)
                },
            )?
            .is_break()
        {
            return Ok(ControlFlow::Break(()));
        }
        conn.each(
            &Revision::ALTERNATES,
            params![name, through, until],
            |row| {
                self.check()?;
                visit(Reference::Alternate {
                    revision: RevisionReference::exact(row.root, row.id),
                    part: None,
                })
            },
        )
    }
}
