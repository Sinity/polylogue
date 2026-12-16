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
