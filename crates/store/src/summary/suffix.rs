//! Session indexes order by place alone. Only rows sharing a place need
//! their IDs compared. Read complete groups so a page boundary can never
//! make insertion order decide a tie.
use super::ordered::Key;
use crate::Result;
use rusqlite::{Connection, Row, params};

const PAGE: usize = 256;

pub(super) struct Suffix<T> {
    pub(super) rows: std::vec::IntoIter<T>,
    session: i64,
    from: Key,
    inclusive: bool,
    done: bool,
}

impl<T> Suffix<T> {
    pub(super) fn new(session: i64, from: &Key, inclusive: bool) -> Self {
        Self {
            rows: Vec::new().into_iter(),
            session,
            from: from.clone(),
            inclusive,
            done: false,
        }
    }

    pub(super) fn skip(&mut self) {
        self.rows = Vec::new().into_iter();
        self.done = true;
    }

    pub(super) fn needs_page(&self) -> bool {
        self.rows.len() == 0 && !self.done
    }

    /// The query ends just before the order predicate, with table alias
    /// `alias` and ?1 bound to the session.
    pub(super) fn fill(
        &mut self,
        conn: &Connection,
        query: &str,
        alias: &str,
        read: impl Fn(&Row<'_>) -> rusqlite::Result<T> + Copy,
        key: fn(&T) -> &Key,
    ) -> Result<()> {
        if !self.needs_page() {
            return Ok(());
        }
        let op = if self.inclusive { ">=" } else { ">" };
        let fetch = |tie: &str| {
            conn.prepare_cached(&format!(
                "{query} AND ({alias}.session_order,{alias}.id) {op} (?2,?3)
                 ORDER BY {alias}.session_order{tie} LIMIT {PAGE}"
            ))?
            .query_map(
                params![self.session, self.from.order(), self.from.id()],
                read,
            )?
            .collect::<rusqlite::Result<Vec<_>>>()
        };
        let mut page = fetch("")?;
        self.done = page.len() < PAGE;
        if !self.done {
            let end = key(page.last().unwrap()).order();
            let complete = page.partition_point(|row| key(row).order() < end);
            if complete == 0 {
                // Even a single tie can exceed the buffer. SQLite's
                // bounded top-N selects its first page in ID order.
                drop(page);
                page = fetch(&format!(",{alias}.id"))?;
            } else {
                page.truncate(complete);
            }
        }
        if !page.is_sorted_by(|a, b| key(a) <= key(b)) {
            page.sort_unstable_by(|a, b| key(a).cmp(key(b)));
        }
        if !self.done {
            self.from.clone_from(key(page.last().unwrap()));
            self.inclusive = false;
        }
        self.rows = page.into_iter();
        Ok(())
    }
}

impl<T> Suffix<(Key, T)> {
    pub(super) fn next(
        &mut self,
        conn: &Connection,
        query: &str,
        alias: &str,
        read: fn(&Row<'_>) -> rusqlite::Result<(Key, T)>,
    ) -> Result<Option<(Key, T)>> {
        self.fill(conn, query, alias, read, |pair| &pair.0)?;
        Ok(self.rows.next())
    }
}
