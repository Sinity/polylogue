//! Composition from marks (docs/architecture.md, composition): a change
//! that is not a plain append to the end of a chain writes its statements
//! beside the rows and marks the sessions it names
//! (`session_composition_due`), in its own transaction, and composes
//! nothing of them. A marked session's rows stay its last composition: every
//! later statement of it, a plain append too, waits beside them. Only
//! composition from marks composes a session whole; it removes the mark in
//! the transaction that composes the session.
//!
//! Marked sessions that share an item are composed together, as one group
//! in one unit ([`compose_groups`]). The writer composes a group at the end
//! of the first batch in which no marking change named a session of it
//! (appends that went beside because a session was marked do not name it),
//! whenever the parse pool has nothing coming, and before it answers a
//! flush with nothing coming, a full flush or a derive. A crash leaves
//! marks; the writer composes them at its next start, and until then status
//! counts them as catching up.
//!
//! A statement a row carries that its chain no longer makes is recorded in
//! `statement_withdrawn` until the composition of its message takes the row
//! from it, so a withdrawal waits for composition across transactions and
//! restarts like the statements beside the rows.

use super::*;
use std::collections::{BTreeSet, HashMap};

/// Which statement table a withdrawal record is about.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Message,
    Event,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::Message => "message",
            Self::Event => "event",
        }
    }
}

/// Marks the sessions `names` names (stated and shown names alike) as due
/// for composition.
pub(crate) fn mark<'a>(tx: &Connection, names: impl IntoIterator<Item = &'a String>) -> Result<()> {
    let mut insert = tx.prepare_cached(
        "INSERT INTO session_composition_due(session_id) VALUES (?1) ON CONFLICT DO NOTHING",
    )?;
    for name in names {
        insert.execute([name])?;
    }
    Ok(())
}

/// Removes the marks of sessions about to be composed whole.
pub(crate) fn unmark<'a>(
    tx: &Connection,
    names: impl IntoIterator<Item = &'a String>,
) -> Result<()> {
    let mut delete =
        tx.prepare_cached("DELETE FROM session_composition_due WHERE session_id=?1")?;
    for name in names {
        delete.execute([name])?;
    }
    Ok(())
}

/// Every marked session name.
pub(crate) fn marked(tx: &Connection) -> Result<BTreeSet<String>> {
    Ok(tx
        .prepare_cached("SELECT session_id FROM session_composition_due")?
        .query_map([], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?)
}

/// Whether sessions are marked, cached per name for one unit. A name the
/// unit itself named whole counts as marked before its mark is written.
#[derive(Default)]
pub(crate) struct Marks {
    known: HashMap<String, bool>,
    rows: HashMap<i64, bool>,
}

impl Marks {
    pub(crate) fn of(
        &mut self,
        tx: &Connection,
        session: &str,
        named: &BTreeSet<String>,
    ) -> Result<bool> {
        if named.contains(session) {
            return Ok(true);
        }
        if let Some(&marked) = self.known.get(session) {
            return Ok(marked);
        }
        let marked = tx.exists(
            "SELECT EXISTS(SELECT 1 FROM session_composition_due WHERE session_id=?1)",
            [session],
        )?;
        self.known.insert(session.to_owned(), marked);
        Ok(marked)
    }

    /// A session marked by the composition under way.
    pub(crate) fn now_marked(&mut self, session: &str) {
        self.known.insert(session.to_owned(), true);
        self.rows.clear();
    }

    /// Whether the session of row `session_pk` is marked.
    pub(crate) fn of_row(&mut self, tx: &Connection, session_pk: i64) -> Result<bool> {
        if let Some(&marked) = self.rows.get(&session_pk) {
            return Ok(marked);
        }
        let marked = tx.exists(
            "SELECT EXISTS(SELECT 1 FROM session s JOIN session_composition_due d
                 ON d.session_id=s.id WHERE s.pk=?1)",
            [session_pk],
        )?;
        self.rows.insert(session_pk, marked);
        Ok(marked)
    }

    /// A session whose mark was removed by the composition under way.
    pub(crate) fn cleared(&mut self, session: &str) {
        self.known.insert(session.to_owned(), false);
        self.rows.clear();
    }
}

/// Records that the statement chain `chain` of `input_pk` made of `id`,
/// which a row still carries, is withdrawn.
pub(crate) fn withdraw(
    tx: &Connection,
    kind: Kind,
    (input_pk, chain): (i64, i64),
    id: &str,
    session: Option<&str>,
) -> Result<()> {
    tx.prepare_cached(
        "INSERT INTO statement_withdrawn(kind,input_pk,chain,id,session_id) VALUES (?1,?2,?3,?4,?5)
         ON CONFLICT DO UPDATE SET session_id=excluded.session_id",
    )?
    .execute(params![kind.name(), input_pk, chain, id, session])?;
    Ok(())
}

/// The IDs whose statement on a row chain `chain` of `input_pk` withdrew.
pub(crate) fn withdrawn_of_chain(
    tx: &Connection,
    kind: Kind,
    input_pk: i64,
    chain: i64,
) -> Result<HashSet<String>> {
    Ok(tx
        .prepare_cached(
            "SELECT id FROM statement_withdrawn WHERE kind=?1 AND input_pk=?2 AND chain=?3",
        )?
        .query_map(params![kind.name(), input_pk, chain], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?)
}

/// Takes the withdrawal of a statement on a row as the composition that
/// takes the row from it begins: true when the statement `key` (ID, input,
/// chain) was withdrawn. The caller moves the row in the same composition,
/// so the record goes now; the row's next statement can have the same key.
pub(crate) fn take(tx: &Connection, kind: Kind, key: &(String, i64, i64)) -> Result<bool> {
    let (id, input_pk, chain) = key;
    Ok(tx
        .prepare_cached(
            "DELETE FROM statement_withdrawn WHERE kind=?1 AND input_pk=?2 AND chain=?3 AND id=?4",
        )?
        .execute(params![kind.name(), input_pk, chain, id])?
        > 0)
}

/// Whether the statement `key` on a row is withdrawn, for a composition that
/// does not move that row.
pub(crate) fn is_withdrawn(tx: &Connection, kind: Kind, key: &(String, i64, i64)) -> Result<bool> {
    let (id, input_pk, chain) = key;
    tx.exists(
        "SELECT EXISTS(SELECT 1 FROM statement_withdrawn
             WHERE kind=?1 AND input_pk=?2 AND chain=?3 AND id=?4)",
        params![kind.name(), input_pk, chain, id],
    )
}

/// The marked sessions a message links to `session`: those that state or
/// show a message `session` states or shows (on a row in it, on a row in
/// another session, or beside a row).
const LINKED_BY_MESSAGES: &str = "
WITH items(id) AS (
    SELECT m.id FROM message m WHERE m.session_pk=(SELECT pk FROM session WHERE id=?1)
    UNION SELECT m.stated_id FROM message m
        WHERE m.session_pk=(SELECT pk FROM session WHERE id=?1) AND m.stated_id IS NOT NULL
    UNION SELECT coalesce(m.stated_id, m.id) FROM message m WHERE m.stated_session=?1
    UNION SELECT o.message_id FROM message_other_parse o WHERE o.session_id=?1
)
SELECT s.id FROM items CROSS JOIN message m ON m.id=items.id CROSS JOIN session s ON s.pk=m.session_pk
UNION SELECT s.id FROM items CROSS JOIN message m ON m.stated_id=items.id
    CROSS JOIN session s ON s.pk=m.session_pk
UNION SELECT m.stated_session FROM items CROSS JOIN message m ON m.id=items.id
    WHERE m.stated_session IS NOT NULL
UNION SELECT m.stated_session FROM items CROSS JOIN message m ON m.stated_id=items.id
    WHERE m.stated_session IS NOT NULL
UNION SELECT o.session_id FROM items CROSS JOIN message_other_parse o ON o.message_id=items.id
UNION SELECT s.id FROM message_other_parse o CROSS JOIN message m ON m.pk=o.message_pk
    CROSS JOIN session s ON s.pk=m.session_pk WHERE o.session_id=?1";

/// The group of `first` among the sessions `marked` names: the marked
/// sessions linked to it, directly or through each other, by messages they
/// state or show, under any of their names.
fn group_of(tx: &Connection, first: &str, marked: &BTreeSet<String>) -> Result<BTreeSet<String>> {
    let mut ids = super::identity::Identities::new(tx);
    let mut group = BTreeSet::from([first.to_owned()]);
    let mut frontier = vec![first.to_owned()];
    let mut query = tx.prepare_cached(LINKED_BY_MESSAGES)?;
    while let Some(session) = frontier.pop() {
        let mut names = ids.stated(&session)?;
        names.push(session);
        for name in names {
            let linked: Vec<String> = query
                .query_map([&name], |row| row.get(0))?
                .collect::<rusqlite::Result<_>>()?;
            for other in linked {
                for candidate in [ids.session(&other)?, other] {
                    if marked.contains(&candidate) && group.insert(candidate.clone()) {
                        frontier.push(candidate);
                    }
                }
            }
        }
    }
    Ok(group)
}

/// Composes the marked sessions `except` does not name, a group at a time,
/// each group in a unit of its own (a transaction of its own outside the
/// writer's batch, a savepoint inside it) at the commit number `counter`
/// gives it. Returns the session names composed.
///
/// A group is the marked sessions linked through items they share (a
/// message or event stated in one and shown in another, or stated in
/// both): composing one of them alone would leave such an item to the
/// other's composition. The group is found from the stored messages first
/// ([`group_of`]). A composition that still reaches a marked session
/// outside it (through an event, which that query does not follow) is
/// undone and the group composed again with that session. So a committed
/// composition leaves no mark in its group and creates none outside it,
/// and the loop ends: every attempt either commits or grows the group by
/// at least one marked session. A group that holds or reaches a session
/// `except` names waits whole for a later batch.
pub(crate) fn compose_groups(
    conn: &Connection,
    except: &BTreeSet<String>,
    mut counter: impl FnMut(&Connection) -> Result<i64>,
) -> Result<usize> {
    let marked_now = marked(conn)?;
    let mut due: BTreeSet<String> = marked_now
        .iter()
        .filter(|session| !except.contains(*session))
        .cloned()
        .collect();
    let mut composed = 0;
    while let Some(first) = due.pop_first() {
        let finding = std::time::Instant::now();
        let mut group = group_of(conn, &first, &marked_now)?;
        super::record::group_found(finding.elapsed(), false);
        for session in &group {
            due.remove(session);
        }
        if group.iter().any(|session| except.contains(session)) {
            continue;
        }
        loop {
            let unit = crate::unit::Unit::begin(conn)?;
            let at = counter(&unit)?;
            let (_, waited) = super::rows::compose_group(&unit, group.clone(), at)?;
            if waited.is_empty() {
                unit.commit()?;
                super::record::composed_group(group.len());
                composed += group.len();
                #[cfg(test)]
                composed_in_tests(group.len());
                break;
            }
            drop(unit);
            super::record::group_found(std::time::Duration::ZERO, true);
            if waited.iter().any(|session| except.contains(session)) {
                break;
            }
            for session in &waited {
                due.remove(session);
            }
            group.extend(waited);
        }
    }
    Ok(composed)
}

/// A test composes few sessions: one that composes more than this many
/// session names from marks keeps composing, and fails here rather than
/// filling its disk.
#[cfg(test)]
fn composed_in_tests(sessions: usize) {
    static COMPOSED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let total = COMPOSED.fetch_add(sessions, std::sync::atomic::Ordering::Relaxed) + sessions;
    assert!(
        total <= 50_000,
        "{total} session names composed from marks in one test process"
    );
}

/// Whether any session is marked.
pub(crate) fn any(conn: &Connection) -> Result<bool> {
    conn.exists("SELECT EXISTS(SELECT 1 FROM session_composition_due)", [])
}
