//! Publish a resolved message against the rows visible to the writer.
//! Selection uses only the statements. Publication can reuse rows, but
//! must never choose a different supplier based on what is already shown.
use super::super::insert::update_markers;
use super::*;

/// The rows an ID is shown with before it is composed: (row, session row)
/// and each copy's (row, ID, session row).
#[derive(Default)]
pub(in crate::writer::session_rows) struct ShownRows {
    row: Option<(i64, i64)>,
    copies: Vec<(i64, String, i64)>,
}

impl CompositionWork<'_, '_> {
    /// Compose the projections of one shown ID from its statements at the
    /// commit position, then link every associated statement to its row.
    /// Each conversation shows what its own source recorded: the origin
    /// keeps the ID, and a conversation whose statements say something else
    /// shows its own message, named by its content ([`own_copy_name`]).
    pub(in crate::writer::session_rows) fn compose_message(
        &mut self,
        shown: &str,
        unshown: bool,
        fresh: &mut Vec<NewMessage>,
    ) -> Result<Vec<String>> {
        let rows = if unshown {
            Ok(ShownRows::default())
        } else {
            self.shown_rows(shown)?
        };
        match rows {
            Ok(rows) => {
                let resolved = self.reducer.resolve(shown)?;
                if self.parent_checks.contains(shown) && self.same_parent(&rows, &resolved)? {
                    self.composed += 1;
                    return Ok(Vec::new());
                }
                self.write_message(resolved, rows, fresh)
            }
            Err(origin) => self.compose_message(&origin, false, fresh),
        }
    }

    /// If only another message's membership or edges changed, the only
    /// possible difference is this message's parent and its field credit.
    /// Publishing an unchanged row would restart the owner's summaries
    /// there. Keep moves and conversation copies on the full path.
    fn same_parent(&self, rows: &ShownRows, resolved: &ResolvedMessage) -> Result<bool> {
        let (Some((pk, _)), [row]) = (rows.row, resolved.rows.as_slice()) else {
            return Ok(false);
        };
        if row.copy
            || !rows.copies.is_empty()
            || resolved
                .standing
                .iter()
                .any(|member| member.row != Some(0) || member.was != (Some(pk), member.apart))
        {
            return Ok(false);
        }
        let donor = row
            .groups
            .iter()
            .find(|(group, _)| *group == FieldGroup::Parent.as_str())
            .map(|(_, pk)| *pk);
        Ok(self
            .context
            .tx
            .prepare_cached(
                "SELECT m.parent_id IS ?2 AND r.statement_pk IS ?3 AND s.id=?4
             FROM message m JOIN session s ON s.pk=m.session_pk
             LEFT JOIN message_route r ON r.message_pk=m.pk AND r.field_group='parent'
             WHERE m.pk=?1",
            )?
            .query_row(params![pk, row.message.parent, donor, row.session], |r| {
                r.get(0)
            })?)
    }

    /// The rows `shown` has now. A conversation's own message is composed
    /// with the ID it shares, which is given instead.
    pub(in crate::writer::session_rows) fn shown_rows(
        &self,
        shown: &str,
    ) -> Result<std::result::Result<ShownRows, String>> {
        let tx = self.context.tx;
        let row: Option<(i64, i64, Option<String>)> = tx
            .prepare_cached("SELECT pk,session_pk,copy_of FROM message WHERE id=?1")?
            .query_row([shown], |row| <(i64, i64, Option<String>)>::try_from(row))
            .optional()?;
        if let Some((_, _, Some(origin))) = &row
            && origin != shown
        {
            return Ok(Err(origin.clone()));
        }
        let copies = tx
            .prepare_cached("SELECT pk,id,session_pk FROM message WHERE copy_of=?1")?
            .query_map([shown], |row| <(i64, String, i64)>::try_from(row))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(Ok(ShownRows {
            row: row.map(|(pk, session_pk, _)| (pk, session_pk)),
            copies,
        }))
    }

    /// Writes what the statements of a shown ID give where it differs from
    /// the rows `shown_rows` it has; returns the sessions that show it.
    pub(in crate::writer::session_rows) fn write_message(
        &mut self,
        resolved: ResolvedMessage,
        shown_rows: ShownRows,
        fresh: &mut Vec<NewMessage>,
    ) -> Result<Vec<String>> {
        let tx = self.context.tx;
        let ShownRows { row, copies } = shown_rows;
        let ResolvedMessage {
            shown,
            standing,
            rows,
        } = resolved;
        if standing.is_empty() && row.is_none() && copies.is_empty() {
            return Ok(Vec::new());
        }
        self.composed += 1;
        let mut sessions = Vec::new();
        let mut produced: Vec<i64> = Vec::with_capacity(rows.len());
        for resolved in rows {
            let ResolvedRow {
                copy,
                session,
                mut message,
                groups,
            } = resolved;
            let existing = if copy {
                copies
                    .iter()
                    .find(|(_, copy, _)| *copy == message.id)
                    .map(|(pk, _, session_pk)| (*pk, *session_pk))
            } else {
                row
            };
            message.place(self.session_row(&session)?);
            sessions.push(session);
            if let Some(entries) = message.entries.take() {
                self.context.changes.projected_message(&message.id, entries);
            }
            if !copy
                && existing.is_none()
                && copies.is_empty()
                && standing.len() == 1
                && standing[0].was.0.is_none()
                && standing[0].apart.is_none()
            {
                // A single statement has no exceptional supplying statements. The paged
                // insert links it by statement_pk and pairs its calls.
                debug_assert!(groups.is_empty());
                fresh.push(message);
                return Ok(sessions);
            }
            let pk = self.show_message(message, &groups, existing)?;
            let copy_of = copy.then_some(shown.as_str());
            if tx
                .prepare_cached("UPDATE message SET copy_of=?2 WHERE pk=?1 AND copy_of IS NOT ?2")?
                .execute(params![pk, copy_of])?
                > 0
            {
                self.written += 1;
            }
            produced.push(pk);
        }
        let ours: Vec<(i64, i64, String)> = row
            .map(|(pk, session_pk)| (pk, session_pk, shown))
            .into_iter()
            .chain(
                copies
                    .into_iter()
                    .map(|(pk, id, session_pk)| (pk, session_pk, id)),
            )
            .collect();
        for (pk, session_pk, id) in &ours {
            if !produced.contains(pk) {
                // The session that showed it is settled again: a conversation
                // shown only by its own copy ends with it.
                if let Some(session) = tx
                    .prepare_cached("SELECT id FROM session WHERE pk=?1")?
                    .query_row([session_pk], |row| row.get::<_, String>(0))
                    .optional()?
                {
                    sessions.push(session);
                }
                self.remove_message(*pk, *session_pk, id)?;
                self.written += 1;
            }
        }
        for member in &standing {
            let now = (member.row.map(|row| produced[row]), member.apart);
            if let Some(old) = member.was.0
                && Some(old) != now.0
                && !ours.iter().any(|(pk, ..)| *pk == old)
                && let Some((old_id, session_pk)) = tx
                    .prepare_cached("SELECT id,session_pk FROM message WHERE pk=?1")?
                    .query_row([old], |row| <(String, i64)>::try_from(row))
                    .optional()?
            {
                self.displaced.push(old_id);
                self.context.changes.whole_session(session_pk);
            }
            if member.was != now {
                set_membership(tx, member.pk, now.0, now.1)?;
            }
        }
        Ok(sessions)
    }

    pub(in crate::writer::session_rows) fn insert_page(
        &mut self,
        fresh: &mut Vec<NewMessage>,
    ) -> Result<()> {
        write_messages(
            self.context.tx,
            self.context.changes,
            fresh,
            true,
            Dependents {
                calls: &mut self.calls,
                events: &mut self.events,
                ids: &mut self.reducer.ids,
            },
        )?;
        self.written += fresh.len() as u64;
        fresh.clear();
        Ok(())
    }

    fn show_message(
        &mut self,
        mut message: NewMessage,
        routes: &[(&str, i64)],
        row: Option<(i64, i64)>,
    ) -> Result<i64> {
        let tx = self.context.tx;
        let mut written = false;
        let mut replace_blocks = true;
        if let Some((pk, old_session)) = row {
            message.pk = Some(pk);
            self.context.changes.message(tx, pk)?;
            let before = self.stored_message_columns(pk)?;
            let changed: Vec<usize> = (0..MESSAGE_COLUMNS.len())
                .filter(|&n| before[n] != message.row[n])
                .collect();
            replace_blocks =
                old_session != message.session_pk || !self.keep_blocks(pk, &message)?;
            if !changed.is_empty() {
                self.update_message(pk, &message.row, &changed)?;
                written = true;
            }
            if replace_blocks {
                self.clear_blocks(pk)?;
                if old_session != message.session_pk {
                    self.context.changes.session(old_session);
                }
            }
        }
        let pk = if replace_blocks {
            self.events_after(&message.id, true)?;
            written = true;
            write_messages(
                tx,
                self.context.changes,
                std::slice::from_mut(&mut message),
                false,
                Dependents {
                    calls: &mut self.calls,
                    events: &mut self.events,
                    ids: &mut self.reducer.ids,
                },
            )?[0]
        } else {
            let pk = message
                .pk
                .expect("an unchanged block set belongs to an existing message");
            update_markers(tx, pk, &message.markers)?;
            self.compose_dependents(pk, &message.id, message.session_pk)?;
            pk
        };
        let mut stored = tx
            .prepare_cached(
                "SELECT field_group,statement_pk FROM message_route WHERE message_pk=?1",
            )?
            .query_map([pk], |row| <(String, i64)>::try_from(row))?
            .collect::<rusqlite::Result<BTreeMap<_, _>>>()?;
        for &(group, source) in routes {
            if stored.remove(group) != Some(source) {
                tx.prepare_cached(
                    "INSERT INTO message_route(message_pk,field_group,statement_pk) VALUES (?1,?2,?3)
                     ON CONFLICT(message_pk,field_group) DO UPDATE SET statement_pk=excluded.statement_pk",
                )?.execute(params![pk, group, source])?;
                written = true;
            }
        }
        for group in stored.keys() {
            tx.prepare_cached("DELETE FROM message_route WHERE message_pk=?1 AND field_group=?2")?
                .execute(params![pk, group])?;
            written = true;
        }
        self.written += u64::from(written);
        Ok(pk)
    }

    /// What is computed from a composed message and so computed again with
    /// it, whether or not composition changed its rows: its session's
    /// summaries, the events that follow it, and the pairing of the calls
    /// it makes or answers. Each compares before it writes. Which outcomes
    /// a call is paired with, and where an event that follows the message
    /// is placed, depend on more than the message's own columns (the names
    /// its session has, the statements beside it), so an unchanged row
    /// does not say they are unchanged.
    fn compose_dependents(&mut self, pk: i64, id: &str, session_pk: i64) -> Result<()> {
        self.context.changes.session(session_pk);
        self.events_after(id, false)?;
        for call in self
            .tx()
            .prepare_cached(
                "SELECT DISTINCT call_id FROM block WHERE message_pk=?1 AND call_id IS NOT NULL",
            )?
            .query_map([pk], |row| row.get::<_, String>(0))?
        {
            self.calls.insert((session_pk, call?));
        }
        Ok(())
    }

    /// Points the message's block rows at `message`'s content where that is
    /// all that differs. A group holds what a parse states of a message
    /// beside its blocks, so any other change of it stores the same blocks
    /// at another place. Every value the block and call rows hold is
    /// compared; what they do not hold is read from the content.
    fn keep_blocks(&mut self, message_pk: i64, message: &NewMessage) -> Result<bool> {
        let tx = self.context.tx;
        let mut statement = tx.prepare_cached(
            "SELECT b.pk,b.position,b.text_id,b.call_id,b.source_position,b.kind,
                    b.blob_hash,b.media_type,b.file_name,b.size,b.url,b.direction,b.encrypted,
                    b.other_type,t.pk IS NOT NULL,t.poll,t.tool,t.action,t.directory,t.command,
                    t.path,t.run_by_script,t.command_norm,
                    b.content_group,b.content_start,b.content_length,b.data_length,t.at
             FROM block b LEFT JOIN tool_call t ON t.call_block_pk=b.pk
             WHERE b.message_pk=?1 ORDER BY b.position",
        )?;
        let mut stored = statement.query([message_pk])?;
        let mut moves = Vec::new();
        let mut retimed = Vec::new();
        let mut position = 0;
        while let Some(row) = stored.next()? {
            let Some(block) = message.blocks.get(position) else {
                return Ok(false);
            };
            let text = |n: usize| row.get::<_, Option<String>>(n);
            let mut same = row.get::<_, i64>(1)? == position as i64
                && row.get::<_, Option<i64>>(2)? == block.text_id
                && text(3)? == block.facts.call_id
                && text(4)? == block.source_position
                && text(5)?.as_deref() == Some(block.facts.kind)
                && row.get::<_, bool>(14)? == block.call.is_some();
            for (n, value) in block.facts.tail.iter().enumerate() {
                same = same && row.get::<_, Value>(6 + n)? == *value;
            }
            if let (true, Some(call)) = (same, &block.call) {
                same = row.get::<_, bool>(15)? == call.poll
                    && text(16)? == call.tool
                    && text(17)?.as_deref() == Some(call.action)
                    && text(18)? == call.directory
                    && text(19)? == call.command
                    && text(20)? == call.path
                    && row.get::<_, bool>(21)? == call.run_by_script
                    && text(22)? == call.command_norm;
                if row.get::<_, Option<i64>>(27)? != message.at {
                    retimed.push(row.get::<_, i64>(0)?);
                }
            }
            if !same {
                return Ok(false);
            }
            if crate::content::ContentPiece::of(row, 23)? != block.piece {
                moves.push((row.get::<_, i64>(0)?, block));
            }
            position += 1;
        }
        if position != message.blocks.len() {
            return Ok(false);
        }
        // Only now is it safe to move any piece. A different block would
        // have required replacing the set and re-pairing its calls.
        drop(stored);
        if !moves.is_empty() || !retimed.is_empty() {
            self.written += 1;
        }
        for pk in retimed {
            tx.prepare_cached("UPDATE tool_call SET at=?2 WHERE call_block_pk=?1")?
                .execute(params![pk, message.at])?;
        }
        for (pk, block) in moves {
            tx.prepare_cached(
                "UPDATE block SET content_group=?2,content_start=?3,content_length=?4,
                        data_length=?5 WHERE pk=?1",
            )?
            .execute(params![
                pk,
                block.piece.group,
                block.piece.start,
                block.piece.length,
                block.piece.data_length
            ])?;
        }
        Ok(true)
    }
}
