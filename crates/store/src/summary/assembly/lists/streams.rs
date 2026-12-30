//! An exec item's number belongs to one run. Its description instead
//! names a submission, whose prompt in a history names the provider turn.
//! Only compare answers inside that turn.
use super::super::submissions;
use super::*;
use polylogue_model::Block;

const STREAMED: &str = "the same answer is in the history of the submitted turn";

impl Lists<'_> {
    pub(in crate::summary::assembly) fn streams(
        &self,
        order: &[Item],
        sent: &[i64],
        marks: &mut HashMap<i64, Mark>,
    ) -> Result<()> {
        let streams: Vec<_> = self
            .records
            .iter()
            .filter_map(|record| {
                let description = record.description.as_ref()?;
                (record.file.as_ref()?.is_transcript()
                    && description.provider == polylogue_model::cloud::Provider::Codex
                    && !record.name.ends_with(".md"))
                .then_some((description.turn.as_deref()?, record))
            })
            .collect();
        if streams.is_empty() || self.histories.is_empty() {
            return Ok(());
        }
        let mut prompts: HashMap<String, HashSet<&str>> = HashMap::new();
        for &pk in sent {
            if let Some((id, _)) = marks.get(&pk)
                && let Some(turn) = submissions::kept(self.conn, pk)?.turn_id
            {
                prompts.entry(turn).or_default().insert(id);
            }
        }
        let mut turns = self.conn.prepare_cached(
            "SELECT id, json_extract(attrs_json, '$.attrs.turn_id') FROM message
             WHERE session_pk = ?1 AND json_type(attrs_json, '$.attrs.turn_id') = 'text'",
        )?;
        let turns = turns
            .query_map([self.session_pk], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?
            .collect::<rusqlite::Result<HashMap<_, _>>>()?;
        let mut by_turn = HashMap::<_, Vec<i64>>::new();
        for &item in order {
            if let Item::Message(pk) = item
                && !marks.contains_key(&pk)
                && let Some(native) = turns.get(self.name(pk))
            {
                by_turn.entry(native).or_default().push(pk);
            }
        }
        let mut copies = Vec::new();
        for (turn, record) in streams {
            let Some(ids) = prompts.get(turn).filter(|ids| ids.len() == 1) else {
                continue;
            };
            let Some(native) = ids.iter().next().and_then(|id| turns.get(*id)) else {
                continue;
            };
            let Some(rows) = by_turn.get(native) else {
                continue;
            };
            let history = self.answers(rows.iter().copied())?;
            for &parse in &record.parses {
                let stream = self.answers(self.messages(parse)?.into_iter().map(|(pk, ..)| pk))?;
                for (text, pk) in stream {
                    if let (Some(pk), Some(Some(original))) = (pk, history.get(&text)) {
                        copies.push((pk, (self.name(*original).to_owned(), STREAMED)));
                    }
                }
            }
        }
        marks.extend(copies);
        Ok(())
    }

    /// Repeated prose within either reading cannot identify an item.
    fn answers(&self, rows: impl IntoIterator<Item = i64>) -> Result<HashMap<String, Option<i64>>> {
        let mut role = self
            .conn
            .prepare_cached("SELECT role FROM message WHERE pk = ?1")?;
        let mut answers = HashMap::new();
        for pk in rows {
            if role.query_row([pk], |r| r.get::<_, String>(0))? != "assistant" {
                continue;
            }
            let blocks = crate::ordered_blocks::of_message(self.conn, pk, false)?;
            if let [Block::Text { text }] = blocks.as_slice()
                && !text.is_empty()
            {
                answers
                    .entry(text.clone())
                    .and_modify(|id| *id = None)
                    .or_insert(Some(pk));
            }
        }
        Ok(answers)
    }
}
