//! An exec item's number belongs to one run. Its description instead
//! names a submission, whose prompt in a history names the provider turn.
//! Only compare answers inside that turn.
mod captures;
use super::super::submissions;
use super::*;
use polylogue_model::{Block, ToolOutcome, UnknownReason};

const STREAMED: &str = "the same item is in the history of the submitted turn";

impl Lists<'_> {
    pub(in crate::summary::assembly) fn streams(
        &self,
        order: &mut Vec<Item>,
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
        if streams.is_empty() {
            return Ok(());
        }
        let earlier = self.stream_prefixes(&streams)?;
        self.match_history(order, sent, marks, streams, &earlier)?;
        for (old, new) in earlier {
            let id = marks
                .get(&new)
                .map_or_else(|| self.name(new).to_owned(), |m| m.0.clone());
            marks.insert(
                old,
                (id, "a later capture of this run includes the same items"),
            );
        }
        Ok(())
    }

    fn match_history(
        &self,
        order: &mut Vec<Item>,
        sent: &[i64],
        marks: &mut HashMap<i64, Mark>,
        streams: Vec<(&str, &RetrievedRecord)>,
        earlier: &HashMap<i64, i64>,
    ) -> Result<()> {
        if sent.is_empty() || self.histories.is_empty() {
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
        for &item in order.iter() {
            if let Item::Message(pk) = item
                && !marks.contains_key(&pk)
                && let Some(native) = turns.get(self.name(pk))
            {
                by_turn.entry(native).or_default().push(pk);
            }
        }
        let mut copies = Vec::new();
        let mut after = HashMap::<i64, Vec<i64>>::new();
        let mut moved = HashSet::new();
        for (turn, record) in streams {
            let Some(ids) = prompts.get(turn).filter(|ids| ids.len() == 1) else {
                continue;
            };
            let Some(&prompt) = ids.iter().next() else {
                continue;
            };
            let Some(native) = turns.get(prompt) else {
                continue;
            };
            let Some(rows) = by_turn.get(native) else {
                continue;
            };
            let history = self.stream_items(rows.iter().copied())?;
            for &parse in &record.parses {
                let messages = self.messages(parse)?;
                if messages.iter().all(|(pk, ..)| earlier.contains_key(pk)) {
                    continue;
                }
                let stream = self.stream_items(messages.iter().map(|&(pk, ..)| pk))?;
                let mut matched = HashMap::new();
                for (key, item) in stream {
                    let (Some(item), Some(Some(original))) = (item, history.get(&key)) else {
                        continue;
                    };
                    if !original.covers(&item) {
                        continue;
                    }
                    matched.insert(item.pk, original.pk);
                    copies.push((item.pk, (self.name(original.pk).to_owned(), STREAMED)));
                    if let (Some(got), Some(full)) = (item.result, &original.result) {
                        matched.insert(got.pk, full.pk);
                        copies.push((got.pk, (self.name(full.pk).to_owned(), STREAMED)));
                    }
                }
                // Stream-only items have no wall time. Place each after its
                // preceding match, or the confirmed prompt for this turn.
                let Some(mut anchor) = rows.iter().copied().find(|&pk| self.name(pk) == prompt)
                else {
                    continue;
                };
                for (pk, ..) in messages {
                    if let Some(&known) = matched.get(&pk) {
                        anchor = known;
                    } else if !marks.contains_key(&pk)
                        && !turns.contains_key(self.name(pk))
                        && moved.insert(pk)
                    {
                        after.entry(anchor).or_default().push(pk);
                    }
                }
            }
        }
        if !moved.is_empty() {
            let previous = std::mem::take(order);
            order.reserve(previous.len());
            for item in previous {
                if let Item::Message(pk) = item {
                    if moved.contains(&pk) {
                        continue;
                    }
                    order.push(item);
                    if let Some(extra) = after.remove(&pk) {
                        order.extend(extra.into_iter().map(Item::Message));
                    }
                } else {
                    order.push(item);
                }
            }
        }
        marks.extend(copies);
        Ok(())
    }

    /// Two calls of the same command within a turn are ambiguous even
    /// if one returned a different result.
    fn stream_items(
        &self,
        rows: impl IntoIterator<Item = i64>,
    ) -> Result<HashMap<Key, Option<Seen>>> {
        let mut role = self
            .conn
            .prepare_cached("SELECT role FROM message WHERE pk = ?1")?;
        let mut entries = HashMap::<Key, Option<Seen>>::new();
        let mut previous = None;
        for pk in rows {
            let blocks = crate::ordered_blocks::of_message(self.conn, pk, true)?;
            let prior = previous.take();
            let key = match blocks.as_slice() {
                [Block::Text { text }]
                    if !text.is_empty()
                        && role.query_row([pk], |r| r.get::<_, String>(0))? == "assistant" =>
                {
                    Key::Answer(text.clone())
                }
                [
                    Block::ToolCall {
                        tool: Some(tool),
                        command: Some(command),
                        ..
                    },
                ] if tool == "exec_command" => Key::Command(command.clone()),
                [
                    Block::ToolCall {
                        tool: Some(tool),
                        input,
                        ..
                    },
                ] if tool == "file_change" => {
                    let Some(changes) = input.as_array() else {
                        continue;
                    };
                    let Some(files) = changes
                        .iter()
                        .map(|c| {
                            Some((
                                c["kind"].as_str()?.to_owned(),
                                c["path"].as_str()?.to_owned(),
                            ))
                        })
                        .collect::<Option<Vec<_>>>()
                    else {
                        continue;
                    };
                    if files.is_empty() {
                        continue;
                    }
                    Key::Files(files)
                }
                [
                    Block::ToolResult {
                        call_id: Some(id),
                        outcome,
                        output,
                        ..
                    },
                    rest @ ..,
                ] if rest.iter().all(|b| b.omission().is_some()) => {
                    if let Some((key, call)) = prior
                        && id == &call
                        && let Some(Some(item)) = entries.get_mut(&key)
                    {
                        item.result = Some(Reply {
                            pk,
                            outcome: outcome.clone(),
                            output: output.clone(),
                        });
                    }
                    continue;
                }
                _ => continue,
            };
            if let [
                Block::ToolCall {
                    call_id: Some(id), ..
                },
            ] = blocks.as_slice()
            {
                previous = Some((key.clone(), id.clone()));
            }
            entries
                .entry(key)
                .and_modify(|entry| *entry = None)
                .or_insert(Some(Seen { pk, result: None }));
        }
        Ok(entries)
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum Key {
    Answer(String),
    Command(String),
    Files(Vec<(String, String)>),
}

struct Seen {
    pk: i64,
    result: Option<Reply>,
}

struct Reply {
    pk: i64,
    outcome: ToolOutcome,
    output: Option<String>,
}

impl Seen {
    fn covers(&self, stream: &Self) -> bool {
        let Some(got) = &stream.result else {
            return true;
        };
        let Some(full) = &self.result else {
            return false;
        };
        if got.outcome
            == (ToolOutcome::Unknown {
                reason: UnknownReason::StillRunning,
            })
        {
            return got.output.as_ref().is_none_or(|partial| {
                partial.is_empty()
                    || full
                        .output
                        .as_ref()
                        .is_some_and(|text| text.starts_with(partial))
            });
        }
        got.outcome == full.outcome && (got.output.is_none() || got.output == full.output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_running_result_can_be_a_prefix() {
        let reply = |outcome, text: &str| Seen {
            pk: 1,
            result: Some(Reply {
                pk: 2,
                outcome,
                output: Some(text.to_owned()),
            }),
        };
        let running = |text| {
            reply(
                ToolOutcome::Unknown {
                    reason: UnknownReason::StillRunning,
                },
                text,
            )
        };
        let full = reply(ToolOutcome::ExitZero, "one two");
        assert!(full.covers(&running("one")));
        assert!(!full.covers(&running("two")));
        assert!(!full.covers(&reply(ToolOutcome::ExitZero, "one")));
        assert!(!full.covers(&reply(ToolOutcome::Error { reason: None }, "one two")));
        assert!(
            !Seen {
                pk: 1,
                result: None
            }
            .covers(&full)
        );
    }
}
