//! A long run can be collected while working and again when it ends.
//! Match by the launcher's turn, then require the same ordered item IDs
//! and contents. Neither the file name nor an item number identifies a run.
use super::*;

struct Line {
    pk: i64,
    local: String,
    blocks: Vec<Block>,
}

impl Line {
    fn covers(&self, old: &Self) -> bool {
        if self.local != old.local {
            return false;
        }
        if self.blocks == old.blocks {
            return true;
        }
        match (self.blocks.as_slice(), old.blocks.as_slice()) {
            (
                [Block::ToolResult { output, .. }, ..],
                [
                    Block::ToolResult {
                        outcome:
                            ToolOutcome::Unknown {
                                reason: UnknownReason::StillRunning,
                            },
                        output: Some(prefix),
                        ..
                    },
                ],
            ) => prefix.is_empty() || output.as_ref().is_some_and(|s| s.starts_with(prefix)),
            _ => false,
        }
    }
}

impl Lists<'_> {
    pub(super) fn stream_prefixes(
        &self,
        streams: &[(&str, &RetrievedRecord)],
    ) -> Result<HashMap<i64, i64>> {
        let mut by_turn = BTreeMap::<_, Vec<_>>::new();
        for &(turn, record) in streams {
            for &parse in &record.parses {
                by_turn.entry(turn).or_default().push((record, parse));
            }
        }
        let mut copies = HashMap::new();
        for group in by_turn.values().filter(|v| v.len() > 1) {
            let mut retained: Vec<Vec<Line>> = Vec::new();
            for &(record, parse) in group.iter().rev() {
                let prefix = format!("exec/{}/", record.name);
                let mut lines = Vec::new();
                for (pk, ..) in self.messages(parse)? {
                    let Some((_, local)) = self.name(pk).split_once(&prefix) else {
                        lines.clear();
                        break;
                    };
                    let mut blocks = crate::ordered_blocks::of_message(self.conn, pk, true)?;
                    for block in &mut blocks {
                        match block {
                            Block::ToolCall {
                                call_id: Some(id), ..
                            }
                            | Block::ToolResult {
                                call_id: Some(id), ..
                            } => {
                                if let Some(short) = id.strip_prefix(&prefix) {
                                    *id = short.to_owned();
                                }
                            }
                            _ => {}
                        }
                    }
                    lines.push(Line {
                        pk,
                        local: local.to_owned(),
                        blocks,
                    });
                }
                if lines.is_empty() {
                    continue;
                }
                let mut later = retained.iter().filter(|new| {
                    new.len() >= lines.len() && new.iter().zip(&lines).all(|(n, o)| n.covers(o))
                });
                if let (Some(new), None) = (later.next(), later.next()) {
                    copies.extend(
                        lines
                            .iter()
                            .zip(new)
                            .filter(|(o, n)| o.pk != n.pk)
                            .map(|(o, n)| (o.pk, n.pk)),
                    );
                } else {
                    retained.push(lines);
                }
            }
        }
        Ok(copies)
    }
}
