//! A Markdown export has no native IDs. Only fold a conversation into
//! typed history when the entire sequence of roles and prose has one
//! possible alignment. Keep both statements and mark the inferred match.
use super::*;
use polylogue_model::Block;

const RENDERED: &str = "the same exchange appears in typed history (inferred from the export)";

/// The earliest and latest embeddings agree exactly when no second one
/// exists. Both scans are linear even for long runs of identical replies.
fn alignment<T: Eq>(history: &[T], export: &[T]) -> Option<Vec<usize>> {
    let mut forward = history.iter().enumerate();
    let mut indexes = Vec::with_capacity(export.len());
    for line in export {
        indexes.push(forward.find(|(_, value)| *value == line)?.0);
    }
    let mut backward = history.iter().enumerate().rev();
    for (line, &index) in export.iter().zip(&indexes).rev() {
        if backward.find(|(_, value)| *value == line)?.0 != index {
            return None;
        }
    }
    // Never bridge a missing exchange and attach an answer to a different prompt.
    indexes
        .windows(2)
        .all(|pair| pair[0] + 1 == pair[1])
        .then_some(indexes)
}

impl Lists<'_> {
    pub(in crate::summary::assembly) fn rendered(
        &self,
        order: &[Item],
        marks: &mut HashMap<i64, Mark>,
    ) -> Result<()> {
        let exports: Vec<_> = self
            .records
            .iter()
            .filter(|r| r.name.ends_with(".md") && r.is_history())
            .flat_map(|r| r.parses.iter().copied())
            .collect();
        if exports.is_empty() || self.histories.is_empty() {
            return Ok(());
        }
        let mut role = self
            .conn
            .prepare_cached("SELECT role FROM message WHERE pk = ?1")?;
        let mut prose = |pk| -> Result<_> {
            let blocks = crate::ordered_blocks::of_message(self.conn, pk, false)?;
            let [Block::Text { text }] = blocks.as_slice() else {
                return Ok(None);
            };
            let who: String = role.query_row([pk], |r| r.get(0))?;
            Ok(
                (!text.is_empty() && matches!(who.as_str(), "user" | "assistant"))
                    .then(|| (who, text.clone())),
            )
        };
        let mut typed = HashSet::new();
        for &(parse, _) in &self.histories {
            typed.extend(self.messages(parse)?.into_iter().map(|(pk, ..)| pk));
        }
        let mut history = Vec::new();
        let mut keys = Vec::new();
        for &item in order {
            if let Item::Message(pk) = item
                && typed.contains(&pk)
                && !marks.contains_key(&pk)
                && let Some(line) = prose(pk)?
            {
                history.push(line);
                keys.push(pk);
            }
        }
        for parse in exports {
            let mut export = Vec::new();
            let mut rows = Vec::new();
            for (pk, ..) in self.messages(parse)? {
                if let Some(line) = prose(pk)? {
                    export.push(line);
                    rows.push(pk);
                }
            }
            if export.first().is_none_or(|(who, _)| who != "user")
                || !export.iter().any(|(who, _)| who == "assistant")
            {
                continue;
            }
            if let Some(indexes) = alignment(&history, &export) {
                for (pk, index) in rows.into_iter().zip(indexes) {
                    marks.insert(pk, (self.name(keys[index]).to_owned(), RENDERED));
                }
            }
        }
        Ok(())
    }
}

#[test]
fn repeated_lines_need_an_unambiguous_exchange() {
    assert_eq!(alignment(b"ABAB", b"AB"), None);
    assert_eq!(alignment(b"AAB", b"AB"), None);
    assert_eq!(alignment(b"AAB", b"AAB"), Some(vec![0, 1, 2]));
    assert_eq!(alignment(b"ABC", b"AC"), None);
    assert_eq!(alignment(b"ABC", b"BA"), None);
}
