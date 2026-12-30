//! Rendered Codex exports have section labels, but no message IDs or clock.
//! Preserve the original ranges. Only an unchanged prefix can reuse section
//! identities from an earlier export, including repeated identical sections.
use super::record::scoped;
use crate::RecordOutcome;
use crate::document::Sink;
use crate::export::{Input, ItemOrder, ItemSink, ScanError, ScanStats};
use polylogue_model::{Block, IdKind, Message, PromptKind, Role, SessionId};

#[derive(Default)]
pub(super) struct Markdown {
    prefix: blake3::Hasher,
    ordinal: u64,
}

fn label(line: &str) -> Option<&str> {
    let title = line.trim_end().strip_prefix("## ")?;
    matches!(
        title,
        "User" | "Assistant" | "Reasoning" | "Plan" | "Activity"
    )
    .then_some(title)
}

pub(super) fn scan(
    reader: &mut dyn Input,
    items: &mut dyn ItemSink,
) -> Result<ScanStats, ScanError> {
    let mut stats = ScanStats::default();
    let mut line = Vec::new();
    let mut section = Vec::new();
    let mut fence = None;
    let mut offset = 0u64;
    let mut start = 0u64;
    let mut emit = |start, end, bytes: &[u8]| -> Result<(), ScanError> {
        if !bytes.is_empty() {
            items
                .push(start..end, ItemOrder::default(), bytes)
                .map_err(ScanError::Callback)?;
            stats.elements += 1;
            stats.peak_element_bytes = stats.peak_element_bytes.max(bytes.len());
        }
        Ok(())
    };
    loop {
        line.clear();
        let size = reader
            .read_until(b'\n', &mut line)
            .map_err(|e| ScanError::Input(serde_json::Error::io(e)))?;
        if size == 0 {
            break;
        }
        let text = std::str::from_utf8(&line).unwrap_or_default();
        if offset == 0 && text.trim_end() != "# Codex conversation" {
            return Ok(ScanStats::default());
        }
        if fence.is_none() && label(text).is_some() {
            emit(start, offset, &section)?;
            start = offset;
            section.clear();
        }
        if start != 0 {
            let code = text.trim_start_matches(' ');
            if text.len() - code.len() <= 3
                && let Some(ch @ ('`' | '~')) = code.chars().next()
            {
                let run = code.chars().take_while(|c| *c == ch).count();
                match fence {
                    Some((c, n)) if ch == c && run >= n && code[run..].trim().is_empty() => {
                        fence = None
                    }
                    None if run >= 3 => fence = Some((ch, run)),
                    _ => {}
                }
            }
            section.extend_from_slice(&line);
        }
        offset += size as u64;
    }
    emit(start, offset, &section)?;
    Ok(stats)
}

impl Markdown {
    pub(super) fn section(
        &mut self,
        session: &SessionId,
        bytes: &[u8],
        sink: &mut Sink<'_>,
    ) -> Result<(), String> {
        let section = std::str::from_utf8(bytes)
            .map_err(|error| format!("invalid UTF-8 in Codex export: {error}"))?;
        let (heading, body) = section.split_once('\n').unwrap_or((section, ""));
        let kind = label(heading).ok_or("missing Codex export heading")?;
        let text = body.trim_matches(['\r', '\n']).to_owned();
        self.prefix.update(kind.as_bytes());
        self.prefix.update(&(text.len() as u64).to_le_bytes());
        self.prefix.update(text.as_bytes());
        let id = scoped(
            session,
            &format!("markdown-{}", self.prefix.finalize().to_hex()),
        )?;
        let role = match kind {
            "User" => Role::User,
            "Activity" => Role::System,
            _ => Role::Assistant,
        };
        let mut message = Message::new(id, session.clone(), role, None);
        message.attrs.insert("export_section".into(), kind.into());
        // A heading in the body can be indistinguishable from a new turn.
        message
            .attrs
            .insert("inferred_boundary".into(), true.into());
        if role == Role::Assistant {
            message.production.response_boundary_unknown = Some(true);
        }
        if role == Role::System {
            message.prompt_kind = Some(PromptKind::Harness);
        }
        message.blocks.push(if kind == "Reasoning" {
            Block::Thinking {
                text: None,
                summary: Some(text),
                signature: None,
                redacted: false,
            }
        } else {
            Block::Text { text }
        });
        sink.push_message(IdKind::Scoped, message).attributes.order = Some(self.ordinal);
        self.ordinal += 1;
        sink.records.record("export section", &RecordOutcome::Used);
        Ok(())
    }
}
