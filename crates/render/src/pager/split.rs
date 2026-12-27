//! An item larger than its page, as a person reads it: the text the pages
//! cut, and what stands above it. The JSON formats cut the item's encoding
//! instead, so that its reader joins the pieces into the exact item.
use crate::encode::{cut_target, page::slot_text, raw_line};
use polylogue_model::annotation::TargetState;
use polylogue_model::read::*;

pub(super) struct Split {
    pub(super) text: String,
    /// Everything the item shows besides the text, above the first piece.
    pub(super) first: ItemKind,
    /// The item's own line, above every later piece.
    pub(super) later: ItemKind,
}

/// `None` for an item with no text of its own to cut along. A transcript's
/// text item is all text and has nothing above it, so it is not one of these.
/// A page read as Markdown is checked back in as the file it is, where a part
/// of a slot would be an edit of it, so Markdown never cuts a slot.
pub(super) fn split(kind: &ItemKind, format: Format) -> Option<Split> {
    let titled = |title: String, text: String| {
        let heading = ItemKind::Card {
            card: Box::new(Card::Fields {
                title,
                figures: Vec::new(),
            }),
        };
        Split {
            text,
            first: heading.clone(),
            later: heading,
        }
    };
    let split = match kind {
        ItemKind::Thinking { words, content } => {
            let (content, text) = match content {
                ThinkingContent::Text { text } => (ThinkingContent::Collapsed, text),
                ThinkingContent::Summary { text } => (ThinkingContent::CollapsedSummary, text),
                _ => return None,
            };
            let heading = ItemKind::Thinking {
                words: words.clone(),
                content,
            };
            Split {
                text: text.clone(),
                first: heading.clone(),
                later: heading,
            }
        }
        ItemKind::Call { call } => {
            let mut first = call.clone();
            // The call line cuts its target, which can be a whole script the
            // input holds too.
            if let ValueState::Value { value } = &mut first.target {
                *value = cut_target(value);
            }
            let input = first.input.take().map(|input| pretty(&input));
            let text: Vec<String> = input.into_iter().chain(first.output.take()).collect();
            let later = CallItem {
                error_line: None,
                output_excerpt: None,
                output_file: None,
                child: None,
                edit: None,
                ..(*first).clone()
            };
            Split {
                text: text.join("\n"),
                first: ItemKind::Call { call: first },
                later: ItemKind::Call {
                    call: Box::new(later),
                },
            }
        }
        ItemKind::Raw { record } => titled(
            raw_line(record),
            std::str::from_utf8(&record.bytes).ok()?.to_owned(),
        ),
        ItemKind::ProviderCitation { title, url } => titled(
            "Source".into(),
            crate::encode::citation_text(title.as_deref(), url),
        ),
        ItemKind::Other { type_name, data } => titled(
            type_name.clone(),
            crate::note::text(type_name, data).unwrap_or_else(|| pretty(data)),
        ),
        ItemKind::Slot { slot } if format != Format::Markdown => {
            let mut first = slot.clone();
            let text = match &mut first.shows {
                SlotContent::Text {
                    text,
                    review,
                    accepted,
                    ..
                } => {
                    let shown = slot_text(text, *review, accepted.as_deref())?.into_owned();
                    text.clear();
                    if let Some(prior) = accepted {
                        prior.text.clear();
                    }
                    shown
                }
                SlotContent::Excerpt { text, .. } => std::mem::take(text),
                _ => return None,
            };
            let mut later = first.clone();
            later.caption = None;
            if let SlotContent::Text {
                citations, facts, ..
            } = &mut later.shows
            {
                citations.clear();
                *facts = None;
            }
            Split {
                text,
                first: ItemKind::Slot { slot: first },
                later: ItemKind::Slot { slot: later },
            }
        }
        _ => return None,
    };
    (!split.text.is_empty()).then_some(split)
}

/// A slot no page can hold, as a slot whose content is not shown. It keeps
/// its place on the page, and check-in ignores what it says.
pub(super) fn not_shown(item: &ReadItem) -> Option<ReadItem> {
    let ItemKind::Slot { slot } = &item.kind else {
        return None;
    };
    let mut slot = slot.clone();
    slot.shows = SlotContent::Absent {
        state: TargetState::Missing,
        reason: Some("too large for one page; the json format gives it exactly".into()),
    };
    Some(ReadItem {
        source: item.source.clone(),
        kind: ItemKind::Slot { slot },
    })
}

fn pretty(value: &serde_json::Value) -> String {
    serde_json::to_string_pretty(value).expect("JSON serializes")
}
