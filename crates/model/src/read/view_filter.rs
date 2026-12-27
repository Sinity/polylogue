use super::{BranchState, Expansion, LayoutFacts, ReadError, ReadOptions, View};
use crate::{Block, bundle::Record, is_harness_message};

/// A document reads as `transcript` or `raw` only; every other view refuses it
/// and names the two that fit.
pub fn document_view(view: View, reference: &str) -> Result<(), ReadError> {
    if matches!(
        view,
        View::Dialogue | View::Overview | View::Tree | View::Changes | View::Time | View::Live
    ) {
        return Err(ReadError::UnsupportedTarget {
            view,
            target: reference.into(),
            accepted_views: vec![View::Transcript, View::Raw],
        });
    }
    Ok(())
}

/// Project a record already selected by the store. Source identity, original
/// block positions, provider metadata and time accuracy are never reconstructed
/// from rendered text. Alternate substitutions belong only to layout.
pub fn project_record(
    mut record: Record,
    options: &ReadOptions,
    facts: &LayoutFacts,
) -> Result<Option<Record>, ReadError> {
    options.validate()?;
    match &mut record {
        Record::Message(row) => {
            row.validate()
                .map_err(|error| ReadError::invalid(error.to_string()))?;
            let message = &row.message;
            if !options.view.keeps_message(message) {
                return Ok(None);
            }
            // A context holds what its reading composed, wherever it came from.
            if options.view != View::Context {
                if facts.inherited && !options.inherited() {
                    return Ok(None);
                }
                if matches!(facts.branch, BranchState::Abandoned { .. }) && !options.branches() {
                    return Ok(None);
                }
            }
            if options.harness() == Expansion::None
                && is_harness_message(message.role, message.prompt_kind)
            {
                return Ok(None);
            }
            let old = std::mem::take(&mut row.message.blocks);
            let ordinals = std::mem::take(&mut row.block_ordinals);
            for (ordinal, block) in ordinals.into_iter().zip(old) {
                let keep = options.view.keeps_block(&block)
                    && !matches!(
                        &block,
                        Block::Thinking {
                            text: None,
                            summary: None,
                            signature: Some(_),
                            redacted: false
                        }
                    )
                    && (!matches!(block, Block::ToolCall { .. } | Block::ToolResult { .. })
                        || options.tools() != Expansion::None)
                    && (!matches!(block, Block::Thinking { .. })
                        || options.thinking() != Expansion::None);
                if keep {
                    row.block_ordinals.push(ordinal);
                    row.message.blocks.push(block);
                }
            }
            row.injections
                .retain(|injection| row.block_ordinals.binary_search(&injection.block).is_ok());
            row.bindings
                .retain(|binding| row.block_ordinals.binary_search(&binding.block).is_ok());
            if options.view == View::Dialogue && row.message.blocks.is_empty() {
                return Ok(None);
            }
            row.validate()
                .map_err(|error| ReadError::invalid(error.to_string()))?;
        }
        Record::Event(_) => {
            if matches!(
                options.view,
                View::Dialogue | View::Overview | View::Tree | View::Time | View::Live
            ) {
                return Ok(None);
            }
            if options.view == View::Changes && facts.cards.is_empty() {
                return Ok(None);
            }
        }
        Record::Document(document) => {
            document_view(options.view, &document.reference)?;
        }
        Record::TextFragment(_) => {
            return Err(ReadError::invalid("text fragment records are import-only"));
        }
        Record::Authored(_) | Record::Annotation(_) => {
            if !options.annotations() {
                return Ok(None);
            }
        }
        Record::Manifest(_)
        | Record::Session(_)
        | Record::Link(_)
        | Record::Vector(_)
        | Record::Blob(_) => {}
    }
    Ok(Some(record))
}

impl View {
    /// The index groups extension blocks together. Only the stored provider
    /// fields can tell a citation from unrelated metadata.
    pub fn keeps_block(self, block: &Block) -> bool {
        self.block_kinds().contains(&block.kind())
            || (self == Self::Dialogue && provider_citations(block).next().is_some())
    }
}

/// ChatGPT records web pages, grouped pages and older URL citations.
/// Claude wraps the citations of each prose block in a citations array.
pub fn provider_citations(block: &Block) -> impl Iterator<Item = (Option<&str>, &str)> {
    use serde_json::Value;
    let entries = match block {
        Block::Other { type_name, data }
            if matches!(type_name.as_str(), "citations" | "content_references") =>
        {
            data.get("citations").unwrap_or(data).as_array()
        }
        _ => None,
    };
    entries
        .into_iter()
        .flatten()
        .flat_map(|entry| match entry.get("type").and_then(Value::as_str) {
            Some("grouped_webpages") => entry["items"].as_array().map_or(&[][..], Vec::as_slice),
            Some("client_defined_widget") => &[],
            _ => std::slice::from_ref(entry),
        })
        .filter_map(|page| {
            let fields = page
                .get("metadata")
                .or_else(|| page.get("source"))
                .filter(|v| v.is_object())
                .unwrap_or(page);
            let url = fields["url"]
                .as_str()
                .or_else(|| page["url"].as_str())
                .or_else(|| {
                    page.as_str()
                        .filter(|url| url.starts_with("https://") || url.starts_with("http://"))
                })
                .filter(|url| !url.is_empty())?;
            let title = fields["title"]
                .as_str()
                .or_else(|| page["title"].as_str())
                .or_else(|| fields["document_title"].as_str());
            Some((title, url))
        })
}
