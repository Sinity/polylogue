//! Reference links in authored Markdown. CommonMark owns the text grammar;
//! the reference parser owns which destinations name archive records.
use crate::{Reference, ReferenceError, annotation::LinkRole};
use pulldown_cmark::{Event, Options, Parser, Tag, TagEnd};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextLink {
    pub role: LinkRole,
    pub reference: Reference,
    pub quotes: Vec<String>,
    pub form: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TextError {
    #[error("reference {written:?}: {error}")]
    Reference {
        written: String,
        #[source]
        error: ReferenceError,
    },
    #[error("unknown embed form {written:?}")]
    Form { written: String },
    #[error("{what} is not built")]
    NotBuilt { what: &'static str },
    #[error("the quote opened at byte {position} of the text is never closed")]
    UnclosedQuote { position: usize },
}

#[derive(Default)]
struct QuotedText {
    closing: Option<char>,
    /// Where the opening quote stands in the written text.
    opened_at: usize,
    text: String,
    complete: bool,
}
impl QuotedText {
    /// Takes the text of one event, which the written text holds at
    /// `source` starting at byte `start`.
    fn push(&mut self, text: &str, source: &str, start: usize) {
        if self.complete {
            return;
        }
        for ch in text.chars() {
            match self.closing {
                Some(end) if ch == end => {
                    self.complete = true;
                    break;
                }
                Some(_) => self.text.push(ch),
                None if ch == '"' || ch == '“' => {
                    self.closing = Some(if ch == '"' { '"' } else { '”' });
                    self.opened_at = start + source.find(ch).unwrap_or(0);
                }
                None => {}
            }
        }
    }
    /// The quote, `None` when there is none, an error when one never closes.
    fn finish(self) -> Result<Option<String>, TextError> {
        match (self.closing, self.complete) {
            (Some(_), false) => Err(TextError::UnclosedQuote {
                position: self.opened_at,
            }),
            (_, complete) => Ok(complete.then_some(self.text)),
        }
    }
}

#[derive(Default)]
struct Footnote {
    quote: QuotedText,
    // A definition may put its quote after its references.
    citations: Vec<usize>,
}

/// References in text order, with each role and reference occurring once.
pub fn links(source: &str) -> Result<Vec<TextLink>, TextError> {
    let mut output: Vec<TextLink> = Vec::new();
    let mut seen = HashMap::new();
    let mut footnotes: Vec<Footnote> = Vec::new();
    let mut images = 0usize;
    let mut link_depth = 0usize;
    let mut code_blocks = 0usize;
    for (event, range) in Parser::new_ext(source, Options::ENABLE_FOOTNOTES).into_offset_iter() {
        match event {
            Event::Start(Tag::CodeBlock(_)) => code_blocks += 1,
            Event::End(TagEnd::CodeBlock) => code_blocks -= 1,
            Event::Start(Tag::FootnoteDefinition(_)) => footnotes.push(Footnote::default()),
            Event::End(TagEnd::FootnoteDefinition) => {
                let note = footnotes.pop().expect("balanced CommonMark footnotes");
                if let Some(quote) = note.quote.finish()? {
                    for index in note.citations {
                        let citation = &mut output[index];
                        if matches!(citation.reference, Reference::Message(_)) {
                            return Err(TextError::NotBuilt {
                                what: "citing a message by quote",
                            });
                        }
                        citation.quotes.push(quote.clone());
                    }
                }
            }
            Event::Start(Tag::Image {
                dest_url, title, ..
            }) => {
                if code_blocks == 0
                    && images == 0
                    && let Some(reference) = destination(&dest_url)?
                {
                    let form = embed_form(&title)?;
                    if matches!(reference, Reference::Query { .. })
                        && matches!(form.as_deref(), Some("value" | "live value"))
                    {
                        return Err(TextError::NotBuilt {
                            what: "values kept in sentences",
                        });
                    }
                    append(
                        &mut output,
                        &mut seen,
                        TextLink {
                            role: LinkRole::Embeds,
                            reference,
                            quotes: Vec::new(),
                            form,
                        },
                    );
                }
                images += 1;
            }
            Event::End(TagEnd::Image) => images -= 1,
            Event::Start(Tag::Link { dest_url, .. }) if code_blocks == 0 && images == 0 => {
                link_depth += 1;
                if let Some(reference) = destination(&dest_url)? {
                    let role = if footnotes.is_empty() {
                        LinkRole::Mentions
                    } else {
                        if matches!(reference, Reference::Session(_)) {
                            return Err(TextError::NotBuilt {
                                what: "citing a session by quote",
                            });
                        }
                        LinkRole::Cites
                    };
                    let index = append(
                        &mut output,
                        &mut seen,
                        TextLink {
                            role,
                            reference,
                            quotes: Vec::new(),
                            form: None,
                        },
                    );
                    if let Some(note) = footnotes.last_mut() {
                        note.citations.push(index);
                    }
                }
            }
            Event::End(TagEnd::Link) if code_blocks == 0 && images == 0 => link_depth -= 1,
            Event::Text(text) | Event::Code(text) if code_blocks == 0 && images == 0 => {
                if let Some(note) = footnotes.last_mut() {
                    if link_depth == 0 {
                        note.quote.push(&text, &source[range.clone()], range.start);
                    } else if note.quote.closing.is_some() && !note.quote.complete {
                        note.quote.text.push_str(&text);
                    }
                }
            }
            Event::SoftBreak | Event::HardBreak if code_blocks == 0 && images == 0 => {
                if let Some(note) = footnotes.last_mut() {
                    note.quote.push("\n", "", range.start);
                }
            }
            _ => {}
        }
    }
    Ok(output)
}

fn append(
    output: &mut Vec<TextLink>,
    seen: &mut HashMap<(LinkRole, Reference), usize>,
    link: TextLink,
) -> usize {
    *seen
        .entry((link.role, link.reference.clone()))
        .or_insert_with(|| {
            let index = output.len();
            output.push(link);
            index
        })
}

fn destination(written: &str) -> Result<Option<Reference>, TextError> {
    let url = written.split_once(':').is_some_and(|(scheme, _)| {
        scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")
    });
    let parsed = if url {
        Reference::parse(&format!("url:{written}"))
    } else {
        Reference::parse(written)
    };
    match parsed {
        Ok(reference) => Ok(Some(reference)),
        Err(ReferenceError::NoKind(_) | ReferenceError::UnknownKind(_)) => Ok(None),
        Err(error) => Err(TextError::Reference {
            written: written.into(),
            error,
        }),
    }
}

fn embed_form(written: &str) -> Result<Option<String>, TextError> {
    let form = written.trim();
    if form.is_empty() {
        return Ok(None);
    }
    if crate::annotation::values::SlotForm::from_name(form).is_some() || form == "live value" {
        Ok(Some(form.into()))
    } else {
        Err(TextError::Form {
            written: written.into(),
        })
    }
}

#[cfg(test)]
mod tests;
