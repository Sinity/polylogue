//! Reference links in authored Markdown. CommonMark owns the text grammar;
//! the reference parser owns which destinations name archive records.
use crate::{Reference, ReferenceError, annotation::LinkRole};
use pulldown_cmark::{Event, Options, Parser, Tag, TagEnd};
use std::collections::HashMap;
mod markers;
pub use markers::{MarkerLine, marker_lines};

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
    #[error("line {line} of the working copy: {problem}")]
    WorkingCopy { line: usize, problem: String },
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
    /// `source` starting at byte `start`. The label of a link opens and
    /// closes no quote.
    fn push(&mut self, text: &str, source: &str, start: usize, label: bool) {
        if self.complete {
            return;
        }
        if label {
            if self.closing.is_some() {
                self.text.push_str(text);
            }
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
                    let written = &source[range.clone()];
                    note.quote.push(&text, written, range.start, link_depth > 0);
                }
            }
            Event::SoftBreak | Event::HardBreak if code_blocks == 0 && images == 0 => {
                if let Some(note) = footnotes.last_mut() {
                    note.quote.push("\n", "", range.start, false);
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

/// A page as one Markdown file: the header names the page and the exact
/// record revision it was read at, and each slot is a comment naming its
/// exact revision followed by what it shows. The same printer writes it and
/// the same parser reads it back, so a file read out and checked in
/// unchanged writes nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkingCopy {
    pub page: String,
    pub title: String,
    /// The exact page record the file was read at, `page:ROOT@REV`.
    pub record: String,
    pub blocks: Vec<Block>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// The exact slot revision, `ROOT@REV`; none for text written without
    /// a slot comment.
    pub slot: Option<String>,
    pub body: BlockBody,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockBody {
    Heading {
        level: u8,
        text: String,
    },
    /// Authored text shown by the slot: the exact annotation revision it
    /// was read at, words written for the reader, and the text.
    Text {
        annotation: String,
        label: String,
        text: String,
    },
    /// The quote is editable only by narrowing its original source.
    Excerpt {
        source: String,
        text: String,
    },
    /// What the slot shows for reading only (a card, query
    /// rows); edits to it are not checked in.
    Generated {
        label: String,
        text: String,
    },
    /// Text with no slot comment.
    New {
        text: String,
    },
}

const GENERATED: &str = "<!-- generated: not checked in -->";
const GENERATED_END: &str = "<!-- /generated -->";

fn one_line(text: &str) -> String {
    text.replace(['\n', '\r'], " ")
}

/// Prints a working copy.
pub fn print_working_copy(copy: &WorkingCopy) -> String {
    let mut out = format!(
        "---\npage: {}\ntitle: {}\nrecord: {}\n---\n",
        one_line(&copy.page),
        one_line(&copy.title),
        one_line(&copy.record)
    );
    for block in &copy.blocks {
        out.push('\n');
        out.push_str(&print_block(block));
    }
    out
}

/// One block of a working copy, as [`print_working_copy`] prints it after
/// a blank line.
pub fn print_block(block: &Block) -> String {
    let mut out = String::new();
    {
        let slot = block.slot.as_deref().map(one_line);
        match &block.body {
            BlockBody::Heading { level, text } => {
                if let Some(slot) = &slot {
                    out.push_str(&format!("<!-- slot {slot} heading -->\n"));
                }
                out.push_str(&format!(
                    "{} {}\n",
                    "#".repeat(usize::from((*level).clamp(1, 6))),
                    one_line(text)
                ));
            }
            BlockBody::Text {
                annotation,
                label,
                text,
            } => {
                if let Some(slot) = &slot {
                    out.push_str(&format!(
                        "<!-- slot {slot} text {} {} -->\n",
                        one_line(annotation),
                        one_line(label).replace("--", "- -")
                    ));
                }
                out.push_str(text.trim_end());
                out.push('\n');
            }
            BlockBody::Excerpt { text, source } => {
                if let Some(slot) = &slot {
                    out.push_str(&format!("<!-- slot {slot} excerpt -->\n"));
                }
                for line in text.split('\n') {
                    out.push_str("> ");
                    out.push_str(line);
                    out.push('\n');
                }
                out.push_str(&one_line(source));
                out.push('\n');
            }
            BlockBody::Generated { label, text } => {
                if let Some(slot) = &slot {
                    out.push_str(&format!(
                        "<!-- slot {slot} generated {} -->\n",
                        one_line(label).replace("--", "- -")
                    ));
                }
                out.push_str(GENERATED);
                out.push('\n');
                if !text.trim_end().is_empty() {
                    out.push_str(text.trim_end());
                    out.push('\n');
                }
                out.push_str(GENERATED_END);
                out.push('\n');
            }
            BlockBody::New { text } => {
                out.push_str(text.trim_end());
                out.push('\n');
            }
        }
    }
    out
}

/// Reads a working copy. A slot comment counts only at the start of a line
/// outside a fenced block; everything up to the next slot comment belongs
/// to its slot, so a paragraph added under a note is part of that note.
pub fn parse_working_copy(source: &str) -> Result<WorkingCopy, TextError> {
    let error = |line: usize, problem: &str| TextError::WorkingCopy {
        line,
        problem: problem.into(),
    };
    let lines: Vec<&str> = source.lines().collect();
    if lines.first().map(|line| line.trim_end()) != Some("---") {
        return Err(error(1, "a working copy starts with a `---` header"));
    }
    let mut header = HashMap::new();
    let mut at = 1;
    loop {
        let Some(line) = lines.get(at) else {
            return Err(error(at + 1, "the header is never closed with `---`"));
        };
        at += 1;
        if line.trim_end() == "---" {
            break;
        }
        if line.starts_with('#') {
            continue;
        }
        let (key, value) = line
            .split_once(':')
            .ok_or_else(|| error(at, "a header line is `key: value`"))?;
        let key = key.trim();
        if !["page", "title", "record"].contains(&key) {
            return Err(error(
                at,
                &format!("unknown header key {key:?}; the keys are page, title and record"),
            ));
        }
        header.insert(key.to_owned(), value.trim().to_owned());
    }
    let take = |key: &str| {
        header
            .get(key)
            .cloned()
            .ok_or_else(|| error(1, &format!("the header has no {key}")))
    };
    let copy = WorkingCopy {
        page: take("page")?,
        title: take("title")?,
        record: take("record")?,
        blocks: parse_blocks(&lines, at)?,
    };
    Ok(copy)
}

/// The same body grammar for standalone notes and Page working copies.
pub fn parse_note_blocks(source: &str) -> Result<Vec<Block>, TextError> {
    parse_blocks(&source.lines().collect::<Vec<_>>(), 0)
}

fn parse_blocks(lines: &[&str], at: usize) -> Result<Vec<Block>, TextError> {
    let mut blocks = Vec::new();
    let error = |line: usize, problem: &str| TextError::WorkingCopy {
        line,
        problem: problem.into(),
    };
    // Each part: the slot comment's line and words (none before the first
    // comment) and the lines under it.
    type SlotComment = Option<(usize, Vec<String>)>;
    let mut parts: Vec<(SlotComment, Vec<&str>)> = vec![(None, Vec::new())];
    // Use the same CommonMark boundaries as link extraction. A shorter
    // fence or a line with an info string cannot close a code sample.
    let body = lines[at..].join("\n");
    let mut comments = Parser::new_ext(&body, Options::ENABLE_FOOTNOTES)
        .into_offset_iter()
        .filter_map(|(event, range)| matches!(event, Event::Html(_)).then_some(range.start))
        .peekable();
    let mut offset = 0;
    let mut generated = false;
    for (index, line) in lines.iter().enumerate().skip(at) {
        let start = offset;
        offset += line.len() + 1;
        while comments.next_if(|pos| *pos < start).is_some() {}
        if generated {
            generated = *line != GENERATED_END;
        } else if comments.next_if_eq(&start).is_some()
            && let Some(words) = line
                .strip_prefix("<!-- slot ")
                .and_then(|rest| rest.trim_end().strip_suffix("-->"))
        {
            generated = words.split_whitespace().nth(1) == Some("generated");
            parts.push((
                Some((
                    index + 1,
                    words.split_whitespace().map(str::to_owned).collect(),
                )),
                Vec::new(),
            ));
            continue;
        }
        parts.last_mut().expect("one part").1.push(line);
    }
    for (comment, body) in parts {
        let text = body.join("\n").trim_matches('\n').trim_end().to_owned();
        let Some((line, words)) = comment else {
            blocks.extend(markdown_blocks(&text));
            continue;
        };
        let slot = words
            .first()
            .cloned()
            .ok_or_else(|| error(line, "a slot comment names its slot"))?;
        let form = words.get(1).map(String::as_str);
        let rest = |from: usize| words.get(from..).unwrap_or_default().join(" ");
        let body = match form {
            Some("heading") => {
                let mut lines = text.lines();
                let heading = lines.next().unwrap_or_default();
                let level = heading.chars().take_while(|c| *c == '#').count();
                if level == 0 || level > 6 {
                    return Err(error(line, "a heading slot holds one `#` line"));
                }
                let after = lines.collect::<Vec<_>>().join("\n");
                blocks.push(Block {
                    slot: Some(slot),
                    body: BlockBody::Heading {
                        level: level as u8,
                        text: heading[level..].trim().to_owned(),
                    },
                });
                let after = after.trim_matches('\n').trim_end();
                blocks.extend(markdown_blocks(after));
                continue;
            }
            Some("text") => BlockBody::Text {
                annotation: words
                    .get(2)
                    .cloned()
                    .ok_or_else(|| error(line, "a text slot names its annotation revision"))?,
                label: rest(3),
                text,
            },
            Some("excerpt") => {
                let mut lines = text.lines();
                let source = lines
                    .next_back()
                    .filter(|s| s.starts_with("— "))
                    .ok_or_else(|| error(line, "keep the excerpt source line"))?;
                BlockBody::Excerpt {
                    source: source.to_owned(),
                    text: lines
                        .map(|s| {
                            s.strip_prefix("> ")
                                .or_else(|| s.strip_prefix('>'))
                                .ok_or_else(|| error(line, "keep the excerpt as a quote"))
                        })
                        .collect::<Result<Vec<_>, _>>()?
                        .join("\n"),
                }
            }
            Some("generated") => BlockBody::Generated {
                label: rest(2),
                text: text
                    .strip_prefix(GENERATED)
                    .and_then(|inner| inner.trim_end().strip_suffix(GENERATED_END))
                    .map(|inner| inner.trim_matches('\n').to_owned())
                    .ok_or_else(|| error(line, "a generated slot keeps its generated region"))?,
            },
            _ => {
                return Err(error(
                    line,
                    "a slot comment says heading, text, excerpt or generated after the slot",
                ));
            }
        };
        blocks.push(Block {
            slot: Some(slot),
            body,
        });
    }
    Ok(blocks)
}

/// Split only unmarked material. An existing note may contain any number
/// of paragraphs, headings and code samples.
pub fn markdown_blocks(source: &str) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut depth = 0;
    for (event, range) in Parser::new_ext(source, Options::ENABLE_FOOTNOTES).into_offset_iter() {
        if matches!(event, Event::End(_)) {
            depth -= 1;
            continue;
        }
        let top = depth == 0;
        if matches!(event, Event::Start(_)) {
            depth += 1;
        }
        if !top {
            continue;
        }
        let raw = source[range].trim_end();
        if raw.is_empty() {
            continue;
        }
        let body = match event {
            Event::Start(Tag::Heading { level, .. }) => BlockBody::Heading {
                level: level as u8,
                text: raw
                    .lines()
                    .next()
                    .unwrap_or_default()
                    .trim_start_matches('#')
                    .trim()
                    .to_owned(),
            },
            Event::Start(Tag::FootnoteDefinition(label)) => {
                let mut attached = false;
                for Block { body, .. } in &mut blocks {
                    if let BlockBody::New { text } = body
                        && text.contains(&format!("[^{label}]"))
                    {
                        text.push_str("\n\n");
                        text.push_str(raw);
                        attached = true;
                    }
                }
                if attached {
                    continue;
                }
                BlockBody::New { text: raw.into() }
            }
            _ => BlockBody::New { text: raw.into() },
        };
        blocks.push(Block { slot: None, body });
    }
    blocks
}

/// Normalize a file stem or wiki title to a Page name.
pub fn page_name(title: &str) -> String {
    title
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join("-")
}

/// Rewrite wiki links in prose only. CommonMark keeps literal brackets in
/// inline code, fenced examples and link destinations out of these ranges.
pub fn wiki_links(source: &str) -> String {
    let mut text = source.to_owned();
    let mut prose: Vec<std::ops::Range<usize>> = Vec::new();
    let mut literal = 0;
    for (event, range) in Parser::new_ext(source, Options::ENABLE_FOOTNOTES).into_offset_iter() {
        match event {
            Event::Start(Tag::CodeBlock(_) | Tag::Link { .. } | Tag::Image { .. }) => literal += 1,
            Event::End(TagEnd::CodeBlock | TagEnd::Link | TagEnd::Image) => literal -= 1,
            Event::Text(_) if literal == 0 => {
                if let Some(last) = prose.last_mut()
                    && last.end == range.start
                {
                    last.end = range.end;
                } else {
                    prose.push(range);
                }
            }
            _ => {}
        }
    }
    for range in prose.into_iter().rev() {
        let mut rest = &source[range.clone()];
        let mut out = String::new();
        while let Some((before, after)) = rest.split_once("[[")
            && let Some((target, tail)) = after.split_once("]]")
        {
            out.push_str(before);
            let (name, label) = target.split_once('|').unwrap_or((target, target));
            let name = page_name(name);
            if name.is_empty() || before.ends_with('\\') {
                out.push_str(&format!("[[{target}]]"));
            } else {
                out.push_str(&format!("[{label}](page:{name})"));
            }
            rest = tail;
        }
        out.push_str(rest);
        text.replace_range(range, &out);
    }
    text
}

#[cfg(test)]
mod tests;

/// Rewrite inline Markdown destinations only. An image or code example
/// containing the same file name is literal text.
pub fn imported_links(source: &str, resolve: impl Fn(&str) -> Option<String>) -> String {
    let mut edits = Vec::new();
    for (event, range) in Parser::new_ext(source, Options::ENABLE_FOOTNOTES).into_offset_iter() {
        if let Event::Start(Tag::Link {
            dest_url,
            link_type: pulldown_cmark::LinkType::Inline,
            ..
        }) = event
            && let Some(target) = resolve(&dest_url)
            && let Some(index) = source[range.clone()].rfind(dest_url.as_ref())
        {
            let at = range.start + index;
            edits.push((at..at + dest_url.len(), target));
        }
    }
    let mut result = source.to_owned();
    for (range, target) in edits.into_iter().rev() {
        result.replace_range(range, &target);
    }
    result
}

/// One footnote's definition as it is written.
struct Definition {
    label: String,
    range: std::ops::Range<usize>,
    places: Vec<Reference>,
    quote: Option<String>,
    /// Whether it stands by itself and every link in it is a reference.
    plain: bool,
}

fn definitions(source: &str) -> Vec<Definition> {
    let mut open: Vec<(Definition, QuotedText)> = Vec::new();
    let mut done = Vec::new();
    let mut labels = 0usize;
    for (event, range) in Parser::new_ext(source, Options::ENABLE_FOOTNOTES).into_offset_iter() {
        match event {
            Event::Start(Tag::FootnoteDefinition(label)) => {
                let plain = open.is_empty();
                for (around, _) in &mut open {
                    around.plain = false;
                }
                let definition = Definition {
                    label: label.into_string(),
                    range,
                    places: Vec::new(),
                    quote: None,
                    plain,
                };
                open.push((definition, QuotedText::default()));
            }
            Event::End(TagEnd::FootnoteDefinition) => {
                let (mut definition, quote) = open.pop().expect("balanced CommonMark footnotes");
                definition.quote = quote.finish().ok().flatten();
                done.push(definition);
            }
            Event::Start(Tag::Link { dest_url, .. }) => {
                labels += 1;
                if let Some((definition, _)) = open.last_mut() {
                    match destination(&dest_url) {
                        Ok(Some(place)) => definition.places.push(place),
                        _ => definition.plain = false,
                    }
                }
            }
            Event::End(TagEnd::Link) => labels -= 1,
            Event::Text(text) | Event::Code(text) => {
                if let Some((_, quote)) = open.last_mut() {
                    quote.push(&text, &source[range.clone()], range.start, labels > 0);
                }
            }
            Event::SoftBreak | Event::HardBreak => {
                if let Some((_, quote)) = open.last_mut() {
                    quote.push("\n", "", range.start, false);
                }
            }
            _ => {}
        }
    }
    done
}

/// Every place the footnotes cite, in text order, each with its footnote's
/// quotation.
pub fn cited_places(source: &str) -> Vec<(Reference, Option<String>)> {
    definitions(source)
        .into_iter()
        .flat_map(|note| {
            let quote = note.quote;
            note.places
                .into_iter()
                .map(move |place| (place, quote.clone()))
        })
        .collect()
}

/// Each footnote that only cites places `shown` knows, as links to where they
/// are shown (`[N](TARGET)`), with its definition left out. `shown` is asked
/// with the footnote's quotation. A footnote that cites anything else stays as
/// it was written.
pub fn shown_citations(
    source: &str,
    shown: impl Fn(&Reference, Option<&str>) -> Option<(usize, String)>,
) -> String {
    let mut markers = HashMap::new();
    let mut gone = Vec::new();
    for note in definitions(source) {
        if !note.plain || note.places.is_empty() {
            continue;
        }
        let links: Option<String> = note
            .places
            .iter()
            .map(|place| {
                shown(place, note.quote.as_deref())
                    .map(|(number, target)| format!("[{number}]({target})"))
            })
            .collect();
        if let Some(links) = links {
            markers.insert(note.label, links);
            gone.push(note.range);
        }
    }
    let mut edits: Vec<_> = Parser::new_ext(source, Options::ENABLE_FOOTNOTES)
        .into_offset_iter()
        .filter_map(|(event, range)| match event {
            Event::FootnoteReference(label) => Some((range, markers.get(label.as_ref())?.clone())),
            _ => None,
        })
        .filter(|(range, _)| {
            !gone
                .iter()
                .any(|gone| gone.start <= range.start && range.end <= gone.end)
        })
        .collect();
    edits.extend(gone.iter().map(|gone| (gone.clone(), String::new())));
    edits.sort_by_key(|(range, _)| range.start);
    let mut text = source.to_owned();
    for (range, with) in edits.into_iter().rev() {
        text.replace_range(range, &with);
    }
    text
}

/// The words of the first paragraph, heading or list item, without its
/// marks: a name for a text in a list. Empty for a text without any.
pub fn first_words(source: &str) -> String {
    let mut words = String::new();
    for event in Parser::new_ext(source, Options::ENABLE_FOOTNOTES) {
        match event {
            Event::Text(text) | Event::Code(text) => words.push_str(&text),
            Event::SoftBreak | Event::HardBreak => words.push(' '),
            Event::End(
                TagEnd::Paragraph | TagEnd::Heading(_) | TagEnd::Item | TagEnd::CodeBlock,
            ) if !words.trim().is_empty() => break,
            _ => {}
        }
    }
    words.trim().to_owned()
}
