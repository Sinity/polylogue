//! A page's slots as terminal text and Markdown, in the linear layout. A
//! text slot prints its Markdown as written, since page text is authored
//! Markdown; captured text an excerpt quotes is escaped like every archived
//! text. Each slot ends with the line that names it, which `withdraw` takes.
use super::*;
use polylogue_model::annotation::TargetState;
use polylogue_model::annotation::values::SlotMode;
use polylogue_model::read::Citation;

/// Preserve whitespace outside the changed words and bound work linearly even
/// when an entire passage was replaced.
pub(crate) fn tracked_change(before: &str, after: &str) -> String {
    let words = |s: &str| s.split_whitespace().count();
    let prefix = before
        .split_whitespace()
        .zip(after.split_whitespace())
        .take_while(|(a, b)| a == b)
        .count();
    let suffix = before
        .split_whitespace()
        .rev()
        .zip(after.split_whitespace().rev())
        .take_while(|(a, b)| a == b)
        .count()
        .min(words(before).min(words(after)) - prefix);
    fn bounds(s: &str, prefix: usize, suffix: usize) -> (usize, usize) {
        let start = s
            .split_whitespace()
            .nth(prefix)
            .map_or(s.len(), |word| word.as_ptr() as usize - s.as_ptr() as usize);
        let end = s.split_whitespace().rev().nth(suffix).map_or(0, |word| {
            word.as_ptr() as usize - s.as_ptr() as usize + word.len()
        });
        (start, end.max(start))
    }
    let (i, j) = bounds(before, prefix, suffix);
    let (a, b) = bounds(after, prefix, suffix);
    if i == j && a == b {
        return format!("[-{before}-]{{+{after}+}}");
    }
    format!(
        "{}[-{}-]{{+{}+}}{}",
        &after[..a],
        &before[i..j],
        &after[a..b],
        &after[b..]
    )
}

/// The text a text slot shows: a proposal over an accepted text as the change
/// it makes. `None` above the pieces of a slot cut along its text.
pub(crate) fn slot_text<'a>(
    text: &'a str,
    review: Option<PageReview>,
    accepted: Option<&AcceptedText>,
) -> Option<std::borrow::Cow<'a, str>> {
    match accepted.filter(|_| review != Some(PageReview::Rejected)) {
        Some(prior) => (!text.is_empty() || !prior.text.is_empty())
            .then(|| tracked_change(&prior.text, text).into()),
        None => (!text.is_empty()).then_some(text.into()),
    }
}

/// Whether this is a line of a study's outline, which no one placed: the
/// record stands for itself, and a heading for the study.
fn is_outline_line(slot: &SlotItem) -> bool {
    match &slot.shows {
        SlotContent::Text { annotation, .. } => *annotation == slot.slot,
        SlotContent::Heading { .. } => slot.slot.starts_with("study:"),
        _ => false,
    }
}

/// The slot's own line: its annotation, who placed it, and what the linear
/// layout does not draw (a fixed revision, its place on the board).
fn slot_line(slot: &SlotItem) -> String {
    let mut line = format!("slot {} · placed by {}", slot.slot, slot.author);
    if slot.mode == SlotMode::Fixed {
        line.push_str(" · fixed");
    }
    if let Some(form) = slot.form {
        line.push_str(&format!(" · as {}", form.as_str()));
    }
    let place: Vec<String> = [
        ("x", &slot.x),
        ("y", &slot.y),
        ("w", &slot.w),
        ("h", &slot.h),
    ]
    .into_iter()
    .filter_map(|(name, value)| value.as_ref().map(|value| format!("{name}={value}")))
    .collect();
    if !place.is_empty() {
        line.push_str(&format!(" · board {}", place.join(" ")));
    }
    line
}

/// How a target that cannot be shown stands, in words.
pub(crate) fn absent_text(state: TargetState) -> &'static str {
    match state {
        TargetState::Waiting => "? waiting: not stored yet",
        TargetState::Withdrawn => "withdrawn",
        TargetState::Missing => "✗ not shown",
        TargetState::Changed => "≠ source changed",
        TargetState::Current => "✓",
        TargetState::Outside => "○ outside, not checked",
    }
}

/// The line of a slot whose target cannot be shown.
pub(crate) fn absent_line(reference: &str, state: TargetState, reason: Option<&str>) -> String {
    let mut line = format!("{reference} · {}", absent_text(state));
    if let Some(reason) = reason {
        line.push_str(&format!(": {reason}"));
    }
    line
}

/// The line under an excerpt: who wrote the quoted text, where and when,
/// its reference, and whether the source still reads as quoted.
pub(crate) fn source_line(
    author: &ValueState<String>,
    session: Option<&str>,
    time: &TimeValue,
    reference: &str,
    state: TargetState,
    zone: &jiff::tz::TimeZone,
) -> String {
    let mut parts = vec![value_text(author)];
    parts.extend(session.map(str::to_owned));
    parts.push(time.at.map_or_else(
        || "time unknown".into(),
        |at| polylogue_model::local_minute(at, zone),
    ));
    format!(
        "— {} · {reference} · {}",
        parts.join(", "),
        absent_text(state)
    )
}

/// The lines under a text slot that show each citation's source and how it
/// stands: the cited words, the words now when they changed, and the parser
/// versions when the source was re-parsed.
pub(crate) fn citation_lines(citations: &[Citation]) -> Vec<String> {
    let mut lines = Vec::new();
    for (number, citation) in citations.iter().enumerate() {
        let mut line = format!(
            "[{}] {} · {}",
            number + 1,
            citation.reference,
            absent_text(citation.state)
        );
        if let Some(reason) = &citation.reason {
            line.push_str(&format!(": {reason}"));
        }
        lines.push(line);
        if let Some(quote) = &citation.quote {
            lines.push(format!("  cited: {}", quote.replace('\n', " ")));
        }
        if let Some(now) = &citation.now {
            lines.push(format!("  now: {}", now.replace('\n', " ")));
        }
        if let Some(now) = &citation.read_under {
            lines.push(format!(
                "  re-parsed: cited under {}, read under {now}",
                citation
                    .cited_under
                    .as_deref()
                    .unwrap_or("an unrecorded version")
            ));
        }
    }
    lines
}

/// What else a statement records: a decision's alternatives and what would
/// reverse it, what supports the whole statement, and its relations.
pub(crate) fn fact_lines(facts: &StatementFacts) -> Vec<String> {
    let mut lines = Vec::new();
    for (name, values) in [
        ("instead of", &facts.alternatives),
        ("constraint", &facts.constraints),
    ] {
        lines.extend(values.iter().map(|value| format!("{name}: {value}")));
    }
    lines.extend(
        facts
            .reverse_if
            .iter()
            .map(|reason| format!("reversed if: {reason}")),
    );
    lines.extend(facts.evidence.iter().map(|source| {
        format!(
            "evidence: {} · {}",
            source.reference,
            absent_text(source.state)
        )
    }));
    lines.extend(
        facts
            .relations
            .iter()
            .map(|relation| format!("{} {}", relation.role.as_str(), relation.reference)),
    );
    lines
}

/// One cell of a query slot's table as text on one line.
pub(crate) fn cell_text(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => String::new(),
        serde_json::Value::String(text) => text.replace('\n', " "),
        other => other.to_string(),
    }
}

pub(crate) fn query_label(evaluation: &SlotQueryEvaluation) -> &'static str {
    match evaluation {
        SlotQueryEvaluation::Live { .. } => "Live query",
        SlotQueryEvaluation::Saved { .. } => "Saved result",
    }
}

pub(crate) fn query_action(evaluation: &SlotQueryEvaluation) -> &'static str {
    match evaluation {
        SlotQueryEvaluation::Live { .. } => "Run a fresh search using your context",
        SlotQueryEvaluation::Saved { .. } => "Open saved result",
    }
}

pub(crate) fn preview_omission(evaluation: &SlotQueryEvaluation) -> &'static str {
    match evaluation {
        SlotQueryEvaluation::Live { .. } => "The preview leaves out more rows.",
        SlotQueryEvaluation::Saved { .. } => "The preview leaves out more saved rows.",
    }
}

impl<W: Write> Encoder<'_, W> {
    pub(super) fn slot(&mut self, item: &ReadItem, slot: &SlotItem) -> io::Result<()> {
        if self.working_copy {
            return self.working_copy_block(item, slot);
        }
        self.slot_shows(item, slot)?;
        if !is_outline_line(slot) {
            self.line(&slot_line(slot))?;
        }
        writeln!(self.out)
    }

    /// One slot of a page's working copy, printed by the one working-copy
    /// printer: headings and authored text as written, anything else as a
    /// generated region that check-in ignores.
    fn working_copy_block(&mut self, item: &ReadItem, slot: &SlotItem) -> io::Result<()> {
        use polylogue_model::markdown::{Block, BlockBody, print_block};
        let body = match &slot.shows {
            SlotContent::Heading { text, level } => BlockBody::Heading {
                level: *level,
                text: text.clone(),
            },
            SlotContent::Text {
                annotation,
                annotation_kind,
                author,
                text,
                ..
            } => BlockBody::Text {
                annotation: annotation.clone(),
                label: format!("· {annotation_kind} · by {author}"),
                text: text.clone(),
            },
            SlotContent::Excerpt {
                text,
                state: state @ polylogue_model::annotation::TargetState::Current,
                author,
                session,
                time,
            } => BlockBody::Excerpt {
                text: text.clone(),
                source: source_line(
                    author,
                    session.as_deref(),
                    time,
                    &item.source.reference,
                    *state,
                    &self.zone,
                ),
            },
            other => {
                let mut shown = Encoder::fragment(
                    Format::Markdown,
                    self.options,
                    self.zone.clone(),
                    Vec::new(),
                );
                shown.slot_shows(item, slot)?;
                BlockBody::Generated {
                    label: slot_content_kind(other).into(),
                    text: String::from_utf8_lossy(&shown.out).trim_end().to_owned(),
                }
            }
        };
        let block = Block {
            slot: Some(
                slot.revision
                    .clone()
                    .unwrap_or_else(|| slot.slot.trim_start_matches("annotation:").to_owned()),
            ),
            body,
        };
        write!(self.out, "\n{}", print_block(&block))
    }

    fn slot_shows(&mut self, item: &ReadItem, slot: &SlotItem) -> io::Result<()> {
        let md = self.format == Format::Markdown;
        if let Some(caption) = &slot.caption {
            self.line(caption)?;
        }
        match &slot.shows {
            SlotContent::Heading { text, level } => {
                let marks = "#".repeat(usize::from(*level).clamp(1, 6));
                let text = if md {
                    markdown_escape(text)
                } else {
                    terminal::escape(text)
                };
                writeln!(self.out, "{marks} {}", text.replace('\n', " "))?;
            }
            SlotContent::Text {
                annotation,
                annotation_kind,
                author,
                text,
                citations,
                review,
                accepted,
                facts,
            } => {
                if let Some(state) = review {
                    self.line(state.label())?;
                    if *state == polylogue_model::read::PageReview::Rejected {
                        return self.line(&crate::commands::shell_line([
                            &annotation.to_string(),
                            "read",
                        ]));
                    }
                    if *state != polylogue_model::read::PageReview::Accepted {
                        let name = annotation.to_string();
                        for action in [&["judge", "accept"][..], &["judge", "reject"], &["edit"]] {
                            self.line(&crate::commands::shell_line(
                                std::iter::once(name.as_str()).chain(action.iter().copied()),
                            ))?;
                        }
                    }
                }
                if let Some(prior) = accepted {
                    self.line(&format!("Accepted text · {}", prior.annotation))?;
                }
                match slot_text(text, *review, accepted.as_deref()) {
                    Some(text) if accepted.is_some() => self.line(&text)?,
                    Some(text) => writeln!(self.out, "{}", terminal::escape(&text))?,
                    None => {}
                }
                self.line(&format!("— {annotation_kind} by {author} · {annotation}"))?;
                for line in citation_lines(citations) {
                    self.line(&line)?;
                }
                for line in facts.iter().flat_map(|facts| fact_lines(facts)) {
                    self.line(&line)?;
                }
            }
            SlotContent::Excerpt {
                text,
                author,
                session,
                time,
                state,
            } => {
                for line in text.split('\n').filter(|_| !text.is_empty()) {
                    let line = if md {
                        markdown_escape(line)
                    } else {
                        terminal::escape(line)
                    };
                    writeln!(self.out, "> {line}")?;
                }
                let source = source_line(
                    author,
                    session.as_deref(),
                    time,
                    &item.source.reference,
                    *state,
                    &self.zone,
                );
                self.line(&source)?;
            }
            SlotContent::Card { card } => {
                self.card(card)?;
                self.line(&format!("shows {}", item.source.reference))?;
            }
            SlotContent::Query {
                query,
                evaluation,
                table,
                open,
            } => {
                self.line(&format!("{}: {query}", query_label(evaluation)))?;
                match table {
                    ValueState::Value { value: table } => {
                        let has_ref = table.rows.iter().any(|row| row.reference.is_some());
                        let row = |cells: Vec<String>| {
                            let cells: Vec<String> = cells
                                .into_iter()
                                .map(|cell| {
                                    let cell = cell.replace('|', "\\|");
                                    if md {
                                        markdown_escape(&cell)
                                    } else {
                                        terminal::escape(&cell)
                                    }
                                })
                                .collect();
                            format!("| {} |", cells.join(" | "))
                        };
                        if table.rows.is_empty() && !table.more && table.incomplete.is_empty() {
                            self.line("No rows.")?;
                        } else if !table.rows.is_empty() {
                            let mut columns = table.columns.clone();
                            if has_ref {
                                columns.push("Reference".into());
                            }
                            writeln!(self.out, "{}", row(columns.clone()))?;
                            writeln!(self.out, "|{}", " --- |".repeat(columns.len().max(1)))?;
                            for shown in &table.rows {
                                let mut cells: Vec<_> = shown.cells.iter().map(cell_text).collect();
                                if has_ref {
                                    cells.push(
                                        shown
                                            .reference
                                            .as_ref()
                                            .map_or_else(String::new, ToString::to_string),
                                    );
                                }
                                writeln!(self.out, "{}", row(cells))?;
                            }
                        }
                        if table.more {
                            self.line(preview_omission(evaluation))?;
                        }
                        for note in table.notes.iter().chain(&table.incomplete) {
                            self.line(note)?;
                        }
                    }
                    ValueState::Error { reason } | ValueState::Unavailable { reason } => {
                        self.line(&format!("Preview unavailable: {reason}"))?;
                    }
                    _ => self.line("The preview has no answer.")?,
                }
                if self.options.commands.is_some() {
                    self.line(&format!(
                        "{}: {}",
                        query_action(evaluation),
                        self.call_text(open)?
                    ))?;
                }
            }
            SlotContent::Absent { state, reason } => {
                self.line(&absent_line(
                    &item.source.reference,
                    *state,
                    reason.as_deref(),
                ))?;
            }
            SlotContent::Unsupported { reason } => {
                self.line(&format!("Unsupported slot: {reason}"))?;
            }
        }
        Ok(())
    }
}

pub(crate) fn slot_content_kind(shows: &SlotContent) -> &'static str {
    match shows {
        SlotContent::Heading { .. } => "heading",
        SlotContent::Text { .. } => "text",
        SlotContent::Excerpt { .. } => "excerpt",
        SlotContent::Card { .. } => "card",
        SlotContent::Query { .. } => "query",
        SlotContent::Absent { .. } => "absent",
        SlotContent::Unsupported { .. } => "unsupported",
    }
}

#[cfg(test)]
mod tests;
