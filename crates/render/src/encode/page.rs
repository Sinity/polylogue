//! A page's slots as terminal text and Markdown, in the linear layout. A
//! text slot prints its Markdown as written, since page text is authored
//! Markdown; captured text an excerpt quotes is escaped like every archived
//! text. Each slot ends with the line that names it, which `withdraw` takes.
use super::*;
use polylogue_model::annotation::TargetState;
use polylogue_model::annotation::values::SlotMode;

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

/// One cell of a query slot's table as text on one line.
pub(crate) fn cell_text(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => String::new(),
        serde_json::Value::String(text) => text.replace('\n', " "),
        other => other.to_string(),
    }
}

impl<W: Write> Encoder<'_, W> {
    pub(super) fn slot(&mut self, item: &ReadItem, slot: &SlotItem) -> io::Result<()> {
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
            } => {
                writeln!(self.out, "{}", terminal::escape(text))?;
                self.line(&format!("— {annotation_kind} by {author} · {annotation}"))?;
            }
            SlotContent::Excerpt {
                text,
                author,
                session,
                time,
                state,
            } => {
                for line in text.split('\n') {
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
            SlotContent::Query { query, table } => {
                self.line(&format!("query: {query}"))?;
                match table {
                    ValueState::Value { value: table } if table.rows.is_empty() => {
                        self.line(&format!("no {} match now", table.unit))?;
                    }
                    ValueState::Value { value: table } => {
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
                        writeln!(self.out, "{}", row(table.columns.clone()))?;
                        writeln!(self.out, "|{}", " --- |".repeat(table.columns.len().max(1)))?;
                        for cells in &table.rows {
                            writeln!(self.out, "{}", row(cells.iter().map(cell_text).collect()))?;
                        }
                        if table.more {
                            self.line(&format!(
                                "… more {} match; list them all with the query",
                                table.unit
                            ))?;
                        }
                    }
                    ValueState::Error { reason } | ValueState::Unavailable { reason } => {
                        self.line(&format!("the query did not run: {reason}"))?;
                    }
                    _ => self.line("the query has no answer")?,
                }
            }
            SlotContent::Absent { state, reason } => {
                self.line(&absent_line(
                    &item.source.reference,
                    *state,
                    reason.as_deref(),
                ))?;
            }
        }
        self.line(&slot_line(slot))?;
        writeln!(self.out)
    }
}

#[cfg(test)]
mod tests;
