//! Fits a brief's sections into its budget.
//!
//! Every entry has forms from its shortest to its whole. Entries are
//! admitted on their shortest form, in order, into half the room, so a long
//! first passage cannot crowd out the rest. Then all of them grow one form
//! at a time, in order, and what growth leaves admits further entries. The
//! entry map says how many of each section are whole, shortened and left
//! out, with the line that reads them.

use super::{PreparedBrief, with_notices};
use polylogue_model::user::LeftOut;
use polylogue_model::{DeliveryEvent, Reason};
use polylogue_render::terminal::escape;
use polylogue_store::read::limit::ReadLimit;
use polylogue_store::{Reader, StoreError};
use std::fmt::Write as _;

pub(super) const MAP_HEADING: &str = "\nEntry map (whole / shortened / omitted):\n";
/// Bytes of a quoted passage in an entry's shortest form; each longer form
/// doubles them.
const SHORT_QUOTE: usize = 160;

/// One form of an entry.
#[derive(Default)]
pub(super) struct Shown {
    pub text: String,
    pub refs: Vec<String>,
    pub whole: bool,
    /// Reading more of the entry failed: it stays as it is.
    pub failed: bool,
}

/// What a section lists.
pub(super) trait Entry {
    /// The entry's form `level`: 0 is the shortest and reads nothing, a
    /// longer one may read the archive. `None` past the longest.
    fn form(&mut self, level: usize) -> Result<Option<Shown>, StoreError>;
}

/// Reads an entry in full; what it gives reads nothing further.
type Read<'a> = Box<dyn FnOnce() -> Result<Item<'static>, StoreError> + 'a>;

/// An entry of one plain line, with the facts and quoted passages under it.
/// The line and the facts are never cut.
#[derive(Default)]
pub(super) struct Item<'a> {
    pub line: String,
    pub refs: Vec<String>,
    pub facts: Vec<String>,
    pub quotes: Vec<Quote>,
    /// Reads the entry in full, once it is admitted on its line.
    pub read: Option<Read<'a>>,
    /// The level its quotes are shortest at.
    first: usize,
}

/// A passage as it was written, shown as data.
#[derive(Default)]
pub(super) struct Quote {
    /// Says what the passage is, when the entry's line does not.
    pub label: Option<String>,
    pub text: String,
    /// The line that reads all of it.
    pub pull: String,
    /// More of the passage exists than `text` holds.
    pub more: bool,
    /// What the passage cites, listed once it is shown whole.
    pub refs: Vec<String>,
}

impl<'a> Item<'a> {
    pub fn new(line: String, refs: Vec<String>) -> Self {
        Self {
            line,
            refs,
            ..Self::default()
        }
    }

    pub fn quoting(mut self, quote: Quote) -> Self {
        self.quotes.push(quote);
        self
    }

    pub fn reading(
        mut self,
        read: impl FnOnce() -> Result<Item<'static>, StoreError> + 'a,
    ) -> Self {
        self.read = Some(Box::new(read));
        self
    }
}

impl Entry for Item<'_> {
    fn form(&mut self, level: usize) -> Result<Option<Shown>, StoreError> {
        if level > 0
            && let Some(read) = self.read.take()
        {
            *self = Item {
                first: level,
                ..read()?
            };
        }
        Ok(Some(self.shown(level)))
    }
}

impl Item<'_> {
    pub(super) fn shown(&self, level: usize) -> Shown {
        let limit = SHORT_QUOTE << (level - self.first).min(40);
        let mut shown = Shown {
            text: format!("- {}\n", one_line(&self.line)),
            refs: self.refs.clone(),
            whole: self.read.is_none(),
            failed: false,
        };
        for fact in &self.facts {
            writeln!(shown.text, "    {}", one_line(fact)).expect("writing to a String");
        }
        for quote in &self.quotes {
            if let Some(label) = &quote.label {
                writeln!(shown.text, "    {}:", one_line(label)).expect("writing to a String");
            }
            let part = prefix(&quote.text, limit);
            shown.text.push_str(&datamarked(part, "    "));
            if quote.more || part.len() < quote.text.len() {
                shown.whole = false;
                let of = if quote.more {
                    String::new()
                } else {
                    format!(" of {}", quote.text.len())
                };
                writeln!(
                    shown.text,
                    "    (its first {}{of} bytes; all of it: `{}`)",
                    part.len(),
                    quote.pull
                )
                .expect("writing to a String");
            } else {
                shown.refs.extend(quote.refs.iter().cloned());
            }
        }
        shown
    }
}

/// Text on one line, so a title or a fact cannot start a line of its own.
pub(super) fn one_line(text: &str) -> String {
    let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    let mut out = lines.next().unwrap_or_default().to_owned();
    for line in lines {
        out.push(' ');
        out.push_str(line);
    }
    out
}

/// The first `bytes` bytes of `text`, cut at a character.
pub(super) fn prefix(text: &str, bytes: usize) -> &str {
    let mut end = text.len().min(bytes);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Transcript text as data: every line marked, and what would read as a
/// chat role or a control tag at the start of a line broken up.
pub(super) fn datamarked(text: &str, indent: &str) -> String {
    const ROLES: [&str; 5] = ["human", "assistant", "system", "user", "developer"];
    let mut out = String::new();
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        let lead = line.trim_start();
        let role = ROLES.iter().find(|role| {
            lead.get(..role.len())
                .is_some_and(|start| start.eq_ignore_ascii_case(role))
                && lead[role.len()..].starts_with(':')
        });
        write!(out, "{indent}┃ ").expect("writing to a String");
        match role {
            Some(role) => {
                let at = line.len() - lead.len() + role.len();
                write!(out, "{}\\{}", &line[..at], &line[at..]).expect("writing to a String");
            }
            None => out.push_str(line),
        }
        out.push('\n');
    }
    out.replace("<|", "<\\|")
        .replace("<system", "<\\system")
        .replace("</system", "<\\/system")
}

/// Entries of each section in the first round of [`admit_all`].
const FIRST_ROUND: usize = 8;

struct Section<'a> {
    heading: String,
    entries: Vec<Box<dyn Entry + 'a>>,
    what: &'static str,
    pull: String,
    /// Fitted before the other sections, the newest (last) entries whole.
    newest_whole: bool,
    shown: Vec<Option<Shown>>,
    /// Why entries could not be read further, once for each.
    unavailable: Vec<&'static str>,
}

impl Section<'_> {
    fn map_line(&self, whole: usize, shortened: usize, omitted: usize, status: &str) -> String {
        escape(&format!(
            "- {}: {whole} whole / {shortened} shortened / {omitted} omitted{status}; expand: `{}`\n",
            self.what, self.pull
        ))
    }

    /// Room for the map line whatever the counts turn out to be.
    fn map_reserve(&self) -> usize {
        let n = self.entries.len();
        let status = format!("; details not available (deadline, read failure): {n}");
        self.map_line(n, n, n, &status).len()
    }

    /// Admits the first `most` entries on their shortest form, in order,
    /// while `keep` bytes of `left` remain. The first that does not fit ends
    /// the section.
    fn admit(&mut self, left: &mut usize, keep: usize, most: usize) -> Result<(), StoreError> {
        let mut heading = if self.shown.iter().any(Option::is_some) {
            0
        } else {
            self.heading.len()
        };
        for (entry, slot) in self.entries.iter_mut().zip(&mut self.shown).take(most) {
            if slot.is_some() {
                continue;
            }
            let Some(form) = escaped(entry.form(0)?) else {
                break;
            };
            match left.checked_sub(heading + form.text.len()) {
                Some(rest) if rest >= keep => *left = rest,
                _ => break,
            }
            heading = 0;
            *slot = Some(form);
        }
        Ok(())
    }

    /// Grows the admitted entries to form `level`, in order, and says
    /// whether any did. The first that does not fit ends the section's
    /// growth: no entry is read that could not be shown.
    fn grow(&mut self, level: usize, left: &mut usize, left_out: &mut Vec<LeftOut>) -> bool {
        let what = self.what;
        let mut grew = false;
        for (entry, slot) in self.entries.iter_mut().zip(&mut self.shown) {
            let Some(shown) = slot.as_mut().filter(|shown| !shown.whole && !shown.failed) else {
                continue;
            };
            match ReadLimit::timed(what, || ReadLimit::during_stage(what, || entry.form(level)))
                .map(escaped)
            {
                Ok(Some(form)) => {
                    let Some(rest) = (*left + shown.text.len()).checked_sub(form.text.len()) else {
                        break;
                    };
                    *left = rest;
                    *shown = form;
                    grew = true;
                }
                Ok(None) => {}
                // One fact about the brief, not one about each entry: the
                // entry map says it.
                Err(StoreError::ReadDeadlineExceeded) => {
                    shown.failed = true;
                    self.unavailable.push("deadline");
                }
                Err(error) => {
                    shown.failed = true;
                    self.unavailable.push("read failure");
                    let line = escape(&format!("    details not available ({error})\n"));
                    if let Some(rest) = left.checked_sub(line.len()) {
                        *left = rest;
                        shown.text.push_str(&line);
                    }
                    left_out.push(LeftOut {
                        item: format!("details of {}", shown.refs.join(" ")),
                        reason: format!("not available ({error})"),
                    });
                }
            }
        }
        grew
    }

    /// Fits a section whose newest entries matter most: all whole when
    /// `left` holds them. Otherwise three quarters of it are filled from the
    /// newest back, and one long entry leaves half of what remains to the
    /// older ones.
    fn fit_newest_whole(&mut self, left: &mut usize) -> Result<(), StoreError> {
        let mut whole = Vec::with_capacity(self.entries.len());
        for entry in &mut self.entries {
            whole.push(escaped(entry.form(usize::MAX)?).unwrap_or_default());
        }
        let total = self.heading.len() + whole.iter().map(|form| form.text.len()).sum::<usize>();
        if let Some(rest) = left.checked_sub(total) {
            *left = rest;
            self.shown = whole.into_iter().map(Some).collect();
            return Ok(());
        }
        let Some(mut room) = (*left - *left / 4).checked_sub(self.heading.len()) else {
            return Ok(());
        };
        let before = room;
        for ((entry, slot), whole) in self
            .entries
            .iter_mut()
            .zip(&mut self.shown)
            .zip(whole)
            .rev()
        {
            let mut best = None;
            if whole.text.len() <= room {
                best = Some(whole);
            } else {
                for level in 0.. {
                    match escaped(entry.form(level)?) {
                        Some(form) if form.text.len() <= room / 2 => best = Some(form),
                        _ => break,
                    }
                }
            }
            if let Some(form) = best {
                room -= form.text.len();
                *slot = Some(form);
            }
        }
        if room < before {
            *left -= self.heading.len() + before - room;
        }
        Ok(())
    }
}

/// Admits the sections' entries in rounds of twice as many each, so that a
/// long section leaves room for the first entries of those after it.
fn admit_all(
    sections: &mut [Section<'_>],
    left: &mut usize,
    keep: usize,
) -> Result<(), StoreError> {
    let longest = sections.iter().map(|section| section.entries.len()).max();
    let mut most = FIRST_ROUND;
    loop {
        for section in sections.iter_mut().filter(|section| !section.newest_whole) {
            section.admit(left, keep, most)?;
        }
        if longest.is_none_or(|longest| longest <= most) {
            return Ok(());
        }
        most *= 2;
    }
}

/// Entries are measured as they are sent: with controls escaped.
fn escaped(form: Option<Shown>) -> Option<Shown> {
    form.map(|form| Shown {
        text: escape(&form.text),
        ..form
    })
}

/// A brief while its parts are read and its sections collected.
pub(super) struct Fitter<'a> {
    budget: u64,
    pub header: String,
    /// References the header names.
    pub refs: Vec<String>,
    pub left_out: Vec<LeftOut>,
    /// Lines after the entry map: what is counted or absent, not listed.
    pub pointers: Vec<String>,
    /// The line that prints this brief without a deadline.
    pub without_deadline: Option<String>,
    /// Entries take all the room on their shortest forms before any grows,
    /// so that a brief whose point is the list names as many as it can.
    pub names_first: bool,
    late: Vec<&'static str>,
    sections: Vec<Section<'a>>,
}

impl<'a> Fitter<'a> {
    pub fn new(budget: u64, header: String) -> Self {
        Self {
            budget,
            header,
            refs: Vec::new(),
            left_out: Vec::new(),
            pointers: Vec::new(),
            without_deadline: None,
            names_first: false,
            late: Vec::new(),
            sections: Vec::new(),
        }
    }

    /// The most bytes the brief may have.
    pub fn bytes(&self) -> usize {
        usize::try_from(self.budget.saturating_mul(4)).unwrap_or(usize::MAX)
    }

    /// Reads one part of the brief. A part that meets the deadline or fails
    /// is named in the brief, which goes out with the parts it has.
    pub fn read<T>(
        &mut self,
        reader: &Reader<'_>,
        what: &'static str,
        work: impl FnOnce() -> Result<T, StoreError>,
    ) -> Option<T> {
        match reader
            .check()
            .and_then(|()| ReadLimit::timed(what, || ReadLimit::during_stage(what, work)))
        {
            Ok(value) => Some(value),
            Err(StoreError::ReadDeadlineExceeded) => {
                self.missed(what);
                None
            }
            Err(error) => {
                let reason = format!("not available ({error})");
                self.pointers.push(format!("{what}: {reason}"));
                self.left_out.push(LeftOut {
                    item: what.into(),
                    reason,
                });
                None
            }
        }
    }

    /// Names a part the deadline left out.
    pub fn missed(&mut self, what: &'static str) {
        self.late.push(what);
        self.left_out.push(LeftOut {
            item: what.into(),
            reason: "deadline".into(),
        });
    }

    pub fn section<E: Entry + 'a>(
        &mut self,
        heading: &str,
        entries: impl IntoIterator<Item = E>,
        what: &'static str,
        pull: &str,
    ) {
        let entries: Vec<Box<dyn Entry + 'a>> = entries
            .into_iter()
            .map(|entry| Box::new(entry) as Box<dyn Entry + 'a>)
            .collect();
        if !entries.is_empty() {
            self.sections.push(Section {
                heading: escape(&format!("\n{heading}\n")),
                shown: entries.iter().map(|_| None).collect(),
                entries,
                what,
                pull: pull.into(),
                newest_whole: false,
                unavailable: Vec::new(),
            });
        }
    }

    /// A section that comes before the others' claim on the budget and
    /// keeps its newest entries, the last ones, whole.
    pub fn newest_whole(
        &mut self,
        heading: &str,
        entries: Vec<Item<'a>>,
        what: &'static str,
        pull: &str,
    ) {
        if !entries.is_empty() {
            self.section(heading, entries, what, pull);
            self.sections.last_mut().expect("just added").newest_whole = true;
        }
    }

    /// Counts the annotations left out because the operator judged none.
    pub fn unjudged(&mut self, count: u64, line: &str) {
        self.left_out.push(LeftOut {
            item: format!("{count} annotations by other authors"),
            reason: "an annotation by another author needs an eligible operator judgment before injection".into(),
        });
        self.pointers.push(format!(
            "{count} annotations by other authors, not yet accepted: `{line}`"
        ));
    }

    /// Whether the brief has nothing but its header.
    pub fn is_empty(&self) -> bool {
        self.sections.is_empty() && self.pointers.is_empty() && self.late.is_empty()
    }

    /// The brief of what was collected; reads the entries that fit.
    pub fn finish(self, event: DeliveryEvent, closing: &str) -> Result<PreparedBrief, StoreError> {
        ReadLimit::timed("reading the entries that fit", || {
            self.fitted(event, closing)
        })
    }

    fn fitted(mut self, event: DeliveryEvent, closing: &str) -> Result<PreparedBrief, StoreError> {
        let too_small = |part: &str| StoreError::from(Reason::BudgetTooSmall { part: part.into() });
        let mut tail = String::new();
        for pointer in &self.pointers {
            writeln!(tail, "- {pointer}").expect("writing to a String");
        }
        if !self.late.is_empty() {
            write!(
                tail,
                "Not available before the deadline: {}",
                self.late.join(", ")
            )
            .expect("writing to a String");
            if let Some(line) = &self.without_deadline {
                write!(tail, "; the whole brief: `{line}`").expect("writing to a String");
            }
            tail.push('\n');
        }
        writeln!(tail, "{closing}").expect("writing to a String");
        let tail = escape(&tail);
        let mut text = escape(&with_notices(&self.header));
        let mut left = self
            .bytes()
            .checked_sub(text.len())
            .ok_or_else(|| too_small("the required header"))?;
        let reserved = MAP_HEADING.len()
            + self
                .sections
                .iter()
                .map(Section::map_reserve)
                .sum::<usize>()
            + tail.len();
        left = left
            .checked_sub(reserved)
            .ok_or_else(|| too_small("the required entry map"))?;

        let sections = &mut self.sections;
        for section in sections.iter_mut().filter(|section| section.newest_whole) {
            section.fit_newest_whole(&mut left)?;
        }
        let keep = if self.names_first { 0 } else { left / 2 };
        for keep in [keep, 0] {
            admit_all(sections, &mut left, keep)?;
            if sections
                .iter()
                .any(|section| section.shown.iter().any(Option::is_some))
            {
                break;
            }
        }
        if !sections.is_empty()
            && !sections
                .iter()
                .any(|section| section.newest_whole || section.shown.iter().any(Option::is_some))
        {
            return Err(too_small("one candidate entry"));
        }
        for level in 1.. {
            let mut grew = false;
            for section in sections.iter_mut().filter(|section| !section.newest_whole) {
                grew |= section.grow(level, &mut left, &mut self.left_out);
            }
            if !grew {
                break;
            }
        }
        admit_all(sections, &mut left, 0)?;

        let mut refs = self.refs;
        let mut maps = String::new();
        for section in &mut self.sections {
            let (mut whole, mut shortened) = (0, 0);
            for (n, shown) in section.shown.iter_mut().flatten().enumerate() {
                if n == 0 {
                    text.push_str(&section.heading);
                }
                text.push_str(&shown.text);
                refs.append(&mut shown.refs);
                if shown.whole {
                    whole += 1;
                } else {
                    shortened += 1;
                }
            }
            let omitted = section.entries.len() - whole - shortened;
            let failures = section.unavailable.len();
            section.unavailable.sort_unstable();
            section.unavailable.dedup();
            let status = if failures == 0 {
                String::new()
            } else {
                format!(
                    "; details not available ({}): {failures}",
                    section.unavailable.join(", ")
                )
            };
            maps.push_str(&section.map_line(whole, shortened, omitted, &status));
            for (count, state) in [(omitted, ""), (shortened, "shortened ")] {
                if count > 0 {
                    self.left_out.push(LeftOut {
                        item: format!("{count} {state}{}", section.what),
                        reason: format!("budget {} tokens; expand: {}", self.budget, section.pull),
                    });
                }
            }
        }
        let mut seen = std::collections::HashSet::new();
        refs.retain(|reference| seen.insert(reference.clone()));
        text.push_str(MAP_HEADING);
        text.push_str(&maps);
        text.push_str(&tail);
        Ok(PreparedBrief {
            event,
            text,
            refs,
            left_out: self.left_out,
            search_summary: None,
            empty: false,
            next: None,
        })
    }
}
