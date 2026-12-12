//! Where a Markdown text is cut between pages, and what a piece that starts
//! inside a construct needs before it to read as it did in the whole text.
//! A code fence and a table are the constructs a cut breaks: the rest of a
//! fence reads as prose and inverts every fence after it, and the rest of a
//! table reads as lines of pipes.
use std::ops::Range;

/// One line of a text.
struct Line {
    /// The byte the line starts at.
    start: usize,
    /// The lines that open the construct this line is inside: a fence's
    /// opening line, or a table's header rows before this line.
    inside: Option<Range<usize>>,
    /// The line follows a blank line outside a fence, or starts the text: a
    /// block starts here.
    block_start: bool,
}

/// The lines of one text, with the construct each is inside.
pub(super) struct Lines(Vec<Line>);

/// The fence a line opens: its character and length. A backtick fence's
/// info string holds no backtick.
fn fence_opening(line: &str) -> Option<(char, usize)> {
    let line = line.trim_start_matches([' ', '\t', '>']);
    let mark = line.chars().next().filter(|c| matches!(c, '`' | '~'))?;
    let length = line.chars().take_while(|c| *c == mark).count();
    (length >= 3 && !(mark == '`' && line[length..].contains('`'))).then_some((mark, length))
}

fn closes_fence(line: &str, (mark, length): (char, usize)) -> bool {
    let line = line.trim_start_matches([' ', '\t', '>']).trim_end();
    line.chars().count() >= length && line.chars().all(|c| c == mark)
}

/// A table's delimiter row: cells of dashes with optional colons.
fn delimiter_row(line: &str) -> bool {
    let line = line.trim();
    let line = line.strip_prefix('|').unwrap_or(line);
    let line = line.strip_suffix('|').unwrap_or(line);
    line.contains('-')
        && line.split('|').all(|cell| {
            let cell = cell.trim();
            let cell = cell.strip_prefix(':').unwrap_or(cell);
            let cell = cell.strip_suffix(':').unwrap_or(cell);
            !cell.is_empty() && cell.bytes().all(|byte| byte == b'-')
        })
}

impl Lines {
    /// Carry fence and table state through the prefix. Keep only the line
    /// containing the lower bound and the possible cuts within this page.
    pub(super) fn within(text: &str, window: Range<usize>) -> Self {
        let mut lines = Vec::new();
        let mut fence: Option<((char, usize), Range<usize>)> = None;
        let mut table: Option<(usize, usize)> = None;
        let mut after_blank = true;
        let mut input = text.split_inclusive('\n').peekable();
        let mut start = 0;
        while let Some(line) = input.next() {
            if start > window.end {
                break;
            }
            let end = start + line.len();
            let blank = line.trim().is_empty();
            let current = if let Some((opening, opened_by)) = &fence {
                let inside = Some(opened_by.clone());
                if closes_fence(line, *opening) {
                    fence = None;
                }
                after_blank = false;
                Line {
                    start,
                    inside,
                    block_start: false,
                }
            } else {
                if blank {
                    table = None;
                }
                let inside = table.map(|(header, rows)| header..rows.min(start));
                let block_start = after_blank;
                if let Some(opening) = fence_opening(line) {
                    fence = Some((opening, start..end));
                    table = None;
                } else if table.is_none()
                    && !blank
                    && line.contains('|')
                    && let Some(row) = input.peek()
                    && delimiter_row(row)
                {
                    table = Some((start, end + row.len()));
                }
                after_blank = blank;
                Line {
                    start,
                    inside,
                    block_start,
                }
            };
            if end > window.start {
                lines.push(current);
            }
            start = end;
        }
        Self(lines)
    }

    /// The lines a piece starting at byte `at` needs before it.
    pub(super) fn opening<'a>(&self, text: &'a str, at: usize) -> Option<&'a str> {
        let line = self
            .0
            .partition_point(|line| line.start <= at)
            .checked_sub(1)?;
        self.0[line].inside.clone().map(|range| &text[range])
    }

    /// The line start to cut at among `lines`: one that starts a block, else
    /// one outside every construct, else any; the last such, or the first.
    fn pick(lines: &[Line], last: bool) -> Option<usize> {
        let choose = |wanted: &dyn Fn(&Line) -> bool| {
            let mut found = lines.iter().filter(|line| wanted(line));
            if last {
                found.next_back()
            } else {
                found.next()
            }
            .map(|line| line.start)
        };
        choose(&|line| line.inside.is_none() && line.block_start)
            .or_else(|| choose(&|line| line.inside.is_none()))
            .or_else(|| choose(&|_| true))
    }

    /// The lines that start in `from..until`.
    fn starting_in(&self, from: usize, until: usize) -> &[Line] {
        let first = self.0.partition_point(|line| line.start < from);
        let end = self.0.partition_point(|line| line.start < until);
        &self.0[first..end.max(first)]
    }

    /// Where to end a piece that may run to byte `upto`: the last good line
    /// start after `after`.
    pub(super) fn end_before(&self, after: usize, upto: usize) -> Option<usize> {
        Self::pick(self.starting_in(after + 1, upto + 1), true)
    }

    /// Where to start a piece that may start at byte `from`: the first good
    /// line start from there and before `before`.
    pub(super) fn start_after(&self, from: usize, before: usize) -> Option<usize> {
        Self::pick(self.starting_in(from, before), false)
    }
}

#[cfg(test)]
mod tests;
