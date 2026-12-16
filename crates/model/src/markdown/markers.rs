//! Locate directives in authored prose before interpreting their arguments.
//! CommonMark decides where code, quotations and literal HTML end.
use super::{Event, HashMap, Options, Parser, Tag, TagEnd};

#[derive(Debug, PartialEq, Eq)]
pub struct MarkerLine<'a> {
    pub head: &'a str,
    pub continuation: String,
    pub offset: usize,
    pub occurrence: usize,
}

pub fn marker_lines(source: &str) -> Vec<MarkerLine<'_>> {
    if !source.contains("::") && !source.contains("@[") {
        return vec![];
    }
    let mut depth = 0;
    let mut prose = Parser::new_ext(source, Options::ENABLE_FOOTNOTES)
        .into_offset_iter()
        .filter_map(|(event, range)| {
            match event {
                Event::Start(Tag::BlockQuote(_) | Tag::CodeBlock(_) | Tag::HtmlBlock) => depth += 1,
                Event::End(TagEnd::BlockQuote(_) | TagEnd::CodeBlock | TagEnd::HtmlBlock) => {
                    depth -= 1
                }
                Event::Text(_) if depth == 0 => return Some(range),
                _ => {}
            }
            None
        })
        .peekable();
    let mut seen = HashMap::<&str, usize>::new();
    let mut result = Vec::new();
    let mut lines = source.split_inclusive('\n').peekable();
    let mut start = 0;
    while let Some(raw) = lines.next() {
        let head = raw.trim_end_matches(['\r', '\n']).trim_start_matches(' ');
        let indent = raw.len() - raw.trim_start_matches(' ').len();
        let offset = start + indent;
        start += raw.len();
        if indent > 3 || !(head.starts_with("::") || head.starts_with("@[")) {
            continue;
        }
        while prose.peek().is_some_and(|span| span.end <= offset) {
            prose.next();
        }
        if !prose.peek().is_some_and(|span| span.contains(&offset)) {
            continue;
        }
        let mut body = Vec::new();
        while let Some(line) = lines.next_if(|line| line.starts_with("  ")) {
            start += line.len();
            body.push(line[2..].trim_end_matches(['\r', '\n']));
        }
        let occurrence = seen.entry(head).or_default();
        result.push(MarkerLine {
            head,
            continuation: body.join("\n"),
            offset,
            occurrence: *occurrence,
        });
        *occurrence += 1;
    }
    result
}
