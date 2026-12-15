//! The Gemini app, from Google Takeout: `My Activity/Gemini Apps/
//! MyActivity.html`, one activity cell per prompt. A cell reads
//! `Prompted <prompt><br>[notes<br>]<date><br><response html>`; its caption
//! or an adjacent anchor names the conversation
//! (`https://gemini.google.com/app/<id>`). `Used …`
//! and `Created …` cells are other activity (a Gem, a canvas) and become
//! events.
//!
//! Messages are named by their content (docs/archive.md), which a later
//! Takeout repeats; a cell with no conversation link is a session of its
//! own. Responses are HTML in the export and are kept as text. The browser
//! extension's capture of a conversation is read by [`capture`].

/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("gemini-app", 3);

pub(crate) mod capture;
mod stream;

use crate::RecordOutcome;
use crate::document::{Sink, session_id};
use crate::export::{ExportParser, ExportState};
use crate::parse::Parse;
use polylogue_model::{
    Attachment, AttachmentDirection, Block, Event, Json, Message, PromptKind, Role, Session,
    SessionKind, Usage,
};
use std::path::Path;

pub const ORIGIN: &str = "gemini-app";

pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    let head = head.bytes;
    let p = path.to_string_lossy();
    p.ends_with("My Activity/Gemini Apps/MyActivity.html")
        && head.trim_ascii_start().starts_with(b"<")
}

pub fn open(_path: &Path) -> Option<Parse> {
    Some(Parse::Export(Box::new(GeminiApp::default())))
}

#[derive(Default)]
pub(crate) struct GeminiApp {
    /// Turns named so far, which the activity page gives no IDs: tells
    /// their written names apart ([`crate::content_ids`]).
    named: u64,
}

const CELL: &str = "<div class=\"outer-cell";
const BODY: &str = "mdl-typography--body-1";
const CAPTION: &str = "mdl-typography--caption";
const APP: &str = "https://gemini.google.com/app/";

struct GeminiActivity {
    verb: String,
    prompt: String,
    at: Option<crate::time::SourceTime>,
    at_text: String,
    notes: Vec<String>,
    files: Vec<String>,
    response: String,
    conversation: Option<String>,
}

impl GeminiApp {
    /// A turn's message, named by the text its routes agree on.
    fn name(
        &mut self,
        session: &polylogue_model::SessionId,
        role: Role,
        blocks: &[Block],
    ) -> Option<polylogue_model::MessageId> {
        self.named += 1;
        crate::content_ids::named(
            session,
            role,
            &crate::content_ids::text(blocks),
            self.named - 1,
        )
    }
}

impl ExportParser for GeminiApp {
    fn scan(
        &mut self,
        _input: &str,
        reader: &mut dyn crate::export::Input,
        items: &mut dyn crate::export::ItemSink,
    ) -> Result<crate::export::ScanStats, crate::export::ScanError> {
        self.named = 0;
        stream::scan(reader, |range, bytes| {
            let cell = String::from_utf8_lossy(bytes);
            let at = entry(&cell).and_then(|e| e.at).map(|t| t.unix_ms());
            let mut order = vec![u8::from(at.is_some())];
            if let Some(at) = at {
                order.extend(((at as u64) ^ (1 << 63)).to_be_bytes());
            }
            items.push(
                range,
                crate::export::ItemOrder {
                    sort: order,
                    newest_at: at,
                    replace: None,
                },
                bytes,
            )
        })
    }
    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        state: &mut dyn ExportState,
    ) -> Result<(), String> {
        let cell = String::from_utf8_lossy(bytes);
        let Some(e) = entry(&cell) else {
            sink.records
                .record("activity", &RecordOutcome::unreadable("no content cell"));
            return Ok(());
        };
        // An entry outside a conversation is its own session, named by what
        // was asked and answered: its time's text depends on the zone the
        // export was made in.
        let native = e.conversation.clone().unwrap_or_else(|| {
            let hash = canonical_json::canonical_hash(
                "polylogue-gemini-activity-entry",
                &(&e.prompt, &e.files, &e.response, &e.notes),
            )
            .expect("strings have a canonical form");
            format!("entry-{}", &hash.to_hex().as_str()[..32])
        });
        let Some(sid) = session_id(ORIGIN, &native) else {
            sink.records.record(
                &e.verb,
                &RecordOutcome::unreadable("unusable conversation ID"),
            );
            return Ok(());
        };
        if state.claim_native_id(&native, &sid)?.is_none() {
            let mut s = Session::new(sid.clone(), SessionKind::Main);
            if let Some(at) = e.at {
                s.offer_start(at.timestamp(), at.accuracy())
                    .expect("decoded source time is valid");
            }
            sink.out.sessions.push(s);
        }
        if e.verb != "Prompted" {
            sink.out.push_event({
                let (at, time_accuracy) = crate::time::parts(e.at);
                Event {
                    session: Some(sid.clone()),
                    kind: "activity".into(),
                    at,
                    at_quality: time_accuracy.quality,
                    at_precision: time_accuracy.precision,
                    at_until: time_accuracy.until,
                    after: state.last_message(&sid)?,
                    range: None,
                    data: serde_json::json!({
                        "verb": e.verb, "text": e.prompt, "notes": e.notes, "detail": e.response, "native_time":e.at_text
                    }),
                }
            });
            sink.records.record(&e.verb, &RecordOutcome::Used);
            return Ok(());
        }
        let mut prompt_blocks = vec![Block::Text { text: e.prompt }];
        prompt_blocks.extend(e.files.iter().map(|f| {
            Block::File(Attachment {
                name: Some(f.clone()),
                direction: AttachmentDirection::Input,
                ..Attachment::default()
            })
        }));
        let mut reply_blocks = Vec::new();
        if !e.response.is_empty() {
            reply_blocks.push(Block::Text {
                text: e.response.clone(),
            });
        }
        for note in &e.notes {
            reply_blocks.push(Block::Other {
                type_name: "note".into(),
                data: Json::String(note.clone()),
            });
        }
        let Some(user_id) = self.name(&sid, Role::User, &prompt_blocks) else {
            sink.records
                .record(&e.verb, &RecordOutcome::unreadable("unusable message ID"));
            return Ok(());
        };
        let mut user = message(user_id.clone(), &sid, Role::User, e.at, prompt_blocks);
        user.parent = state.last_message(&sid)?;
        user.attrs
            .insert("activity_time".into(), Json::String(e.at_text.clone()));
        let mut last = user_id.clone();
        let mut rows = vec![user];
        if !reply_blocks.is_empty() {
            let Some(reply_id) = self.name(&sid, Role::Assistant, &reply_blocks) else {
                sink.records
                    .record(&e.verb, &RecordOutcome::unreadable("unusable message ID"));
                return Ok(());
            };
            let mut reply = message(reply_id.clone(), &sid, Role::Assistant, e.at, reply_blocks);
            reply.parent = Some(user_id);
            reply
                .attrs
                .insert("activity_time".into(), Json::String(e.at_text.clone()));
            last = reply_id;
            rows.push(reply);
        }
        for row in rows {
            sink.push_message(polylogue_model::IdKind::Content, row);
        }
        state.set_last_message(&sid, &last)?;
        sink.records.record("Prompted", &RecordOutcome::Used);
        Ok(())
    }
}

fn message(
    id: polylogue_model::MessageId,
    session: &polylogue_model::SessionId,
    role: Role,
    at: Option<crate::time::SourceTime>,
    blocks: Vec<Block>,
) -> Message {
    {
        let (at, time_accuracy) = crate::time::parts(at);
        Message {
            id,
            session: session.clone(),
            parent: None,
            role,
            at,
            at_quality: time_accuracy.quality,
            at_precision: time_accuracy.precision,
            at_until: time_accuracy.until,
            model: None,
            prompt_kind: (role == Role::User).then_some(PromptKind::Prose),
            blocks,
            usage: Usage::default(),
            stop_reason: None,
            reported_cost_usd: None,
            duration_ms: None,
            attrs: Default::default(),
            production: Default::default(),
        }
    }
}

/// The parts of a cell between HTML line breaks, in any spelling
/// (`<br>`, `<br/>`, `<br />`, any letter case).
fn break_segments(body: &str) -> Vec<&str> {
    let mut segments = Vec::new();
    let mut start = 0;
    let mut at = 0;
    let bytes = body.as_bytes();
    while let Some(found) = body[at..].find('<') {
        let open = at + found;
        let mut end = open + 1;
        if bytes.len() >= end + 2 && bytes[end..end + 2].eq_ignore_ascii_case(b"br") {
            end += 2;
            while end < bytes.len() && bytes[end].is_ascii_whitespace() {
                end += 1;
            }
            if bytes.get(end) == Some(&b'/') {
                end += 1;
            }
            if bytes.get(end) == Some(&b'>') {
                segments.push(&body[start..open]);
                start = end + 1;
                at = start;
                continue;
            }
        }
        at = open + 1;
    }
    segments.push(&body[start..]);
    segments
}

/// One activity cell and its conversation link.
fn entry(cell: &str) -> Option<GeminiActivity> {
    let (body, conversation) = activity_content(cell)?;
    let segments = break_segments(body);
    let first = text_of(segments.first()?);
    let (verb, prompt) = match first.split_once([' ', '\u{a0}']) {
        Some((v, rest)) => (v.to_owned(), rest.trim().to_owned()),
        None => (first.clone(), String::new()),
    };
    let date_at = segments
        .iter()
        .position(|s| activity_time_text(&text_of(s)));
    // Without a recognisable date slot the second segment is kept as a note
    // and everything after it as the response, so no text is dropped.
    let (notes_end, response_start, at, at_text) = match date_at {
        Some(i) => {
            let t = text_of(segments[i]);
            (i, i + 1, parse_time(&t), t)
        }
        None => {
            let end = segments.len().min(2);
            (end, end, None, String::new())
        }
    };
    let mut notes = Vec::new();
    let mut files = Vec::new();
    for s in &segments[1..notes_end.max(1)] {
        notes.push(text_of(s));
        let mut rest = *s;
        while let Some(i) = rest.find("<a href=\"") {
            rest = &rest[i + 9..];
            if let Some(end) = rest.find('"') {
                files.push(decode_entities(&rest[..end]));
                rest = &rest[end..];
            }
        }
    }
    let response = segments
        .get(response_start..)
        .map(|r| html_text(&r.join("<br>")))
        .unwrap_or_default();
    Some(GeminiActivity {
        verb,
        prompt,
        at,
        at_text,
        notes,
        files,
        response,
        conversation: conversation.map(str::to_owned),
    })
}

fn activity_content(cell: &str) -> Option<(&str, Option<&str>)> {
    let mut depth = 0usize;
    let mut divs = tags(cell).filter_map(|(range, tag)| {
        let name_end = tag.find(char::is_whitespace).unwrap_or(tag.len());
        let name = &tag[..name_end];
        match name {
            "div" => {
                let nested = depth;
                depth += 1;
                Some((range, nested, Some(&tag[name_end..])))
            }
            "/div" => {
                depth = depth.saturating_sub(1);
                Some((range, depth, None))
            }
            _ => None,
        }
    });
    let has_class = |attrs: Option<&str>, class| {
        attrs
            .and_then(|attrs| attribute(attrs, "class"))
            .is_some_and(|value| value.split_ascii_whitespace().any(|word| word == class))
    };
    let (body, level, _) = divs.find(|(_, _, attrs)| has_class(*attrs, BODY))?;
    let Some((end, _, _)) = divs.find(|(_, depth, attrs)| *depth == level && attrs.is_none())
    else {
        return Some((&cell[body.end..], None));
    };
    let body = &cell[body.end..end.start];
    let caption = divs
        .by_ref()
        .take_while(|(_, depth, _)| *depth >= level)
        .find(|(_, depth, attrs)| *depth == level && has_class(*attrs, CAPTION))
        .and_then(|(caption, _, _)| {
            let (end, _, _) = divs.find(|(_, depth, attrs)| *depth == level && attrs.is_none())?;
            Some(&cell[caption.end..end.start])
        })
        .unwrap_or_default();
    // Some exports put the conversation anchor directly after the body.
    // Only the caption and those adjacent anchors can identify this turn.
    let caption_ids = caption
        .match_indices(APP)
        .filter_map(|(at, _)| conversation_id(&caption[at..]));
    let mut ids = adjacent_conversation_links(&cell[end.end..]).chain(caption_ids);
    let conversation = ids.next().filter(|first| ids.all(|id| id == *first));
    Some((body, conversation))
}

fn conversation_id(url: &str) -> Option<&str> {
    let native = url.strip_prefix(APP)?;
    let end = native
        .find(|c: char| !c.is_ascii_alphanumeric())
        .unwrap_or(native.len());
    (end > 0).then(|| &native[..end])
}

fn adjacent_conversation_links(tail: &str) -> impl Iterator<Item = &str> {
    let mut cursor = 0;
    let mut tags = tags(tail);
    std::iter::from_fn(move || {
        loop {
            let (range, tag) = tags.next()?;
            if !tail[cursor..range.start].trim().is_empty() {
                return None;
            }
            cursor = range.end;
            if tag.is_empty() {
                continue;
            }
            let name_end = tag.find(char::is_whitespace).unwrap_or(tag.len());
            if &tag[..name_end] != "a" {
                return None;
            }
            let (end, close) = tags.find(|(_, tag)| matches!(*tag, "/a" | "/div"))?;
            if close != "/a" {
                return None;
            }
            cursor = end.end;
            if let Some(id) = attribute(&tag[name_end..], "href").and_then(conversation_id) {
                return Some(id);
            }
        }
    })
}

fn attribute<'a>(mut attrs: &'a str, wanted: &str) -> Option<&'a str> {
    while !attrs.trim_start().is_empty() {
        attrs = attrs.trim_start();
        let end = attrs
            .find(|c: char| c.is_whitespace() || c == '=')
            .unwrap_or(attrs.len());
        let (name, rest) = attrs.split_at(end);
        attrs = rest.trim_start();
        let Some(value) = attrs.strip_prefix('=') else {
            continue;
        };
        let value = value.trim_start();
        let quote = value.chars().next()?;
        let (value, rest) = if matches!(quote, '"' | '\'') {
            value[1..].split_once(quote)?
        } else {
            value.split_once(char::is_whitespace).unwrap_or((value, ""))
        };
        if name == wanted {
            return Some(value);
        }
        attrs = rest;
    }
    None
}

/// Tags in a Takeout cell. A quoted attribute or comment can contain angle
/// brackets without opening or closing an element.
fn tags(html: &str) -> impl Iterator<Item = (std::ops::Range<usize>, &str)> {
    let mut cursor = 0;
    std::iter::from_fn(move || {
        let start = cursor + html[cursor..].find('<')?;
        let content = &html[start + 1..];
        let (end, tag) = if let Some(comment) = content.strip_prefix("!--") {
            let len = comment.find("-->")? + 6;
            (start + 1 + len, "")
        } else {
            let mut quote = None;
            let end = content.bytes().position(|b| match quote {
                Some(q) if b == q => {
                    quote = None;
                    false
                }
                Some(_) => false,
                None if b == b'\'' || b == b'"' => {
                    quote = Some(b);
                    false
                }
                None => b == b'>',
            })?;
            (start + end + 2, &content[..end])
        };
        cursor = end;
        Some((start..end, tag))
    })
}

fn text_of(segment: &str) -> String {
    html_text(segment).trim().to_owned()
}

/// HTML to readable text: block ends become newlines, list items keep a
/// dash, the common named entities and numeric references are decoded, other
/// tags dropped.
fn html_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut cursor = 0;
    for (range, tag) in tags(html) {
        out.push_str(&decode_entities(&html[cursor..range.start]));
        let tag = tag.to_ascii_lowercase();
        let name = tag
            .trim_start_matches('/')
            .split(|c: char| c.is_whitespace() || c == '/')
            .next()
            .unwrap_or("");
        match (tag.starts_with('/'), name) {
            (false, "br")
            | (true, "div" | "p" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "pre" | "tr") => {
                out.push('\n')
            }
            (false, "hr") => out.push_str("\n---\n"),
            (false, "li") => out.push_str("\n- "),
            (false, "h1" | "h2" | "h3" | "h4" | "h5" | "h6") => out.push_str("\n## "),
            (false, "td" | "th") => out.push_str(" | "),
            _ => {}
        }
        cursor = range.end;
    }
    out.push_str(&decode_entities(&html[cursor..]));
    let mut cleaned = String::new();
    let mut blank = 0;
    for line in out.lines() {
        if line.trim().is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        cleaned.push_str(line.trim_end());
        cleaned.push('\n');
    }
    cleaned.trim().to_owned()
}

fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let tail = &rest[i..];
        let Some(semi) = tail.find(';').filter(|&j| j <= 10) else {
            out.push('&');
            rest = &tail[1..];
            continue;
        };
        let name = &tail[1..semi];
        let ch = match name {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some('\u{a0}'),
            "emsp" => Some('\u{2003}'),
            _ => name
                .strip_prefix("#x")
                .and_then(|h| u32::from_str_radix(h, 16).ok())
                .or_else(|| name.strip_prefix('#').and_then(|d| d.parse().ok()))
                .and_then(char::from_u32),
        };
        match ch {
            Some(c) => {
                out.push(c);
                rest = &tail[semi + 1..];
            }
            None => {
                out.push('&');
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// `Jul 27, 2026, 10:59:30 PM CEST` (a narrow no-break space before the
/// meridiem). An unknown zone abbreviation leaves the time unknown.
// Recognize the date slot as written independently of resolving its timezone or
// civil date, so an unreadable clock keeps its original text and response.
fn activity_time_text(text: &str) -> bool {
    let words: Vec<_> = text.split_whitespace().collect();
    words.len() == 6
        && matches!(
            words[0],
            "Jan"
                | "Feb"
                | "Mar"
                | "Apr"
                | "May"
                | "Jun"
                | "Jul"
                | "Aug"
                | "Sep"
                | "Oct"
                | "Nov"
                | "Dec"
        )
        && words[1].trim_end_matches(',').parse::<u32>().is_ok()
        && words[2].trim_end_matches(',').parse::<i64>().is_ok()
        && words[3].matches(':').count() == 2
        && matches!(words[4], "AM" | "PM")
}

fn parse_time(s: &str) -> Option<crate::time::SourceTime> {
    let s = s.replace(['\u{202f}', '\u{a0}'], " ");
    let mut it = s.split_whitespace();
    let month = match it.next()? {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    };
    let day: i64 = it.next()?.trim_end_matches(',').parse().ok()?;
    let year: i64 = it.next()?.trim_end_matches(',').parse().ok()?;
    let mut hms = it.next()?.split(':').map(|x| x.parse::<i64>());
    let (mut h, m, sec) = (hms.next()?.ok()?, hms.next()?.ok()?, hms.next()?.ok()?);
    if !(1..=12).contains(&h) || !(0..60).contains(&m) || !(0..60).contains(&sec) {
        return None;
    }
    match it.next()? {
        "AM" if h == 12 => h = 0,
        "PM" if h != 12 => h += 12,
        "AM" | "PM" => {}
        _ => return None,
    }
    // Ambiguous abbreviations need source timezone settings; the host zone
    // cannot disambiguate them. Keep their activity time as written, without an instant.
    let offset = match it.next()? {
        "UTC" | "GMT" => "+00:00".to_owned(),
        "CET" | "WEST" => "+01:00".to_owned(),
        "CEST" | "EET" => "+02:00".to_owned(),
        "EEST" => "+03:00".to_owned(),
        zone => numeric_offset(zone)?,
    };
    if it.next().is_some() {
        return None;
    }
    crate::time::rfc3339(&Json::String(format!(
        "{year:04}-{month:02}-{day:02}T{h:02}:{m:02}:{sec:02}{offset}"
    )))
}

/// An explicit `GMT+05:30`, `GMT-8` or `UTC+0530` offset as `+05:30`.
fn numeric_offset(zone: &str) -> Option<String> {
    let rest = zone
        .strip_prefix("GMT")
        .or_else(|| zone.strip_prefix("UTC"))?;
    let sign = rest.chars().next().filter(|c| matches!(c, '+' | '-'))?;
    let digits = &rest[1..];
    let (hours, minutes) = match digits.split_once(':') {
        Some((h, m)) => (h, m),
        None if digits.len() == 4 => digits.split_at(2),
        None => (digits, "0"),
    };
    let valid = |part: &str, len: std::ops::RangeInclusive<usize>| {
        len.contains(&part.len()) && part.bytes().all(|b| b.is_ascii_digit())
    };
    if !valid(hours, 1..=2) || !valid(minutes, 1..=2) {
        return None;
    }
    let (hours, minutes): (u32, u32) = (hours.parse().ok()?, minutes.parse().ok()?);
    (hours <= 14 && minutes < 60 && hours * 60 + minutes <= 14 * 60)
        .then(|| format!("{sign}{hours:02}:{minutes:02}"))
}

#[cfg(test)]
mod tests;
