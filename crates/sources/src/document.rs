//! Helpers shared by the parsers of whole documents (exports, captures):
//! the sink that gives the rows they emit their evidence range, and small
//! JSON readers.
//!
//! Its output is versioned by [`crate::parse::PART`].

pub mod native;

use crate::Records;
use crate::parse::{MessageRow, Output};
use polylogue_model::batch::{Alias, DocumentRow, EventRow, FragmentRow};
use polylogue_model::{Json, JsonExt, MessageId, NativeId, Origin, SessionId};
use std::collections::BTreeMap;
use std::io::{self, Read, Seek};
use std::ops::Range;

/// The UTF-8 byte order mark some tools write at the start of a text file.
/// It is part of the stored input and of every recorded byte offset, and is
/// not part of the document: every reader starts after it, through the
/// functions below.
pub(crate) const BYTE_ORDER_MARK: &[u8] = b"\xEF\xBB\xBF";

/// How many bytes of a document's start a recognizer sees, after the mark.
pub(crate) const HEAD_LEN: usize = 64;

/// The first bytes of a SQLite database file.
pub(crate) const SQLITE_MAGIC: &[u8] = b"SQLite format 3\0";

/// Why a database file handed to a row-dump reader is not read: tools'
/// databases are captured as rows where the tool keeps them, and their row
/// dump is what a parser reads.
pub(crate) const RAW_DATABASE: &str = "a SQLite database file, not its row dump: \
     a tool's database is read as rows from where the tool keeps it, by the database capture";

/// `bytes` without a leading byte order mark.
pub(crate) fn after_byte_order_mark(bytes: &[u8]) -> &[u8] {
    bytes.strip_prefix(BYTE_ORDER_MARK).unwrap_or(bytes)
}

/// The first [`HEAD_LEN`] bytes of a document, after a byte order mark.
pub fn read_head(reader: &mut impl Read) -> io::Result<Vec<u8>> {
    let mut head = Vec::new();
    reader
        .by_ref()
        .take((HEAD_LEN + BYTE_ORDER_MARK.len()) as u64)
        .read_to_end(&mut head)?;
    let mark = head.len() - after_byte_order_mark(&head).len();
    head.drain(..mark);
    head.truncate(HEAD_LEN);
    Ok(head)
}

/// Seeks to the start of a document: past a byte order mark when there is one.
pub fn rewind_past_byte_order_mark(file: &mut (impl Read + Seek)) -> io::Result<()> {
    file.rewind()?;
    let mut mark = Vec::new();
    file.by_ref()
        .take(BYTE_ORDER_MARK.len() as u64)
        .read_to_end(&mut mark)?;
    if mark != BYTE_ORDER_MARK {
        file.rewind()?;
    }
    Ok(())
}

/// What a document or conversation parser writes into. A sink is bound to
/// the evidence range of the record its rows come from: each message,
/// document, alias and fragment gets that range as it is added, and so does
/// an event that states no range of its own. The reading order of messages
/// is their order in the step, not their ranges.
pub struct Sink<'a> {
    pub out: &'a mut Output,
    pub records: &'a mut Records,
    source: Range<u64>,
    /// A browser capture cites its body for every row, events included.
    capture: bool,
}

impl<'a> Sink<'a> {
    /// A sink whose rows cite `source`, the record's bytes in its input.
    pub fn new(out: &'a mut Output, records: &'a mut Records, source: Range<u64>) -> Self {
        Self {
            out,
            records,
            source,
            capture: false,
        }
    }

    /// A sink for one capture's body: every row cites the body, and an
    /// event's own stated range gives way to it.
    pub(crate) fn capture(out: &'a mut Output, records: &'a mut Records, body: Range<u64>) -> Self {
        Self {
            capture: true,
            ..Self::new(out, records, body)
        }
    }

    /// The bytes this sink's rows cite.
    pub fn source(&self) -> Range<u64> {
        self.source.clone()
    }

    /// Adds a message citing the record. The provider's own text, never
    /// the browser extension's page text, unless the caller says so on the
    /// returned row.
    pub fn push_message(
        &mut self,
        id_kind: polylogue_model::IdKind,
        message: polylogue_model::Message,
    ) -> &mut MessageRow {
        self.push_message_at(self.source(), id_kind, message)
    }

    /// Adds a message whose evidence is `range` rather than the record, such
    /// as a document's header outside the record that states it.
    pub fn push_message_at(
        &mut self,
        range: Range<u64>,
        id_kind: polylogue_model::IdKind,
        message: polylogue_model::Message,
    ) -> &mut MessageRow {
        self.out.messages.push(MessageRow {
            response: None,
            page_text: false,
            id_kind,
            offset: range.start,
            end: range.end,
            message,
            attributes: Default::default(),
        });
        self.out.messages.last_mut().expect("message just added")
    }

    pub fn push_document(&mut self, document: polylogue_model::Document) {
        self.out.documents.push(DocumentRow {
            offset: self.source.start,
            end: self.source.end,
            document,
        });
    }

    /// Adds a record that stands for `target` in a chain of parents.
    pub fn push_alias(
        &mut self,
        name: polylogue_model::MessageId,
        target: Option<polylogue_model::MessageId>,
    ) {
        self.out.aliases.push(Alias {
            offset: self.source.start,
            end: self.source.end,
            name,
            target,
        });
    }

    pub fn push_fragment(
        &mut self,
        record: polylogue_model::bundle::fragments::TextFragmentRecord,
    ) {
        self.out.fragments.push(FragmentRow {
            offset: self.source.start,
            end: self.source.end,
            record,
        });
    }

    /// Adds an event with nothing else said about it.
    pub fn push_event(&mut self, event: polylogue_model::Event) {
        self.push_event_row(event.into());
    }

    /// Adds an event row. An event that states its own range keeps it,
    /// except in a capture, whose body is the evidence of all it holds.
    pub fn push_event_row(&mut self, mut row: EventRow) {
        if self.capture || row.event.range.is_none() {
            row.event.range = Some((self.source.start, self.source.end));
        }
        self.out.events.push(row);
    }
}

pub fn session_id(origin: &str, native: &str) -> Option<SessionId> {
    Some(SessionId::new(
        Origin::new(origin).ok()?,
        NativeId::new(native).ok()?,
    ))
}

pub fn message_id(origin: &str, native: &str) -> Option<MessageId> {
    Some(MessageId::new(
        Origin::new(origin).ok()?,
        NativeId::new(native).ok()?,
    ))
}

/// Native message IDs a conversation states but its reader refuses (a role
/// it does not know), each with the parent the refused message names. A
/// message whose parent was refused takes the nearest stored message above
/// it, so no parent names a message that is not stored.
#[derive(Default)]
pub(crate) struct RefusedMessages<'a>(std::collections::HashMap<&'a str, Option<&'a str>>);

impl<'a> RefusedMessages<'a> {
    pub(crate) fn insert(&mut self, id: &'a str, parent: Option<&'a str>) {
        self.0.insert(id, parent);
    }

    /// The nearest stated parent that is not refused.
    pub(crate) fn parent(&self, mut parent: Option<&'a str>) -> Option<&'a str> {
        // Each step leaves one refused message; more steps than refused
        // messages means the parents form a cycle.
        for _ in 0..=self.0.len() {
            match parent {
                Some(id) if self.0.contains_key(id) => parent = self.0[id],
                other => return other,
            }
        }
        None
    }
}

/// The first non-whitespace byte of a document.
pub(crate) fn first_byte(head: &[u8]) -> Option<u8> {
    head.iter().copied().find(|b| !b.is_ascii_whitespace())
}

/// Whether a file's first bytes can begin a stream of JSON object lines: no
/// content yet, or an object.
pub(crate) fn starts_object_lines(head: &[u8]) -> bool {
    first_byte(head).is_none_or(|byte| byte == b'{')
}

/// The first key of the first object in a document's first bytes: in
/// `[{"uuid": …` it is `uuid`, in `{"source": …` it is `source`. Exports
/// that share a file name (`conversations.json`) are told apart by it.
pub fn first_key(head: &[u8]) -> Option<&str> {
    let mut rest = head;
    let skip = |r: &mut &[u8]| {
        while let [b, tail @ ..] = *r
            && b.is_ascii_whitespace()
        {
            *r = tail;
        }
    };
    skip(&mut rest);
    if let [b'[', tail @ ..] = rest {
        rest = tail;
        skip(&mut rest);
    }
    let [b'{', tail @ ..] = rest else {
        return None;
    };
    rest = tail;
    skip(&mut rest);
    let [b'"', tail @ ..] = rest else {
        return None;
    };
    let end = tail.iter().position(|&b| b == b'"')?;
    std::str::from_utf8(&tail[..end]).ok()
}

/// What a recognizer sees of a file: its first bytes and, when the whole
/// document was read for it (an import), its top-level structure. A file
/// found at an origin's location is recognized from its first bytes alone.
#[derive(Debug, Clone, Copy)]
pub struct Head<'a> {
    /// The first [`HEAD_LEN`] bytes, after a byte order mark.
    pub bytes: &'a [u8],
    pub shape: Option<&'a Shape>,
}

impl<'a> Head<'a> {
    /// The first bytes alone.
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, shape: None }
    }

    /// The kind of the top-level value: from the whole document when it was
    /// read, else from the first byte.
    pub fn top(&self) -> Option<Kind> {
        match self.shape {
            Some(shape) => shape.top,
            None => first_byte(self.bytes).map(|byte| match byte {
                b'{' => Kind::Object,
                b'[' => Kind::Array,
                b'"' => Kind::String,
                _ => Kind::Other,
            }),
        }
    }

    /// Whether the top-level object, or an array's first element, has
    /// `key`. Without the whole document only the first key is known.
    pub(crate) fn has(&self, key: ShapeKey) -> bool {
        match self.shape {
            Some(shape) => shape.keys.contains_key(&key),
            None => first_key(self.bytes).map(ShapeKey::from_str) == Some(key),
        }
    }

    /// Whether the top-level object, or an array's first element, holds
    /// `key` with a value of `kind`. Field order and a long first value do
    /// not matter. Without the whole document only the first key is known,
    /// and its value is assumed to be of `kind`.
    pub(crate) fn holds(&self, key: ShapeKey, kind: Kind) -> bool {
        match self.shape {
            Some(shape) => shape.keys.get(&key) == Some(&kind),
            None => first_key(self.bytes).map(ShapeKey::from_str) == Some(key),
        }
    }

    /// Whether the first element of the array under the top-level `array`
    /// holds `key` with a value of `kind`. Known only when the whole document
    /// was read.
    pub(crate) fn first_element_holds(&self, array: ShapeKey, key: ShapeKey, kind: Kind) -> bool {
        self.shape.is_some_and(|shape| {
            shape
                .first_elements
                .get(&array)
                .and_then(|keys| keys.get(&key))
                == Some(&kind)
        })
    }
}

/// The kind of a JSON value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Object,
    Array,
    String,
    Other,
}

/// External field names that an origin can ask about during recognition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ShapeKey {
    Characters,
    ChatMessages,
    #[serde(rename = "chunkedPrompt")]
    ChunkedPrompt,
    Conversation,
    ConversationId,
    Conversations,
    CurrentNode,
    Docs,
    Id,
    Mapping,
    Messages,
    PromptTemplate,
    Provider,
    #[serde(rename = "resourceSpans")]
    ResourceSpans,
    Responses,
    #[serde(rename = "sessionId")]
    SessionId,
    Turns,
    Uuid,
    Version,
    #[serde(other)]
    Unknown,
}

impl ShapeKey {
    fn from_str(key: &str) -> Self {
        use serde::de::value::{Error, StrDeserializer};
        serde::Deserialize::deserialize(StrDeserializer::<Error>::new(key)).unwrap_or(Self::Unknown)
    }
}

/// A JSON document's top-level structure: what it is, and the keys of its
/// top-level object (or of an array's first element) used by recognition.
/// Read through the whole stream, retaining only the kinds of known fields.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Shape {
    /// The kind of the top-level value; `None` for an empty document.
    top: Option<Kind>,
    keys: BTreeMap<ShapeKey, Kind>,
    /// For each known top-level key that holds an array, the keys of the
    /// array's first element (empty when it is not an object).
    first_elements: BTreeMap<ShapeKey, BTreeMap<ShapeKey, Kind>>,
}

impl Shape {
    /// The shape of the JSON document `reader` holds, after a byte order
    /// mark; `None` when it is not one complete JSON value.
    pub fn read(reader: impl Read) -> Option<Shape> {
        let mut reader = io::BufReader::new(reader);
        let mut mark = [0u8; 3];
        let n = read_up_to(&mut reader, &mut mark).ok()?;
        let start: &[u8] = if mark[..n] == *BYTE_ORDER_MARK {
            &[]
        } else {
            &mark[..n]
        };
        let mut de = serde_json::Deserializer::from_reader(start.chain(reader));
        let node = serde::de::DeserializeSeed::deserialize(Probe { depth: 3 }, &mut de).ok()?;
        de.end().ok()?;
        Some(node.into_shape())
    }
}

fn read_up_to(reader: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..])? {
            0 => break,
            n => filled += n,
        }
    }
    Ok(filled)
}

/// A JSON value as far as recognition reads it: its kind, the kinds of its
/// known keys when it is an object, and its first element when it is an
/// array, each to a bounded depth. Everything deeper is skipped unread.
#[derive(Default)]
struct Node {
    kind: Option<Kind>,
    keys: BTreeMap<ShapeKey, Node>,
    first: Option<Box<Node>>,
}

impl Node {
    fn kinds(&self) -> BTreeMap<ShapeKey, Kind> {
        self.keys
            .iter()
            .filter_map(|(key, node)| Some((*key, node.kind?)))
            .collect()
    }
}

/// Reads a [`Node`], looking `depth` levels into objects and arrays.
#[derive(Clone, Copy)]
struct Probe {
    depth: u8,
}

impl<'de> serde::de::DeserializeSeed<'de> for Probe {
    type Value = Node;
    fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<Node, D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> serde::de::Visitor<'de> for Probe {
    type Value = Node;
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a JSON value")
    }
    fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<Node, M::Error> {
        use serde::de::IgnoredAny;
        let mut node = Node::of(Kind::Object);
        if self.depth == 0 {
            while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
            return Ok(node);
        }
        let inner = Probe {
            depth: self.depth - 1,
        };
        while let Some(key) = map.next_key::<ShapeKey>()? {
            if key == ShapeKey::Unknown {
                map.next_value::<IgnoredAny>()?;
            } else {
                node.keys.insert(key, map.next_value_seed(inner)?);
            }
        }
        Ok(node)
    }
    fn visit_seq<S: serde::de::SeqAccess<'de>>(self, mut seq: S) -> Result<Node, S::Error> {
        let mut node = Node::of(Kind::Array);
        if self.depth > 0 {
            node.first = seq
                .next_element_seed(Probe {
                    depth: self.depth - 1,
                })?
                .map(Box::new);
        }
        while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
        Ok(node)
    }
    fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Node, E> {
        Ok(Node::of(Kind::String))
    }
    fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Node, E> {
        Ok(Node::of(Kind::Other))
    }
    fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Node, E> {
        Ok(Node::of(Kind::Other))
    }
    fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Node, E> {
        Ok(Node::of(Kind::Other))
    }
    fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Node, E> {
        Ok(Node::of(Kind::Other))
    }
    fn visit_unit<E: serde::de::Error>(self) -> Result<Node, E> {
        Ok(Node::of(Kind::Other))
    }
}

impl Node {
    fn of(kind: Kind) -> Self {
        Self {
            kind: Some(kind),
            ..Self::default()
        }
    }

    /// The recognition shape of a top-level value read to depth 3: a
    /// top-level object's member arrays keep their first element's keys; a
    /// top-level array contributes its first element's keys.
    fn into_shape(self) -> Shape {
        match self.kind {
            Some(Kind::Object) => Shape {
                top: self.kind,
                keys: self.kinds(),
                first_elements: self
                    .keys
                    .iter()
                    .filter(|(_, node)| node.kind == Some(Kind::Array))
                    .map(|(key, node)| {
                        (
                            *key,
                            node.first.as_deref().map(Node::kinds).unwrap_or_default(),
                        )
                    })
                    .collect(),
            },
            Some(Kind::Array) => Shape {
                top: self.kind,
                keys: self.first.as_deref().map(Node::kinds).unwrap_or_default(),
                first_elements: BTreeMap::new(),
            },
            top => Shape {
                top,
                ..Shape::default()
            },
        }
    }
}

/// A time written either as epoch seconds or as an RFC 3339 string.
pub(crate) fn time_of(v: &Json) -> Option<crate::time::SourceTime> {
    crate::time::epoch_seconds(v).or_else(|| crate::time::rfc3339(v))
}

/// Text of `content`: a non-empty string, or the non-empty text of its
/// parts (strings, or objects' `text`) joined by newlines.
pub fn text_of(content: Option<&Json>) -> Option<String> {
    match content? {
        Json::String(s) if !s.is_empty() => Some(s.clone()),
        Json::Array(parts) => {
            let texts: Vec<&str> = parts
                .iter()
                .filter_map(|p| p.as_str().or_else(|| p.str("text")))
                .filter(|s| !s.is_empty())
                .collect();
            (!texts.is_empty()).then(|| texts.join("\n"))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests;
