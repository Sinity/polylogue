//! The escapes of a reference's ID parts (docs/references.md#escapes).
//!
//! A part escapes only the separators that would change how its form splits;
//! every other character, `:` and `~` included, is written as it is, so an ID
//! with none of them prints unchanged. An escape is `%` and two uppercase hex
//! digits of a UTF-8 byte, as in the shared references crate. A `%` followed
//! by two hex digits is itself written `%25`; any other `%` stays literal.
//! Decoding reads every `%XX` in an escaped part, in either case.

use std::borrow::Cow;
use std::fmt::{self, Write};

/// An ID part's place in its form, which fixes what it escapes.
#[derive(Debug, Clone, Copy)]
pub(super) enum Part {
    /// A message ID in `message:<id>` or `message:<id>..<id>`: a `.` followed
    /// by a `.` or ending the ID, so the text holds no `..` and ends in none.
    Message,
    /// The session of `tool:<session>#<call id>`.
    ToolSession,
    /// The root of `annotation:`, `alternate:`, `page:` and `role:`.
    Root,
    /// The revision after a root's `@`.
    Revision,
    /// The key of `query:<key>(…)`.
    QueryKey,
    /// A parameter name inside `query:<key>(…)`.
    ParameterName,
    /// A parameter value inside `query:<key>(…)`.
    ParameterValue,
    /// The ID of `result:<id>#<row>`.
    Result,
    /// The path of `file:<path>@<commit>`.
    FilePath,
}

impl Part {
    fn separators(self) -> &'static [char] {
        match self {
            Self::Message => &[],
            Self::ToolSession | Self::Revision | Self::Result => &['#'],
            Self::Root | Self::FilePath => &['@', '#'],
            Self::QueryKey => &['('],
            Self::ParameterName => &['=', ','],
            Self::ParameterValue => &[','],
        }
    }
}

/// Writes `text` as the part `part`.
pub(super) fn write(f: &mut impl Write, text: &str, part: Part) -> fmt::Result {
    let separators = part.separators();
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let next = chars.peek().map(|(_, next)| *next);
        let escaped = separators.contains(&c)
            || (c == '%' && starts_escape(&text.as_bytes()[at..]))
            || (matches!(part, Part::Message) && c == '.' && matches!(next, Some('.') | None));
        if escaped {
            let mut buffer = [0u8; 4];
            for byte in c.encode_utf8(&mut buffer).bytes() {
                write!(f, "%{byte:02X}")?;
            }
        } else {
            f.write_char(c)?;
        }
    }
    Ok(())
}

/// A part as written, with its escapes read. Fails only when they do not
/// decode to UTF-8 text.
pub(super) fn read(text: &str) -> Result<Cow<'_, str>, NotUtf8> {
    if !text.contains('%') {
        return Ok(Cow::Borrowed(text));
    }
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        if starts_escape(&bytes[at..]) {
            out.push(hex(bytes[at + 1]) << 4 | hex(bytes[at + 2]));
            at += 3;
        } else {
            out.push(bytes[at]);
            at += 1;
        }
    }
    String::from_utf8(out).map(Cow::Owned).map_err(|_| NotUtf8)
}

fn starts_escape(bytes: &[u8]) -> bool {
    bytes.len() >= 3
        && bytes[0] == b'%'
        && bytes[1].is_ascii_hexdigit()
        && bytes[2].is_ascii_hexdigit()
}

fn hex(digit: u8) -> u8 {
    (digit as char)
        .to_digit(16)
        .expect("checked to be a hex digit") as u8
}

/// Escapes in a reference that do not decode to UTF-8 text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct NotUtf8;
