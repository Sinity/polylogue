//! Reads one large JSON document by position: the caller walks its wrapper
//! and takes each value whole or decoded. The reader finds where a value
//! ends; serde decides whether what it holds is JSON.

use super::{ScanError, ScanStats};
use crate::document::BYTE_ORDER_MARK;
use polylogue_model::Json;
use serde::de::DeserializeOwned;
use serde_json::value::RawValue;
use std::io::{self, BufRead, BufReader, Read};
use std::ops::Range;

/// Serde's own limit on values it decodes, for wrappers walked here.
const DEEPEST: usize = 128;

type Source<R> = io::Chain<io::Cursor<Vec<u8>>, BufReader<R>>;

pub(super) struct Reader<R> {
    source: Source<R>,
    /// Bytes of the input before the next one, a byte order mark included.
    position: u64,
    depth: usize,
    pub(super) stats: ScanStats,
}

impl<R: Read> Reader<R> {
    pub(super) fn new(source: R) -> Result<Self, ScanError> {
        let mut source = BufReader::new(source);
        let mut head = Vec::new();
        (&mut source)
            .take(BYTE_ORDER_MARK.len() as u64)
            .read_to_end(&mut head)
            .map_err(input)?;
        let mut position = 0;
        if head == BYTE_ORDER_MARK {
            position = head.len() as u64;
            head.clear();
        }
        Ok(Self {
            source: io::Cursor::new(head).chain(source),
            position,
            depth: 0,
            stats: ScanStats::default(),
        })
    }

    pub(super) fn position(&self) -> u64 {
        self.position
    }

    /// The next byte that is not whitespace, left unread.
    pub(super) fn peek(&mut self) -> Result<Option<u8>, ScanError> {
        loop {
            let bytes = self.source.fill_buf().map_err(input)?;
            if bytes.is_empty() {
                return Ok(None);
            }
            let blank = bytes.iter().take_while(|byte| is_blank(**byte)).count();
            let next = bytes.get(blank).copied();
            self.take(blank);
            if next.is_some() {
                return Ok(next);
            }
        }
    }

    fn take(&mut self, bytes: usize) {
        self.source.consume(bytes);
        self.position += bytes as u64;
    }

    /// Reads one of the bytes `any`, or says that `expected` is missing.
    fn mark(&mut self, any: &[u8], expected: &str) -> Result<u8, ScanError> {
        match self.peek()? {
            Some(byte) if any.contains(&byte) => {
                self.take(1);
                Ok(byte)
            }
            Some(_) => Err(self.refuse(&format!("expected {expected}"))),
            None => Err(ScanError::ends_early(&format!(
                "expected {expected} at byte {}",
                self.position
            ))),
        }
    }

    pub(super) fn refuse(&self, problem: &str) -> ScanError {
        ScanError::malformed(format!("{problem} at byte {}", self.position))
    }

    /// Nothing may follow the document.
    pub(super) fn end(mut self) -> Result<ScanStats, ScanError> {
        match self.peek()? {
            None => Ok(self.stats),
            Some(_) => Err(self.refuse("trailing characters")),
        }
    }

    /// Walks an array: `each` reads one element.
    pub(super) fn array(
        &mut self,
        mut each: impl FnMut(&mut Self) -> Result<(), ScanError>,
    ) -> Result<(), ScanError> {
        self.collection(b'[', "an array", b']', "`,` or `]`", |reader| each(reader))
    }

    /// Walks an object: `each` is given a key and reads its value.
    pub(super) fn object(
        &mut self,
        mut each: impl FnMut(&mut Self, String) -> Result<(), ScanError>,
    ) -> Result<(), ScanError> {
        self.collection(b'{', "an object", b'}', "`,` or `}`", |reader| {
            let key = reader.key()?;
            reader.mark(b":", "`:`")?;
            each(reader, key)
        })
    }

    /// The value of the field `name` of the object that follows. Reads no
    /// further than that value.
    pub(super) fn field(&mut self, name: &str) -> Result<Option<Json>, ScanError> {
        self.mark(b"{", "an object")?;
        if self.peek()? == Some(b'}') {
            return Ok(None);
        }
        loop {
            let key = self.key()?;
            self.mark(b":", "`:`")?;
            if key == name {
                return self.value().map(Some);
            }
            self.skip()?;
            if self.mark(b",}", "`,` or `}`")? == b'}' {
                return Ok(None);
            }
        }
    }

    fn collection(
        &mut self,
        open: u8,
        name: &str,
        close: u8,
        or_close: &str,
        mut each: impl FnMut(&mut Self) -> Result<(), ScanError>,
    ) -> Result<(), ScanError> {
        self.mark(&[open], name)?;
        self.depth += 1;
        if self.depth > DEEPEST {
            return Err(self.refuse("recursion limit exceeded"));
        }
        if self.peek()? == Some(close) {
            self.take(1);
        } else {
            loop {
                each(self)?;
                if self.mark(&[b',', close], or_close)? == close {
                    break;
                }
            }
        }
        self.depth -= 1;
        Ok(())
    }

    fn key(&mut self) -> Result<String, ScanError> {
        if self.peek()? != Some(b'"') {
            self.mark(b"\"", "an object key")?;
        }
        // Nearly every key is in the buffer and written as it reads; serde
        // decodes, or refuses, the others.
        let bytes = &self.source.fill_buf().map_err(input)?[1..];
        let plain = bytes
            .iter()
            .position(|byte| matches!(byte, b'"' | b'\\' | ..0x20))
            .filter(|end| bytes[*end] == b'"')
            .and_then(|end| std::str::from_utf8(&bytes[..end]).ok());
        match plain.map(str::to_owned) {
            Some(key) => {
                self.take(key.len() + 2);
                Ok(key)
            }
            None => self.value(),
        }
    }

    /// Hands over one value with the range of its bytes. Only it is held.
    pub(super) fn element(
        &mut self,
        item: impl FnOnce(Range<u64>, &RawValue) -> Result<(), String>,
    ) -> Result<(), ScanError> {
        let mut bytes = Vec::new();
        let start = self
            .one_value(|value| value.read_to_end(&mut bytes).map_err(input))?
            .0;
        let raw = String::from_utf8(bytes)
            .map_err(serde::de::Error::custom)
            .and_then(RawValue::from_string)
            .map_err(|error| in_value(error, start))?;
        let length = raw.get().len();
        self.stats.elements += 1;
        self.stats.peak_element_bytes = self.stats.peak_element_bytes.max(length);
        item(start..start + length as u64, &raw).map_err(ScanError::Callback)
    }

    /// Decodes one value as it is read.
    pub(super) fn value<T: DeserializeOwned>(&mut self) -> Result<T, ScanError> {
        let (start, value) = self.one_value(|value| {
            let mut decoder = serde_json::Deserializer::from_reader(value);
            Ok(T::deserialize(&mut decoder).and_then(|value| decoder.end().map(|()| value)))
        })?;
        value.map_err(|error| in_value(error, start))
    }

    pub(super) fn skip(&mut self) -> Result<(), ScanError> {
        self.value::<serde::de::IgnoredAny>().map(drop)
    }

    /// Passes over one value of bytes already known to be JSON.
    pub(super) fn pass(&mut self) -> Result<(), ScanError> {
        self.one_value(|value| {
            while !value.ended {
                let bytes = value.reader.source.fill_buf().map_err(input)?;
                if bytes.is_empty() {
                    break;
                }
                let (length, ended) = value.extent.advance(bytes);
                value.reader.take(length);
                value.ended = ended;
            }
            Ok(())
        })
        .map(drop)
    }

    /// Gives `read` the bytes of the next value and no others.
    fn one_value<T>(
        &mut self,
        read: impl FnOnce(&mut Value<'_, R>) -> Result<T, ScanError>,
    ) -> Result<(u64, T), ScanError> {
        if matches!(self.peek()?, None | Some(b',' | b':' | b']' | b'}')) {
            self.mark(b"", "a value")?;
        }
        let start = self.position;
        let mut value = Value {
            reader: self,
            extent: Extent::default(),
            ended: false,
        };
        Ok((start, read(&mut value)?))
    }
}

/// The bytes of one value, which ends where its brackets close.
struct Value<'a, R> {
    reader: &'a mut Reader<R>,
    extent: Extent,
    ended: bool,
}

impl<R: Read> Read for Value<'_, R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.ended || out.is_empty() {
            return Ok(0);
        }
        let bytes = self.reader.source.fill_buf()?;
        let bytes = &bytes[..bytes.len().min(out.len())];
        let (length, ended) = self.extent.advance(bytes);
        out[..length].copy_from_slice(&bytes[..length]);
        self.reader.take(length);
        self.ended = ended;
        Ok(length)
    }
}

/// How much of a value has been passed: enough to find its end, not to
/// judge it.
#[derive(Default)]
struct Extent {
    depth: usize,
    in_string: bool,
    escaped: bool,
    in_scalar: bool,
}

impl Extent {
    /// How many of these bytes are the value's, and whether it ends there.
    fn advance(&mut self, bytes: &[u8]) -> (usize, bool) {
        let mut next = 0;
        while let Some(&byte) = bytes.get(next) {
            let at = next;
            next += 1;
            if self.in_string {
                if std::mem::take(&mut self.escaped) {
                    continue;
                }
                let Some(ahead) = memchr::memchr2(b'"', b'\\', &bytes[at..]) else {
                    break;
                };
                next = at + ahead + 1;
                self.escaped = bytes[next - 1] == b'\\';
                if !self.escaped {
                    self.in_string = false;
                    if self.depth == 0 {
                        return (next, true);
                    }
                }
            } else if self.in_scalar {
                if is_blank(byte) || matches!(byte, b',' | b':' | b']' | b'}') {
                    return (at, true);
                }
            } else {
                match byte {
                    b'"' => self.in_string = true,
                    b'{' | b'[' => self.depth += 1,
                    b'}' | b']' => {
                        self.depth -= 1;
                        if self.depth == 0 {
                            return (at + 1, true);
                        }
                    }
                    _ => self.in_scalar = self.depth == 0,
                }
            }
        }
        (bytes.len(), false)
    }
}

fn is_blank(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

fn input(error: io::Error) -> ScanError {
    ScanError::Input(serde_json::Error::io(error))
}

/// Serde counts lines and columns from the value's first byte.
fn in_value(error: serde_json::Error, start: u64) -> ScanError {
    if error.is_io() {
        return ScanError::Input(error);
    }
    let problem = format!("{error} of the value at byte {start}");
    if error.is_eof() {
        ScanError::ends_early(&problem)
    } else {
        ScanError::malformed(problem)
    }
}
