//! The order of a session's rows: its messages, and among them its events
//! (docs/sessions.md, messages). Every reading of a session in order
//! compares these keys and nothing else.

use serde::{Deserialize, Serialize};

/// The bytes every order starts with: `00` and zeros for an unknown order
/// time, `01` and the time, or `02` and zeros after every placed row; then
/// `00` for a message or an event following one, `01` for an event placed
/// by itself, which so comes after the messages of the same order time.
const PLACE: usize = 1 + 8 + 1;
/// A message's order: its place, the first sixteen bytes of the BLAKE3 hash
/// of its input's ID, its sequence and its record position.
const MESSAGE: usize = PLACE + 16 + 8 + 8;
/// What orders events at one place: position in the input, then start of
/// the record.
const EVENT_TAIL: usize = 8 + 8;

/// Follows a message's order: `00` and the message's ID, or `01` and the
/// [`EVENT_TAIL`] of an event following it.
const OF_MESSAGE: u8 = 0;
const OF_EVENT: u8 = 1;

/// A number as bytes that compare as it does.
fn sortable(n: i64) -> [u8; 8] {
    ((n as u64) ^ (1 << 63)).to_be_bytes()
}

/// The inclusive lower bound of ordered rows at this order time.
/// Order time can differ from the message's recorded timestamp.
pub fn time_prefix(ms: i64) -> [u8; 9] {
    let mut prefix = [1; 9];
    prefix[1..].copy_from_slice(&sortable(ms));
    prefix
}

/// A message's `session_order`: bytes that compare as (order time, input,
/// sequence, record position), an unknown time first. The input's digest
/// orders inputs by their content and never by arrival.
pub fn message_order(
    order_time: Option<i64>,
    input: &str,
    sequence: i64,
    record_position: i64,
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(MESSAGE);
    match order_time {
        None => bytes.extend_from_slice(&[0; 9]),
        Some(ms) => bytes.extend_from_slice(&time_prefix(ms)),
    }
    bytes.push(OF_MESSAGE);
    bytes.extend_from_slice(&blake3::hash(input.as_bytes()).as_bytes()[..16]);
    bytes.extend_from_slice(&sortable(sequence));
    bytes.extend_from_slice(&sortable(record_position));
    bytes
}

/// An event's `session_order`. It goes right after the message it names
/// when its session shows that message, whatever its own time; otherwise
/// before the first message with a later order time; and without a time
/// after every placed row. Events at one place read by position, then by
/// record start; the event's ID breaks a remaining tie.
pub fn event_order(
    shown_anchor: Option<&[u8]>,
    at: Option<i64>,
    position: i64,
    start: i64,
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(MESSAGE + 1 + EVENT_TAIL);
    match (shown_anchor, at) {
        (Some(message), _) => bytes.extend_from_slice(message),
        (None, Some(ms)) => bytes.extend_from_slice(&time_prefix(ms)),
        (None, None) => {
            bytes.push(2);
            bytes.extend_from_slice(&[0; 8]);
        }
    }
    bytes.push(OF_EVENT);
    bytes.extend_from_slice(&sortable(position));
    bytes.extend_from_slice(&sortable(start));
    bytes
}

/// The order time a message's order was made with.
pub fn order_time(message_order: &[u8]) -> Option<i64> {
    let time: [u8; 8] = message_order.get(1..9)?.try_into().ok()?;
    (message_order.first() == Some(&1)).then(|| (u64::from_be_bytes(time) ^ (1 << 63)) as i64)
}

/// A row's place in its session, as stored bytes: a message's order, `00`
/// and its ID, or an event's order and its ID. No order of an event is a
/// prefix of another, so keys compare as (`session_order`, ID) does. The
/// empty key comes before every row and `FF` after every row.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Key(pub Vec<u8>);

impl Key {
    pub fn start() -> Self {
        Self(Vec::new())
    }

    /// After every row: what a cause outside the session's rows marks.
    pub fn past_every_row() -> Self {
        Self(vec![0xFF])
    }

    pub fn message(order: &[u8], id: &str) -> Self {
        Self([order, &[OF_MESSAGE], id.as_bytes()].concat())
    }

    pub fn event(order: &[u8], id: &str) -> Self {
        Self([order, id.as_bytes()].concat())
    }

    /// The bytes of the row's `session_order`, and whether it is an event's.
    fn order_length(&self) -> (usize, bool) {
        let bytes = &self.0;
        if bytes.get(PLACE - 1) == Some(&OF_EVENT) {
            (PLACE + EVENT_TAIL, true)
        } else if bytes.get(MESSAGE) == Some(&OF_EVENT) {
            (MESSAGE + 1 + EVENT_TAIL, true)
        } else {
            (MESSAGE.min(bytes.len()), false)
        }
    }

    /// The `session_order` the key starts with.
    pub fn order(&self) -> &[u8] {
        &self.0[..self.order_length().0]
    }

    /// The ID of the row the key names; empty for a key that names none.
    pub fn id(&self) -> &str {
        let (length, event) = self.order_length();
        let id = self.0.get(length + usize::from(!event)..).unwrap_or(&[]);
        std::str::from_utf8(id).unwrap_or_default()
    }

    /// The ID of the message the key names; `None` for an event or a key
    /// that names no row.
    pub fn message_id(&self) -> Option<&str> {
        let (length, event) = self.order_length();
        (!event && self.0.len() > length).then(|| self.id())
    }

    pub fn is_start(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether the row is an event after every placed row.
    pub fn is_unplaced(&self) -> bool {
        self.0.first() == Some(&2)
    }

    /// The row the key names, as a log line says it.
    pub fn row(&self) -> String {
        if self.is_start() {
            return "the first row".into();
        }
        if *self >= Self::past_every_row() {
            return "no row".into();
        }
        let order = hex::encode(self.order());
        match self.message_id() {
            Some(id) => format!("message {id} at {order}"),
            None => format!("event {} at {order}", self.id()),
        }
    }
}

#[cfg(test)]
mod tests;
