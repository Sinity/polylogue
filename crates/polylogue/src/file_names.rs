//! A native ID as one file name: ASCII letters, digits, `-` and `_` stay, and
//! every other byte of its UTF-8 is written `%XX` in uppercase, so an ID
//! holding `/` or `..` still names one file. Mailbox flags and bundle session
//! directories are named this way on disk.
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, utf8_percent_encode};

const ENCODED: &AsciiSet = &NON_ALPHANUMERIC.remove(b'-').remove(b'_');

pub(crate) fn encode(native: &str) -> String {
    utf8_percent_encode(native, ENCODED).to_string()
}
