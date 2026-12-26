use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IdError {
    #[error("origin {0:?} must be lowercase ASCII letters, digits and '-'")]
    BadOrigin(String),
    #[error("native id must not be empty")]
    EmptyNative,
    #[error("id {0:?} has no origin prefix")]
    NoOrigin(String),
    #[error("blob hash {0:?} is not 64 hex digits")]
    BadHash(String),
    #[error("run id {0:?} must be a lowercase hyphenated UUID")]
    BadRun(String),
}

/// The format family a session came from: `claude-code`, `codex`,
/// `chatgpt`. It never contains a colon, so `origin:native` splits at the
/// first colon.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Origin(String);

impl Origin {
    pub fn new(name: &str) -> Result<Self, IdError> {
        let ok = !name.is_empty()
            && name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
        if ok {
            Ok(Self(name.to_owned()))
        } else {
            Err(IdError::BadOrigin(name.to_owned()))
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Origin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// An identifier as the source wrote it. Opaque; may contain colons.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct NativeId(String);

impl NativeId {
    pub fn new(id: &str) -> Result<Self, IdError> {
        if id.is_empty() {
            Err(IdError::EmptyNative)
        } else {
            Ok(Self(id.to_owned()))
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for NativeId {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = String::deserialize(d)?;
        Self::new(&text).map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for NativeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A run identity Polylogue makes itself, in canonical UUID spelling. This is not
/// a provider ID or a caller's retry key; the stored run establishes existence.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RunId(String);

/// Whether `text` has a UUID's shape: hexadecimal digits in groups of 8, 4,
/// 4, 4 and 12, joined by hyphens, in either case. Provider IDs of this
/// shape are written in whatever case the provider chose.
pub fn is_uuid(text: &str) -> bool {
    text.len() == 36
        && text.bytes().enumerate().all(|(i, byte)| {
            if matches!(i, 8 | 13 | 18 | 23) {
                byte == b'-'
            } else {
                byte.is_ascii_hexdigit()
            }
        })
}

impl RunId {
    /// A run ID Polylogue made: a UUID in its canonical lowercase spelling.
    pub fn parse(id: &str) -> Result<Self, IdError> {
        if is_uuid(id) && !id.bytes().any(|byte| byte.is_ascii_uppercase()) {
            Ok(Self(id.to_owned()))
        } else {
            Err(IdError::BadRun(id.to_owned()))
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for RunId {
    type Err = IdError;
    fn from_str(id: &str) -> Result<Self, Self::Err> {
        Self::parse(id)
    }
}

impl Serialize for RunId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for RunId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::parse(&String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

macro_rules! scoped_id {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name {
            origin: Origin,
            native: NativeId,
        }

        impl $name {
            pub fn new(origin: Origin, native: NativeId) -> Self {
                Self { origin, native }
            }

            pub fn origin(&self) -> &Origin {
                &self.origin
            }

            pub fn native(&self) -> &NativeId {
                &self.native
            }

            /// Parses `origin:native`, splitting at the first colon.
            pub fn parse(text: &str) -> Result<Self, IdError> {
                let (origin, native) = text
                    .split_once(':')
                    .ok_or_else(|| IdError::NoOrigin(text.to_owned()))?;
                Ok(Self::new(Origin::new(origin)?, NativeId::new(native)?))
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}:{}", self.origin, self.native)
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_newtype_struct("polylogue_reference", &self.to_string())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let text = String::deserialize(d)?;
                Self::parse(&text).map_err(serde::de::Error::custom)
            }
        }
    };
}

scoped_id!(
    /// A provider text document, independent of conversation/session identities.
    DocumentId
);

scoped_id!(
    /// `origin:native_id`. Stored session IDs never change.
    SessionId
);

scoped_id!(
    /// A message's identity within its origin. A message copied into another
    /// session's file keeps this ID, so it is stored once, in the session
    /// where it originated.
    MessageId
);

/// BLAKE3 of a blob's bytes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlobHash(pub [u8; 32]);

impl BlobHash {
    pub fn of(bytes: &[u8]) -> Self {
        Self(*blake3::hash(bytes).as_bytes())
    }

    /// Hash all bytes through EOF and return the length of that same stream.
    pub fn of_reader(mut reader: impl std::io::Read) -> std::io::Result<(Self, u64)> {
        let mut hash = blake3::Hasher::new();
        let size = std::io::copy(&mut reader, &mut hash)?;
        Ok((Self(*hash.finalize().as_bytes()), size))
    }

    pub fn parse(hex: &str) -> Result<Self, IdError> {
        let mut out = [0u8; 32];
        if ::hex::decode_to_slice(hex, &mut out).is_err() {
            return Err(IdError::BadHash(hex.to_owned()));
        }
        Ok(Self(out))
    }
}

impl fmt::Display for BlobHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

impl fmt::Debug for BlobHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BlobHash({self})")
    }
}

impl Serialize for BlobHash {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for BlobHash {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = String::deserialize(d)?;
        Self::parse(&text).map_err(serde::de::Error::custom)
    }
}

impl Serialize for Origin {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for Origin {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = String::deserialize(d)?;
        Self::new(&text).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests;
