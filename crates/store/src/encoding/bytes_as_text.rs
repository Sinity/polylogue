//! Byte fields of prepared rows as base64 text when they are written to a
//! work file as JSON. JSON has no bytes: by default every byte becomes a
//! number in an array, about four characters each, which the index writer
//! then parses back number by number. Used with `#[serde(with = ...)]` on
//! fields of `Vec<u8>` and `[u8; 32]`.
use base64::Engine as _;
use serde::{Deserializer, Serializer, de};

const BASE64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

pub(crate) fn serialize<S: Serializer>(bytes: &impl AsRef<[u8]>, to: S) -> Result<S::Ok, S::Error> {
    to.serialize_str(&BASE64.encode(bytes.as_ref()))
}

pub(crate) fn deserialize<'de, D, T>(from: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: TryFrom<Vec<u8>>,
{
    struct Text;
    impl de::Visitor<'_> for Text {
        type Value = Vec<u8>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bytes as base64 text")
        }
        fn visit_str<E: de::Error>(self, text: &str) -> Result<Vec<u8>, E> {
            BASE64.decode(text).map_err(E::custom)
        }
    }
    let bytes = from.deserialize_str(Text)?;
    let length = bytes.len();
    // T can return the full byte vector on failure. Expose only its size.
    match T::try_from(bytes) {
        Ok(value) => Ok(value),
        Err(_) => Err(de::Error::custom(format!(
            "{length} bytes do not fit the field"
        ))),
    }
}
