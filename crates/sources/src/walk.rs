//! The one walk over a JSON value. It tells a [`Shape`] each value it meets,
//! from a value a parser has decoded or from bytes as they are read. What a
//! parser's declaration does not expect ([`crate::fields`]) and an inferred
//! schema ([`crate::schema`]) are both made from it.

use polylogue_model::JsonType;
use serde::Deserialize;
use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use std::borrow::Cow;
use std::fmt;

/// What is made of a walked value.
pub(crate) trait Shape {
    /// Where a value is.
    type At: Copy;

    /// The place one step below the value at `at`; none when nothing is made
    /// of the values there, which are then passed over.
    fn below(&mut self, at: Self::At, step: Step<'_>) -> Option<Self::At>;

    /// The value at `at`, told after what it holds.
    fn value(&mut self, at: Self::At, met: Met<'_>, path: &Path<'_>);
}

/// What the walk says of one value.
#[derive(Clone, Copy)]
pub(crate) struct Met<'a> {
    pub json_type: JsonType,
    /// A number written without a fraction or an exponent.
    pub integer: bool,
    /// A string's text.
    pub text: Option<&'a str>,
    /// A scalar or an empty container.
    pub leaf: bool,
}

/// One step into a value: an object's key or an array's element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step<'a> {
    Key(&'a str),
    Element,
}

/// The steps from the record to a value, linked through the walk's frames:
/// they are written out only where a path is wanted.
#[derive(Clone, Copy)]
pub(crate) struct Path<'a>(Option<(&'a Path<'a>, Step<'a>)>);

impl<'a> Path<'a> {
    /// The steps, from the record down.
    pub fn steps(&self) -> Vec<Step<'a>> {
        let mut steps = Vec::new();
        let mut at = *self;
        while let Some((above, step)) = at.0 {
            steps.push(step);
            at = *above;
        }
        steps.reverse();
        steps
    }
}

/// A value to walk, at `at`.
pub(crate) struct Walk<'w, S: Shape> {
    shape: &'w mut S,
    at: S::At,
    path: Path<'w>,
}

impl<'w, S: Shape> Walk<'w, S> {
    /// A whole record.
    pub fn new(shape: &'w mut S, at: S::At) -> Self {
        Self {
            shape,
            at,
            path: Path(None),
        }
    }

    fn tell(self, json_type: JsonType, leaf: bool) {
        self.scalar(Met {
            json_type,
            integer: false,
            text: None,
            leaf,
        });
    }

    fn number(self, integer: bool) {
        self.scalar(Met {
            json_type: JsonType::Number,
            integer,
            text: None,
            leaf: true,
        });
    }

    fn scalar(self, met: Met<'_>) {
        self.shape.value(self.at, met, &self.path);
    }
}

/// A level of nesting is sure of this much stack, and is given more when
/// less is left: how deep a value nests is up to its bytes.
const LEVEL_STACK: usize = 64 * 1024;
const MORE_STACK: usize = 1024 * 1024;

impl<'de, S: Shape> DeserializeSeed<'de> for Walk<'_, S> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, source: D) -> Result<(), D::Error> {
        stacker::maybe_grow(LEVEL_STACK, MORE_STACK, || source.deserialize_any(self))
    }
}

impl<'de, S: Shape> Visitor<'de> for Walk<'_, S> {
    type Value = ();

    fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str("a JSON value")
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        self.tell(JsonType::Null, true);
        Ok(())
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        self.tell(JsonType::Boolean, true);
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        self.number(true);
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        self.number(true);
        Ok(())
    }

    fn visit_u128<E>(self, _: u128) -> Result<(), E> {
        self.number(true);
        Ok(())
    }

    fn visit_i128<E>(self, _: i128) -> Result<(), E> {
        self.number(true);
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        self.number(false);
        Ok(())
    }

    fn visit_str<E>(self, text: &str) -> Result<(), E> {
        self.scalar(Met {
            json_type: JsonType::String,
            integer: false,
            text: Some(text),
            leaf: true,
        });
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<(), A::Error> {
        let mut empty = true;
        while items
            .next_element_seed(Element {
                of: Walk {
                    shape: &mut *self.shape,
                    at: self.at,
                    path: self.path,
                },
                empty: &mut empty,
            })?
            .is_some()
        {}
        self.tell(JsonType::Array, empty);
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut members: A) -> Result<(), A::Error> {
        let mut empty = true;
        while let Some(key) = members.next_key::<Key<'de>>()? {
            let Key::Name(name) = key else {
                let digits: Cow<'de, str> = members.next_value()?;
                self.number(!digits.contains(['.', 'e', 'E']));
                return Ok(());
            };
            empty = false;
            let step = Step::Key(&name);
            let Some(at) = self.shape.below(self.at, step) else {
                members.next_value::<IgnoredAny>()?;
                continue;
            };
            members.next_value_seed(Walk {
                shape: &mut *self.shape,
                at,
                path: Path(Some((&self.path, step))),
            })?;
        }
        self.tell(JsonType::Object, empty);
        Ok(())
    }
}

/// One element of the array `of`: its place is made once it is known to be
/// there.
struct Element<'w, S: Shape> {
    of: Walk<'w, S>,
    empty: &'w mut bool,
}

impl<'de, S: Shape> DeserializeSeed<'de> for Element<'_, S> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, source: D) -> Result<(), D::Error> {
        *self.empty = false;
        let Walk { shape, at, path } = self.of;
        let Some(at) = shape.below(at, Step::Element) else {
            return IgnoredAny::deserialize(source).map(drop);
        };
        Walk {
            shape,
            at,
            path: Path(Some((&path, Step::Element))),
        }
        .deserialize(source)
    }
}

/// An object's key, or serde_json's stand-in for a number it keeps as
/// written: an object with one key, lent from the program. A key read from a
/// document is never lent by a reader, so a document that holds the same
/// name still has an object there.
enum Key<'de> {
    Name(Cow<'de, str>),
    Number,
}

const NUMBER: &str = "$serde_json::private::Number";

impl<'de> Deserialize<'de> for Key<'de> {
    fn deserialize<D: Deserializer<'de>>(source: D) -> Result<Self, D::Error> {
        struct Name;
        impl<'de> Visitor<'de> for Name {
            type Value = Key<'de>;
            fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
                out.write_str("an object key")
            }
            fn visit_borrowed_str<E>(self, name: &'de str) -> Result<Key<'de>, E> {
                Ok(if name == NUMBER {
                    Key::Number
                } else {
                    Key::Name(Cow::Borrowed(name))
                })
            }
            fn visit_str<E>(self, name: &str) -> Result<Key<'de>, E> {
                Ok(Key::Name(Cow::Owned(name.to_owned())))
            }
        }
        source.deserialize_str(Name)
    }
}

#[cfg(test)]
mod tests;
