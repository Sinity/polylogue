//! What a recursive type of a bound query holds of itself.
use query_language::depth::deeper;
use std::fmt;
use std::ops::Deref;

/// A list or box of the type that holds it. Copying, comparing, printing,
/// serializing and dropping it go on one level [`deeper`], as the code that walks a query
/// does, so a query of any depth has them without overflowing the stack.
/// It prints and serializes as `T` does.
pub struct Nested<T>(Option<T>);

impl<T> Nested<T> {
    pub fn into_inner(mut self) -> T {
        self.0.take().expect("held until it is dropped")
    }
}
impl<T> From<T> for Nested<T> {
    fn from(value: T) -> Self {
        Self(Some(value))
    }
}
impl<T> FromIterator<T> for Nested<Vec<T>> {
    fn from_iter<I: IntoIterator<Item = T>>(values: I) -> Self {
        Self(Some(values.into_iter().collect()))
    }
}
impl<T> Deref for Nested<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.0.as_ref().expect("held until it is dropped")
    }
}
impl<T: Clone> Clone for Nested<T> {
    fn clone(&self) -> Self {
        deeper(|| Self(self.0.clone()))
    }
}
impl<T: PartialEq> PartialEq for Nested<T> {
    fn eq(&self, other: &Self) -> bool {
        deeper(|| self.0 == other.0)
    }
}
impl<T: Eq> Eq for Nested<T> {}
impl<T: serde::Serialize> serde::Serialize for Nested<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        deeper(|| (**self).serialize(serializer))
    }
}
impl<T: fmt::Debug> fmt::Debug for Nested<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        deeper(|| (**self).fmt(f))
    }
}
impl<T> Drop for Nested<T> {
    fn drop(&mut self) {
        if let Some(value) = self.0.take() {
            deeper(move || drop(value));
        }
    }
}
