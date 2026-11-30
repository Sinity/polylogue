use std::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard};

/// Recover the value returned by a lock or condition-variable wait after a panic.
pub fn unpoisoned<T>(result: std::sync::LockResult<T>) -> T {
    result.unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Access shared state even when an earlier owner panicked.
pub trait LockExt {
    type Guard<'a>
    where
        Self: 'a;
    fn locked(&self) -> Self::Guard<'_>;
}
impl<T: ?Sized> LockExt for Mutex<T> {
    type Guard<'a>
        = MutexGuard<'a, T>
    where
        T: 'a;
    fn locked(&self) -> Self::Guard<'_> {
        unpoisoned(self.lock())
    }
}
impl<T: ?Sized> LockExt for RwLock<T> {
    type Guard<'a>
        = RwLockReadGuard<'a, T>
    where
        T: 'a;
    fn locked(&self) -> Self::Guard<'_> {
        unpoisoned(self.read())
    }
}
/// Typed fields of a JSON object. Absent fields and other types return None.
pub trait JsonExt {
    fn str(&self, key: &str) -> Option<&str>;
    fn u64(&self, key: &str) -> Option<u64>;
    fn i64(&self, key: &str) -> Option<i64>;
    fn bool(&self, key: &str) -> Option<bool>;
    fn array(&self, key: &str) -> Option<&Vec<serde_json::Value>>;
    fn object(&self, key: &str) -> Option<&serde_json::Map<String, serde_json::Value>>;
}
impl JsonExt for serde_json::Value {
    fn str(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }
    fn u64(&self, key: &str) -> Option<u64> {
        self.get(key)?.as_u64()
    }
    fn i64(&self, key: &str) -> Option<i64> {
        self.get(key)?.as_i64()
    }
    fn bool(&self, key: &str) -> Option<bool> {
        self.get(key)?.as_bool()
    }
    fn array(&self, key: &str) -> Option<&Vec<serde_json::Value>> {
        self.get(key)?.as_array()
    }
    fn object(&self, key: &str) -> Option<&serde_json::Map<String, serde_json::Value>> {
        self.get(key)?.as_object()
    }
}

/// Lowercase hexadecimal without a separator.
pub fn hex(bytes: &[u8]) -> String {
    ::hex::encode(bytes)
}

/// The bytes of hexadecimal text, either case; `None` for an odd length or
/// a character that is not a hex digit.
pub fn unhex(text: &str) -> Option<Vec<u8>> {
    ::hex::decode(text).ok()
}

/// What runs at the start of every thread [`spawn_named`] starts; what it
/// returns is dropped when the thread ends.
static THREAD_OBSERVER: std::sync::OnceLock<fn() -> Box<dyn std::any::Any>> =
    std::sync::OnceLock::new();

/// Has `observer` run on every thread [`spawn_named`] starts from now on,
/// and its value dropped when that thread ends: how a process records each
/// of its threads' work without each thread asking for it. The first
/// observer set stays.
pub fn observe_threads(observer: fn() -> Box<dyn std::any::Any>) {
    let _ = THREAD_OBSERVER.set(observer);
}

/// Start a thread whose name appears in panics, debuggers and `top -H`.
pub fn spawn_named<F, T>(
    name: impl Into<String>,
    f: F,
) -> std::io::Result<std::thread::JoinHandle<T>>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            let _observed = THREAD_OBSERVER.get().map(|observer| observer());
            f()
        })
}

#[cfg(test)]
mod tests;
