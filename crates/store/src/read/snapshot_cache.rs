//! A figure a pool's readers compute once and share while the access scope
//! and the index file stay the same. A scope change or a replaced index
//! makes the held value stale; the value itself says which read position it
//! holds for.
use super::scope::ReadScopeToken;
use polylogue_model::LockExt as _;
use std::sync::Mutex;

pub(super) struct SnapshotCache<T> {
    held: Mutex<Option<CachedSnapshot<T>>>,
}

struct CachedSnapshot<T> {
    scope: ReadScopeToken,
    index_instance: String,
    value: T,
}

impl<T> Default for SnapshotCache<T> {
    fn default() -> Self {
        Self {
            held: Mutex::new(None),
        }
    }
}

impl<T> SnapshotCache<T> {
    /// Runs `f` on the value held for this scope and index instance, if any,
    /// under the cache's lock.
    pub(super) fn with<R>(
        &self,
        scope: &ReadScopeToken,
        index_instance: &str,
        f: impl FnOnce(Option<&mut T>) -> R,
    ) -> R {
        let mut held = self.held.locked();
        f(held
            .as_mut()
            .filter(|held| held.scope.same(scope) && held.index_instance == index_instance)
            .map(|held| &mut held.value))
    }

    /// Holds `value` for this scope and index instance, unless the value
    /// already held for them should stay (`keep_held`).
    pub(super) fn store(
        &self,
        scope: ReadScopeToken,
        index_instance: String,
        value: T,
        keep_held: impl FnOnce(&T) -> bool,
    ) {
        let mut held = self.held.locked();
        if held.as_ref().is_some_and(|held| {
            held.scope.same(&scope)
                && held.index_instance == index_instance
                && keep_held(&held.value)
        }) {
            return;
        }
        *held = Some(CachedSnapshot {
            scope,
            index_instance,
            value,
        });
    }
}

impl<T: Clone> SnapshotCache<(i64, T)> {
    /// Reuses a figure only at the stored revision visible to this reader.
    /// A pinned reader can recount an older revision without evicting a newer one.
    pub(super) fn at_position(
        &self,
        reader: &super::Reader<'_>,
        key: &str,
        read: impl FnOnce() -> crate::Result<T>,
    ) -> crate::Result<T> {
        let (instance, position): (String, i64) = reader
            .conn()?
            .prepare_cached(
                "SELECT (SELECT value FROM main.meta WHERE key='index_instance'),
                    COALESCE((SELECT CAST(value AS INTEGER) FROM main.meta WHERE key=?1), 0)",
            )?
            .query_row([key], |row| Ok((row.get(0)?, row.get(1)?)))?;
        let scope = reader.scope_token();
        if let Some(value) = self.with(&scope, &instance, |held| {
            held.and_then(|(at, value)| (*at == position).then(|| value.clone()))
        }) {
            return Ok(value);
        }
        let value = read()?;
        self.store(scope, instance, (position, value.clone()), |(at, _)| {
            *at >= position
        });
        Ok(value)
    }
}
