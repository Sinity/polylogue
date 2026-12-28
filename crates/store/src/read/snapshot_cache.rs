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
