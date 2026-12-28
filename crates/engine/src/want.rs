//! A session a reader waits for and the index does not hold yet. The
//! request finds the stored files that name it and hands them to the loop,
//! which parses them first. Equal requests share one [`Want`]; when the last
//! of them has left, its files lose their place before the others and stay
//! pending like any other.

use crate::LoopMsg;
use polylogue_model::SessionId;
use polylogue_store::Reader;
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::Instant;

#[derive(Default)]
pub struct Want {
    answered: Mutex<bool>,
    changed: Condvar,
}

impl Want {
    /// Nothing of the wanted files is left to parse now. Whether the session
    /// is there is for the reader to look up.
    pub(crate) fn answer(&self) {
        *polylogue_model::unpoisoned(self.answered.lock()) = true;
        self.changed.notify_all();
    }

    /// Waits for the answer until `until` at most; `check` ends the wait
    /// early, and is asked at least every `every`.
    pub fn wait<E>(
        &self,
        until: Instant,
        every: std::time::Duration,
        mut check: impl FnMut() -> Result<(), E>,
    ) -> Result<bool, E> {
        let mut answered = polylogue_model::unpoisoned(self.answered.lock());
        loop {
            if *answered {
                return Ok(true);
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(false);
            }
            check()?;
            answered =
                polylogue_model::unpoisoned(self.changed.wait_timeout(answered, left.min(every))).0;
        }
    }
}

/// The stored files not parsed yet that name a session the index does not
/// hold; none when it holds it.
pub fn missing(reader: &Reader<'_>, session: &SessionId) -> polylogue_store::Result<Vec<String>> {
    if !reader
        .session_ids_starting(&session.to_string(), 1)?
        .is_empty()
    {
        return Ok(Vec::new());
    }
    reader.unparsed_naming(
        &crate::parser_contracts(),
        session.origin().as_str(),
        session.native().as_str(),
    )
}

/// The sessions readers wait for now.
#[derive(Default)]
pub struct Wants(Mutex<HashMap<SessionId, Weak<Want>>>);

impl Wants {
    /// The one want for `session`; the first to ask hands its files to the
    /// loop through `inbox`.
    pub fn ask(
        &self,
        session: &SessionId,
        files: Vec<String>,
        inbox: impl FnOnce(LoopMsg),
    ) -> Arc<Want> {
        let mut wants = polylogue_model::unpoisoned(self.0.lock());
        if let Some(want) = wants.get(session).and_then(Weak::upgrade)
            && !*polylogue_model::unpoisoned(want.answered.lock())
        {
            return want;
        }
        wants.retain(|_, want| want.strong_count() > 0);
        let want = Arc::new(Want::default());
        wants.insert(session.clone(), Arc::downgrade(&want));
        drop(wants);
        inbox(LoopMsg::Wanted {
            want: Arc::downgrade(&want),
            inputs: files,
        });
        want
    }
}
