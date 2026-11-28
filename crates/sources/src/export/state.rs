//! In-memory state for individual captures and small parser fixtures.
/// Version of the rows this module produces.
pub const VERSION: u32 = 1;

parser_modules! {}

use std::collections::HashMap;

#[derive(Default)]
pub struct MemoryState {
    first: HashMap<String, polylogue_model::SessionId>,
    previous: HashMap<polylogue_model::SessionId, polylogue_model::MessageId>,
    metadata: HashMap<String, Vec<u8>>,
}

impl MemoryState {
    pub fn with_staged_metadata(metadata: impl IntoIterator<Item = (String, Vec<u8>)>) -> Self {
        Self {
            metadata: metadata.into_iter().collect(),
            ..Self::default()
        }
    }
}

impl crate::export::ExportState for MemoryState {
    fn metadata(&mut self, key: &str) -> Result<Option<Vec<u8>>, String> {
        Ok(self.metadata.get(key).cloned())
    }
    fn remember_metadata(&mut self, key: &str, data: &[u8]) -> Result<(), String> {
        self.metadata.insert(key.to_owned(), data.to_vec());
        Ok(())
    }

    fn claim_native_id(
        &mut self,
        native: &str,
        session: &polylogue_model::SessionId,
    ) -> Result<Option<polylogue_model::SessionId>, String> {
        use std::collections::hash_map::Entry;
        Ok(match self.first.entry(native.to_owned()) {
            Entry::Occupied(entry) => Some(entry.get().clone()),
            Entry::Vacant(entry) => {
                entry.insert(session.clone());
                None
            }
        })
    }
    fn last_message(
        &mut self,
        session: &polylogue_model::SessionId,
    ) -> Result<Option<polylogue_model::MessageId>, String> {
        Ok(self.previous.get(session).cloned())
    }
    fn set_last_message(
        &mut self,
        session: &polylogue_model::SessionId,
        message: &polylogue_model::MessageId,
    ) -> Result<(), String> {
        self.previous.insert(session.clone(), message.clone());
        Ok(())
    }
}
