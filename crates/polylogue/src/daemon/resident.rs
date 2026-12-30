//! Apply the configured budget to the physical index observed by status.
//! Content enters the cache only when a read needs it.
use super::service::Daemon;

pub(crate) fn configure(daemon: &Daemon, reader: &polylogue_store::Reader<'_>, catching_up: bool) {
    // Preserve the former group share and shrink it during catch-up.
    let budget = reader
        .setting_current("daemon.resident_memory", daemon.config.requests.machine())
        .ok()
        .and_then(|setting| {
            polylogue_model::settings::Snapshot::new([setting])
                .resident_memory()
                .ok()
        })
        .unwrap_or(0);
    let groups = (budget / 4).min(polylogue_store::memory::RESIDENT);
    if let Ok(view) = reader.set_resident_budget(if catching_up { groups / 4 } else { groups }) {
        daemon.warm.set_resident(view);
    }
}

#[cfg(test)]
mod tests;
