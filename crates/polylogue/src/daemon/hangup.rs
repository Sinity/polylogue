//! One thread watches every connected client for a hang-up, even while the
//! client's request is inside SQLite, and cancels that client's reads.
use polylogue_model::LockExt as _;
use polylogue_store::cancellation::Cancellation;
use std::collections::HashMap;
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

#[cfg(not(target_os = "macos"))]
#[path = "hangup/epoll.rs"]
mod platform;
#[cfg(target_os = "macos")]
#[path = "hangup/kqueue.rs"]
mod platform;

/// The event data of the watcher's own stop signal.
const STOP: u64 = u64::MAX;

struct HangupShared {
    events: platform::Queue,
    watched: Mutex<Option<HashMap<u64, Cancellation>>>,
    next: AtomicU64,
}

pub(crate) struct Watcher {
    shared: Arc<HangupShared>,
    stop: Option<UnixStream>,
    thread: Option<JoinHandle<()>>,
}

/// Watches one connection until dropped; drop it before the connection.
pub(crate) struct WatchedConnection {
    shared: Arc<HangupShared>,
    id: u64,
    fd: OwnedFd,
}

impl Watcher {
    pub(crate) fn start() -> std::io::Result<Self> {
        let events = platform::Queue::new()?;
        let (stop, stopped) = UnixStream::pair()?;
        events.watch(&stopped, STOP)?;
        let shared = Arc::new(HangupShared {
            events,
            watched: Mutex::new(Some(HashMap::new())),
            next: AtomicU64::new(0),
        });
        let thread = {
            let shared = Arc::clone(&shared);
            polylogue_model::spawn_named("polylogue-hangup", move || {
                let _stopped = stopped;
                shared.run();
            })?
        };
        Ok(Self {
            shared,
            stop: Some(stop),
            thread: Some(thread),
        })
    }

    /// Cancels `cancellation` when the peer of `socket` hangs up.
    pub(crate) fn watch(
        &self,
        socket: &impl AsFd,
        cancellation: Cancellation,
    ) -> std::io::Result<WatchedConnection> {
        let id = self.shared.next.fetch_add(1, Ordering::Relaxed);
        let fd = socket.as_fd().try_clone_to_owned()?;
        let mut watched = self.shared.watched.locked();
        let connections = watched
            .as_mut()
            .ok_or(std::io::Error::other("hang-up watcher stopped"))?;
        // A peer that hung up before registration is seen at registration.
        self.shared.events.watch(&fd, id)?;
        connections.insert(id, cancellation);
        Ok(WatchedConnection {
            shared: Arc::clone(&self.shared),
            id,
            fd,
        })
    }
}

impl HangupShared {
    fn run(&self) {
        let mut events = Vec::with_capacity(64);
        loop {
            match self.events.wait(&mut events) {
                Ok(_) => {}
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => {
                    polylogue_store::log!(error, "hang-up watcher: {error}");
                    // Without a watcher no read could notice its client
                    // leave; cancel what is watched rather than leave it.
                    if let Some(connections) = self.watched.locked().take() {
                        for cancellation in connections.into_values() {
                            cancellation.cancel();
                        }
                    }
                    return;
                }
            }
            for id in events.iter().filter_map(platform::hangup_id) {
                if id == STOP {
                    return;
                }
                if let Some(cancellation) = self
                    .watched
                    .locked()
                    .as_mut()
                    .and_then(|connections| connections.remove(&id))
                {
                    cancellation.cancel();
                }
            }
        }
    }
}

impl Drop for WatchedConnection {
    fn drop(&mut self) {
        if let Err(error) = self.shared.events.remove(&self.fd) {
            polylogue_store::log!(warning, "removing client hang-up watch: {error}");
        }
        if let Some(connections) = self.shared.watched.locked().as_mut() {
            connections.remove(&self.id);
        }
    }
}

impl Drop for Watcher {
    fn drop(&mut self) {
        // EOF wakes the queue even if the worker has already stopped reading.
        drop(self.stop.take());
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            polylogue_store::log!(error, "hang-up watcher panicked");
        }
    }
}

#[cfg(test)]
mod tests;
