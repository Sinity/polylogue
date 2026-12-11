//! The startup wait ends at publication, cancellation or its deadline.
use rustix::event::{PollFd, PollFlags, Timespec, poll};
use std::io;
use std::os::fd::BorrowedFd;
use std::path::Path;
use std::time::{Duration, Instant};

pub(crate) enum Wake {
    Changed,
    Woken,
    TimedOut,
}

pub(crate) struct Watch {
    #[cfg(target_os = "linux")]
    events: super::inotify::Events,
}

impl Watch {
    pub(crate) fn new(path: &Path) -> io::Result<Self> {
        #[cfg(target_os = "linux")]
        return Ok(Self {
            events: super::inotify::Events::new(path)?,
        });
        #[cfg(target_os = "macos")]
        {
            let _ = path;
            Ok(Self {})
        }
    }

    pub(crate) fn add_lock(&self, home: &Path) -> io::Result<()> {
        #[cfg(target_os = "linux")]
        return self.events.add_lock(home);
        #[cfg(target_os = "macos")]
        {
            let _ = home;
            Ok(())
        }
    }

    pub(crate) fn wait(
        &self,
        wake: Option<BorrowedFd<'_>>,
        remaining: Option<Duration>,
    ) -> io::Result<Wake> {
        // Darwin has no notification for close releasing a file lock. Check
        // the address and lock together during startup, with immediate wake
        // from the caller's cancellation or the hosted child's exit.
        #[cfg(target_os = "macos")]
        const PROBE_INTERVAL: Duration = Duration::from_millis(100);
        #[cfg(target_os = "macos")]
        let delay = Some(remaining.map_or(PROBE_INTERVAL, |left| left.min(PROBE_INTERVAL)));
        #[cfg(target_os = "linux")]
        let delay = remaining;
        let started = Instant::now();
        loop {
            let timeout = delay
                .map(|delay| Timespec::try_from(delay.saturating_sub(started.elapsed())))
                .transpose()
                .map_err(io::Error::other)?;
            let mut fds = Vec::with_capacity(2);
            fds.extend(wake.map(|fd| PollFd::from_borrowed_fd(fd, PollFlags::IN)));
            #[cfg(target_os = "linux")]
            fds.push(PollFd::new(&self.events, PollFlags::IN));
            let ready = match poll(&mut fds, timeout.as_ref()) {
                Ok(ready) => ready,
                Err(rustix::io::Errno::INTR) => continue,
                Err(error) => return Err(error.into()),
            };
            if wake.is_some() && !fds[0].revents().is_empty() {
                return Ok(Wake::Woken);
            }
            if ready == 0 || remaining.is_some_and(|left| started.elapsed() >= left) {
                #[cfg(target_os = "macos")]
                if remaining.is_none_or(|left| left > PROBE_INTERVAL) {
                    return Ok(Wake::Changed);
                }
                return Ok(Wake::TimedOut);
            }
            #[cfg(target_os = "linux")]
            if self.events.changed()? {
                return Ok(Wake::Changed);
            }
        }
    }
}
