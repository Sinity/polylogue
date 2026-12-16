use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::ptr::{null, null_mut};

pub(super) type Event = libc::kevent64_s;
pub(super) struct Queue(OwnedFd);

impl Queue {
    pub(super) fn new() -> std::io::Result<Self> {
        Ok(Self(rustix::event::kqueue::kqueue()?))
    }

    pub(super) fn watch(&self, fd: &impl AsFd, id: u64) -> std::io::Result<()> {
        let filter = if id == super::STOP {
            libc::EVFILT_READ
        } else {
            // Read EOF also reports a peer shutdown(SHUT_WR). Write EOF
            // reports that the socket can no longer send to the peer.
            libc::EVFILT_WRITE
        };
        self.change(fd, filter, libc::EV_ADD | libc::EV_CLEAR, id)
    }

    pub(super) fn remove(&self, fd: &impl AsFd) -> std::io::Result<()> {
        self.change(fd, libc::EVFILT_WRITE, libc::EV_DELETE, 0)
    }

    fn change(&self, fd: &impl AsFd, filter: i16, flags: u16, id: u64) -> std::io::Result<()> {
        let change = Event {
            ident: fd.as_fd().as_raw_fd() as u64,
            filter,
            flags,
            fflags: 0,
            data: 0,
            udata: id,
            ext: [0; 2],
        };
        loop {
            // SAFETY: `change` and both descriptors are live. Zero output
            // slots make this a synchronous update with no wait.
            #[allow(unsafe_code)]
            let result =
                unsafe { libc::kevent64(self.0.as_raw_fd(), &change, 1, null_mut(), 0, 0, null()) };
            if result >= 0 {
                return Ok(());
            }
            let error = std::io::Error::last_os_error();
            if error.kind() != std::io::ErrorKind::Interrupted {
                return Err(error);
            }
        }
    }

    pub(super) fn wait(&self, events: &mut Vec<Event>) -> std::io::Result<()> {
        events.clear();
        let slots = events.spare_capacity_mut();
        // SAFETY: the event buffer has space for each advertised slot. There
        // are no changes, and the descriptor is live for the entire wait.
        #[allow(unsafe_code)]
        let count = unsafe {
            libc::kevent64(
                self.0.as_raw_fd(),
                null(),
                0,
                slots.as_mut_ptr().cast(),
                slots.len() as libc::c_int,
                0,
                null(),
            )
        };
        if count < 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: the return value is the number of initialized entries.
        #[allow(unsafe_code)]
        unsafe {
            events.set_len(count as usize)
        };
        Ok(())
    }
}

pub(super) fn hangup_id(event: &Event) -> Option<u64> {
    // Ordinary writability may be reported, including on registration.
    // EV_CLEAR keeps the queue from returning it repeatedly.
    (event.udata == super::STOP || event.flags & (libc::EV_EOF | libc::EV_ERROR) != 0)
        .then_some(event.udata)
}
