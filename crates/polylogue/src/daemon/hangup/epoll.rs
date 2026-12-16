use rustix::event::epoll;
use std::os::fd::{AsFd, OwnedFd};

pub(super) type Event = epoll::Event;
pub(super) struct Queue(OwnedFd);

impl Queue {
    pub(super) fn new() -> std::io::Result<Self> {
        Ok(Self(epoll::create(epoll::CreateFlags::CLOEXEC)?))
    }

    pub(super) fn watch(&self, fd: &impl AsFd, id: u64) -> std::io::Result<()> {
        let flags = if id == super::STOP {
            epoll::EventFlags::IN
        } else {
            epoll::EventFlags::HUP | epoll::EventFlags::ERR | epoll::EventFlags::ONESHOT
        };
        Ok(epoll::add(
            &self.0,
            fd,
            epoll::EventData::new_u64(id),
            flags,
        )?)
    }

    pub(super) fn remove(&self, fd: &impl AsFd) -> std::io::Result<()> {
        epoll::delete(&self.0, fd).map_err(Into::into)
    }

    pub(super) fn wait(&self, events: &mut Vec<Event>) -> std::io::Result<()> {
        events.clear();
        epoll::wait(&self.0, rustix::buffer::spare_capacity(events), None)?;
        Ok(())
    }
}

pub(super) fn hangup_id(event: &Event) -> Option<u64> {
    Some(event.data.u64())
}
