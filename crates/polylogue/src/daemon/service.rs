//! Application operations and the archive state they share.
mod answers;
mod start;
mod state;
mod status;
pub(crate) mod time_left;
mod wait;

use crate::daemon::Failure;
pub(crate) use answers::*;
pub(crate) use start::start_owned;
pub use start::{ModeRefused, Runtime, start};
pub use state::Daemon;
pub(super) use state::{Requests, check};
pub(crate) use state::{RunningRequest, STOP_WAIT};
pub(crate) use status::headline;
#[cfg(test)]
pub(crate) use status::headline_of;

pub(crate) mod browser;
pub(crate) mod handlers;
pub(crate) mod line;
pub(crate) mod read;

#[cfg(test)]
mod tests;

pub(crate) mod acts;
pub(crate) mod feeds;
pub(crate) mod follow;
