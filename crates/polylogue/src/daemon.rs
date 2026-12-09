//! The daemon: the only path to the archive. It holds the archive lock,
//! runs the loop, keeps a pool of read connections and its the daemon's cache
//! ([`warm`]: embedding vectors, query vectors, completion
//! data), and serves every client over one request format: an operation, its typed
//! arguments and the request's identity and deadline.

pub(crate) mod attachment;
pub mod daemon_cache;
pub mod embedding;
pub(crate) mod execution;
mod failure;
pub(crate) mod handler;
pub(crate) mod hangup;
pub(crate) mod here;
mod idle;
pub(crate) mod lifecycle;
pub(crate) mod measure;
pub(crate) mod output;
pub(crate) mod peer_build;
pub(crate) mod phase;
pub(crate) mod query;
mod resident;
pub(crate) mod rest;
pub(crate) mod schema;
pub(crate) mod scope;
pub mod server;
pub mod service;
pub mod state_lock;
pub(crate) mod storage_stop;
pub(crate) mod verbs;
mod verify;

pub use failure::Failure;
