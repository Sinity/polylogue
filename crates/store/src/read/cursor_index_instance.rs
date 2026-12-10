//! Authenticate a query cursor before using its index instance or run.
use query_language::cursor::{
    AuthenticatedCursor, Continuation, CursorContext, CursorSeal, SealedCursor,
};
use query_language::identity::QueryId;
use query_language::{Error, ErrorKind};

/// Opens `cursor` against the current generation and the query's read authority.
pub fn open_cursor(
    seal: &CursorSeal,
    current: &str,
    cursor: &SealedCursor,
    query_id: QueryId,
    resolve_zone: impl FnOnce(&str) -> Result<jiff::tz::TimeZone, Error>,
    available: impl FnOnce(&CursorContext) -> bool,
) -> Result<Continuation, Error> {
    authenticate(seal, current, cursor)?.bind(query_id, resolve_zone, available)
}

/// Authenticate a cursor before resolving the run that owns its query.
pub fn authenticate(
    seal: &CursorSeal,
    current: &str,
    cursor: &SealedCursor,
) -> Result<AuthenticatedCursor, Error> {
    let authenticated = seal.authenticate(cursor)?;
    match authenticated.context().read_positions.get("index_instance") {
        Some(instance) if instance == current => Ok(authenticated),
        Some(_) => Err(Error::new(
            ErrorKind::StaleCursor,
            "the index changed since this cursor was issued",
            0,
        )
        .hint("run the query again without its cursor")),
        None => Err(Error::new(
            ErrorKind::InvalidQuery,
            "the cursor does not name an index instance",
            0,
        )),
    }
}
