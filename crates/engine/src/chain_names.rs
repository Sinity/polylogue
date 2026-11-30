//! The earlier rows a parse step's chain-local names are settled against
//! (`polylogue_sources::chain_names`): the rows settled earlier in the same
//! run, in front of the chain's committed rows when the run continues the
//! committed parse.
use polylogue_model::{MessageId, MessageRow, SessionId};
use polylogue_sources::chain_names::{ChainNames, EarlierRows};
use polylogue_store::chain_names::ChainRows;

pub(crate) struct CommittedChainRows(Option<ChainRows>);

pub(crate) type Names = ChainNames<CommittedChainRows>;

/// The names of an input's ranges read so far in a pass, handed from each
/// range to the next. The next range settles its names against them, so it
/// does not need the range before it committed in the index: the index
/// writer commits ranges in batches.
pub(crate) struct CarriedNames(pub(crate) Names);

impl std::fmt::Debug for CarriedNames {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CarriedNames")
    }
}

/// The names for a run over `chain` of `input` that starts at `start`.
/// `None` when the run starts past the first byte but the chain's committed
/// reading does not stand there: it must be read from its start.
pub(crate) fn open(
    archive: &polylogue_store::Archive,
    input: &str,
    chain: Option<i64>,
    parse_version: &str,
    start: u64,
) -> polylogue_store::Result<Option<Names>> {
    if start == 0 {
        return Ok(Some(ChainNames::new(CommittedChainRows(None))));
    }
    let Some(chain) = chain else {
        return Ok(None);
    };
    Ok(
        ChainRows::open(archive, input, chain, parse_version, start)?
            .map(|rows| ChainNames::new(CommittedChainRows(Some(rows)))),
    )
}

impl EarlierRows for CommittedChainRows {
    type Error = polylogue_store::StoreError;

    fn response(
        &mut self,
        session: &SessionId,
        key: &str,
    ) -> Result<Option<MessageRow>, Self::Error> {
        match &mut self.0 {
            Some(rows) => rows.response(session, key),
            None => Ok(None),
        }
    }
    fn alias(&mut self, name: &MessageId) -> Result<Option<Option<MessageId>>, Self::Error> {
        match &mut self.0 {
            Some(rows) => rows.alias(name),
            None => Ok(None),
        }
    }
    fn content_count(&mut self, name: &str) -> Result<u64, Self::Error> {
        match &mut self.0 {
            Some(rows) => rows.content_count(name),
            None => Ok(0),
        }
    }
    fn content_before(&mut self, name: &str, position: u64) -> Result<u64, Self::Error> {
        match &mut self.0 {
            Some(rows) => rows.content_before(name, position),
            None => Ok(0),
        }
    }
    fn latest_opened(&mut self, session: &SessionId) -> Result<Option<MessageId>, Self::Error> {
        match &mut self.0 {
            Some(rows) => rows.latest_opened(session),
            None => Ok(None),
        }
    }
    fn session_of(&mut self, message: &MessageId) -> Result<Option<SessionId>, Self::Error> {
        match &mut self.0 {
            Some(rows) => rows.session_of(message),
            None => Ok(None),
        }
    }
}
