//! The earlier rows a parse's chain-local names are settled against
//! (`polylogue_sources::chain_names`): the rows settled earlier in the same
//! run of the driver, in front of the chain's committed rows when the run
//! continues the committed parse.
use polylogue_sources::chain_names::ChainNames;
use polylogue_store::chain_names::ChainRows;

pub(crate) type Names = ChainNames<Option<ChainRows>>;

/// The names for a run over `chain` of `input` that starts at `start`.
/// `None` when the run starts past the first byte but the chain's committed
/// parse does not stand there: it must be read from its start.
pub(crate) fn open(
    writer: &polylogue_store::WriterSender,
    input: &str,
    chain: i64,
    parse_version: &str,
    start: u64,
) -> polylogue_store::Result<Option<Names>> {
    if start == 0 {
        return Ok(Some(ChainNames::new(None)));
    }
    Ok(writer
        .chain_rows(input, chain, parse_version, start)?
        .map(|rows| ChainNames::new(Some(rows))))
}
