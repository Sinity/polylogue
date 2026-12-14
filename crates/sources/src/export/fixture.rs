//! Small parser fixtures use in-memory ordering; engine tests exercise disk spill.
use polylogue_sources::{Parse, ParseStep};

pub fn parse(parser: &mut Parse, bytes: &[u8]) -> Result<ParseStep, String> {
    parse_input(
        parser,
        &polylogue_model::BlobHash::of(bytes).to_string(),
        bytes,
    )
}

pub(crate) fn parse_input(
    parser: &mut Parse,
    input: &str,
    bytes: &[u8],
) -> Result<ParseStep, String> {
    let Parse::Export(export) = parser else {
        let (steps, _) = parser
            .steps(None, bytes, 0, true)
            .map_err(|e| e.to_string())?;
        let [mut step] = <[_; 1]>::try_from(steps).map_err(|_| "one step expected")?;
        polylogue_sources::chain_names::settle(
            &mut step.output,
            &mut polylogue_sources::chain_names::NoEarlierRows,
        )
        .map_err(|error| error.problem().to_owned())?;
        return Ok(step);
    };
    let mut sink = Items::default();
    if let Err(error) = export.scan(input, &mut std::io::Cursor::new(bytes), &mut sink) {
        let polylogue_sources::export::ScanError::Malformed(error) = error else {
            return Err(error.to_string());
        };
        return Ok(polylogue_sources::export::refused(
            error.to_string(),
            bytes.len() as u64,
        ));
    }
    let mut items: Vec<_> = sink.rows.into_iter().flatten().collect();
    items.sort_by(|a, b| a.1.cmp(&b.1));
    let metadata = sink
        .metadata
        .into_iter()
        .map(|(key, (_, data))| (key, data));
    let mut first_sessions = polylogue_sources::export::MemoryState::with_staged_metadata(metadata);
    let mut output = polylogue_sources::Output::default();
    let mut counts = polylogue_model::RecordCounts::default();
    let first = items.first().map(|(_, _, bytes)| bytes.as_slice());
    let mut steps: Vec<_> = export
        .begin(bytes.len() as u64, first)?
        .into_iter()
        .collect();
    // As in the engine: an element the parser cannot read is that
    // element's outcome, and the export's other elements still parse.
    for (range, _, raw) in items {
        steps.push(
            polylogue_sources::export::parse_item(
                &mut **export,
                &raw,
                range.clone(),
                &mut first_sessions,
            )
            .unwrap_or_else(|error| polylogue_sources::export::unreadable_item(error, range)),
        );
    }
    let repeats = steps
        .first()
        .is_some_and(|step| step.repeats_whole_conversations);
    let mut names = polylogue_sources::chain_names::ChainNames::new(
        polylogue_sources::chain_names::NoEarlierRows,
    );
    for mut step in steps {
        if repeats {
            polylogue_sources::chain_names::settle(
                &mut step.output,
                &mut polylogue_sources::chain_names::NoEarlierRows,
            )
            .map_err(|error| error.problem().to_owned())?;
        } else {
            names
                .settle(&mut step.output)
                .map_err(|error| error.problem().to_owned())?;
        }
        counts.merge(&step.counts);
        append_output(&mut output, step.output);
    }
    Ok(ParseStep {
        output,
        counts,
        consumed: bytes.len() as u64,
        start: 0,
        repeats_whole_conversations: false,
    })
}

// Exhaustive destructuring keeps new Output fields visible at this aggregation
// boundary.
fn append_output(output: &mut polylogue_sources::Output, next: polylogue_sources::Output) {
    let polylogue_sources::Output {
        mut sessions,
        mut messages,
        mut documents,
        mut fragments,
        mut events,
        mut links,
        mut aliases,
        mut copies,
        mut background,
        mut blobs,
        mut repo_lookups,
    } = next;
    macro_rules! append {
        ($($field:ident),*) => { $(output.$field.append(&mut $field);)* };
    }
    append!(
        sessions,
        messages,
        documents,
        fragments,
        events,
        links,
        aliases,
        copies,
        background,
        blobs,
        repo_lookups
    );
}

type Row = (std::ops::Range<u64>, Vec<u8>, Vec<u8>);
type Metadata = std::collections::BTreeMap<String, (Vec<u8>, Vec<u8>)>;
type Checkpoint = (
    Vec<Option<Row>>,
    std::collections::BTreeMap<String, usize>,
    Metadata,
);
#[derive(Default)]
struct Items {
    rows: Vec<Option<Row>>,
    keys: std::collections::BTreeMap<String, usize>,
    metadata: Metadata,
    checkpoint: Option<Checkpoint>,
}
impl polylogue_sources::export::ItemSink for Items {
    fn push(
        &mut self,
        range: std::ops::Range<u64>,
        order: polylogue_sources::export::ItemOrder<'_>,
        raw: &[u8],
    ) -> Result<(), String> {
        if let Some(source_key) = order.replace
            && let Some(previous) = self.keys.insert(source_key.to_owned(), self.rows.len())
        {
            self.rows[previous] = None;
        }
        self.rows.push(Some((range, order.sort, raw.to_vec())));
        Ok(())
    }
    fn stage_metadata(&mut self, key: &str, rank: &[u8], data: &[u8]) -> Result<(), String> {
        if self
            .metadata
            .get(key)
            .is_none_or(|(best, _)| rank < best.as_slice())
        {
            self.metadata
                .insert(key.to_owned(), (rank.to_vec(), data.to_vec()));
        }
        Ok(())
    }
    fn begin(&mut self) -> Result<(), String> {
        if self.checkpoint.is_some() {
            return Err("nested fixture scan group".into());
        }
        self.checkpoint = Some((self.rows.clone(), self.keys.clone(), self.metadata.clone()));
        Ok(())
    }
    fn commit(&mut self) -> Result<(), String> {
        self.checkpoint.take().ok_or("no fixture scan group")?;
        Ok(())
    }
    fn rollback(&mut self) -> Result<(), String> {
        let (rows, keys, metadata) = self.checkpoint.take().ok_or("no fixture scan group")?;
        self.rows = rows;
        self.keys = keys;
        self.metadata = metadata;
        Ok(())
    }
}

/// A transactional sink that counts staged records without holding them.
#[derive(Default)]
pub(crate) struct Counter {
    pub(crate) accepted: u64,
    pub(crate) newest_at: Option<i64>,
    pub(crate) metadata: u64,
    pub(crate) checkpoint: Option<(u64, u64)>,
    pub(crate) fail_at: Option<u64>,
}
impl polylogue_sources::export::ItemSink for Counter {
    fn push(
        &mut self,
        _: std::ops::Range<u64>,
        order: polylogue_sources::export::ItemOrder<'_>,
        _: &[u8],
    ) -> Result<(), String> {
        self.accepted += 1;
        self.newest_at = self.newest_at.max(order.newest_at);
        if self.fail_at == Some(self.accepted) {
            return Err("synthetic sink failure".into());
        }
        Ok(())
    }
    fn stage_metadata(&mut self, _: &str, _: &[u8], _: &[u8]) -> Result<(), String> {
        self.metadata += 1;
        Ok(())
    }
    fn begin(&mut self) -> Result<(), String> {
        assert!(self.checkpoint.is_none());
        self.checkpoint = Some((self.accepted, self.metadata));
        Ok(())
    }
    fn commit(&mut self) -> Result<(), String> {
        self.checkpoint.take().unwrap();
        Ok(())
    }
    fn rollback(&mut self) -> Result<(), String> {
        (self.accepted, self.metadata) = self.checkpoint.take().unwrap();
        Ok(())
    }
}
