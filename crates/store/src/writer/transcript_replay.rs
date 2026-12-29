//! Feed a read's selected prefixes through the same statement writer and
//! transcript composition as capture. Nothing here owns an archive writer.
use super::*;
use crate::Reader;

pub struct TranscriptReplay<'a> {
    reader: Reader<'a>,
    pending: rows::Pending,
}

impl<'a> TranscriptReplay<'a> {
    pub fn new(source: &'a Reader<'_>, captures: &crate::read::TranscriptCaptures) -> Result<Self> {
        let reader = source.transient_index()?;
        source.copy_imports(reader.conn()?, captures)?;
        let mut pending = rows::Pending::default();
        // This index is composed in one transaction from empty. Its initial
        // rewrite versions must stay stable across later live commits. The
        // cursor separately binds the selected input revisions.
        pending.names.counter = 1;
        Ok(Self { reader, pending })
    }

    pub fn append(
        &mut self,
        input: &InputKey,
        point: crate::read::RevisionPoint,
        part: ParsePart,
    ) -> Result<()> {
        let tx = self.reader.conn()?;
        let batch = ParsedBatch::prepare(
            ParsedChain {
                input: input.clone(),
                chain: point.chain,
                length: point.length,
            },
            vec![part],
            InFlight::default(),
        )?;
        let step = &batch.parts[0];
        let source_commit =
            crate::source::parse_commit(tx, &input.id, point.chain, step.parsed_upto, None)?;
        rows::write_append(
            tx,
            &batch.source,
            step,
            rows::AppendWrite {
                chain: point.chain,
                latest_revision: Some(point.number),
                source_commit: &source_commit,
                inputs: tx,
                replacement: false,
                changes: &self.pending.changes,
                compared: None,
            },
            &mut self.pending.names,
        )?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Reader<'a>> {
        let tx = self.reader.conn()?;
        self.pending.finish_chains(tx)?;
        self.pending.finish(tx, &HashSet::new())?;
        Ok(self.reader)
    }
}
