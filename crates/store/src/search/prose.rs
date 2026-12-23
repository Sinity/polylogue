//! The word index over prose (docs/search.md: Index maintenance): one
//! Tantivy index in `search/<id>/prose/` beside the index database. Each
//! text or thinking block, and each document block, is one entry holding its
//! folded words with their positions, and beside them the facts a search
//! filters and orders by: message, session, time, whether the message is
//! shown in its session, and whether its writer makes it searchable. So a
//! search reads neither blocks nor messages to choose its rows.
//!
//! The entries follow the index through the queue `prose_pending`
//! ([`queue`]). Searches read them in SQL through the table function
//! `prose` ([`table`]), which evaluates the match expression and its
//! ranking over the postings ([`matches`]).

use crate::{Result, StoreError};
use polylogue_model::LockExt as _;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};
use tantivy::directory::MmapDirectory;
use tantivy::indexer::{IndexWriterOptions, LogMergePolicy};
use tantivy::schema::{
    Field, INDEXED, IndexRecordOption, NumericOptions, Schema, TextFieldIndexing, TextOptions,
};
use tantivy::tokenizer::{TextAnalyzer, Token, TokenStream, Tokenizer};
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy, Searcher, TantivyDocument, Term};

mod matches;
pub(crate) mod queue;
pub(crate) mod table;

/// The directory of the index in its search set.
pub(crate) const DIRECTORY: &str = "prose";
const TOKENIZER: &str = "polylogue";
/// The longest word kept, in bytes: a longer run of letters and digits, as
/// encoded data has, is found by its start.
const LONGEST_WORD: usize = 32 * 1024;
/// What the indexing thread buffers before it writes a segment.
const WRITER_MEMORY: usize = 64 * 1024 * 1024;

pub(super) fn failed(error: tantivy::TantivyError) -> StoreError {
    match error {
        tantivy::TantivyError::IoError(error) => match Arc::try_unwrap(error) {
            Ok(error) => error.into(),
            Err(error) => std::io::Error::new(error.kind(), error.to_string()).into(),
        },
        error => StoreError::stored_data(format!("the prose index: {error}")),
    }
}

/// What an entry was made from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
pub(crate) enum Kind {
    Text = 1,
    Thinking = 2,
    Document = 3,
}

/// One entry: a block's folded text and its facts.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Entry {
    pub kind: Kind,
    /// `block.pk`, or the position of a document's block.
    pub block: i64,
    /// `message.pk`, or `document.pk`.
    pub message: i64,
    pub session: i64,
    pub at: Option<i64>,
    pub at_until: Option<i64>,
    /// The message is on its session's shown path and repeats no other.
    pub own: bool,
    /// Its writer makes it searchable by plain words.
    pub eligible: bool,
    pub folded: String,
}

/// What owns a set of entries, which are replaced together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Owner {
    Block(i64),
    Document(i64),
}

impl Owner {
    /// One number for either kind, as entries are found by it.
    fn key(self) -> u64 {
        match self {
            Self::Block(pk) => (pk as u64) << 1,
            Self::Document(pk) => (pk as u64) << 1 | 1,
        }
    }
}

#[derive(Clone, Copy)]
struct Fields {
    owner: Field,
    body: Field,
    kind: Field,
    block: Field,
    message: Field,
    session: Field,
    at: Field,
    at_until: Field,
    own: Field,
    eligible: Field,
    length: Field,
}

const COLUMNS: [&str; 9] = [
    "kind", "block", "message", "session", "at", "at_until", "own", "eligible", "length",
];

fn schema() -> Schema {
    let mut schema = Schema::builder();
    schema.add_u64_field("owner", INDEXED);
    schema.add_text_field(
        "body",
        TextOptions::default().set_indexing_options(
            TextFieldIndexing::default()
                .set_tokenizer(TOKENIZER)
                .set_fieldnorms(false)
                .set_index_option(IndexRecordOption::WithFreqsAndPositions),
        ),
    );
    for column in COLUMNS {
        schema.add_i64_field(column, NumericOptions::default().set_fast());
    }
    schema.build()
}

impl Fields {
    fn of(schema: &Schema) -> Result<Self> {
        let field = |name: &str| schema.get_field(name).map_err(failed);
        Ok(Self {
            owner: field("owner")?,
            body: field("body")?,
            kind: field("kind")?,
            block: field("block")?,
            message: field("message")?,
            session: field("session")?,
            at: field("at")?,
            at_until: field("at_until")?,
            own: field("own")?,
            eligible: field("eligible")?,
            length: field("length")?,
        })
    }

    fn document(&self, owner: Owner, entry: &Entry) -> TantivyDocument {
        let mut document = TantivyDocument::default();
        document.add_u64(self.owner, owner.key());
        document.add_text(self.body, &entry.folded);
        for (field, value) in [
            (self.kind, entry.kind as i64),
            (self.block, entry.block),
            (self.message, entry.message),
            (self.session, entry.session),
            (self.own, i64::from(entry.own)),
            (self.eligible, i64::from(entry.eligible)),
            (
                self.length,
                polylogue_model::text::tokens(&entry.folded).len() as i64,
            ),
        ] {
            document.add_i64(field, value);
        }
        for (field, value) in [(self.at, entry.at), (self.at_until, entry.at_until)] {
            if let Some(value) = value {
                document.add_i64(field, value);
            }
        }
        document
    }
}

/// A word as the index holds it.
pub(super) fn word(token: &str) -> String {
    let mut word = polylogue_model::text::key(token);
    if word.len() > LONGEST_WORD {
        let end = (0..=LONGEST_WORD)
            .rev()
            .find(|&end| word.is_char_boundary(end))
            .unwrap_or(0);
        word.truncate(end);
    }
    word
}

/// Splits text into the words snippets mark ([`polylogue_model::text`]).
#[derive(Clone, Default)]
struct Words;

struct WordStream<'a> {
    text: &'a str,
    ranges: std::vec::IntoIter<(usize, usize)>,
    token: Token,
}

impl Tokenizer for Words {
    type TokenStream<'a> = WordStream<'a>;
    fn token_stream<'a>(&'a mut self, text: &'a str) -> WordStream<'a> {
        WordStream {
            text,
            ranges: polylogue_model::text::tokens(text).into_iter(),
            token: Token::default(),
        }
    }
}

impl TokenStream for WordStream<'_> {
    fn advance(&mut self) -> bool {
        let Some((start, end)) = self.ranges.next() else {
            return false;
        };
        self.token.position = self.token.position.wrapping_add(1);
        self.token.offset_from = start;
        self.token.offset_to = end;
        let written = &self.text[start..end];
        if written.is_ascii() && written.len() <= LONGEST_WORD {
            self.token.text.clear();
            self.token.text.push_str(written);
            self.token.text.make_ascii_lowercase();
        } else {
            self.token.text = word(written);
        }
        true
    }
    fn token(&self) -> &Token {
        &self.token
    }
    fn token_mut(&mut self) -> &mut Token {
        &mut self.token
    }
}

fn registered(index: Index) -> Index {
    index
        .tokenizers()
        .register(TOKENIZER, TextAnalyzer::builder(Words).build());
    index
}

/// What the last commit states about itself, in the index's own metadata.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Commit {
    /// Counts the commits that changed entries.
    pub revision: u64,
    /// The index commit the entries were read at.
    pub index: u64,
}

fn commit_of(index: &Index) -> Result<Commit> {
    match index.load_metas().map_err(failed)?.payload {
        Some(payload) => Ok(serde_json::from_str(&payload)?),
        None => Ok(Commit::default()),
    }
}

/// Creates the empty index of a new search set.
pub(super) fn create(directory: &Path) -> Result<()> {
    std::fs::create_dir_all(directory)?;
    Index::create_in_dir(directory, schema()).map_err(failed)?;
    std::fs::File::open(directory)?.sync_all()?;
    Ok(())
}

/// The entries of one commit, unchanged for as long as it is held.
#[derive(Clone)]
pub(crate) struct Snapshot {
    searcher: Searcher,
    commit: Commit,
    statistics: Arc<matches::Statistics>,
}

/// One open index, shared by every connection of the process that reads it.
pub(crate) struct Prose {
    index: Index,
    reader: IndexReader,
    /// The metadata file the newest snapshot was read from, and the snapshot.
    newest: Mutex<Option<(FileState, Snapshot)>>,
    /// `None` for an index held in memory.
    directory: Option<PathBuf>,
}

type FileState = Option<(u64, i64, i64, u64)>;

impl std::fmt::Debug for Prose {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Prose")
            .field("directory", &self.directory)
            .finish()
    }
}

impl Prose {
    fn over(index: Index, directory: Option<PathBuf>) -> Result<Arc<Self>> {
        let index = registered(index);
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .doc_store_cache_num_blocks(0)
            .try_into()
            .map_err(failed)?;
        Ok(Arc::new(Self {
            index,
            reader,
            newest: Mutex::new(None),
            directory,
        }))
    }

    /// The index in `directory`, or, for `None`, the one held in memory
    /// under `name`: the one already open in this process, when a
    /// connection holds it.
    pub(super) fn open(name: &str, directory: Option<&Path>) -> Result<Arc<Self>> {
        static OPEN: Mutex<Option<HashMap<PathBuf, Weak<Prose>>>> = Mutex::new(None);
        let key = directory.map_or_else(|| PathBuf::from(name), Path::to_owned);
        let mut open = OPEN.locked();
        let open = open.get_or_insert_default();
        if let Some(prose) = open.get(&key).and_then(Weak::upgrade) {
            return Ok(prose);
        }
        open.retain(|_, prose| prose.strong_count() > 0);
        let index = match directory {
            None => Index::create_in_ram(schema()),
            Some(directory) => {
                let files = MmapDirectory::open(directory).map_err(|error| failed(error.into()))?;
                Index::open(files).map_err(failed)?
            }
        };
        if index.schema() != schema() {
            return Err(StoreError::stored_data(
                "the prose index has the columns of another version",
            ));
        }
        let prose = Self::over(index, directory.map(Path::to_owned))?;
        open.insert(key, Arc::downgrade(&prose));
        Ok(prose)
    }

    /// The metadata file is replaced by every commit and merge.
    fn file_state(&self) -> Result<FileState> {
        use std::os::unix::fs::MetadataExt as _;
        self.directory
            .as_ref()
            .map(|directory| {
                let file = std::fs::metadata(directory.join("meta.json"))?;
                Ok((file.ino(), file.mtime(), file.mtime_nsec(), file.len()))
            })
            .transpose()
    }

    /// The newest committed entries.
    pub(crate) fn snapshot(&self) -> Result<Snapshot> {
        let mut newest = self.newest.locked();
        loop {
            let state = self.file_state()?;
            if state.is_some()
                && let Some((read, snapshot)) = newest.as_ref()
                && *read == state
            {
                return Ok(snapshot.clone());
            }
            let commit = commit_of(&self.index)?;
            let loaded = self.reader.reload().map_err(failed);
            // A commit between the two reads replaced the metadata, and can
            // have removed files the older metadata names.
            if self.file_state()? != state || commit_of(&self.index)? != commit {
                continue;
            }
            loaded?;
            let snapshot = Snapshot {
                searcher: self.reader.searcher(),
                commit,
                statistics: match newest.take() {
                    Some((_, old)) => old.statistics,
                    None => Arc::default(),
                },
            };
            *newest = Some((state, snapshot.clone()));
            return Ok(snapshot);
        }
    }
}

impl Snapshot {
    pub(crate) fn commit(&self) -> Commit {
        self.commit
    }
}

impl Prose {
    /// The files of the index whose content does not have the checksum they
    /// were written with.
    pub(crate) fn damaged(&self) -> Result<Vec<String>> {
        loop {
            let segments = self.index.searchable_segment_ids().map_err(failed)?;
            let damaged = self.index.validate_checksum();
            if matches!(&damaged, Ok(files) if files.is_empty()) {
                return Ok(Vec::new());
            }
            // A merge meanwhile removes the files it replaced.
            if self.index.searchable_segment_ids().map_err(failed)? == segments {
                let mut files: Vec<_> = damaged
                    .map_err(failed)?
                    .into_iter()
                    .map(|file| file.display().to_string())
                    .collect();
                files.sort();
                return Ok(files);
            }
        }
    }
}

/// The one writer of an index.
pub(crate) struct Writer {
    prose: Arc<Prose>,
    writer: IndexWriter,
    fields: Fields,
    commit: Commit,
}

impl Writer {
    pub(crate) fn new(prose: Arc<Prose>) -> Result<Self> {
        let writer: IndexWriter = prose
            .index
            .writer_with_options(
                IndexWriterOptions::builder()
                    .num_worker_threads(1)
                    .memory_budget_per_thread(WRITER_MEMORY)
                    .num_merge_threads(1)
                    .build(),
            )
            .map_err(failed)?;
        let mut merges = LogMergePolicy::default();
        // A removed entry still takes room and time until its segment merges.
        merges.set_del_docs_ratio_before_merge(0.3);
        writer.set_merge_policy(Box::new(merges));
        // Tantivy numbers operations on from the last commit and gives the
        // first one that commit's own number. A segment that lost entries in
        // that commit would take a removal with this number as done already,
        // and a merge would drop it. An empty group of operations uses the
        // number up.
        writer
            .run(Vec::<tantivy::indexer::UserOperation>::new())
            .map_err(failed)?;
        let fields = Fields::of(&prose.index.schema())?;
        let commit = commit_of(&prose.index)?;
        Ok(Self {
            prose,
            writer,
            fields,
            commit,
        })
    }

    /// Replaces the entries of `owner`. Repeating it changes nothing.
    pub(crate) fn replace(&mut self, owner: Owner, entries: &[Entry]) -> Result<()> {
        self.writer
            .delete_term(Term::from_field_u64(self.fields.owner, owner.key()));
        for entry in entries {
            self.writer
                .add_document(self.fields.document(owner, entry))
                .map_err(failed)?;
        }
        Ok(())
    }

    /// Makes the replaced entries durable and visible. They were read from
    /// the index at its commit `index`.
    /// Given the archive's paths, the commit becomes visible under the
    /// snapshot lock, as every file a read pins does.
    pub(crate) fn commit(
        &mut self,
        index: u64,
        paths: Option<&crate::paths::HomePaths>,
    ) -> Result<()> {
        let commit = Commit {
            revision: self.commit.revision + 1,
            index: self.commit.index.max(index),
        };
        let mut prepared = self.writer.prepare_commit().map_err(failed)?;
        prepared.set_payload(&serde_json::to_string(&commit)?);
        let publication = paths
            .map(|paths| {
                crate::snapshot_lock::hold_with_wait(paths, || {
                    crate::fault::check("search.waiting_for_snapshot", DIRECTORY)
                })
            })
            .transpose()?;
        prepared.commit().map_err(failed)?;
        drop(publication);
        // The commit renamed its metadata file into place. Queue rows leave
        // the index once this returns, so the rename must be on disk.
        if let Some(directory) = &self.prose.directory {
            std::fs::File::open(directory)?.sync_all()?;
        }
        self.commit = commit;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
