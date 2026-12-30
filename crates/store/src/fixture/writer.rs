//! A writer over a temporary archive, for tests of what the writer and the
//! derive step make from parsed records: a test hands it messages or a
//! parser's output and reads back the rows. Its synthetic record bytes use
//! the production source store; no provider file or parser is involved.

use super::changes::{Batch, Change, PreparedBatch};
use crate::staging::{PreparedBytes, StoredInput};
use crate::writer::{InFlight, InputKey, Observation, ParsePart, Replacement, WriterSender};
use crate::{Archive, ReadPool, StoreError, Writer};
use polylogue_model::LockExt as _;
use polylogue_model::{
    Block, CopyMode, CopyObservation, CopyRun, ErrorReason, Json, Message, MessageId, MessageRow,
    Output, PromptKind, RecordCounts, RecordOutcome, Role, Route, Session, SessionId, SessionKind,
    Timestamp, ToolAction, ToolOutcome, Usage,
};
use std::sync::mpsc::sync_channel;

/// An archive in a temporary directory with its writer running.
pub struct WriterArchive {
    pub writer: Writer,
    pub archive: Archive,
    _lock: crate::ArchiveLock,
    // Reuse the reader connection, never a snapshot or a remembered head.
    source: std::sync::OnceLock<ReadPool>,
    /// Links sent with the next write.
    pub links: Vec<polylogue_model::Link>,
    /// Events sent with the next write.
    pub events: Vec<polylogue_model::Event>,
    /// Repository lookups sent with the next write.
    pub directories: Vec<polylogue_model::DirectoryStatement>,
    /// The last request time [`WriterArchive::user`] gave, in ms.
    requests: std::sync::atomic::AtomicI64,
    figures: FiguresChecked,
    deferred_derive: Option<std::sync::atomic::AtomicBool>,
    /// The next write's parse stops short of its input's stored end, as a
    /// chain still being parsed does: its session waits for its summary.
    pub mid_parse: bool,
    _dir: tempfile::TempDir,
}

/// The figures compared with the rows after each write, and those left out
/// at the end.
#[derive(Default)]
struct FiguresChecked(std::sync::Mutex<crate::summary::figures::Checked>);

impl Drop for FiguresChecked {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            self.0.locked().end();
        }
    }
}

impl Default for WriterArchive {
    fn default() -> Self {
        Self::new()
    }
}

pub fn sid(n: &str) -> SessionId {
    SessionId::parse(&format!("claude-code:{n}")).unwrap()
}

pub fn message(id: &str, session: &str, role: Role, at: i64, blocks: Vec<Block>) -> Message {
    message_in(
        &format!("claude-code:{session}"),
        &format!("claude-code:{session}-{id}"),
        role,
        at,
        blocks,
    )
}

/// A message of the session `session` (a full session ID, `codex:s`) under
/// the full message ID `id`.
pub fn message_in(session: &str, id: &str, role: Role, at: i64, blocks: Vec<Block>) -> Message {
    let at = Timestamp::from_unix_ms(at);
    let accuracy = at.map_or(polylogue_model::TimeAccuracy::UNKNOWN, |_| {
        polylogue_model::TimeAccuracy::intrinsic(polylogue_model::Precision::Instant)
    });
    Message {
        at_quality: accuracy.quality,
        at_precision: accuracy.precision,
        at_until: accuracy.until,
        id: MessageId::parse(id).unwrap(),
        session: SessionId::parse(session).unwrap(),
        parent: None,
        role,
        at,
        model: None,
        prompt_kind: (role == Role::User).then_some(PromptKind::Prose),
        blocks,
        usage: Usage::default(),
        stop_reason: None,
        reported_cost_usd: None,
        duration_ms: None,
        production: Default::default(),
        attrs: Default::default(),
    }
}

/// A message of `claude-code:<session>` holding one text, at one second.
pub fn text_message(
    id: &str,
    session: &str,
    role: Role,
    text: &str,
    stop: Option<&str>,
) -> Message {
    Message {
        at_quality: polylogue_model::TimeQuality::Intrinsic,
        at_precision: Some(polylogue_model::Precision::Instant),
        at_until: None,
        id: MessageId::parse(&format!("claude-code:{id}")).unwrap(),
        session: sid(session),
        parent: None,
        role,
        at: Timestamp::from_unix_ms(1_000),
        model: None,
        prompt_kind: (role == Role::User).then_some(PromptKind::Prose),
        blocks: vec![Block::Text { text: text.into() }],
        usage: Usage::default(),
        stop_reason: stop.map(Into::into),
        reported_cost_usd: None,
        duration_ms: None,
        production: Default::default(),
        attrs: Default::default(),
    }
}

/// The counts of `n` user records, all used.
pub fn counts(n: u64) -> RecordCounts {
    let mut a = RecordCounts {
        records: n,
        ..RecordCounts::default()
    };
    for _ in 0..n {
        a.add("user", &RecordOutcome::Used);
    }
    a
}

/// One parse step of `input`: the 100 bytes from `start` on, stating `rows`
/// and these sessions.
pub fn batch(
    input: &str,
    route: Route,
    start: u64,
    rows: Vec<MessageRow>,
    sessions: &[&str],
) -> Batch {
    let n = rows.len() as u64;
    Batch {
        input: InputKey {
            id: input.into(),
            format: "claude-code".into(),
            route,
        },
        change: if start == 0 {
            Change::First
        } else {
            Change::Appended { from: start }
        },
        observation: Some(Observation {
            machine: "m".into(),
            host: "h".into(),
            path: format!("/p/{input}"),
            path_bytes: format!("/p/{input}").into_bytes(),
            facts: None,
            seen_at_ms: 0,
            import: None,
            container: None,
            database: None,
        }),
        length: start + 100,
        parse: vec![{
            let mut step = ParsePart::new(
                Output {
                    sessions: sessions
                        .iter()
                        .map(|s| Session::new(sid(s), SessionKind::Main))
                        .collect(),
                    messages: rows,
                    ..Output::default()
                },
                counts(n),
                start..start + 100,
                true,
            );
            step.parse_version = "synthetic=1".into();
            step
        }],
        release: InFlight::default(),
    }
}

/// `message` as the record at `offset` states it.
pub fn row(offset: u64, message: Message) -> MessageRow {
    MessageRow {
        response: None,
        page_text: false,
        id_kind: polylogue_model::IdKind::Native,
        offset,
        end: offset,
        message,
        attributes: Default::default(),
    }
}

/// The input a session is written from when a test names none.
fn input_key(session: &Session) -> String {
    format!("input-{}", session.id.native().as_str())
}

fn message_rows(messages: Vec<Message>, start: u64) -> Vec<MessageRow> {
    messages
        .into_iter()
        .enumerate()
        .map(|(i, message)| MessageRow {
            response: None,
            page_text: false,
            id_kind: polylogue_model::IdKind::Native,
            offset: start + i as u64,
            end: start + i as u64 + 1,
            message,
            attributes: Default::default(),
        })
        .collect()
}

/// The directory of a synthetic checkout whose remote is `repo`. A session
/// the fixture writes there comes with its source's statement of that
/// repository, as a Codex header's.
pub fn checkout_of(repo: &str) -> String {
    format!("{CHECKOUTS}{repo}")
}

const CHECKOUTS: &str = "/checkouts/";

/// What the source of `s` states about a directory of [`checkout_of`].
pub fn checkout_statement(s: &Session) -> Option<polylogue_model::DirectoryStatement> {
    let cwd = s.cwd.first()?;
    let remote = cwd.strip_prefix(CHECKOUTS)?;
    let at = s
        .started
        .filter(|_| s.started_quality == polylogue_model::TimeQuality::Intrinsic);
    Some(polylogue_model::DirectoryStatement::inside(
        cwd,
        at,
        polylogue_model::RepositoryIdentity::of_remote(remote),
    ))
}

fn session_output(s: Session, messages: Vec<Message>, start: u64) -> Output {
    let rows = message_rows(messages, start);
    // This fixture writes one harness session file. Rows naming another
    // session are copies of its messages, independent of any provider relation.
    let copies = rows
        .iter()
        .filter(|row| row.message.session != s.id)
        .map(|row| row.message.session.clone())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .map(|parent| CopyObservation::Source {
            run: CopyRun {
                parent,
                child: s.id.clone(),
                mode: CopyMode::FromChain,
                source: None,
            },
            expected_members: None,
        })
        .collect();
    Output {
        directories: checkout_statement(&s).into_iter().collect(),
        sessions: vec![s],
        messages: rows,
        copies,
        ..Output::default()
    }
}

/// One tool call and its result, as two messages. `result` is the output,
/// `Ok` for a successful call and `Err` for a failed one.
pub fn call(
    session: &str,
    n: u32,
    at: i64,
    tool: &str,
    command: Option<&str>,
    input: Json,
    result: Result<&str, &str>,
) -> Vec<Message> {
    let (ok, output) = match result {
        Ok(o) => (true, o),
        Err(o) => (false, o),
    };
    let call_id = format!("t{n}");
    let c = message(
        &format!("c{n}"),
        session,
        Role::Assistant,
        at,
        vec![Block::ToolCall {
            written_text: None,
            run_by_script: false,
            call_id: Some(call_id.clone()),
            tool: Some(tool.into()),
            // A parser decides the action from its tool names; here a call
            // with a command is a shell call.
            action: if command.is_some() {
                ToolAction::Shell
            } else {
                ToolAction::Other
            },
            input,
            command: command.map(Into::into),
            path: None,
        }],
    );
    let outcome = if ok {
        ToolOutcome::Ok
    } else {
        ToolOutcome::Error {
            reason: Some(ErrorReason::ExitCode(1)),
        }
    };
    let r = message(
        &format!("r{n}"),
        session,
        Role::User,
        at + 1,
        vec![Block::ToolResult {
            reported_duration_ms: None,
            call_id: Some(call_id),
            outcome,
            output: Some(output.into()),
            data: None,
            attachments: vec![],
            output_file: None,
        }],
    );
    vec![c, r]
}

/// A shell call's block, as a parser makes it.
pub fn shell_block(call_id: &str, command: &str) -> Block {
    Block::ToolCall {
        written_text: None,
        run_by_script: false,
        call_id: Some(call_id.into()),
        tool: Some("Bash".into()),
        action: ToolAction::Shell,
        input: Json::Null,
        command: Some(command.into()),
        path: None,
    }
}

/// A tool result's block for the call `call_id`.
pub fn result_block(call_id: &str, outcome: ToolOutcome, output: &str) -> Block {
    Block::ToolResult {
        reported_duration_ms: None,
        call_id: Some(call_id.into()),
        outcome,
        output: Some(output.into()),
        data: None,
        attachments: vec![],
        output_file: None,
    }
}

/// An undated statement that `path` holds a checkout.
pub fn checkout(
    path: &str,
    remote: Option<&str>,
    roots: &[&str],
) -> polylogue_model::DirectoryStatement {
    polylogue_model::DirectoryStatement {
        path: path.into(),
        at: None,
        until: None,
        was: polylogue_model::DirectoryWas::Checkout {
            repository: polylogue_model::RepositoryIdentity {
                remote: remote.map(Into::into),
                root_commits: roots.iter().map(|root| (*root).into()).collect(),
            },
            main: None,
        },
    }
}

/// A link between two sessions (full IDs), as a parser states it.
pub fn link(kind: polylogue_model::LinkKind, parent: &str, child: &str) -> polylogue_model::Link {
    polylogue_model::Link {
        kind,
        copies_prefix: false,
        reason: None,
        parent: SessionId::parse(parent).unwrap(),
        child: SessionId::parse(child).unwrap(),
        branch_point: None,
        call_id: None,
        evidence: "synthetic".into(),
    }
}

/// An event of `kind` in the session `session` (a full ID) at `at` ms,
/// after the message `after` (a full ID) when given, as a parser states it:
/// `active_leaf` marks a session's active leaf.
pub fn event(session: &str, kind: &str, at: i64, after: Option<&str>) -> polylogue_model::Event {
    polylogue_model::Event {
        session: Some(SessionId::parse(session).unwrap()),
        kind: kind.into(),
        at: Timestamp::from_unix_ms(at),
        at_quality: polylogue_model::TimeQuality::Intrinsic,
        at_precision: Some(polylogue_model::Precision::Instant),
        at_until: None,
        after: after.map(|id| MessageId::parse(id).unwrap()),
        range: None,
        data: Json::Null,
    }
}

/// Every tool call's ID, outcome and outcome reason as readers see it
/// ([`crate::session_sql::call_reason`]), ordered by `order` over `t`.
pub fn calls_with_reasons(order: &str) -> String {
    format!(
        "SELECT t.call_id, t.outcome, {} AS outcome_reason FROM tool_call t
         JOIN block b ON b.pk = t.call_block_pk JOIN message m ON m.pk = b.message_pk
         ORDER BY {order}",
        crate::session_sql::call_reason("t", "m")
    )
}

pub fn bash(session: &str, n: u32, at: i64, command: &str, ok: bool, output: &str) -> Vec<Message> {
    let result = if ok { Ok(output) } else { Err(output) };
    call(session, n, at, "Bash", Some(command), Json::Null, result)
}

pub fn prose(session: &str, n: u32, at: i64, text: &str) -> Vec<Message> {
    vec![message(
        &format!("p{n}"),
        session,
        Role::User,
        at,
        vec![Block::Text { text: text.into() }],
    )]
}

/// An observation by `machine` of the file at `path` at `seen_at_ms`, with
/// no file facts, import or container.
pub fn seen(machine: &str, path: &str, seen_at_ms: i64) -> Observation {
    Observation {
        machine: machine.into(),
        host: "h".into(),
        path: path.into(),
        path_bytes: path.as_bytes().to_vec(),
        facts: None,
        seen_at_ms,
        import: None,
        container: None,
        database: None,
    }
}

/// One step of an input's bytes as capture sees it, with no parse:
/// `change` relates `bytes` to the input's stored bytes, `observation` is
/// where and when they were seen (`None`: a step recording no observation;
/// one with an import comes by the export route) and `length` is the
/// chain's stored length after it.
pub struct SourceStep<'a> {
    pub input: &'a str,
    pub format: &'a str,
    pub change: crate::Change,
    pub observation: Option<Observation>,
    pub bytes: &'a [u8],
    pub length: u64,
}

/// Many main sessions for [`WriterArchive::write_many`], for tests that
/// bound how much of the archive a read touches. Session `n` (from 0) is
/// `test:many-<n>`, works in `<prefix>/d<n mod 97>/w<n mod 13>` and starts
/// `last - 30 s - (sessions - 1 - n)` minutes, so the highest numbers are
/// the newest. Each has `messages` messages one ms apart, alternating a
/// person's prompt and a model answer and ending on an answer; the newest
/// `answered` sessions' last answer says `Answer <n>: the synthetic work is
/// finished.`, and no other message holds text.
pub fn many_sessions(
    prefix: &str,
    sessions: usize,
    messages: usize,
    answered: usize,
    last: i64,
) -> Vec<(Session, Vec<Message>)> {
    (0..sessions)
        .map(|n| {
            let id = format!("test:many-{n}");
            let mut session = Session::new(SessionId::parse(&id).unwrap(), SessionKind::Main);
            session.cwd = vec![format!("{prefix}/d{}/w{}", n % 97, n % 13)];
            let started = last - 60_000 * (sessions - 1 - n) as i64 - 30_000;
            let has_answer = n + answered >= sessions;
            let rows = (0..messages)
                .map(|m| {
                    let model = (messages - 1 - m).is_multiple_of(2);
                    let blocks = if has_answer && m + 1 == messages {
                        vec![Block::Text {
                            text: format!("Answer {n}: the synthetic work is finished."),
                        }]
                    } else {
                        vec![]
                    };
                    message_in(
                        &id,
                        &format!("{id}-{m}"),
                        if model { Role::Assistant } else { Role::User },
                        started + m as i64,
                        blocks,
                    )
                })
                .collect();
            (session, rows)
        })
        .collect()
}

/// Records a new archive at `root` whose entries without times are numbered
/// 1, 2, 3 ([`crate::input_rows::COUNTING`]), so that a test can name them.
/// An archive already there stays as it is.
fn count(root: &std::path::Path) {
    let paths = crate::paths::HomePaths::of(root);
    if let Ok(None) = crate::archive::metadata::read(&paths) {
        let id = uuid::Uuid::new_v4().simple().to_string();
        let id = format!("{}{}", crate::input_rows::COUNTING, &id[8..]);
        crate::archive::metadata::create(&paths, crate::archive::metadata::ArchiveId(id))
            .expect("record the archive");
    }
}

/// [`Archive::open_or_create`] of an archive that counts its entries.
pub(crate) fn open_counting(
    root: &std::path::Path,
) -> crate::Result<(Archive, crate::ArchiveLock)> {
    count(root);
    Archive::open_or_create(root)
}

impl WriterArchive {
    pub fn new() -> Self {
        Self::with_archive(|archive| archive)
    }

    /// An archive that numbers its entries as a product archive does, ending
    /// with the digits of its own random ID.
    #[cfg(test)]
    pub(crate) fn with_digits() -> Self {
        let dir = tempfile::tempdir().expect("temporary directory");
        let root = dir.path().join("archive");
        crate::archive::metadata::open(&crate::paths::HomePaths::of(&root))
            .expect("record the archive");
        Self::serving(dir, &root, |archive| archive)
    }

    /// A serving archive whose open `adjust` changes before the writer starts.
    pub(crate) fn with_archive(adjust: impl FnOnce(Archive) -> Archive) -> Self {
        let dir = tempfile::tempdir().expect("temporary directory");
        let root = dir.path().join("archive");
        Self::serving(dir, &root, adjust)
    }

    fn serving(
        dir: tempfile::TempDir,
        root: &std::path::Path,
        adjust: impl FnOnce(Archive) -> Archive,
    ) -> Self {
        let archive = Self::open(
            dir,
            root,
            polylogue_model::Catalog::builtin_shared(),
            adjust,
        );
        // A serving index, as after a daemon's first catch-up: it keeps
        // every derived column as each write changes it.
        archive.writer.index_filled();
        archive.writer.flush().expect("flush the filled index");
        archive
    }

    /// An archive whose empty index nobody reads until its fill ends.
    pub(crate) fn unread() -> Self {
        let dir = tempfile::tempdir().expect("temporary directory");
        let root = dir.path().join("archive");
        let (archive, lock) = open_counting(&root).expect("open the archive");
        let writer = Writer::start_unread(&archive).expect("start the writer");
        Self::with_writer(dir, archive, lock, writer)
    }

    /// Stops the writer and goes on filling an index nobody reads.
    #[cfg(test)]
    pub(crate) fn restart_unread(&mut self) {
        self.writer.stop();
        self.writer = Writer::start_unread(&self.archive).expect("start the writer");
    }

    /// An archive at `root`, for a test that serves it once this value is
    /// dropped (which stops the writer and releases the archive's lock).
    pub fn at(root: &std::path::Path) -> Self {
        Self::in_directory(tempfile::tempdir().expect("temporary directory"), root)
    }

    /// Keep the ingested archive's temporary home alive until the writer stops.
    pub fn in_directory(dir: tempfile::TempDir, root: &std::path::Path) -> Self {
        Self::open(
            dir,
            root,
            polylogue_model::Catalog::builtin_shared(),
            |archive| archive,
        )
    }

    #[cfg(test)]
    pub(crate) fn priced_at(
        root: &std::path::Path,
        catalog: std::sync::Arc<polylogue_model::Catalog>,
    ) -> Self {
        Self::open(
            tempfile::tempdir().expect("temporary directory"),
            root,
            catalog,
            |archive| archive,
        )
    }

    fn open(
        dir: tempfile::TempDir,
        root: &std::path::Path,
        catalog: std::sync::Arc<polylogue_model::Catalog>,
        adjust: impl FnOnce(Archive) -> Archive,
    ) -> Self {
        count(root);
        let (archive, lock) =
            Archive::open_with_catalog(root, catalog, |_| {}).expect("open the archive");
        // The archive's open created its empty index; the writer catches up
        // into it as the daemon's does.
        Self::start(dir, adjust(archive), lock)
    }

    pub(crate) fn start(
        dir: tempfile::TempDir,
        archive: Archive,
        lock: crate::ArchiveLock,
    ) -> Self {
        let writer = Writer::start(&archive).expect("start the writer");
        Self::with_writer(dir, archive, lock, writer)
    }

    fn with_writer(
        dir: tempfile::TempDir,
        archive: Archive,
        lock: crate::ArchiveLock,
        writer: Writer,
    ) -> Self {
        Self {
            _dir: dir,
            archive,
            _lock: lock,
            writer,
            source: Default::default(),
            links: vec![],
            events: vec![],
            mid_parse: false,
            directories: vec![],
            requests: Default::default(),
            figures: FiguresChecked::default(),
            deferred_derive: None,
        }
    }

    pub(crate) fn into_parts(self) -> (Writer, Archive, crate::ArchiveLock, tempfile::TempDir) {
        (self.writer, self.archive, self._lock, self._dir)
    }

    /// Close every handle before changing the index, then take a fresh lock.
    pub(crate) fn reopen_after(self, change: impl FnOnce(&std::path::Path)) -> Self {
        let (mut writer, archive, lock, dir) = self.into_parts();
        writer.stop();
        drop(writer);
        let root = archive.root.clone();
        let index = archive.paths.index_db();
        let summary_work = archive.summary_work_kib();
        let log = archive.index_log_limit();
        let catalog = archive.state.prices.catalog.clone();
        drop(archive);
        drop(lock);
        change(&index);
        // Another test spawning a process can briefly inherit the lock
        // until exec closes the descriptor.
        let (archive, lock) = loop {
            match Archive::open_with_catalog(&root, catalog.clone(), |_| {}) {
                Err(StoreError::Locked { .. }) => {
                    std::thread::sleep(std::time::Duration::from_millis(10))
                }
                opened => break opened.unwrap(),
            }
        };
        Self::start(
            dir,
            archive
                .with_summary_work_kib(summary_work)
                .with_index_log_limit(log),
            lock,
        )
    }

    fn source_reader(&self) -> crate::read::Reader<'_> {
        self.source
            .get_or_init(|| self.reads().unwrap())
            .reader()
            .unwrap()
    }

    /// The archive's current head, including bytes accepted without a parse.
    pub fn head(&self, input: &str) -> Option<crate::read::RevisionPoint> {
        self.source_reader().latest_stored_chain(input).unwrap()
    }

    /// First byte of the next synthetic record of this input.
    pub fn next_byte(&self, input: &str) -> u64 {
        self.head(input).map_or(0, |head| head.length)
    }

    /// Stops the writer and starts a new one on the same archive.
    pub fn restart(&mut self) {
        self.writer.stop();
        self.writer = Writer::start(&self.archive).expect("start the writer");
    }

    /// Writes `messages` as one appended step of the session's input.
    pub fn write(&mut self, session: &str, messages: Vec<Message>) {
        self.write_session(Session::new(sid(session), SessionKind::Main), messages);
    }

    /// As [`WriterArchive::write`], with the session's own facts.
    pub fn write_session(&mut self, s: Session, messages: Vec<Message>) {
        let input = input_key(&s);
        self.write_from(&input, s, messages);
    }

    /// Write distinct inputs together, each with its own active-path events.
    pub fn write_sessions_with_events(
        &mut self,
        sessions: impl IntoIterator<Item = (Session, Vec<Message>, Vec<polylogue_model::Event>)>,
    ) {
        assert!(
            self.events.is_empty(),
            "a pending event needs its own write"
        );
        self.write_distinct(sessions.into_iter().map(|(s, messages, events)| {
            let mut output = session_output(s, messages, 0);
            output.events = events.into_iter().map(Into::into).collect();
            output
        }));
    }

    /// Observe message revisions from a source that repeats snapshots. Plain
    /// append records keep their first same-ID occurrence; this uses the source
    /// parser contract that later snapshot observations replace earlier ones.
    pub fn write_snapshot(&mut self, session: &str, messages: Vec<Message>) {
        self.write_snapshot_at(session, 0, messages);
    }

    /// An incremental snapshot observation with the producer's declared full
    /// message position. Source bytes still append at their byte offsets;
    /// `from` is the source's message order, not a replacement byte range.
    pub fn write_snapshot_at(&mut self, session: &str, from: u64, messages: Vec<Message>) {
        let session = Session::new(sid(session), SessionKind::Main);
        let input = input_key(&session);
        self.write_from_mode(&input, session, messages, Some(from));
    }

    /// As [`WriterArchive::write_from`], leaving the session behind: the
    /// derive step is the caller's.
    pub fn write_from_underived(&mut self, input: &str, s: Session, messages: Vec<Message>) {
        self.write_rows(input, s, messages, None, false);
    }

    /// As [`WriterArchive::write_session`], from the named input.
    pub fn write_from(&mut self, input: &str, s: Session, messages: Vec<Message>) {
        self.write_from_mode(input, s, messages, None);
    }

    fn write_from_mode(
        &mut self,
        input: &str,
        s: Session,
        messages: Vec<Message>,
        snapshot_from: Option<u64>,
    ) {
        self.write_rows(input, s, messages, snapshot_from, true);
        self.writer.summarize().expect("summarize");
    }

    /// As [`WriterArchive::write_from`], the input an export of `format`
    /// read by the export route, named by its bytes (`input` names only its
    /// path).
    pub fn write_export_from(
        &mut self,
        input: &str,
        format: &str,
        s: Session,
        messages: Vec<Message>,
    ) {
        // An import is named by its complete bytes: those the commit stores
        // for `records` records.
        let records = messages.len() as u64;
        let mut bytes = vec![b'r'; usize::try_from(records).unwrap()];
        bytes.push(b'\n');
        let id = polylogue_model::BlobHash::of(&bytes).to_string();
        let path = format!("/p/{input}");
        let output = session_output(s, messages, 0);
        let mut batch = step(&id, format, &path, output, 0, records);
        batch.input.route = polylogue_model::Route::Export;
        self.write_step(batch, None, true);
        self.writer.summarize().expect("summarize");
    }

    /// As [`WriterArchive::write`], leaving the session behind: the derive
    /// step is the caller's.
    pub fn write_underived(&mut self, session: &str, messages: Vec<Message>) {
        let s = Session::new(sid(session), SessionKind::Main);
        let input = input_key(&s);
        self.write_rows(&input, s, messages, None, false);
    }

    fn write_rows(
        &mut self,
        input: &str,
        s: Session,
        messages: Vec<Message>,
        snapshot_from: Option<u64>,
        derive: bool,
    ) {
        let path = format!("/p/{}", s.id.native().as_str());
        let start = self.next_byte(input);
        let records = messages.len() as u64;
        let mut output = session_output(s, messages, start);
        output.links = std::mem::take(&mut self.links);
        output.events = self.events.drain(..).map(Into::into).collect();
        output.directories.append(&mut self.directories);
        let batch = step(input, "claude-code", &path, output, start, records);
        self.write_step(batch, snapshot_from, derive);
    }

    /// Writes each session as the first step of its own new input, every
    /// input's bytes in one commit and their parses in one flush: an archive
    /// of many sessions through the real writer, at the cost of a few
    /// transactions rather than one per session.
    pub fn write_many(&mut self, sessions: Vec<(Session, Vec<Message>)>) {
        self.write_distinct(
            sessions
                .into_iter()
                .map(|(s, messages)| session_output(s, messages, 0)),
        );
    }

    /// As [`WriterArchive::write_many`], each session's input stating its
    /// own links.
    pub fn write_many_linked(
        &mut self,
        sessions: Vec<(Session, Vec<Message>, Vec<polylogue_model::Link>)>,
    ) {
        self.write_distinct(sessions.into_iter().map(|(s, messages, links)| {
            let mut output = session_output(s, messages, 0);
            output.links = links;
            output
        }));
    }

    fn write_distinct(&mut self, sessions: impl Iterator<Item = Output>) {
        let batches = sessions.map(|output| {
            let s = &output.sessions[0];
            let input = input_key(s);
            let path = format!("/p/{}", s.id.native().as_str());
            let records = output.messages.len() as u64;
            step(&input, "claude-code", &path, output, 0, records)
        });
        self.commit_inputs(batches, true);
    }

    /// Writes `output` as one appended step of `input` (in `format`, found
    /// at `path`) holding `records` records, each one byte at the input's
    /// next offsets, and waits until it is committed.
    pub fn write_output(
        &mut self,
        input: &str,
        format: &str,
        path: &str,
        output: Output,
        records: u64,
    ) {
        self.append_output(input, format, path, records, |_| output);
    }

    /// Build record ranges at the same committed end used for the append.
    pub fn append_output(
        &mut self,
        input: &str,
        format: &str,
        path: &str,
        records: u64,
        output: impl FnOnce(u64) -> Output,
    ) {
        let start = self.next_byte(input);
        self.write_step(
            step(input, format, path, output(start), start, records),
            None,
            true,
        );
    }

    fn write_step(&mut self, mut batch: Batch, snapshot_from: Option<u64>, derive: bool) {
        let mid_parse = std::mem::take(&mut self.mid_parse);
        for parsed in &mut batch.parse {
            parsed.repeats_whole_conversations = snapshot_from.is_some();
            parsed.order_from = snapshot_from;
            parsed.at_end &= !mid_parse;
        }
        self.commit_inputs([batch], derive);
    }

    /// Accept independent originals together. The source writer receives no
    /// parse parts. Every returned parse names its own acknowledged bytes.
    pub(crate) fn commit_readings(
        &self,
        readings: impl IntoIterator<Item = (Batch, PreparedBytes)>,
    ) -> crate::Result<Vec<(StoredInput, Batch)>> {
        let mut parses = Vec::new();
        let mut group = Vec::new();
        for (mut batch, file) in readings {
            // Clone only the source metadata. The commit callback stays
            // with the parsed payload until the index accepts or refuses it.
            let parts = std::mem::take(&mut batch.parse);
            group.push(PreparedBatch::new(batch.clone(), vec![file]));
            batch.parse = parts;
            parses.push(batch);
        }
        let archive = self.writer.archive();
        let steps = archive.steps(group)?;
        let units = steps.into_iter().map(|step| vec![step]).collect();
        let receipts = archive.commit_groups(units)?.outcome;
        assert_eq!(receipts.len(), parses.len());
        receipts
            .into_iter()
            .zip(parses)
            .map(|(receipt, parse)| {
                let stored = receipt?;
                assert_eq!(stored.length, parse.length);
                let parse = parse.into_parsed(&stored);
                Ok((stored, parse))
            })
            .collect()
    }

    pub(crate) fn commit_reading(
        &self,
        batch: Batch,
        bytes: &[u8],
    ) -> crate::Result<(StoredInput, Batch)> {
        self.commit_readings([(batch, self.archive.prepare_bytes(bytes)?)])?
            .pop()
            .ok_or_else(|| StoreError::internal("no source receipt"))
    }

    /// Wait for this reading's own result. No implicit summary or search flush.
    pub(crate) fn store_reading(
        &self,
        mut batch: Batch,
        bytes: Option<&[u8]>,
    ) -> crate::Result<StoredInput> {
        let original = if let Some(bytes) = bytes {
            let (stored, parse) = self.commit_reading(batch, bytes)?;
            if parse.parse.is_empty() {
                return Ok(stored);
            }
            batch = parse;
            Some(stored)
        } else {
            assert!(matches!(batch.change, Change::Reparse { .. }));
            batch.observation = None;
            None
        };
        let committed = self
            .writer
            .store_group(vec![PreparedBatch::new(batch, vec![])])?
            .pop()
            .expect("one reading")?;
        Ok(original.unwrap_or(committed.stored))
    }

    /// Return the parse at the raw acknowledgment boundary, before queueing it.
    pub(crate) fn commit_source(&self, batch: Batch, bytes: &[u8]) -> crate::Result<Batch> {
        self.commit_reading(batch, bytes).map(|(_, parse)| parse)
    }

    fn commit_inputs(&self, batches: impl IntoIterator<Item = Batch>, derive: bool) {
        let readings = batches.into_iter().map(|batch| {
            let records = batch.parse[0].counts.records;
            let mut bytes = vec![b'r'; usize::try_from(records).unwrap()];
            bytes.push(b'\n');
            let file = self
                .archive
                .prepare_bytes(bytes.as_slice())
                .expect("prepare source bytes");
            (batch, file)
        });
        for (_, parse) in self.commit_readings(readings).expect("commit source bytes") {
            self.writer.send(parse).expect("send the parse");
        }
        self.flush_parses(derive);
    }

    fn flush_parses(&self, derive: bool) {
        let report = if derive {
            self.writer.flush()
        } else {
            self.writer.flush_rows()
        }
        .expect("flush");
        assert!(report.errors.is_empty(), "{report:?}");
        if let Some(last) = &self.deferred_derive {
            last.store(derive, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.check_index(derive);
        }
    }

    /// Check the final index after a measured batch. The fixture scans all
    /// statements, including those unrelated to the writer operation.
    #[cfg(test)]
    pub(crate) fn check_after(&mut self, batch: impl FnOnce(&mut Self)) {
        assert!(self.deferred_derive.is_none());
        // A rows-only flush can leave figures unset. Check them only
        // when the final flush requested derivation, just as above.
        self.deferred_derive = Some(Default::default());
        batch(self);
        let derive = self.deferred_derive.take().unwrap().into_inner();
        self.check_index(derive);
    }

    fn check_index(&self, derive: bool) {
        self.assert_statements_apart();
        if derive {
            let index = self.archive.paths.index_db();
            self.figures.0.locked().check(&index);
        }
    }

    /// Each statement's stored `apart` is what its message row says now:
    /// composition finds a session's parent readers by it alone.
    fn assert_statements_apart(&self) {
        let index = rusqlite::Connection::open(self.archive.paths.index_db()).unwrap();
        // Until the end of a fill nobody reads, its statements belong to no row.
        if crate::summary::unread_fill::running(&index).unwrap() {
            return;
        }
        let wrong: Vec<(String, String, Option<i64>, Option<i64>)> = index
            .prepare(
                "SELECT p.session_id, p.message_id, p.apart, expected FROM (
                   SELECT p.pk,
                     CASE WHEN m.pk IS NULL THEN 1
                          WHEN m.session_pk IS NOT shown.pk THEN
                            CASE WHEN m.parent_id IS NOT NULL AND m.copy_of IS NULL
                              AND owner.id=coalesce(b.session_id,donor.session_id) THEN 2 ELSE 1 END
                          WHEN p.hash <> selected.hash THEN 1 END AS expected
                   FROM message_parse p
                   LEFT JOIN message m ON m.pk=p.message_pk
                   LEFT JOIN message_parse selected ON selected.pk=m.statement_pk
                   LEFT JOIN session owner ON owner.pk=m.session_pk
                   LEFT JOIN message_route r ON r.message_pk=m.pk AND r.field_group='parent'
                   LEFT JOIN message_parse donor ON donor.pk=coalesce(r.statement_pk,m.statement_pk)
                   LEFT JOIN session_binding b ON b.alias=donor.session_id
                   LEFT JOIN session shown ON shown.id=coalesce(
                     (SELECT b.session_id FROM session_binding b WHERE b.alias=p.session_id),
                     p.session_id)
                 ) e JOIN message_parse p ON p.pk=e.pk WHERE p.apart IS NOT e.expected",
            )
            .unwrap()
            .query_map([], |r| {
                <(String, String, Option<i64>, Option<i64>)>::try_from(r)
            })
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert!(
            wrong.is_empty(),
            "statements whose apart is stale: {wrong:?}"
        );
    }

    /// Parses the whole stored chain of `input` again into `s` and
    /// `messages` (with the pending links and events), as a new parser
    /// version re-reads the same bytes: the new parse replaces the chain's
    /// earlier one, so a link or a message it no longer states leaves.
    pub fn reparse_session(&mut self, input: &str, s: Session, messages: Vec<Message>) {
        self.reparse_rows(input, s, messages, true);
    }

    /// As [`WriterArchive::reparse_session`], leaving the derive step to
    /// the caller.
    pub fn reparse_session_underived(&mut self, input: &str, s: Session, messages: Vec<Message>) {
        self.reparse_rows(input, s, messages, false);
    }

    fn reparse_rows(&mut self, input: &str, s: Session, messages: Vec<Message>, derive: bool) {
        let output = Output {
            sessions: vec![s],
            messages: message_rows(messages, 0),
            links: std::mem::take(&mut self.links),
            events: std::mem::take(&mut self.events)
                .into_iter()
                .map(Into::into)
                .collect(),
            ..Output::default()
        };
        self.reparse_output(input, output, derive);
    }

    /// Parses the whole stored chain of `input` again into `output`.
    pub fn reparse_output(&mut self, input: &str, output: Output, derive: bool) {
        let reader = self.source_reader();
        let head = reader
            .latest_stored_chain(input)
            .unwrap()
            .expect("stored input");
        let format: String = reader
            .conn()
            .unwrap()
            .query_row(
                "SELECT origin FROM inputs.input WHERE id=?1",
                [input],
                |row| row.get(0),
            )
            .unwrap();
        drop(reader);
        let length = head.length;
        assert!(
            output.messages.iter().all(|row| row.end < length),
            "a re-parse reads only the stored bytes"
        );
        let mut batch = step(input, &format, "", output, 0, length - 1);
        assert_eq!(batch.length, length);
        batch.change = crate::Change::Reparse { chain: head.chain };
        batch.observation = None;
        self.writer.send(batch).expect("send the parse");
        self.flush_parses(derive);
    }

    /// Ends the quiet interval of every pending summary, as if its session
    /// had stopped changing long ago: the marks then count as missing work.
    pub fn end_summary_quiet_intervals(&self) {
        rusqlite::Connection::open(self.archive.paths.index_db())
            .unwrap()
            .execute(
                "UPDATE summary_pending SET observed_at = -1,
                   waiting_since = CASE WHEN waiting_since IS NULL THEN NULL ELSE -1 END",
                [],
            )
            .unwrap();
    }

    pub fn corrupt_document_block(&self, ordinal: u64) {
        let index = rusqlite::Connection::open(self.archive.paths.index_db()).unwrap();
        assert_eq!(
            index
                .execute(
                    "UPDATE document_block SET body=x'00' WHERE position=?1",
                    [i64::try_from(ordinal).unwrap()],
                )
                .unwrap(),
            1,
        );
    }

    fn next_request_time(&self) -> i64 {
        self.requests
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1
    }

    /// The operator's write `write`, through the authored writer, at the
    /// next of this archive's request times (1, 2, ... ms); the outcome's
    /// ID (the request's, for annotations).
    pub fn user(&self, write: polylogue_model::user::UserWrite) -> crate::Result<String> {
        let at = self.next_request_time();
        self.user_at(write, Timestamp::from_unix_ms(at).expect("a request time"))
    }

    /// [`WriterArchive::user`] at a chosen request time.
    pub fn user_at(
        &self,
        write: polylogue_model::user::UserWrite,
        at: Timestamp,
    ) -> crate::Result<String> {
        let mut request =
            crate::fixture::authored::operator_request(crate::user_writes::new_request_id(), write);
        request.at = at;
        Ok(self.writer.archive().user(request)?.id)
    }

    /// An annotation of `kind` about `target`, written as the operator's
    /// request through the authored writer; its ID.
    pub fn note(&self, kind: &str, key: Option<&str>, value: Option<&str>, target: &str) -> String {
        use polylogue_model::annotation::{
            AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink,
        };
        self.user(polylogue_model::user::UserWrite::Assert {
            annotations: vec![NewAnnotation {
                kind: AnnotationKind::from_name(kind).expect("an annotation kind"),
                key: key.map(str::to_owned),
                value: value.map(|value| Json::String(value.into())),
                valid_until: None,
                links: vec![NewAnnotationLink {
                    role: LinkRole::About,
                    reference: polylogue_model::Reference::parse(target)
                        .expect("an annotation target"),
                }],
            }],
        })
        .expect("write the annotation")
    }

    /// An annotation of `kind` about `target` as another archive wrote it,
    /// brought in through the restore path, which decides nothing again
    /// (two first titles written apart stay two heads); its ID.
    pub fn restore_note(
        &self,
        kind: &str,
        key: Option<&str>,
        value: Option<&str>,
        target: &str,
    ) -> String {
        use polylogue_model::annotation::{
            AnnotationFact, AnnotationKind, AnnotationLink, LinkRole,
        };
        let at = self.next_request_time();
        let id = crate::user_writes::new_request_id();
        let fact = AnnotationFact {
            id: id.clone(),
            root: id.clone(),
            kind: AnnotationKind::from_name(kind).expect("an annotation kind"),
            key: key.map(str::to_owned),
            value: value.map(|value| Json::String(value.into())),
            author: polylogue_model::Author::Operator,
            via: polylogue_model::authorship::Channel::Cli,
            machine: "another-machine".into(),
            created_at: Some(Timestamp::from_unix_ms(at).expect("a request time")),
            valid_until: None,
            links: vec![AnnotationLink {
                role: LinkRole::About,
                reference: polylogue_model::Reference::parse(target).expect("an annotation target"),
                seen_hash: None,
                quote: None,
                reading_version: None,
            }],
        };
        self.writer
            .archive()
            .restore_annotation(fact, None)
            .expect("restore the annotation");
        id
    }

    /// A revision of the page `root` named `name`, as another machine wrote
    /// it through the restore path: beside a revision of the same root
    /// written elsewhere, both are current (a conflict); its ID.
    pub fn restore_page(&self, root: &str, name: &str, title: &str) -> String {
        use polylogue_model::annotation::{AnnotationFact, AnnotationKind};
        let at = self.next_request_time();
        let id = crate::user_writes::new_request_id();
        let fact = AnnotationFact {
            id: id.clone(),
            root: root.to_owned(),
            kind: AnnotationKind::Page,
            key: Some(name.to_owned()),
            value: Some(serde_json::json!({ "title": title, "layout": "linear", "brief": "off" })),
            author: polylogue_model::Author::Operator,
            via: polylogue_model::authorship::Channel::Cli,
            machine: "another-machine".into(),
            created_at: Some(Timestamp::from_unix_ms(at).expect("a request time")),
            valid_until: None,
            links: vec![],
        };
        self.writer
            .archive()
            .restore_annotation(fact, None)
            .expect("restore the page");
        id
    }

    /// The saved query `name` defined by `plan` as another archive wrote
    /// it, brought in through the restore path: beside a saved query of the
    /// same name written here it is a second current definition, not a
    /// revision; its ID.
    pub fn restore_saved_query(&self, name: &str, plan: &polylogue_query::plan::Plan) -> String {
        use polylogue_model::annotation::{AnnotationFact, AnnotationKind, values::SavedQuery};
        let at = self.next_request_time();
        let id = crate::user_writes::new_request_id();
        let fact = AnnotationFact {
            id: id.clone(),
            root: id.clone(),
            kind: AnnotationKind::SavedQuery,
            key: Some(name.into()),
            value: Some(
                serde_json::to_value(SavedQuery {
                    text: plan.text().into(),
                    hash: polylogue_model::BlobHash(plan.query_id().0),
                    denominator: None,
                })
                .expect("a saved query value"),
            ),
            author: polylogue_model::Author::Operator,
            via: polylogue_model::authorship::Channel::Cli,
            machine: "another-machine".into(),
            created_at: Some(Timestamp::from_unix_ms(at).expect("a request time")),
            valid_until: None,
            links: vec![],
        };
        self.writer
            .archive()
            .restore_annotation(fact, None)
            .expect("restore the saved query");
        id
    }

    /// The stored key of the session `id` (a full session ID).
    pub fn session_pk(&self, id: &str) -> i64 {
        self.rows(&format!("SELECT pk FROM session WHERE id = '{id}'"))[0]["pk"]
            .as_i64()
            .expect("a stored session")
    }

    /// The stored key of the message `id` (a full message ID).
    pub fn message_pk(&self, id: &str) -> i64 {
        self.rows(&format!("SELECT pk FROM message WHERE id = '{id}'"))[0]["pk"]
            .as_i64()
            .expect("a stored message")
    }

    /// Readers over the archive.
    pub fn reads(&self) -> crate::Result<ReadPool> {
        ReadPool::open(&self.archive)
    }

    pub fn rows(&self, sql: &str) -> Vec<Json> {
        let pool = ReadPool::open(&self.archive).unwrap();
        pool.reader().unwrap().query(sql, &[]).unwrap()
    }

    pub fn live_task(&self, session: &str) -> Json {
        self.rows(&format!(
            "SELECT json_extract(live_facts, '$.task') AS task FROM session WHERE id = 'claude-code:{session}'"
        ))[0]
            .clone()
    }

    /// The archive-wide setting `key`, set by the operator through the
    /// authored writer; the request's ID.
    pub fn setting(&self, key: &str, value: &str) -> String {
        self.user(polylogue_model::user::UserWrite::SetSetting {
            key: key.into(),
            value: value.into(),
            machine: None,
        })
        .expect("set the setting")
    }

    /// The saved query `name` defined by `plan`, asserted by the operator
    /// through the writer with the daemon's catalog of origins, so its
    /// query objects are kept as a command keeps them; the request's ID.
    pub fn saved_query(&self, name: &str, plan: &polylogue_query::plan::Plan) -> String {
        use polylogue_model::annotation::{AnnotationKind, NewAnnotation, values::SavedQuery};
        self.prepared_user(polylogue_model::user::UserWrite::Assert {
            annotations: vec![NewAnnotation {
                kind: AnnotationKind::SavedQuery,
                key: Some(name.into()),
                value: Some(
                    serde_json::to_value(SavedQuery {
                        text: plan.text().into(),
                        hash: polylogue_model::BlobHash(plan.query_id().0),
                        denominator: None,
                    })
                    .expect("a saved query value"),
                ),
                valid_until: None,
                links: vec![],
            }],
        })
    }

    /// The figure `name`: the `| measure` or aggregate query `text` over the
    /// denominator query `denominator`, saved by the operator under that
    /// name through the writer as `save NAME --denominator` saves it; the
    /// request's ID.
    pub fn saved_figure(&self, name: &str, text: &str, denominator: &str) -> String {
        self.prepared_user(polylogue_model::user::UserWrite::Save(Box::new(
            polylogue_model::user::Save {
                origin: None,
                name: Some(name.into()),
                query: text.into(),
                denominator: Some(denominator.into()),
                rows_json: r#"{"unit":"tool_calls","columns":[],"rows":[]}"#.into(),
                read_position: "{}".into(),
                watch: None,
                outcomes: None,
            },
        )))
    }

    /// The operator's write `write` at the next request time, with the
    /// daemon's catalog of origins for the queries it names; its ID.
    fn prepared_user(&self, write: polylogue_model::user::UserWrite) -> String {
        let at = self.next_request_time();
        let mut request =
            crate::fixture::authored::operator_request(crate::user_writes::new_request_id(), write);
        request.at = Timestamp::from_unix_ms(at).expect("a request time");
        self.writer
            .archive()
            .user(crate::writer::CheckedRequest {
                request,
                scope: None,
                preparation: Some(crate::user_writes::PreparationContext::new(
                    polylogue_sources::origin::ORIGINS
                        .iter()
                        .map(|origin| origin.name.to_owned())
                        .collect(),
                )),
                parent: None,
            })
            .expect("save the query")
            .id
    }

    /// A kept result `id` of `query` holding `rows_json`, as the operator's
    /// unnamed save through the writer.
    pub fn keep_result(&self, id: &str, query: &str, rows_json: &str) {
        let at = self.next_request_time();
        let mut request = crate::fixture::authored::operator_request(
            id.into(),
            polylogue_model::user::UserWrite::Save(Box::new(polylogue_model::user::Save {
                origin: None,
                name: None,
                query: query.into(),
                denominator: None,
                rows_json: rows_json.into(),
                read_position: "{}".into(),
                watch: None,
                outcomes: None,
            })),
        );
        request.at = Timestamp::from_unix_ms(at).expect("a request time");
        self.writer
            .archive()
            .user(request)
            .expect("keep the result");
    }

    /// Stores `step` (no parse) and waits for its commit; where it is stored.
    pub fn store_step(&self, step: SourceStep<'_>) -> crate::staging::StoredInput {
        self.store_steps(vec![step]).pop().expect("one stored step")
    }

    /// Store the group, then make its catch-up order visible to the next reader.
    /// The original result alone promises storage but no index progress.
    pub fn store_steps(&self, steps: Vec<SourceStep<'_>>) -> Vec<crate::staging::StoredInput> {
        let group = steps
            .into_iter()
            .map(|step| {
                // An observation made by an import comes by the export route.
                let route = if step
                    .observation
                    .as_ref()
                    .is_some_and(|o| o.import.is_some())
                {
                    polylogue_model::Route::Export
                } else {
                    polylogue_model::Route::Live
                };
                // A step of no new bytes (a file gone, seen again, or empty)
                // has no blob.
                let files = if step.bytes.is_empty() {
                    Vec::new()
                } else {
                    vec![
                        self.archive
                            .prepare_bytes(step.bytes)
                            .expect("prepare source bytes"),
                    ]
                };
                PreparedBatch::new(
                    Batch {
                        input: InputKey {
                            id: step.input.to_owned(),
                            format: step.format.into(),
                            route,
                        },
                        change: step.change,
                        observation: step.observation,
                        length: step.length,
                        release: Default::default(),
                        parse: vec![],
                    },
                    files,
                )
            })
            .collect();
        let owners = self
            .writer
            .archive()
            .commit_batches(group)
            .expect("commit source bytes");
        self.writer
            .followed(owners.position, None)
            .expect("publish the stored input order");
        owners
            .outcome
            .into_iter()
            .map(|stored| stored.expect("store the step"))
            .collect()
    }
}

/// One appended step of `input` (in `format`, found at `path`): `records`
/// records of one byte each from offset `start`, parsed into `output`.
pub fn step(
    input: &str,
    format: &str,
    path: &str,
    output: Output,
    start: u64,
    records: u64,
) -> Batch {
    let length = start + records + 1;
    let mut counts = RecordCounts {
        records,
        ..RecordCounts::default()
    };
    for _ in 0..records {
        counts.add("record", &RecordOutcome::Used);
    }
    Batch {
        input: InputKey {
            id: input.to_owned(),
            format: format.into(),
            route: polylogue_model::Route::Live,
        },
        change: if start == 0 {
            crate::Change::First
        } else {
            crate::Change::Appended { from: start }
        },
        observation: Some(seen("m", path, 0)),
        length,
        release: Default::default(),
        parse: vec![{
            let mut step = ParsePart::new(output, counts, start..length, true);
            step.parse_version = "synthetic=1".into();
            step
        }],
    }
}

#[cfg(test)]
mod tests;

/// A person's prompt in `session` at `at`.
pub fn prompt_in(session: &str, id: &str, at: i64) -> Message {
    message_in(
        session,
        id,
        Role::User,
        at,
        vec![Block::Text {
            text: "a prompt".into(),
        }],
    )
}

/// A hook event of `session` (full ID): `kind` without its `hook_` prefix.
pub fn hook_event(session: &str, kind: &str, at: i64) -> polylogue_model::Event {
    polylogue_model::Event {
        session: Some(SessionId::parse(session).unwrap()),
        kind: format!("{}{kind}", polylogue_model::live::HOOK_PREFIX),
        at: polylogue_model::Timestamp::from_unix_ms(at),
        at_quality: polylogue_model::TimeQuality::Intrinsic,
        at_precision: Some(polylogue_model::Precision::Instant),
        at_until: None,
        after: None,
        range: None,
        data: serde_json::json!({}),
    }
}

impl WriterSender {
    /// Replaces one chain's parsed rows in one index transaction and waits
    /// for its commit, as a replacement's `end` does.
    pub(crate) fn replace_chain(
        &self,
        input: InputKey,
        chain: i64,
        length: u64,
        parse: Replacement,
    ) -> crate::Result<()> {
        let (reply, wait) = sync_channel(1);
        self.send_chain(input, chain, length, parse, reply)?;
        wait.recv()
            .map_err(|std::sync::mpsc::RecvError| StoreError::WriterGone)?
    }
}
