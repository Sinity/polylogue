//! A writer over a temporary archive, for tests of what the writer and the
//! derive step make from parsed records: a test hands it messages or a
//! parser's output and reads back the rows. Its synthetic record bytes use
//! the production source store; no provider file or parser is involved.

use crate::writer::{Batch, InputKey, Observation, ParsePart};
use crate::{Archive, ReadPool, Writer};
use polylogue_model::{
    Block, ErrorReason, Json, Message, MessageId, MessageRow, Output, PromptKind, RecordCounts,
    RecordOutcome, Role, Session, SessionId, SessionKind, Timestamp, ToolAction, ToolOutcome,
    Usage,
};

/// An archive in a temporary directory with its writer running.
pub struct WriterArchive {
    pub writer: Writer,
    pub archive: Archive,
    _lock: crate::ArchiveLock,
    offset: u64,
    positions: std::collections::BTreeMap<String, u64>,
    /// Each written input's chain, format and path, for a re-parse.
    chains: std::collections::BTreeMap<String, (i64, String, String)>,
    /// Links sent with the next write.
    pub links: Vec<polylogue_model::Link>,
    /// Events sent with the next write.
    pub events: Vec<polylogue_model::Event>,
    /// Repository lookups sent with the next write.
    pub repo_lookups: Vec<polylogue_model::RepoLookup>,
    /// The last request time [`WriterArchive::user`] gave, in ms.
    requests: std::cell::Cell<i64>,
    /// The next write's parse stops short of its input's stored end, as a
    /// chain still being parsed does: its session waits for its summary.
    pub mid_parse: bool,
    _dir: tempfile::TempDir,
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

/// The input a session is written from when a test names none.
fn input_key(session: &Session) -> String {
    format!("input-{}", session.id.native().as_str())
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

impl WriterArchive {
    pub fn new() -> Self {
        let dir = tempfile::tempdir().expect("temporary directory");
        let root = dir.path().join("archive");
        Self::open(dir, &root, polylogue_model::Catalog::builtin_shared())
    }

    /// An archive at `root`, for a test that serves it once this value is
    /// dropped (which stops the writer and releases the archive's lock).
    pub fn at(root: &std::path::Path) -> Self {
        Self::open(
            tempfile::tempdir().expect("temporary directory"),
            root,
            polylogue_model::Catalog::builtin_shared(),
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
        )
    }

    fn open(
        dir: tempfile::TempDir,
        root: &std::path::Path,
        catalog: std::sync::Arc<polylogue_model::Catalog>,
    ) -> Self {
        let (archive, lock, _) = Archive::open_with_prepared_index(root, None, catalog, |_| {})
            .expect("open the archive");
        // The archive's open created its empty index; the writer catches up
        // into it as the daemon's does.
        let writer = Writer::start(&archive).expect("start the writer");
        Self {
            _dir: dir,
            archive,
            _lock: lock,
            writer,
            offset: 0,
            positions: Default::default(),
            chains: Default::default(),
            links: vec![],
            events: vec![],
            mid_parse: false,
            repo_lookups: vec![],
            requests: std::cell::Cell::new(0),
        }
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

    /// Writes distinct sessions in sequence, then settles their summaries and
    /// search once. Each session retains its own input and active-path events.
    pub fn write_sessions_with_events(
        &mut self,
        sessions: impl IntoIterator<Item = (Session, Vec<Message>, Vec<polylogue_model::Event>)>,
    ) {
        assert!(
            self.events.is_empty(),
            "a pending event needs its own write"
        );
        for (session, messages, events) in sessions {
            self.events = events;
            let input = input_key(&session);
            self.write_from_underived(&input, session, messages);
        }
        self.writer
            .summarize()
            .expect("derive the generated sessions");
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
        let start = self.positions.get(input).copied().unwrap_or(0);
        let rows: Vec<MessageRow> = messages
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
            .collect();
        let records = rows.len() as u64;
        // This fixture writes one harness session file. Rows naming another
        // session are copies of its messages, independent of any provider relation.
        let prefix_copies = rows
            .iter()
            .filter(|row| row.message.session != s.id)
            .map(|row| row.message.session.clone())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(|parent| polylogue_model::PrefixCopy {
                parent,
                child: s.id.clone(),
                explicit_members: false,
            })
            .collect();
        let output = Output {
            sessions: vec![s],
            messages: rows,
            prefix_copies,
            links: std::mem::take(&mut self.links),
            events: std::mem::take(&mut self.events)
                .into_iter()
                .map(Into::into)
                .collect(),
            repo_lookups: std::mem::take(&mut self.repo_lookups),
            ..Output::default()
        };
        self.write_output_mode(
            input,
            "claude-code",
            &path,
            output,
            records,
            snapshot_from,
            derive,
        );
    }

    /// Writes each session as the first step of its own new input, every
    /// input's bytes in one commit and their parses in one flush: an archive
    /// of many sessions through the real writer, at the cost of a few
    /// transactions rather than one per session.
    pub fn write_many(&mut self, sessions: Vec<(Session, Vec<Message>)>) {
        self.write_many_linked(
            sessions
                .into_iter()
                .map(|(s, messages)| (s, messages, vec![]))
                .collect(),
        );
    }

    /// As [`WriterArchive::write_many`], each session's input stating its
    /// own links.
    pub fn write_many_linked(
        &mut self,
        sessions: Vec<(Session, Vec<Message>, Vec<polylogue_model::Link>)>,
    ) {
        let mut stores = Vec::with_capacity(sessions.len());
        let mut parses = Vec::with_capacity(sessions.len());
        let mut source_bytes = std::collections::BTreeMap::new();
        for (s, messages, links) in sessions {
            let input = input_key(&s);
            assert!(
                !self.positions.contains_key(&input),
                "write_many writes new inputs only"
            );
            let path = format!("/p/{}", s.id.native().as_str());
            let records = messages.len() as u64;
            let rows = messages
                .into_iter()
                .enumerate()
                .map(|(i, message)| MessageRow {
                    response: None,
                    page_text: false,
                    id_kind: polylogue_model::IdKind::Native,
                    offset: i as u64,
                    end: i as u64 + 1,
                    message,
                    attributes: Default::default(),
                })
                .collect();
            let output = Output {
                sessions: vec![s],
                messages: rows,
                links,
                ..Output::default()
            };
            let mut batch = step(&input, "claude-code", &path, output, 0, records);
            // The synthetic input's bytes are determined by its record count.
            let (new_blob, file) = source_bytes
                .entry(records)
                .or_insert_with(|| {
                    let count = usize::try_from(records).expect("synthetic record count");
                    let mut bytes = vec![b'r'; count];
                    bytes.push(b'\n');
                    self.archive
                        .prepare_blob(&bytes)
                        .expect("prepare source bytes")
                })
                .clone();
            let parse = std::mem::take(&mut batch.parse);
            let mut raw = batch.clone();
            batch.parse = parse;
            raw.new_blob = Some(new_blob);
            stores.push(crate::staging::PreparedBatch {
                batch: raw,
                files: file.into_iter().collect(),
            });
            parses.push(batch);
        }
        let stored = self
            .writer
            .store_group(stores)
            .expect("commit source bytes");
        for (result, mut batch) in stored.into_iter().zip(parses) {
            let stored = result.expect("store one input").stored;
            assert_eq!(stored.length, batch.length);
            batch.change = crate::Change::Reparse {
                chain: stored.chain,
            };
            batch.observation = None;
            self.positions.insert(batch.input.id.clone(), stored.length);
            self.writer.send(batch).expect("send the parse");
        }
        let report = self.writer.flush().expect("flush");
        assert!(report.errors.is_empty(), "{report:?}");
    }

    /// The last written input's next byte offset.
    pub fn offset(&self) -> u64 {
        self.offset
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
        self.write_output_mode(input, format, path, output, records, None, true);
    }

    #[allow(clippy::too_many_arguments)]
    fn write_output_mode(
        &mut self,
        input: &str,
        format: &str,
        path: &str,
        output: Output,
        records: u64,
        snapshot_from: Option<u64>,
        derive: bool,
    ) {
        let start = self.positions.get(input).copied().unwrap_or(0);
        let mut bytes = vec![b'r'; usize::try_from(records).expect("synthetic record count")];
        bytes.push(b'\n');
        let mut batch = step(input, format, path, output, start, records);
        let mid_parse = std::mem::take(&mut self.mid_parse);
        for parsed in &mut batch.parse {
            parsed.repeats_whole_conversations = snapshot_from.is_some();
            parsed.order_from = snapshot_from;
            parsed.at_end &= !mid_parse;
        }
        let parse = std::mem::take(&mut batch.parse);
        let raw = batch.clone();
        batch.parse = parse;
        let prepared = self
            .archive
            .prepare_bytes(&bytes[..])
            .expect("prepare source bytes");
        let stored = self
            .writer
            .store_bytes(prepared, raw)
            .expect("commit source bytes");
        assert_eq!(stored.length, batch.length);
        batch.change = crate::Change::Reparse {
            chain: stored.chain,
        };
        batch.observation = None;
        self.writer.send(batch).expect("send the parse");
        let report = if derive {
            self.writer.flush()
        } else {
            self.writer.flush_rows()
        }
        .expect("flush");
        assert!(report.errors.is_empty(), "{report:?}");
        self.offset = stored.length;
        self.positions.insert(input.into(), stored.length);
        self.chains
            .insert(input.into(), (stored.chain, format.into(), path.into()));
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
        let rows = messages
            .into_iter()
            .enumerate()
            .map(|(i, message)| MessageRow {
                response: None,
                page_text: false,
                id_kind: polylogue_model::IdKind::Native,
                offset: i as u64,
                end: i as u64 + 1,
                message,
                attributes: Default::default(),
            })
            .collect();
        let output = Output {
            sessions: vec![s],
            messages: rows,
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
        let length = self.positions[input];
        let (chain, format, path) = self.chains[input].clone();
        assert!(
            output.messages.iter().all(|row| row.end < length),
            "a re-parse reads only the stored bytes"
        );
        let mut batch = step(input, &format, &path, output, 0, length - 1);
        assert_eq!(batch.length, length);
        batch.change = crate::Change::Reparse { chain };
        batch.observation = None;
        self.writer.send(batch).expect("send the parse");
        let report = if derive {
            self.writer.flush()
        } else {
            self.writer.flush_rows()
        }
        .expect("flush");
        assert!(report.errors.is_empty(), "{report:?}");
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

    /// The operator's write `write`, through the authored writer, at the
    /// next of this archive's request times (1, 2, ... ms); the outcome's
    /// ID (the request's, for annotations).
    pub fn user(&self, write: polylogue_model::user::UserWrite) -> crate::Result<String> {
        let at = self.requests.get() + 1;
        self.requests.set(at);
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
        let at = self.requests.get() + 1;
        self.requests.set(at);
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
            }],
        };
        self.writer
            .archive()
            .restore_annotation(fact, None)
            .expect("restore the annotation");
        id
    }

    /// The saved query `name` defined by `plan` as another archive wrote
    /// it, brought in through the restore path: beside a saved query of the
    /// same name written here it is a second current definition, not a
    /// revision; its ID.
    pub fn restore_saved_query(&self, name: &str, plan: &polylogue_query::plan::Plan) -> String {
        use polylogue_model::annotation::{AnnotationFact, AnnotationKind, values::SavedQuery};
        let at = self.requests.get() + 1;
        self.requests.set(at);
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
        let at = self.requests.get() + 1;
        self.requests.set(at);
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
        let at = self.requests.get() + 1;
        self.requests.set(at);
        let mut request = crate::fixture::authored::operator_request(
            id.into(),
            polylogue_model::user::UserWrite::Save(Box::new(polylogue_model::user::Save {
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

    /// Stores `steps` in order as one commit, as one capture group is; where
    /// each is stored.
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
                let (new_blob, files) = if step.bytes.is_empty() {
                    (None, vec![])
                } else {
                    let (blob, file) = self
                        .archive
                        .prepare_blob(step.bytes)
                        .expect("prepare source bytes");
                    (Some(blob), file.into_iter().collect())
                };
                crate::staging::PreparedBatch {
                    batch: Batch {
                        input: InputKey {
                            id: step.input.to_owned(),
                            format: step.format.into(),
                            route,
                        },
                        change: step.change,
                        observation: step.observation,
                        continues: false,
                        new_blob,
                        blobs: vec![],
                        length: step.length,
                        capture_read: None,
                        release: Default::default(),
                        parse: vec![],
                    },
                    files,
                }
            })
            .collect();
        self.writer
            .store_group(group)
            .expect("commit source bytes")
            .into_iter()
            .map(|stored| stored.expect("store the step").stored)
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
        observation: Some(Observation {
            machine: "m".into(),
            host: "h".into(),
            path: path.into(),
            path_bytes: path.as_bytes().to_vec(),
            facts: None,
            seen_at_ms: 1,
            import: None,
            container: None,
            database: None,
        }),
        continues: false,
        new_blob: None,
        blobs: vec![],
        length,
        capture_read: None,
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
