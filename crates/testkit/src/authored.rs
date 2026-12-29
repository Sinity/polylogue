//! What a person or an agent wrote into an archive, and the way of it into
//! another one: the records are exported, the archive is left, and an empty
//! one takes them from the export and everything else from the tools' files.

use crate::ClaudeHome;
use notify::Watcher as _;
use polylogue_engine::Engine;
use polylogue_model::annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink};
use polylogue_model::authorship::{Authorship, Channel};
use polylogue_model::bundle::{
    AuthoredRecord, BundleSelection, Counts, Flags, Format, Manifest, ReadSnapshot, Record,
};
use polylogue_model::user::{Delivery, UserRequest, UserWrite};
use polylogue_model::{Author, DeliveryOutcome, LockExt as _, Reference, Timestamp};
use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

// Two answers for the same query in different embedding spaces. Only the
// current key can answer a lookup in that space, even after a second import.
const CURRENT: &str = "synthetic/current/2/document/unit";
const STALE: &str = "synthetic/older/2/document/unit";
const QUERY: &str = "why is the build slow";

pub(crate) fn seed_vectors(engine: &Engine) {
    use polylogue_store::vectors::{ProviderCall, Vectors};
    let vectors = Vectors::writer(&engine.archive, 256).expect("open query vectors");
    let clock = polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap());
    for (key, values) in [(STALE, [0., 1.]), (CURRENT, [1., 0.])] {
        let call = ProviderCall {
            provider: "synthetic".into(),
            model: "fixture".into(),
            query: true,
            inputs: 1,
            tokens: 7,
            reported: true,
            free_allowance: 0,
            pico_usd_per_token: 20000,
        };
        let values = if key == CURRENT && *PLANTED.locked() == Some(Defect::StaleVector) {
            [0., 1.]
        } else {
            values
        };
        vectors
            .put_bought_query_vector(key, QUERY, &values, Some(&call), &clock)
            .expect("store the answer with its receipt");
    }
}

pub(crate) fn check_vectors(engine: &Engine) {
    let vectors = polylogue_store::vectors::Vectors::snapshot(&engine.archive, 256)
        .expect("read restored vectors");
    let lookup = |key: &str, text: &str| vectors.query_vector(&[key.to_owned()], text).unwrap();
    assert_eq!(
        lookup(CURRENT, QUERY),
        Some(vec![1., 0.]),
        "the current query vector changed"
    );
    assert_eq!(lookup(STALE, QUERY), Some(vec![0., 1.]));
    assert_eq!(lookup(CURRENT, "a different query"), None);
    let sent = vectors.sent(0).expect("read provider receipts");
    assert_eq!(sent.len(), 1);
    assert_eq!(
        (sent[0].month_calls, sent[0].tokens),
        (2, 14),
        "a purchase disappeared or was billed again"
    );
}

/// Something a case writes into the archive itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Authored {
    /// A note of the operator's about a reference.
    Note { about: String, text: String },
    /// A claim with a separate reference to the cited evidence.
    Claim {
        about: String,
        evidence: String,
        text: String,
    },
    /// The translation of a message consisting of one text block.
    Translation {
        message: String,
        original: String,
        from: String,
        to: String,
        text: String,
    },
    /// A brief sent to a session and delivered: an effect outside the
    /// archive, which must never happen again.
    Brief { session: String, text: String },
    /// Bodies stored by their hashes alone, which no input holds: `text`,
    /// or with `count` that many, each with its number after it.
    Bodies { text: String, count: Option<usize> },
}

/// The time of the first record; each later one is a second after.
const FIRST: i64 = 1_790_000_000_000;

impl Authored {
    /// Writes record `number` of a case, always under the same request IDs.
    pub(crate) fn write(&self, engine: &Engine, number: usize) {
        match self {
            Authored::Note { about, text } | Authored::Claim { about, text, .. } => {
                let mut links = vec![NewAnnotationLink {
                    role: LinkRole::About,
                    reference: Reference::parse(about).expect("checked by the case"),
                }];
                let kind = if let Authored::Claim { evidence, .. } = self {
                    links.push(NewAnnotationLink {
                        role: LinkRole::Evidence,
                        reference: Reference::parse(evidence).expect("checked by the case"),
                    });
                    AnnotationKind::Claim
                } else {
                    AnnotationKind::Note
                };
                let annotation = NewAnnotation {
                    kind,
                    key: None,
                    value: Some(text.as_str().into()),
                    valid_until: None,
                    links,
                };
                request(
                    engine,
                    number,
                    0,
                    UserWrite::Assert {
                        annotations: vec![annotation],
                    },
                );
            }
            Authored::Translation {
                message,
                original,
                from,
                to,
                text,
            } => {
                use polylogue_model::{
                    AlternateKind, AlternateRelation, BlobHash, NewAlternate, NewAlternatePart,
                };
                let hash = BlobHash::of(original.as_bytes());
                let alternate = NewAlternate {
                    base: None,
                    source: format!("message:{message}"),
                    source_hash: hash,
                    kind: AlternateKind::Translation,
                    from_lang: Some(from.clone()),
                    to_lang: Some(to.clone()),
                    method: None,
                    parts: vec![NewAlternatePart {
                        of: format!("block:{message}#0"),
                        of_hash: hash,
                        relation: AlternateRelation::Translates,
                        body: text.clone(),
                    }],
                };
                request(engine, number, 0, UserWrite::Alternate { alternate });
            }
            Authored::Bodies { text, count } => {
                if *PLANTED.locked() == Some(Defect::LacksABody) && count.is_none() {
                    return;
                }
                let texts = match count {
                    None => vec![text.clone()],
                    Some(count) => (0..*count).map(|n| format!("{text} {n}")).collect(),
                };
                let bodies = texts
                    .iter()
                    .map(|text| engine.archive.prepare_bytes(text.as_bytes()))
                    .collect::<Result<_, _>>()
                    .expect("prepare the bodies");
                let stored = engine.writer().archive().store_blobs(bodies);
                stored.expect("store the bodies");
            }
            Authored::Brief { session, text } => {
                let delivery = request(
                    engine,
                    number,
                    0,
                    UserWrite::Deliver(Delivery {
                        recipient_kind: "session".into(),
                        recipient_id: Some(session.clone()),
                        sender: polylogue_model::DeliverySender::Hook,
                        event: polylogue_model::DeliveryEvent::SessionStart,
                        cwd: None,
                        text: text.clone(),
                        refs: Vec::new(),
                        left_out: Vec::new(),
                        read_position: None,
                        channel: None,
                        control: None,
                        chat: None,
                    }),
                );
                let delivered = UserWrite::DeliveryEvent {
                    delivery,
                    outcome: DeliveryOutcome::Delivered,
                    channel: None,
                    reason: None,
                    detail: None,
                };
                request(engine, number, 1, delivered);
            }
        }
    }
}

fn request(engine: &Engine, number: usize, part: usize, write: UserWrite) -> String {
    let seconds = i64::try_from(number).expect("a small number") * 1000;
    let request = UserRequest {
        authorship: Authorship {
            author: Author::Operator,
            via: Channel::Cli,
        },
        id: format!("0199d8a0-0000-7000-8000-{:012}", number * 10 + part),
        machine: "test-machine".into(),
        at: Timestamp::from_unix_ms(FIRST + seconds).expect("a time"),
        write,
    };
    let checked = polylogue_store::writer::CheckedRequest {
        request,
        scope: None,
        preparation: Some(polylogue_store::user_writes::PreparationContext::new(vec![
            "claude-code".into(),
        ])),
        parent: None,
    };
    let written = engine.writer().archive().user(checked);
    written.expect("write the authored record").id
}

/// The notes as `ABOUT: TEXT`, in the order they were written.
pub(crate) fn notes(home: &ClaudeHome) -> Vec<String> {
    texts(
        home,
        "SELECT l.ref AS about, a.value AS text FROM authored.annotation a
         JOIN authored.annotation_link l ON l.annotation = a.id AND l.role = 'about'
         WHERE a.kind='note' ORDER BY a.created_at, a.id",
    )
}

/// The two links must belong to the same restored claim.
pub(crate) fn claims(home: &ClaudeHome) -> Vec<String> {
    texts(
        home,
        "SELECT l.ref || ' <- ' || e.ref AS about,a.value AS text
        FROM authored.annotation a
        JOIN authored.annotation_link l ON l.annotation=a.id AND l.role='about'
        JOIN authored.annotation_link e ON e.annotation=a.id AND e.role='evidence'
        WHERE a.kind='claim' ORDER BY a.created_at,a.id",
    )
}

/// Resolve the preferred translation against the current source, then
/// check each aligned block against the reader's actual original text.
pub(crate) fn translations(home: &ClaudeHome) -> Vec<String> {
    home.read(|reader| {
        let mut shown = Vec::new();
        for row in reader.query(
            "SELECT id FROM authored.alternate ORDER BY created_at,id",
            &[],
        )? {
            let id = row["id"].as_str().expect("alternate ID");
            let alt = reader.alternate(id)?.expect("stored alternate");
            let source = Reference::parse(&alt.source).expect("message reference");
            let selected = reader.reading_alternate(&source, &[alt.key()], false)?;
            assert_eq!(
                selected,
                Some((alt.clone(), false)),
                "translation does not match the source"
            );
            let block = format!(
                "block:{}#0",
                alt.source
                    .strip_prefix("message:")
                    .expect("translated message")
            );
            for part in reader.alternate_parts_for(id, &block)? {
                assert_eq!(
                    part.relation,
                    polylogue_model::AlternateRelation::Translates
                );
                assert_eq!(
                    reader.reference_hash(&Reference::parse(&part.of).unwrap())?,
                    Some(part.of_hash),
                    "translation does not match the block"
                );
                shown.push(format!(
                    "{} {} {}: {}",
                    alt.key(),
                    alt.source,
                    part.of,
                    part.body
                ));
            }
        }
        Ok(shown)
    })
}

/// The briefs sent as `SESSION: TEXT`, in the order they were sent.
pub(crate) fn briefs(home: &ClaudeHome) -> Vec<String> {
    texts(
        home,
        "SELECT recipient_id AS about, pl_text(body) AS text FROM authored.delivery ORDER BY at, id",
    )
}

fn texts(home: &ClaudeHome, sql: &str) -> Vec<String> {
    home.read(|reader| reader.query(sql, &[]))
        .iter()
        .map(|row| {
            let text = |column: &str| row[column].as_str().expect(column).to_owned();
            let value = text("text");
            // A note's value is stored as JSON.
            let value = serde_json::from_str::<String>(&value).unwrap_or(value);
            format!("{}: {value}", text("about"))
        })
        .collect()
}

/// Effects outside the archive that this archive may still carry out.
fn actionable(home: &ClaudeHome) -> i64 {
    home.count("SELECT count(*) AS n FROM authored.delivery WHERE execution <> 'historical'")
}

/// An archive that was left for an empty one, and what was carried out.
pub(crate) struct LeftArchive {
    pub export: PathBuf,
    path: PathBuf,
    opened: Arc<Mutex<Vec<PathBuf>>>,
    _watcher: notify::RecommendedWatcher,
}

impl LeftArchive {
    /// Exports what was authored and puts the closed archive where nothing
    /// is told of it. From here on every file opened in it is recorded.
    pub fn leave(home: &ClaudeHome) -> Self {
        let export = home.root.with_extension("authored.jsonl");
        export_authored(home, &export);
        let path = home.root.with_extension("left");
        std::fs::rename(&home.root, &path).expect("move the archive away");
        std::fs::write(path.join(LAST), "").expect("write into the archive that was left");
        let opened = Arc::new(Mutex::new(Vec::new()));
        let record = Arc::clone(&opened);
        let mut watcher = notify::recommended_watcher(move |event: notify::Result<_>| {
            let event: notify::Event = event.expect("watch the archive that was left");
            if let notify::EventKind::Access(notify::event::AccessKind::Open(_)) = event.kind {
                record.locked().extend(event.paths);
            }
        })
        .expect("a file watcher");
        watcher
            .watch(&path, notify::RecursiveMode::Recursive)
            .expect("watch the archive that was left");
        Self {
            export,
            path,
            opened,
            _watcher: watcher,
        }
    }

    /// Fails when any file of the archive was opened since it was left.
    pub fn assert_unopened(&self) {
        // The watch reports in order: what was opened before this file has
        // been recorded once this file has.
        let last = self.path.join(LAST);
        drop(std::fs::File::open(&last).expect("open the marker"));
        for _ in 0..1000 {
            let opened = self.opened.locked().clone();
            if opened.contains(&last) {
                let read: std::collections::BTreeSet<_> = opened
                    .iter()
                    .filter(|path| **path != last && !path.is_dir())
                    .filter_map(|path| path.strip_prefix(&self.path).ok())
                    .collect();
                assert!(
                    read.is_empty(),
                    "the archive that was left was read: {read:?}"
                );
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("the watch on the archive that was left reports nothing");
    }
}

const LAST: &str = "left";

/// Imports what [`LeftArchive::leave`] exported. The effects among it are
/// history: none may be carried out from here.
pub(crate) fn bring(home: &ClaudeHome, engine: &mut Engine, export: &Path) {
    let before = actionable(home);
    let report = engine.import(&[export.to_owned()]).expect("an import");
    assert!(
        report.refused.is_empty() && report.work.errors.is_empty(),
        "{report:?}"
    );
    assert_eq!(
        actionable(home),
        before,
        "an imported effect may be carried out again"
    );
}

/// Imports a pack, whole. One that is here already adds nothing.
pub(crate) fn bring_pack(home: &ClaudeHome, engine: &mut Engine, pack: &Path, again: bool) {
    let (before, held) = (actionable(home), rows_held(home));
    let report = engine.import(&[pack.to_owned()]).expect("an import");
    assert!(
        report.refused.is_empty() && report.work.errors.is_empty(),
        "{report:?}"
    );
    let [brought] = &report.packs[..] else {
        panic!("one pack was imported: {report:?}")
    };
    let known = |outcome: &String| outcome == "repeated" || (outcome == "accepted" && !again);
    assert!(brought.outcomes.keys().all(known), "{brought:?}");
    if again {
        assert_eq!(report.already_stored, [pack], "{report:?}");
        assert_eq!(rows_held(home), held, "the same pack again added rows");
    }
    assert_eq!(
        actionable(home),
        before,
        "an imported effect may be carried out again"
    );
}

/// Asks for a pack that builds on one which is not here. It is refused as
/// missing that, and nothing of it stays.
pub(crate) fn refuse_pack(home: &ClaudeHome, engine: &mut Engine, pack: &Path) {
    let held = rows_held(home);
    let report = engine.import(&[pack.to_owned()]).expect("an import");
    let [refused] = &report.refused[..] else {
        panic!("the pack was not refused: {report:?}")
    };
    assert_eq!(refused.code, polylogue_model::Code::NotFound, "{refused:?}");
    assert_eq!(rows_held(home), held, "a refused pack left rows");
}

/// The number of rows in each table of the archive's own files.
fn rows_held(home: &ClaudeHome) -> BTreeMap<String, i64> {
    let paths = polylogue_store::paths::HomePaths::of(&home.root);
    let mut held = BTreeMap::new();
    let vectors = paths.vectors_db();
    for file in [paths.inputs_db(), paths.authored_db(), paths.queries_db()]
        .into_iter()
        .chain(vectors.exists().then_some(vectors))
    {
        let conn = rusqlite::Connection::open_with_flags(
            &file,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .expect("open an archive file");
        let tables: Vec<String> = conn
            .prepare("SELECT name FROM sqlite_schema WHERE type = 'table'")
            .and_then(|mut tables| tables.query_map([], |row| row.get(0))?.collect())
            .expect("its tables");
        let name = file.file_stem().expect("a file name").to_string_lossy();
        for table in tables {
            let count = format!("SELECT count(*) FROM \"{table}\"");
            let rows = conn.query_row(&count, [], |row| row.get(0));
            held.insert(format!("{name}.{table}"), rows.expect("its rows"));
        }
    }
    held
}

/// Fails, and names it, when anything the archive refers to is not here.
pub(crate) fn assert_whole(home: &ClaudeHome, engine: &Engine) {
    let blobs = Arc::new(engine.archive.blobs().expect("the stored bodies"));
    let found = polylogue_store::verify::verify(&home.reads(), &blobs, None, &mut |_| Ok(()))
        .expect("check the archive");
    let problems: Vec<_> = found
        .problems
        .iter()
        .map(|problem| format!("{:?} {}: {}", problem.kind, problem.subject, problem.detail))
        .collect();
    assert!(
        problems.is_empty(),
        "the restored archive is not whole:\n  {}",
        problems.join("\n  ")
    );
}

fn export_authored(home: &ClaudeHome, path: &Path) {
    let pool = home.reads();
    let reader = pool.reader().expect("a reader");
    let commits: BTreeMap<String, u64> = reader
        .query("SELECT id, commit_number FROM authored.request", &[])
        .expect("the requests")
        .iter()
        .map(|row| {
            let id = row["id"].as_str().expect("an ID").to_owned();
            (id, row["commit_number"].as_u64().expect("a commit"))
        })
        .collect();
    let mut records = Vec::new();
    reader
        .visit_authored(&mut |prepared| {
            records.push(Record::Authored(Box::new(AuthoredRecord {
                reference: format!("request:{}", prepared.request.id),
                commit: commits[&prepared.request.id],
                prepared: prepared.clone(),
            })));
            Ok(())
        })
        .expect("the authored records");
    records.sort_by(|a, b| (a.commit(), a.reference()).cmp(&(b.commit(), b.reference())));
    let manifest = Manifest::from_snapshot(
        ReadSnapshot {
            selection: BundleSelection::Query {
                query: polylogue_model::BlobHash([0; 32]),
            },
            execution: None,
            selector: "what was authored".into(),
            ran_at: Timestamp::from_unix_ms(FIRST).expect("a time"),
            read_position: reader.read_position().expect("the read position"),
            missing: Vec::new(),
            enabled_alternates: Vec::new(),
            author: Author::Operator,
            notes: Vec::new(),
            incomplete: Vec::new(),
        },
        Counts {
            authored: records.len() as u64,
            ..Counts::default()
        },
        Flags {
            format: Format::Jsonl,
            with_blobs: false,
            read: polylogue_model::read::ReadOptions::default(),
        },
        None,
    );
    let mut file = std::fs::File::create(path).expect("create the export");
    for record in std::iter::once(Record::Manifest(Box::new(manifest))).chain(records) {
        record.validate().expect("a valid record");
        writeln!(file, "{}", serde_json::to_string(&record).expect("JSON")).expect("write");
    }
}

/// A defect put into the way from one archive to another, to show that a
/// case fails for that reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Defect {
    /// A vector from an older embedding space is stored as current.
    StaleVector,
    /// Of two hook lines that differ only by ID, the second is taken for a
    /// repetition and left out.
    LosesAnEqualEvent,
    /// The first record arrives under a second identity.
    RepeatsARecord,
    /// The export holds a note written after its cut.
    CarriesALaterNote,
    /// The new archive takes bytes from the archive that was left.
    ReadsTheLeftArchive,
    /// A brief that was delivered is sent once more.
    SendsAgain,
    /// The archive that is left lacks a body one of its messages names, and
    /// so does every pack of it.
    LacksABody,
    /// An index whose building was killed is served.
    ServesAnUnfinishedIndex,
}

static PLANTED: Mutex<Option<Defect>> = Mutex::new(None);

/// Plants `defect` in every later delivery of this process.
pub fn plant(defect: Option<Defect>) {
    *PLANTED.locked() = defect;
}

const LATER: usize = 900;

/// The planted defect's part before an archive is left.
pub(crate) fn defect_before_leaving(home: &ClaudeHome, engine: &Engine) {
    match *PLANTED.locked() {
        Some(Defect::LosesAnEqualEvent) => {
            let spool = home.home.join(".local/state/polylogue/hooks");
            let lost = std::fs::read_dir(spool)
                .expect("the hook files")
                .any(|entry| leave_out_an_equal_line(&entry.expect("a hook file").path()));
            assert!(lost, "the defect finds no two equal events");
        }
        Some(Defect::CarriesALaterNote) => {
            let later = Authored::Note {
                about: "repo:synthetic".into(),
                text: "written after the cut".into(),
            };
            later.write(engine, LATER);
        }
        _ => {}
    }
}

/// The planted defect's part after the building of a new index was killed.
pub(crate) fn defect_after_a_killed_index(home: &ClaudeHome) {
    if *PLANTED.locked() != Some(Defect::ServesAnUnfinishedIndex) {
        return;
    }
    let serving = polylogue_store::paths::HomePaths::of(&home.root).index_db();
    let target = std::fs::read_link(&serving).expect("the serving index is a link");
    let directory = serving.parent().expect("the index directory");
    let unfinished = std::fs::read_dir(directory)
        .expect("the index directory")
        .map(|entry| Path::new(&entry.expect("an entry").file_name()).join("index.db"))
        .find(|index| *index != target && directory.join(index).exists())
        .expect("an unfinished index");
    std::fs::remove_file(&serving).expect("remove the link");
    std::os::unix::fs::symlink(unfinished, &serving).expect("link the unfinished index");
}

/// The planted defect's part after an empty archive took the export.
pub(crate) fn defect_after_bringing(
    engine: &Engine,
    left: &LeftArchive,
    authored: &[Authored],
    written: &[bool],
) {
    let mut of_kind = authored
        .iter()
        .zip(written)
        .filter(|(_, written)| **written);
    match *PLANTED.locked() {
        Some(Defect::RepeatsARecord) => {
            let note = of_kind.find(|(record, _)| matches!(record, Authored::Note { .. }));
            note.expect("a note to repeat").0.write(engine, LATER);
        }
        Some(Defect::SendsAgain) => {
            let brief = of_kind.find(|(record, _)| matches!(record, Authored::Brief { .. }));
            brief.expect("a brief to repeat").0.write(engine, LATER);
        }
        Some(Defect::ReadsTheLeftArchive) => {
            let paths = polylogue_store::paths::HomePaths::of(&left.path);
            std::fs::read(paths.index_db()).expect("read the archive that was left");
        }
        _ => {}
    }
}

fn leave_out_an_equal_line(path: &Path) -> bool {
    let text = std::fs::read_to_string(path).expect("a hook file");
    let mut seen = Vec::new();
    let mut lost = false;
    let kept: String = text
        .split_inclusive('\n')
        .filter(|line| {
            let mut event: serde_json::Value = serde_json::from_str(line).expect("a hook line");
            event["event_id"].take();
            let repeats = !lost && seen.contains(&event);
            lost |= repeats;
            seen.push(event);
            !repeats
        })
        .collect();
    std::fs::write(path, kept).expect("write the hook file");
    lost
}
