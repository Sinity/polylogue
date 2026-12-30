//! The case file: TOML whose every key is known, turned into the files and
//! schedules a Rust case would hold.

use super::{Case, Facts};
use crate::authored::Authored;
use crate::schedule::{Schedule, ScheduleStep, Stop, WHOLE_FILES, declared_point};
use crate::{File, claude_assistant, claude_user};
use serde::Deserialize;
use std::path::{Component, Path, PathBuf};

/// The most a case and its assets hold. Larger inputs are generated.
const CASE_BYTES: u64 = 1 << 20;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseFile {
    about: String,
    file: Vec<Written>,
    /// Whether the files are also delivered in pieces, the last file first.
    #[serde(default = "yes")]
    pieces: bool,
    #[serde(default)]
    note: Vec<Note>,
    #[serde(default)]
    claim: Vec<Claim>,
    #[serde(default)]
    translation: Vec<Translation>,
    #[serde(default)]
    brief: Vec<Brief>,
    #[serde(default)]
    body: Vec<Body>,
    #[serde(default)]
    way: Vec<Way>,
    facts: Facts,
}

fn yes() -> bool {
    true
}

/// A file's contents. The same `at` again is the file saved later.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Written {
    name: String,
    /// Its path under the home.
    at: Option<PathBuf>,
    /// The earlier entry whose bytes these follow.
    after: Option<String>,
    text: Option<String>,
    asset: Option<PathBuf>,
    json: Option<toml::Value>,
    json_lines: Option<Vec<toml::Value>>,
    claude: Option<Vec<ClaudeRecord>>,
    hooks: Option<Vec<HookLine>>,
    /// In place of `at` and contents: what stands beside a record of a
    /// cloud session that another program retrieved.
    describes: Option<Describes>,
}

/// The description of a retrieved record. Its session and digest are those
/// of the record's place and bytes.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Describes {
    record: String,
    retrieved_at: String,
    /// The record this one was made from, for `base_digest`.
    base: Option<String>,
    /// Further keys, as they are.
    #[serde(default)]
    with: toml::Table,
}

/// A note written into the archive itself.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Note {
    name: String,
    about: String,
    text: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Claim {
    name: String,
    about: String,
    evidence: String,
    text: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Translation {
    name: String,
    message: String,
    original: String,
    from: String,
    to: String,
    text: String,
}

/// A brief sent to a session and delivered.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Brief {
    name: String,
    session: String,
    text: String,
}

/// A body stored by its hash alone, which no file holds; with `count`, that
/// many, each with its number after the text.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Body {
    name: String,
    text: String,
    count: Option<usize>,
}

/// One Claude Code record of plain text: `user` or `assistant` names it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClaudeRecord {
    user: Option<String>,
    assistant: Option<String>,
    session: String,
    says: String,
}

/// One line the hook command appends for an invocation.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HookLine {
    id: String,
    at_ns: String,
    event: String,
    session: String,
    #[serde(default = "claude_code")]
    provider: String,
    #[serde(default)]
    payload: toml::Table,
}

fn claude_code() -> String {
    "claude-code".into()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Way {
    name: String,
    /// The most one part of a parse reads; without it a file is one part.
    chunk: Option<u64>,
    steps: Vec<Step>,
}

/// The steps of a [`ScheduleStep`], with files by name.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Step {
    Store,
    Restart,
    Rebuild,
    OlderParser,
    NewIndex,
    NewIndexFailsOnce,
    FailsOnce,
    Write(Until),
    WriteDuringParse(Until),
    WriteDuringReparse(Until),
    WriteDuringNewIndex(Until),
    GivesWay(Until),
    StopsDuringParse(Until),
    Truncate(Until),
    TruncateDuringParse(Until),
    Rewrite(String),
    Recreate(String),
    RecreateDuringParse(String),
    Remove(String),
    Compress(String),
    Unreadable(String),
    FutureTime(String),
    Aged(Aged),
    FillHeld(FillHeld),
    FillKilledAt(Point),
    Fill,
    Import(String),
    ImportInterrupted(String),
    ImportKilledAt(ImportPoint),
    FailsAt(Point),
    KilledAt(Point),
    NewIndexKilledAt(Point),
    HeldAt(Held),
    AppendLines(Lines),
    Shows(usize),
    Waiting(usize),
    SeedVectors,
    CheckVectors,
    OtherSpelling,
    Pack(PackStep),
    ImportPack(PackStep),
    PackRefused(String),
    Author(String),
    LeaveArchive,
    BringAuthored,
    BringFailsAt(String),
    BringKilledAt(String),
}

/// Up to where a file is written: whole, or its first `lines` lines and
/// `bytes` bytes more.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Until {
    file: String,
    lines: Option<usize>,
    bytes: Option<usize>,
}

/// Lines appended one at a time, each stored before the next is written.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Lines {
    file: String,
    /// How many lines are there already.
    #[serde(default)]
    from: usize,
    to: usize,
}

/// A declared fault point, reached for the time after the first `skip`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Point {
    point: String,
    #[serde(default)]
    skip: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportPoint {
    file: String,
    point: String,
    #[serde(default)]
    skip: u32,
}

/// The writing or the import of a pack. With `fails_at` or `killed_at` it is
/// stopped at that declared fault point.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackStep {
    name: String,
    /// When it is written: the pack it builds on.
    since: Option<String>,
    fails_at: Option<String>,
    killed_at: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    point: String,
    #[serde(default)]
    skip: u32,
    /// What grows while the store is held.
    write: Option<Until>,
}

/// A file last changed so many days ago.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Aged {
    file: String,
    days: u64,
}

/// What happens while a complete second index does not serve yet.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FillHeld {
    write: Option<Until>,
    /// The session a reader opens.
    opens: Option<String>,
}

pub(super) fn read(path: &Path) -> Result<Case, String> {
    let shown = path.display();
    let text = bounded(path).map_err(|error| format!("{shown}: {error}"))?;
    let text = String::from_utf8(text).map_err(|error| format!("{shown}: {error}"))?;
    let case: CaseFile = toml::from_str(&text).map_err(|error| format!("{shown}: {error}"))?;
    build(path, &text, case).map_err(|error| format!("{shown}: {error}"))
}

fn bounded(path: &Path) -> Result<Vec<u8>, String> {
    let bytes = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if bytes > CASE_BYTES {
        return Err(format!("{bytes} bytes; a case holds at most {CASE_BYTES}"));
    }
    std::fs::read(path).map_err(|e| e.to_string())
}

fn build(path: &Path, text: &str, case: CaseFile) -> Result<Case, String> {
    if case.file.is_empty() {
        return Err("the case has no files".into());
    }
    if let Some(empty) = case.facts.empty_fact() {
        return Err(empty);
    }
    for session in &case.facts.session {
        polylogue_model::SessionId::parse(&session.id)
            .map_err(|error| format!("{}: {error}", session.id))?;
    }
    let dir = path.parent().expect("a case lies in a directory");
    let mut names: Vec<String> = Vec::new();
    let mut files: Vec<File> = Vec::new();
    let mut assets = Vec::new();
    for written in case.file {
        if names.contains(&written.name) {
            return Err(format!("two files are named {}", written.name));
        }
        let mut bytes = match &written.after {
            None => Vec::new(),
            Some(earlier) => files[index(&names, earlier)?].bytes.clone(),
        };
        let name = written.name.clone();
        let at = match (&written.at, &written.describes) {
            (Some(at), None) => {
                let at = at.clone();
                bytes.extend(
                    contents(dir, written, &mut assets)
                        .map_err(|error| format!("{name}: {error}"))?,
                );
                at
            }
            (None, Some(describes)) => {
                let (at, description) = description(describes, &names, &files)
                    .map_err(|error| format!("{name}: {error}"))?;
                bytes.extend(description.to_string().into_bytes());
                at
            }
            _ => return Err(format!("{name}: give either `at` or `describes`")),
        };
        inside(&at).map_err(|error| format!("{name}: {error}"))?;
        names.push(name);
        files.push(File { path: at, bytes });
    }
    let (authored_names, authored) = authored(
        case.note,
        case.claim,
        case.translation,
        case.brief,
        case.body,
    )?;
    let mut ways: Vec<(String, Schedule)> = Vec::new();
    for way in case.way {
        if ways.iter().any(|(name, _)| *name == way.name) {
            return Err(format!("two ways are named {}", way.name));
        }
        if way.steps.is_empty() {
            return Err(format!("the way {} has no steps", way.name));
        }
        let mut packs = Vec::new();
        let steps = way
            .steps
            .iter()
            .map(|step| match pack_step(step, &mut packs)? {
                Some(step) => Ok(vec![step]),
                None => schedule_steps(step, &names, &files, &authored_names),
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| format!("the way {}: {error}", way.name))?;
        let chunk = way.chunk.unwrap_or(WHOLE_FILES);
        let steps = steps.into_iter().flatten().collect();
        ways.push((way.name, Schedule { chunk, steps }));
    }
    let mut facts = case.facts;
    facts.locate(text);
    Ok(Case {
        name: path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or("the file's name is not UTF-8")?
            .to_owned(),
        path: path.to_owned(),
        about: case.about,
        files,
        authored,
        ways,
        pieces: case.pieces,
        facts,
        assets,
    })
}

/// The records the case writes into the archive, notes first, by name.
fn authored(
    notes: Vec<Note>,
    claims: Vec<Claim>,
    translations: Vec<Translation>,
    briefs: Vec<Brief>,
    bodies: Vec<Body>,
) -> Result<(Vec<String>, Vec<Authored>), String> {
    let mut names = Vec::new();
    let mut records = Vec::new();
    for Note { name, about, text } in notes {
        polylogue_model::Reference::parse(&about).map_err(|error| format!("{about}: {error}"))?;
        names.push(name);
        records.push(Authored::Note { about, text });
    }
    for Claim {
        name,
        about,
        evidence,
        text,
    } in claims
    {
        for reference in [&about, &evidence] {
            polylogue_model::Reference::parse(reference)
                .map_err(|error| format!("{reference}: {error}"))?;
        }
        names.push(name);
        records.push(Authored::Claim {
            about,
            evidence,
            text,
        });
    }
    for Translation {
        name,
        message,
        original,
        from,
        to,
        text,
    } in translations
    {
        polylogue_model::MessageId::parse(&message)
            .map_err(|error| format!("{message}: {error}"))?;
        names.push(name);
        records.push(Authored::Translation {
            message,
            original,
            from,
            to,
            text,
        });
    }
    for Brief {
        name,
        session,
        text,
    } in briefs
    {
        polylogue_model::SessionId::parse(&session)
            .map_err(|error| format!("{session}: {error}"))?;
        names.push(name);
        records.push(Authored::Brief { session, text });
    }
    for Body { name, text, count } in bodies {
        names.push(name);
        records.push(Authored::Bodies { text, count });
    }
    for (at, name) in names.iter().enumerate() {
        if names[..at].contains(name) {
            return Err(format!("two authored records are named {name}"));
        }
    }
    Ok((names, records))
}

/// Where a description lies, and what it says.
fn description(
    describes: &Describes,
    names: &[String],
    files: &[File],
) -> Result<(PathBuf, serde_json::Value), String> {
    let record = &files[index(names, &describes.record)?];
    let path = record.path.to_str().expect("a case's path is text");
    let mut from_name = path.rsplitn(4, '/');
    let mut part = || from_name.next().ok_or("no record of a cloud session");
    let (name, session, provider) = (part()?, part()?, part()?);
    let mut more = json_of(&toml::Value::Table(describes.with.clone()))?;
    if let Some(base) = &describes.base {
        more["base_digest"] = crate::cloud::digest(&files[index(names, base)?].bytes).into();
    }
    let described = crate::cloud::description(
        &format!("{provider}/{session}/{name}"),
        &describes.retrieved_at,
        &record.bytes,
        &more,
    );
    Ok((PathBuf::from(format!("{path}.json")), described))
}

/// Refuses a path that leaves the directory it is meant for.
fn inside(path: &Path) -> Result<(), String> {
    let plain = !path.as_os_str().is_empty()
        && path.components().all(|c| matches!(c, Component::Normal(_)));
    plain
        .then_some(())
        .ok_or_else(|| format!("{} is not a plain relative path", path.display()))
}

fn contents(dir: &Path, written: Written, assets: &mut Vec<PathBuf>) -> Result<Vec<u8>, String> {
    let Written {
        text,
        asset,
        json,
        json_lines,
        claude,
        hooks,
        ..
    } = written;
    let stated = [
        text.is_some(),
        asset.is_some(),
        json.is_some(),
        json_lines.is_some(),
        claude.is_some(),
        hooks.is_some(),
    ];
    if stated.iter().filter(|stated| **stated).count() != 1 {
        return Err(
            "give its contents once, as text, asset, json, json_lines, claude or hooks".into(),
        );
    }
    let lines = |values: Vec<serde_json::Value>| {
        values
            .iter()
            .flat_map(|value| format!("{value}\n").into_bytes())
            .collect()
    };
    Ok(if let Some(text) = text {
        text.into_bytes()
    } else if let Some(asset) = asset {
        inside(&asset)?;
        let path = dir.join(&asset);
        let bytes = bounded(&path).map_err(|error| format!("{}: {error}", asset.display()))?;
        assets.push(path);
        bytes
    } else if let Some(value) = json {
        json_of(&value)?.to_string().into_bytes()
    } else if let Some(values) = json_lines {
        lines(values.iter().map(json_of).collect::<Result<_, _>>()?)
    } else if let Some(records) = claude {
        records
            .iter()
            .map(claude_line)
            .collect::<Result<String, _>>()?
            .into_bytes()
    } else {
        let hooks = hooks.unwrap_or_default();
        lines(hooks.iter().map(hook_line).collect::<Result<_, _>>()?)
    })
}

fn claude_line(record: &ClaudeRecord) -> Result<String, String> {
    match (&record.user, &record.assistant) {
        (Some(id), None) => Ok(claude_user(id, &record.session, &record.says)),
        (None, Some(id)) => Ok(claude_assistant(id, &record.session, &record.says)),
        _ => Err("a claude record is either a user's or an assistant's".into()),
    }
}

fn hook_line(line: &HookLine) -> Result<serde_json::Value, String> {
    let mut payload = json_of(&toml::Value::Table(line.payload.clone()))?;
    payload["session_id"] = line.session.clone().into();
    Ok(serde_json::json!({
        "event_id": line.id, "at_ns": line.at_ns, "event": line.event, "harness_pid": 4242,
        "provider": line.provider, "session_id": line.session, "payload": payload,
    }))
}

/// The JSON a TOML value stands for. A date has none: write it as a string.
fn json_of(value: &toml::Value) -> Result<serde_json::Value, String> {
    use toml::Value;
    Ok(match value {
        Value::String(text) => text.clone().into(),
        Value::Integer(number) => (*number).into(),
        Value::Float(number) => serde_json::Number::from_f64(*number)
            .ok_or_else(|| format!("{number} is no JSON number"))?
            .into(),
        Value::Boolean(value) => (*value).into(),
        Value::Datetime(at) => return Err(format!("{at} is a date; write it as a string")),
        Value::Array(values) => values.iter().map(json_of).collect::<Result<_, _>>()?,
        Value::Table(table) => table
            .iter()
            .map(|(key, value)| Ok((key.clone(), json_of(value)?)))
            .collect::<Result<_, String>>()?,
    })
}

fn index(names: &[String], name: &str) -> Result<usize, String> {
    names
        .iter()
        .position(|known| known == name)
        .ok_or_else(|| format!("no file is named {name}"))
}

/// A step about a pack, whose name counts from the step that first writes it.
fn pack_step(step: &Step, packs: &mut Vec<String>) -> Result<Option<ScheduleStep>, String> {
    let known = |packs: &[String], name: &String| {
        let at = packs.iter().position(|pack| pack == name);
        at.ok_or_else(|| format!("no pack {name} was written before this step"))
    };
    let stops = |step: &PackStep| {
        let point = |name: &String| {
            declared_point(name).ok_or_else(|| format!("{name} is no declared fault point"))
        };
        Ok::<_, String>(match (&step.fails_at, &step.killed_at) {
            (None, None) => None,
            (Some(at), None) => Some((Stop::Fails, point(at)?)),
            (None, Some(at)) => Some((Stop::Killed, point(at)?)),
            (Some(_), Some(_)) => return Err("a step stops once".into()),
        })
    };
    Ok(Some(match step {
        Step::Pack(step) => {
            let since = step.since.as_ref();
            let since = since.map(|name| known(packs, name)).transpose()?;
            let stops = stops(step)?;
            let pack = known(packs, &step.name).unwrap_or(packs.len());
            if pack == packs.len() {
                packs.push(step.name.clone());
            }
            if since == Some(pack) {
                return Err(format!("the pack {} builds on itself", step.name));
            }
            ScheduleStep::Pack { pack, since, stops }
        }
        Step::ImportPack(step) if step.since.is_some() => {
            return Err("`since` belongs to the step that writes a pack".into());
        }
        Step::ImportPack(step) => ScheduleStep::ImportPack {
            pack: known(packs, &step.name)?,
            stops: stops(step)?,
        },
        Step::PackRefused(name) => ScheduleStep::PackRefused {
            pack: known(packs, name)?,
        },
        _ => return Ok(None),
    }))
}

fn schedule_steps(
    step: &Step,
    names: &[String],
    files: &[File],
    authored: &[String],
) -> Result<Vec<ScheduleStep>, String> {
    let Step::AppendLines(Lines { file, from, to }) = step else {
        return schedule_step(step, names, files, authored).map(|step| vec![step]);
    };
    if from >= to {
        return Err(format!("no line of {file} lies after {from} up to {to}"));
    }
    let mut steps = Vec::new();
    for line in from + 1..=*to {
        let write = Step::Write(Until {
            file: file.clone(),
            lines: Some(line),
            bytes: None,
        });
        steps.push(schedule_step(&write, names, files, authored)?);
        steps.push(ScheduleStep::Store);
    }
    Ok(steps)
}

fn schedule_step(
    step: &Step,
    names: &[String],
    files: &[File],
    authored: &[String],
) -> Result<ScheduleStep, String> {
    use ScheduleStep as To;
    let file = |name: &String| index(names, name);
    let until = |until: &Until| -> Result<(usize, usize), String> {
        let file = file(&until.file)?;
        Ok((file, end_of(until, &files[file].bytes)?))
    };
    let point = |name: &str| {
        declared_point(name).ok_or_else(|| format!("{name} is no declared fault point"))
    };
    Ok(match step {
        Step::Store => To::Store,
        Step::Restart => To::Restart,
        Step::Rebuild => To::Rebuild,
        Step::OlderParser => To::OlderParser,
        Step::NewIndex => To::NewIndex,
        Step::NewIndexFailsOnce => To::NewIndexFailsOnce,
        Step::FailsOnce => To::FailsOnce,
        Step::Write(to) => {
            let (file, end) = until(to)?;
            // It would follow the bytes of the earlier entry.
            if files[..file].iter().any(|f| f.path == files[file].path) {
                return Err(format!(
                    "{} is a later contents of its file: rewrite it",
                    to.file
                ));
            }
            To::Write { file, end }
        }
        Step::WriteDuringParse(to) => {
            until(to).map(|(file, end)| To::WriteDuringParse { file, end })?
        }
        Step::WriteDuringReparse(to) => {
            until(to).map(|(file, end)| To::WriteDuringReparse { file, end })?
        }
        Step::WriteDuringNewIndex(to) => {
            until(to).map(|(file, end)| To::WriteDuringNewIndex { file, end })?
        }
        Step::GivesWay(to) => until(to).map(|(file, end)| To::GivesWay { file, end })?,
        Step::StopsDuringParse(to) => {
            until(to).map(|(file, end)| To::StopsDuringParse { file, end })?
        }
        Step::Truncate(to) => until(to).map(|(file, end)| To::Truncate { file, end })?,
        Step::TruncateDuringParse(to) => {
            until(to).map(|(file, end)| To::TruncateDuringParse { file, end })?
        }
        Step::Rewrite(name) => To::Rewrite { file: file(name)? },
        Step::Recreate(name) => To::Recreate { file: file(name)? },
        Step::RecreateDuringParse(name) => To::RecreateDuringParse { file: file(name)? },
        Step::Remove(name) => To::Remove { file: file(name)? },
        Step::Compress(name) => To::Compress { file: file(name)? },
        Step::Unreadable(name) => To::Unreadable { file: file(name)? },
        Step::FutureTime(name) => To::FutureTime { file: file(name)? },
        Step::Aged(aged) => To::Aged {
            file: file(&aged.file)?,
            days: aged.days,
        },
        Step::FillHeld(held) => To::FillHeld {
            write: held.write.as_ref().map(until).transpose()?,
            // Steps are copied freely; the few names a case opens stay.
            opens: match &held.opens {
                Some(session) => {
                    polylogue_model::SessionId::parse(session)
                        .map_err(|error| format!("{session}: {error}"))?;
                    Some(session.clone().leak())
                }
                None => None,
            },
        },
        Step::FillKilledAt(at) => To::FillKilledAt {
            point: point(&at.point)?,
            skip: at.skip,
        },
        Step::Fill => To::Fill,
        Step::Import(name) => To::Import {
            file: file(name)?,
            interrupted: false,
        },
        Step::ImportInterrupted(name) => To::Import {
            file: file(name)?,
            interrupted: true,
        },
        Step::ImportKilledAt(at) => To::ImportKilledAt {
            file: file(&at.file)?,
            point: point(&at.point)?,
            skip: at.skip,
        },
        Step::FailsAt(at) => To::FailsAt {
            point: point(&at.point)?,
            skip: at.skip,
        },
        Step::KilledAt(at) => To::KilledAt {
            point: point(&at.point)?,
            skip: at.skip,
        },
        Step::NewIndexKilledAt(at) => To::NewIndexKilledAt {
            point: point(&at.point)?,
            skip: at.skip,
        },
        Step::SeedVectors => To::SeedVectors,
        Step::CheckVectors => To::CheckVectors,
        Step::Waiting(sessions) => To::Waiting {
            sessions: *sessions,
        },
        Step::Shows(sessions) => To::Shows {
            sessions: *sessions,
        },
        Step::OtherSpelling => To::OtherSpelling,
        Step::AppendLines(_) => unreachable!("several steps"),
        Step::Pack(_) | Step::ImportPack(_) | Step::PackRefused(_) => {
            unreachable!("a step about a pack")
        }
        Step::HeldAt(at) => To::HeldAt {
            point: point(&at.point)?,
            skip: at.skip,
            write: at.write.as_ref().map(until).transpose()?,
        },
        Step::Author(name) => To::Author {
            record: authored
                .iter()
                .position(|known| known == name)
                .ok_or_else(|| format!("no note, brief or body is named {name}"))?,
        },
        Step::LeaveArchive => To::LeaveArchive,
        Step::BringAuthored => To::BringAuthored { stops: None },
        Step::BringFailsAt(name) => To::BringAuthored {
            stops: Some((Stop::Fails, point(name)?)),
        },
        Step::BringKilledAt(name) => To::BringAuthored {
            stops: Some((Stop::Killed, point(name)?)),
        },
    })
}

fn end_of(until: &Until, bytes: &[u8]) -> Result<usize, String> {
    if until.lines.is_none() && until.bytes.is_none() {
        return Ok(bytes.len());
    }
    let lines = until.lines.unwrap_or(0);
    let start = if lines == 0 {
        0
    } else {
        bytes
            .iter()
            .enumerate()
            .filter(|(_, byte)| **byte == b'\n')
            .nth(lines - 1)
            .map(|(at, _)| at + 1)
            .ok_or_else(|| format!("{} has fewer than {lines} lines", until.file))?
    };
    let end = start + until.bytes.unwrap_or(0);
    if end > bytes.len() {
        return Err(format!("{} has only {} bytes", until.file, bytes.len()));
    }
    Ok(end)
}
