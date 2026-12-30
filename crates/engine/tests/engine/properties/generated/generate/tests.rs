//! The generator reaches every case it is written from.

use super::{delivered_activity, delivered_files};
use polylogue_testkit::File;
use polylogue_testkit::activity::{Activity, ActivityPart, Body, ChangeHow};
use polylogue_testkit::schedule::{Interruption, Schedule, ScheduleStep, is_rollout};
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
use std::collections::{BTreeMap, BTreeSet};

/// The cases one generated activity and schedule hold.
fn cases(activity: &Activity, files: &[File], schedule: &Schedule) -> BTreeSet<&'static str> {
    let mut found = BTreeSet::new();
    for (index, transcript) in activity.sessions.iter().enumerate() {
        let mut replies: BTreeMap<&str, usize> = BTreeMap::new();
        let mut times: BTreeMap<bool, Vec<i64>> = BTreeMap::new();
        let mut previous_record: Option<&str> = None;
        for line in activity.lines(index) {
            let entry = line.entry;
            if line.owner == transcript.session {
                if let Some(parent) = &entry.parent {
                    found.insert("a parent link");
                    *replies.entry(parent).or_default() += 1;
                }
                if entry.sidechain {
                    found.insert("a sidechain");
                }
                let session = times.entry(entry.sidechain).or_default();
                if session.contains(&entry.at) {
                    found.insert("two records with equal times");
                }
                if session.iter().any(|at| *at > entry.at) {
                    found.insert("times out of file order");
                }
                session.push(entry.at);
            }
            match &entry.body {
                Body::Response { records, .. } if records.len() > 1 => {
                    found.insert("a split response");
                }
                Body::Results(results) => {
                    if results.iter().any(|r| r.error) {
                        found.insert("an error result");
                    }
                    if previous_record == entry.parent.as_deref()
                        && let Some(Body::Response { records, .. }) = activity
                            .sessions
                            .iter()
                            .flat_map(|t| &t.entries)
                            .find(|e| e.last_record() == previous_record.unwrap_or_default())
                            .map(|e| &e.body)
                        && records.last().is_some_and(|r| {
                            r.parts.iter().any(|p| {
                                matches!(p, ActivityPart::Call { id, .. } if results.iter().any(|res| &res.call == id))
                            })
                        })
                    {
                        found.insert("a tool result in the next record");
                    }
                }
                _ => {}
            }
            let texts = match &entry.body {
                Body::Prompt(text) => vec![text.as_str()],
                Body::Response { records, .. } => records
                    .iter()
                    .flat_map(|r| &r.parts)
                    .filter_map(|p| match p {
                        ActivityPart::Text(t) | ActivityPart::Thinking(t) => Some(t.as_str()),
                        ActivityPart::Call { .. } | ActivityPart::Tool { .. } => None,
                    })
                    .collect(),
                _ => Vec::new(),
            };
            if texts.iter().any(|t| !t.is_ascii()) {
                found.insert("non-ASCII text");
            }
            previous_record = Some(entry.last_record());
        }
        if replies.values().any(|n| *n > 1) {
            found.insert("a fork");
        }
        if let Some(copy) = &transcript.copy {
            match copy.change.as_ref().map(|c| c.how) {
                None => found.insert("a copied prefix, exact"),
                Some(ChangeHow::Edited) => found.insert("a copied prefix, edited"),
                Some(ChangeHow::CutShort) => found.insert("a copied prefix, cut short"),
            };
            if activity.sessions[copy.from].copy.is_some() {
                found.insert("a chained resume");
            }
        }
    }
    if files.iter().any(|f| f.bytes.len() as u64 > schedule.chunk) {
        found.insert("a file above the chunk size");
    }
    found.extend(schedule_cases(files, schedule));
    found
}

/// The cases one schedule holds.
fn schedule_cases(files: &[File], schedule: &Schedule) -> BTreeSet<&'static str> {
    let mut found = BTreeSet::new();
    let mut unstored = false;
    for step in &schedule.steps {
        match *step {
            ScheduleStep::Write { file, end }
            | ScheduleStep::WriteDuringParse { file, end }
            | ScheduleStep::GivesWay { file, end }
            | ScheduleStep::WriteDuringReparse { file, end }
            | ScheduleStep::StopsDuringParse { file, end }
            | ScheduleStep::WriteDuringNewIndex { file, end } => {
                let bytes = &files[file].bytes;
                if end > 0 && end < bytes.len() && bytes[end - 1] != b'\n' {
                    found.insert("a cut inside a line");
                    if bytes[end] & 0xC0 == 0x80 {
                        found.insert("a cut inside a multi-byte character");
                    }
                }
                match step {
                    ScheduleStep::WriteDuringParse { .. } => {
                        found.insert("an append while the file is parsed");
                    }
                    ScheduleStep::GivesWay { .. } => {
                        found.insert("an append between two parts of a parse that gives way");
                    }
                    ScheduleStep::WriteDuringReparse { .. } => {
                        found.insert("an append while the file is parsed again");
                    }
                    ScheduleStep::WriteDuringNewIndex { .. } => {
                        found.insert("an append while a new index is built");
                    }
                    ScheduleStep::StopsDuringParse { .. } => {
                        found.insert("a stop while a parse is set aside");
                    }
                    _ => {}
                }
                if is_rollout(&files[file]) {
                    found.insert("a Codex rollout");
                }
                if polylogue_testkit::schedule::is_document(&files[file]) {
                    found.insert("a document");
                }
            }
            // Only a written case saves a file with other contents.
            ScheduleStep::Rewrite { .. } => {}
            ScheduleStep::Restart => {
                found.insert("a restart between steps");
            }
            ScheduleStep::Rebuild => {
                found.insert("a rebuild between steps");
            }
            ScheduleStep::Interrupted { at } => {
                found.insert(match at {
                    Interruption::BeforeArchive => "a capture interrupted before its commit",
                    Interruption::AfterArchive => "a capture interrupted after its commit",
                    Interruption::Index => "an index commit that fails",
                });
            }
            ScheduleStep::FailsOnce => {
                found.insert("a parse that fails once");
            }
            ScheduleStep::Unreadable { .. } => {
                found.insert("a file that may not be read for a while");
            }
            ScheduleStep::FutureTime { .. } => {
                found.insert("a file time in the future");
            }
            ScheduleStep::NewIndexFailsOnce => {
                found.insert("a new index built while a parse fails once");
            }
            ScheduleStep::Truncate { .. } => {
                found.insert("a file cut back and written again");
            }
            ScheduleStep::TruncateDuringParse { .. } => {
                found.insert("a file cut back while it is parsed");
            }
            ScheduleStep::RecreateDuringParse { .. } => {
                found.insert("a file written again while it is parsed");
            }
            ScheduleStep::Recreate { .. } => {
                found.insert("a file written again as a new file");
            }
            ScheduleStep::Remove { .. } => {
                found.insert("a file gone after its capture");
            }
            ScheduleStep::Compress { .. } => {
                found.insert("a rollout replaced by its compressed form");
            }
            ScheduleStep::OlderParser => {
                found.insert("a new parser version");
            }
            ScheduleStep::NewIndex => {
                found.insert(if unstored {
                    "a new index built while a file is captured"
                } else {
                    "a new index built"
                });
            }
            ScheduleStep::Import { interrupted, .. } => {
                found.insert(if interrupted {
                    "an export whose parse stops after its first delivery"
                } else {
                    "an export imported whole"
                });
            }
            ScheduleStep::Database { .. } => {
                found.insert("a tool database written");
            }
            ScheduleStep::Store => {}
            // Only case files name a fault point, write into the archive or
            // fill an index beside its readers.
            ScheduleStep::FailsAt { .. }
            | ScheduleStep::KilledAt { .. }
            | ScheduleStep::NewIndexKilledAt { .. }
            | ScheduleStep::ImportKilledAt { .. }
            | ScheduleStep::Shows { .. }
            | ScheduleStep::Waiting { .. }
            | ScheduleStep::SeedVectors
            | ScheduleStep::CheckVectors
            | ScheduleStep::HeldAt { .. }
            | ScheduleStep::Author { .. }
            | ScheduleStep::LeaveArchive
            | ScheduleStep::BringAuthored { .. }
            | ScheduleStep::OtherSpelling
            | ScheduleStep::Pack { .. }
            | ScheduleStep::ImportPack { .. }
            | ScheduleStep::PackRefused { .. }
            | ScheduleStep::Aged { .. }
            | ScheduleStep::FillHeld { .. }
            | ScheduleStep::FillKilledAt { .. }
            | ScheduleStep::Fill => unreachable!("generated {step:?}"),
        }
        unstored = matches!(step, ScheduleStep::Write { .. });
    }
    found
}

/// Sixty-four cases from a fixed seed hold every listed case at least once.
#[test]
fn the_generator_reaches_every_listed_case() {
    let mut runner = TestRunner::new_with_rng(
        Config::default(),
        TestRng::from_seed(RngAlgorithm::ChaCha, &[7; 32]),
    );
    let strategy = delivered_activity();
    let mut found = BTreeSet::new();
    for _ in 0..64 {
        let (activity, files, schedule) = strategy.new_tree(&mut runner).expect("a case").current();
        found.extend(cases(&activity, &files, &schedule));
    }
    let listed: BTreeSet<&str> = [
        "a parent link",
        "a fork",
        "a sidechain",
        "two records with equal times",
        "times out of file order",
        "a split response",
        "a tool result in the next record",
        "an error result",
        "a copied prefix, exact",
        "a copied prefix, edited",
        "a copied prefix, cut short",
        "a chained resume",
        "non-ASCII text",
        "a file above the chunk size",
        "a cut inside a line",
        "a cut inside a multi-byte character",
        "a restart between steps",
        "a rebuild between steps",
        "an append while the file is parsed",
        "an append between two parts of a parse that gives way",
        "an append while the file is parsed again",
        "an append while a new index is built",
        "a stop while a parse is set aside",
        "a file that may not be read for a while",
        "a file time in the future",
        "a new index built while a parse fails once",
        "a file cut back while it is parsed",
        "a file written again while it is parsed",
        "a capture interrupted before its commit",
        "a capture interrupted after its commit",
        "an index commit that fails",
        "a parse that fails once",
        "a file cut back and written again",
        "a file written again as a new file",
        "a file gone after its capture",
        "a new parser version",
        "a new index built",
        "a new index built while a file is captured",
    ]
    .into();
    assert_eq!(found, listed);
}

/// Sixty-four mixed deliveries from a fixed seed hold every case of a
/// schedule, with those only a rollout or an export has.
#[test]
fn mixed_deliveries_reach_every_schedule_case() {
    let mut runner = TestRunner::new_with_rng(
        Config::default(),
        TestRng::from_seed(RngAlgorithm::ChaCha, &[11; 32]),
    );
    let strategy = delivered_files();
    let mut found = BTreeSet::new();
    for _ in 0..64 {
        let (files, schedule, _) = strategy.new_tree(&mut runner).expect("a case").current();
        found.extend(schedule_cases(&files, &schedule));
    }
    let listed: BTreeSet<&str> = [
        "a cut inside a line",
        "a cut inside a multi-byte character",
        "a restart between steps",
        "a rebuild between steps",
        "an append while the file is parsed",
        "an append between two parts of a parse that gives way",
        "an append while the file is parsed again",
        "an append while a new index is built",
        "a stop while a parse is set aside",
        "a file that may not be read for a while",
        "a file time in the future",
        "a new index built while a parse fails once",
        "a file cut back while it is parsed",
        "a file written again while it is parsed",
        "a capture interrupted before its commit",
        "a capture interrupted after its commit",
        "an index commit that fails",
        "a parse that fails once",
        "a file cut back and written again",
        "a file written again as a new file",
        "a file gone after its capture",
        "a new parser version",
        "a new index built",
        "a new index built while a file is captured",
        "a Codex rollout",
        "a document",
        "a rollout replaced by its compressed form",
        "an export imported whole",
        "an export whose parse stops after its first delivery",
        "a tool database written",
    ]
    .into();
    assert_eq!(found, listed);
}

/// The step made for it does make a parse give its worker up: with one
/// worker, the file's capture and its parse take turns part by part while
/// the file grows, and every line is read.
#[test]
fn the_gives_way_step_makes_a_parse_give_its_worker_up() {
    use polylogue_testkit::schedule::{GAVE_WAY, deliver};
    let home = polylogue_testkit::ClaudeHome::new();
    let lines: String = (0..60)
        .map(|n| {
            polylogue_testkit::claude_user(
                &format!("u{n}"),
                "gives-way",
                &format!("line {n} ").repeat(24),
            )
        })
        .collect();
    let files = [File {
        path: ".claude/projects/-proj/gives-way.jsonl".into(),
        bytes: lines.into_bytes(),
    }];
    let end = files[0].bytes.len();
    let schedule = Schedule {
        chunk: 512,
        steps: vec![
            ScheduleStep::Write {
                file: 0,
                end: end / 2,
            },
            ScheduleStep::GivesWay { file: 0, end },
        ],
    };
    let (_engine, _archive_lock) = deliver(&home, &files, &schedule);
    assert!(
        GAVE_WAY.load(std::sync::atomic::Ordering::Relaxed) > 0,
        "no task gave its worker up"
    );
    assert_eq!(home.texts("gives-way").len(), 60);
}

/// A new index built while one parse fails as a busy database does comes
/// to serve without waiting for the parse to be tried again, and the next
/// store parses the chain.
#[test]
fn a_new_index_with_a_parse_that_fails_once_serves_at_once() {
    use polylogue_testkit::schedule::deliver_beside;
    let home = polylogue_testkit::ClaudeHome::new();
    let mut files = vec![File {
        path: ".claude/projects/-proj/fails-once.jsonl".into(),
        bytes: polylogue_testkit::claude_user("u1", "fails-once", "a line").into_bytes(),
    }];
    files.extend(super::rollouts(&mut super::Choices::new(vec![2, 1, 3, 1, 2])).0);
    let mut steps: Vec<ScheduleStep> = files
        .iter()
        .enumerate()
        .map(|(file, f)| ScheduleStep::Write {
            file,
            end: f.bytes.len(),
        })
        .collect();
    steps.extend([ScheduleStep::Store, ScheduleStep::NewIndexFailsOnce]);
    let schedule = Schedule { chunk: 512, steps };
    let began = std::time::Instant::now();
    let (_engine, _archive_lock) = deliver_beside(&home, &files, &schedule, Some("broken.jsonl"));
    assert!(
        began.elapsed() < std::time::Duration::from_secs(20),
        "the delivery took {:?}",
        began.elapsed()
    );
    assert_eq!(home.texts("fails-once").len(), 1);
}

#[test]
fn copied_answer_then_first_child_reply() {
    use polylogue_testkit::{ClaudeHome, View, schedule::deliver};
    let (files, expected) = super::rollouts(&mut super::Choices::new(vec![
        1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 3, 0, 0, 0, 0, 0, 0, 1,
    ]));
    assert_eq!(expected[1].inherited, ["codex:a-0-2"]);
    assert_eq!(expected[1].own, [("codex:a-1-2".into(), "the".into())]);
    for order in [[0, 1], [1, 0]] {
        let home = ClaudeHome::new();
        let mut steps = Vec::new();
        for file in order {
            let bytes = &files[file].bytes;
            if file == 1 {
                let end = bytes
                    .split_inclusive(|&c| c == b'\n')
                    .take(5)
                    .map(<[u8]>::len)
                    .sum();
                steps.extend([ScheduleStep::Write { file, end }, ScheduleStep::Store]);
            }
            steps.extend([
                ScheduleStep::Write {
                    file,
                    end: bytes.len(),
                },
                ScheduleStep::Store,
            ]);
        }
        let schedule = Schedule { chunk: 512, steps };
        drop(deliver(&home, &files, &schedule));
        let view = View::stored(&home);
        for rollout in &expected {
            rollout.check(&home, &view);
        }
    }
}
