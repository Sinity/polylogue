//! The status view for each situation the daemon can be in
//! (layout of docs/operations.md#status), written from the expected text.
use super::*;
use crate::protocol::status::{
    CacheSummary, FiguresFrom, NotReadSince, PendingWrites, Prices, Version,
};
use polylogue_model::Timestamp;
use polylogue_model::missing::{Missing, MissingKind};
use polylogue_store::activity::{Stage, Unit};
use polylogue_store::log::Record;
use polylogue_store::read::{FileCount, FileCounts, FileState, SideFiles};

/// 2026-11-24 14:05:00 UTC.
const NOW: i64 = 1_795_529_100_000;
const MINUTE: i64 = 60_000;
const DAY: i64 = 24 * 60 * MINUTE;

/// `hh:mm:ss` today, in milliseconds.
fn today(hours: i64, minutes: i64, seconds: i64) -> i64 {
    NOW - 14 * 60 * MINUTE - 5 * MINUTE + hours * 60 * MINUTE + minutes * MINUTE + seconds * 1000
}

fn at(ms: i64) -> Timestamp {
    Timestamp::from_unix_ms(ms).unwrap()
}

fn record(ms: i64, priority: Priority, text: &str) -> Record {
    Record {
        at: at(ms),
        priority,
        text: text.into(),
    }
}

/// A daemon that has caught up, with no figures read yet.
fn answer() -> Answer {
    Answer {
        // Each test's view composes the headline of the reply it draws.
        headline: crate::protocol::status::Headline {
            state: crate::protocol::status::HeadlineState::UpToDate,
            words: "up to date".into(),
            problems: Vec::new(),
            line: "up to date".into(),
        },
        archive: Some("/home/op/archive".into()),
        socket: None,
        web: None,
        pid: 4479,
        uptime_seconds: 17 * 3600 + 35 * 60,
        previous_run: None,
        version: Version {
            polylogue: "0.41.0".into(),
            revision: None,
            protocol: "0123456789abcdef".into(),
            parsers: [
                ("claude-code", "record-readers=1,claude-code=12"),
                ("codex", "codex=7"),
            ]
            .into_iter()
            .map(|(origin, version)| (origin.to_owned(), version.to_owned()))
            .collect(),
        },
        prices: Prices {
            hash: "4f1c2a9be07d55e3a1".into(),
            label: "synthetic prices".into(),
            error: None,
            unpriced_models: Vec::new(),
        },
        figures_from: FiguresFrom::Snapshot {
            read_at: at(NOW - MINUTE),
        },
        changes: 0,
        caught_up: true,
        sources: None,
        work: Vec::new(),
        files: None,
        side_files: Vec::new(),
        origins: Vec::new(),
        store: None,
        index: None,
        totals_error: None,
        quota: Vec::new(),
        quota_error: None,
        vectors: None,
        vectors_error: None,
        embedding: None,
        verification: None,
        session_starts_without_context: None,
        extensions: Default::default(),
        writes_held: None,
        pending_writes: PendingWrites {
            delivery_write_failures: 0,
            mailbox_failures: 0,
            host_reattachment_failures: 0,
            codex_unreachable: None,
            delivery_outcomes: 0,
            live_event_lines: 0,
            last_error: None,
        },
        loop_status: polylogue_engine::LoopStatus::default(),
        notice_rules: None,
        notices: Some(Notices::Measured {
            last_day: 0,
            latest: Vec::new(),
        }),
        running: Some(RunningSessions::Measured {
            waiting: 0,
            sessions: Vec::new(),
        }),
        cache: CacheSummary {
            vectors: None,
            vector_loads: 0,
            query_vectors_reused: 0,
            resident: None,
        },
        counters: None,
        recent_log: Vec::new(),
        threads: Vec::new(),
        slow_statements: Vec::new(),
        slow_reads: Vec::new(),
        flight: None,
        memory: None,
    }
}

/// Archive figures with `sessions` sessions and 41.2 GiB stored in 8.6 GiB.
fn store(
    sessions: u64,
    messages: u64,
    tool_calls: u64,
    documents: u64,
) -> crate::protocol::status::Store {
    crate::protocol::status::Store {
        figures: polylogue_store::Status {
            sessions,
            sessions_physical: sessions,
            totals: Some(polylogue_store::read::SummaryTotals {
                messages,
                tool_calls,
            }),
            documents,
            stored_bytes: 44_234_567_890,
            disk_bytes: 9_234_567_890,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn files(counts: &[(&str, FileState, u64)]) -> FileCounts {
    FileCounts {
        counts: counts
            .iter()
            .map(|(origin, state, count)| FileCount {
                origin: (*origin).to_owned(),
                state: *state,
                count: *count,
                bytes: 0,
            })
            .collect(),
        counting: false,
    }
}

/// A running stage started `minutes` ago with `done` of `total` in `unit`.
fn stage(name: &str, unit: Unit, done: u64, total: u64, minutes: i64) -> Stage {
    Stage {
        name: name.into(),
        unit: Some(unit),
        done,
        total: Some(total),
        started: Some(at(NOW - minutes * MINUTE)),
        last_progress: Some(at(NOW - 1_000)),
        ..Stage::default()
    }
}

/// `stage` with a steady rate over the last five minutes and its time left.
fn rated(mut stage: Stage, per_second: f64, left: [u64; 2]) -> Stage {
    stage.per_second = Some(per_second);
    stage.rate_seconds = Some(300.);
    stage.left_seconds = Some(left);
    stage
}

/// `stage`, which ends what `missing` says replies lack.
fn ends(mut stage: Stage, missing: Missing) -> Stage {
    stage.missing = vec![missing];
    stage
}

static UTC: jiff::tz::TimeZone = jiff::tz::TimeZone::UTC;

fn view(style: TextStyle) -> View<'static> {
    View {
        style,
        width: 120,
        now_ms: NOW,
        zone: &UTC,
        whole_log: false,
        details: false,
    }
}

/// The view of the reply the daemon finishes with these degraded reasons:
/// it composes the headline from them, and the view draws it.
fn render(status: &Answer, reasons: &[String], view: &View<'_>) -> String {
    let mut status: Answer = serde_json::from_value(serde_json::to_value(status).unwrap()).unwrap();
    status.headline =
        crate::daemon::service::headline_of(&status, reasons.iter().cloned(), view.now_ms);
    super::render(&status, view)
}

/// `status --line` of the reply the daemon finishes with these reasons.
fn line(status: &Answer, reasons: &[String], now_ms: i64) -> String {
    crate::daemon::service::headline_of(status, reasons.iter().cloned(), now_ms).line
}

/// The view, with the reply's problems.
fn plain(status: &Answer, problems: &[&str]) -> String {
    let reasons: Vec<String> = problems
        .iter()
        .map(|problem| (*problem).to_owned())
        .collect();
    render(status, &reasons, &view(TextStyle::Plain))
}

#[test]
fn extension_versions_and_problems_are_visible_without_details() {
    let mut status = answer();
    status.extensions.insert(
        "profile".into(),
        serde_json::from_value(serde_json::json!({
            "at_ms": NOW, "installed_version":"2.0", "capture_version":"1.2",
            "version_mismatch": true,
            "problems":[{"at":"2026-03-01T10:00:00Z","text":"File delivery interrupted"}]
        }))
        .unwrap(),
    );
    let text = plain(&status, &[]);
    assert!(text.contains("Extension version mismatch · installed 2.0 · latest capture 1.2"));
    assert!(text.contains("2026-03-01 10:00 · File delivery interrupted"));
    let problem = &mut status.extensions.get_mut("profile").unwrap().problems[0];
    problem.text = format!("{} check file access", "example/".repeat(25));
    for width in [80, 120, usize::MAX] {
        let text = render(
            &status,
            &[],
            &View {
                width,
                ..view(TextStyle::Plain)
            },
        );
        let words = text.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(words.matches("check file access").count(), 1, "{text}");
        assert!(text.lines().all(|l| l.chars().count() <= width.min(120)));
    }
}

/// The embedding fill: what it is doing, what the month has cost, and each
/// model's free tokens with whether they are stated or only assumed.
#[test]
fn the_embedding_fill_shows_its_spending_and_what_it_assumes() {
    use crate::embeddings::spending::{Account, ModelAccount};
    let mut status = answer();
    let model = |name: &str, sent, free, stated, left| ModelAccount {
        model: name.into(),
        tokens_sent: sent,
        free_tokens: free,
        free_tokens_stated: stated,
        free_tokens_left: left,
        price_per_mtok: None,
    };
    status.embedding = Some(crate::protocol::status::EmbeddingFill {
        provider: "voyage".into(),
        model: "voyage-4-large".into(),
        state: "paused".into(),
        reason: Some("the embedding limit of $2.00 is reached".into()),
        spending: Some(Account {
            month: "2026-12".into(),
            spent: polylogue_model::money::Amount(2_000_000_000),
            limit: polylogue_model::money::Amount(2_000_000_000),
            models: vec![
                model("voyage-4-large", 126_000_000, 197_000_000, true, 71_000_000),
                model("voyage-4-lite", 300_000_000, 200_000_000, false, 0),
            ],
        }),
        vectors_stored: 1_350_000,
        texts_refused: 2,
        tokens_sent: 426_000_000,
        requests: 4_100,
    });
    let summary = plain(&status, &[]);
    assert!(summary.contains("embedding paused:") && summary.contains("embedding spending"));
    assert!(!summary.contains("embedding free tokens"));
    let text = render(
        &status,
        &[],
        &View {
            details: true,
            ..view(TextStyle::Plain)
        },
    );
    for line in [
        "embedding with voyage voyage-4-large: paused · 1.35M vectors stored since the start\n",
        "embedding paused: the embedding limit of $2.00 is reached\n",
        "embedding spending in 2026-12: $2.00 of the $2.00 limit, beyond the free tokens\n",
        "embedding free tokens, voyage-4-large: 71,000,000 left of 197,000,000 stated (126,000,000 sent)\n",
        "embedding free tokens, voyage-4-lite: 0 left of 200,000,000 assumed, not stated (300,000,000 sent)\n",
        "state an account's free tokens: `polylogue set embed.free_tokens.MODEL N`\n",
    ] {
        assert!(text.contains(line), "{line}\nis not in\n{text}");
    }
}

/// Caught up and idle: what can be read, what happened to every stored
/// file with the side files named by tool and kind, and the last check.
#[test]
fn caught_up_and_idle() {
    let mut status = answer();
    let mut archive = store(18_204, 1_920_000, 412_330, 3_110);
    archive.index_log.copies_stopped_short = 7;
    archive.index_log.truncations_refused = 2;
    archive.index_log.held_seconds = 3.5;
    status.store = Some(archive);
    status.files = Some(files(&[
        ("claude-code", FileState::Read, 100_000),
        ("codex", FileState::Read, 12_592),
        ("codex", FileState::Growing, 1),
        ("tool-context", FileState::Side, 34_100),
        ("pi", FileState::NoReader, 600),
        ("llm", FileState::NoReader, 98),
    ]));
    let side = |origin: &str, kind: &str, count, in_sessions| SideFiles {
        origin: origin.into(),
        kind: kind.into(),
        count,
        in_sessions,
    };
    status.side_files = vec![
        side("claude-code", "tool outputs", 18_410, 18_000),
        side("claude-code", "file history", 9_102, 9_102),
        side("claude-code", "todos and tasks", 2_215, 2_000),
        side("claude-code", "shell snapshots", 1_020, 0),
        side("claude-code", "debug logs", 493, 400),
        side("codex", "memories", 1_904, 0),
        side("codex", "attachments", 956, 900),
    ];
    status.loop_status.times_idle = 12;
    status.loop_status.last_report_at = Some(at(today(13, 58, 4)));
    status.loop_status.last_report.inputs_seen = 4_120;
    assert_eq!(
        plain(&status, &[]),
        "\
polylogue  ✓ up to date · checked 13:58, nothing new
           daemon 4479 · up 17h 35m · polylogue 0.41.0 · prices synthetic prices · /home/op/archive

ARCHIVE    18,204 sessions · 1.92M messages · 412,330 tool calls · 3,110 documents
           search ready
           index log: incomplete checkpoints 7
           index log: busy truncation attempts 2
           index log: background writes held for 3.5 s in total

FILES      147,391 stored (41.2 GiB, 8.6 GiB on disk)
           112,592 of 112,592 files parsed
           1 partly read, waiting for a trailing record
           34,100 side files, kept beside their sessions (30,402 linked to one)
           698 stored, no reader yet: pi 600 · llm 98; kept until a reader exists

SOURCES    checked 13:58:04 · 0 of 4,120 files changed

MORE       polylogue status --details
"
    );
    let full = render(
        &status,
        &[],
        &View {
            details: true,
            ..view(TextStyle::Plain)
        },
    );
    for kind in ["tool outputs 18,410", "debug logs 493", "attachments 956"] {
        assert!(full.contains(kind), "{full}");
    }
    assert_eq!(line(&status, &[], NOW), "up to date");
}

/// Catching up after a start: the stored files read newest first with how
/// far the scan has reached, session details and search filling at
/// once, each with its rate and time left; the headline takes the longest.
#[test]
fn catching_up_after_a_start() {
    let mut status = answer();
    status.uptime_seconds = 6 * 60;
    status.caught_up = false;
    status.loop_status.busy = true;
    let mut figures = store(11_980, 1_240_000, 270_114, 2_040);
    figures.last_summaries = figures.totals.take();
    figures.summaries_pending = 9_400;
    figures.search_pending = 210_000;
    status.store = Some(figures);
    status.origins = vec![polylogue_store::read::OriginSessions {
        origin: "codex".into(),
        sessions: 2_500,
        newest_active: Some(at(today(13, 50, 0))),
        ..Default::default()
    }];
    status.files = Some(files(&[
        ("claude-code", FileState::Read, 100_000),
        ("codex", FileState::Read, 12_592),
        ("codex", FileState::NotRead, 34_800),
    ]));
    let mut parsing = rated(
        stage(stages::PARSING, Unit::Files, 112_592, 147_392, 6),
        61.2,
        [600, 600],
    );
    parsing.reached = Some(at(NOW - 52 * DAY));
    let details = rated(
        stage(stages::SESSION_DETAILS, Unit::Sessions, 8_804, 18_204, 6),
        30.,
        [300, 420],
    );
    let mut search = rated(
        stage(stages::SEARCH, Unit::Texts, 1_840_000, 2_050_000, 6),
        1_400.,
        [1_500, 1_500],
    );
    search.reached = Some(at(NOW - 10 * DAY));
    status.work = vec![
        ends(
            parsing,
            Missing::files(MissingKind::FilesNotRead, "codex", 34_800),
        ),
        ends(
            details,
            Missing::counted(MissingKind::SessionDetails, 9_400, false),
        ),
        ends(
            search,
            Missing::counted(MissingKind::SearchText, 10_000, true),
        ),
    ];
    assert_eq!(
        plain(&status, &[]),
        "\
polylogue  ◐ catching up · about 25 min left
           daemon 4479 · up 6m · polylogue 0.41.0 · prices synthetic prices · /home/op/archive

NOW        parsing stored files, newest first
           ######################........  76%  112,592 of 147,392 files · 61 files/s · about 10 min left
           latest batch reached files dated 3 Oct
           34,800 codex files are stored but not parsed yet; they are being parsed now, newest first

           computing titles and counts
           ##############................  48%  8,804 of 18,204 sessions · 30 sessions/s · 5 to 7 min left
           titles and message counts of 9,400 sessions are still being computed

           filling search, newest first
           ##########################....  89%  1.84M of 2.05M texts · 1,400 texts/s · about 25 min left
           latest batch reached texts dated 14 Nov
           more than 10,000 texts are not in the search index yet, so a search can miss matches in them; search fills n…

ARCHIVE    11,980 sessions · message and tool counts pending · 2,040 documents
           last published summaries · 1.24M messages · 270,114 tool calls
           latest activity in readable sessions: 13:50:00

FILES      147,392 stored (41.2 GiB, 8.6 GiB on disk)
           112,592 of 147,392 files parsed · 34,800 pending
"
    );
    assert_eq!(line(&status, &[], NOW), "catching up · about 25 min left");
}

/// A table group recomputed after an upgrade says which and why.
#[test]
fn a_group_recomputed_after_an_upgrade() {
    let mut status = answer();
    status.caught_up = false;
    let mut details = rated(
        stage(stages::SESSION_DETAILS, Unit::Sessions, 5_640, 18_204, 5),
        18.,
        [720, 720],
    );
    details.reason = Some("their rules changed in this version".into());
    status.work = vec![ends(
        details,
        Missing::counted(MissingKind::SessionDetails, 10_000, true),
    )];
    assert_eq!(
        plain(&status, &[]),
        "\
polylogue  ◐ computing titles and counts after the upgrade · about 12 min left
           daemon 4479 · up 17h 35m · polylogue 0.41.0 · prices synthetic prices · /home/op/archive

NOW        computing titles and counts: their rules changed in this version
           #########.....................  30%  5,640 of 18,204 sessions · 18 sessions/s · about 12 min left
           titles and message counts of more than 10,000 sessions are still being computed
"
    );
}

/// Search still filling: the headline says how many texts are not
/// searchable yet.
#[test]
fn search_still_filling() {
    let mut status = answer();
    status.caught_up = false;
    let mut search = rated(
        stage(stages::SEARCH, Unit::Texts, 1_840_000, 2_050_000, 20),
        1_400.,
        [1_500, 1_500],
    );
    search.reached = Some(at(NOW - 52 * DAY));
    status.work = vec![ends(
        search,
        Missing::counted(MissingKind::SearchText, 210_000, false),
    )];
    assert_eq!(
        plain(&status, &[]),
        "\
polylogue  ◐ search is filling: 210,000 texts not searchable yet · about 25 min left
           daemon 4479 · up 17h 35m · polylogue 0.41.0 · prices synthetic prices · /home/op/archive

NOW        filling search, newest first
           ##########################....  89%  1.84M of 2.05M texts · 1,400 texts/s · about 25 min left
           latest batch reached texts dated 3 Oct
           210,000 texts are not in the search index yet, so a search can miss matches in them; search fills newest fir…
"
    );
}

/// A failing source leads the headline exactly once.
#[test]
fn a_failing_source() {
    let mut status = answer();
    let problem = "/home/op/.codex/sessions: cannot be read";
    assert_eq!(
        plain(&status, &[problem]),
        "\
polylogue  ⚠ /home/op/.codex/sessions: cannot be read
           daemon 4479 · up 17h 35m · polylogue 0.41.0 · prices synthetic prices · /home/op/archive
"
    );
    status.files = Some(files(&[("codex", FileState::Failed, 12)]));
    assert!(plain(&status, &[problem]).contains("           12 could not be parsed\n"));
}

/// A stage that has made no progress says so instead of an estimate, with
/// what it was working on; the daemon names it as a problem.
#[test]
fn a_stalled_stage() {
    let mut status = answer();
    status.caught_up = false;
    let mut parsing = rated(
        stage(stages::PARSING, Unit::Files, 60_400, 147_392, 30),
        12.,
        [7_000, 7_000],
    );
    parsing.last_progress = Some(at(NOW - 14 * MINUTE));
    parsing.subject = Some("/home/op/.codex/sessions/rollout.jsonl.zst".into());
    status.work = vec![ends(
        parsing,
        Missing::files(MissingKind::FilesNotRead, "codex", 86_992),
    )];
    assert_eq!(
        plain(&status, &["parsing stored files: no progress for 14 min"]),
        "\
polylogue  ⚠ parsing stored files: no progress for 14 min
           daemon 4479 · up 17h 35m · polylogue 0.41.0 · prices synthetic prices · /home/op/archive

NOW        parsing stored files
           ############..................  40%  60,400 of 147,392 files · no progress for 14m
           last: /home/op/.codex/sessions/rollout.jsonl.zst
           86,992 codex files are stored but not parsed yet; they are being parsed now, newest first
"
    );
}

/// Before a snapshot is read the headline says since when; the stages to
/// come of a running one are named.
#[test]
fn a_reply_without_figures_and_stages_to_come() {
    let mut status = answer();
    status.figures_from = FiguresFrom::NotReadYet {
        since: NotReadSince::Start,
    };
    status.store = None;
    let mut opening = stage(stages::OPENING, Unit::Files, 0, 0, 1);
    opening.unit = None;
    opening.total = None;
    let mut done = stage("opening the index", Unit::Files, 0, 0, 1);
    done.unit = None;
    done.total = None;
    done.ended = Some(at(NOW - 58_000));
    let mut to_come = stage("starting the writer", Unit::Files, 0, 0, 0);
    to_come.unit = None;
    to_come.total = None;
    to_come.started = None;
    opening.children = vec![done, to_come];
    status.work = vec![opening];
    assert_eq!(
        plain(&status, &[]),
        "\
polylogue  ◐ figures not read yet since the daemon started
           daemon 4479 · up 17h 35m · polylogue 0.41.0 · prices synthetic prices · /home/op/archive

NOW        opening
           ✓ opening the index    in 2s
           · starting the writer
"
    );
}

#[test]
fn numbers_and_bytes_read_as_words() {
    assert_eq!(count_words(999_999), "999,999");
    assert_eq!(count_words(1_234_567), "1.23M");
    assert_eq!(polylogue_render::size(1023), "1023 B");
    assert_eq!(polylogue_render::size(1536), "1.5 KiB");
    assert_eq!(percent(999, 1000), "99.9%");
    assert_eq!(percent(9_999, 10_000), "99.9%");
    assert_eq!(percent(1000, 1000), "100%");
    assert_eq!(rate_words(0.5, Unit::Sessions), "0.5 sessions/s");
    assert_eq!(rate_words(2_400_000., Unit::Bytes), "2.4 MB/s");
}

/// Archived text reaches the view escaped: a rule named with terminal
/// controls prints them as `\x..` sequences.
#[test]
fn archived_text_is_escaped_in_the_view() {
    let mut status = answer();
    status.notice_rules = Some(crate::protocol::status::NoticeRules::Observed {
        rules: vec![crate::protocol::status::NoticeRule {
            id: "rule-1".into(),
            held: None,
            name: "\x1b]0;title\x07\x7f".into(),
            query: "since:1d".into(),
            author: "operator".into(),
            last_fired: None,
        }],
        unusable: Vec::new(),
        held: Vec::new(),
    });
    let text = render(
        &status,
        &[],
        &View {
            details: true,
            ..view(TextStyle::Plain)
        },
    );
    assert!(
        text.contains("RULES      \\x1b]0;title\\x07\\x7f · by operator · never fired\n"),
        "{text}"
    );
}

/// Log history is available separately from current issues.
#[test]
fn recent_shows_warnings_and_points_at_the_rest() {
    let mut status = answer();
    status.recent_log = (0..7)
        .map(|n| record(today(13, n, 0), Priority::Warning, &format!("record {n}")))
        .chain([
            record(today(13, 7, 0), Priority::Notice, "importing took 3 min"),
            record(today(13, 8, 0), Priority::Info, "a stage took 1.000 s"),
        ])
        .collect();
    let brief = plain(&status, &[]);
    assert!(brief.contains("7 warning or error records · `polylogue status --log`"));
    assert!(!brief.contains("record 6"));
    let all = render(
        &status,
        &[],
        &View {
            whole_log: true,
            ..view(TextStyle::Plain)
        },
    );
    for n in 0..7 {
        assert_eq!(all.matches(&format!("record {n}")).count(), 1, "{all}");
    }
    assert!(
        all.contains("importing took 3 min") && all.contains("a stage took 1.000 s"),
        "{all}"
    );
    assert!(!all.contains("earlier in"), "{all}");
    let details = render(
        &status,
        &[],
        &View {
            details: true,
            ..view(TextStyle::Plain)
        },
    );
    assert!(
        details.contains("13:08:00  a stage took 1.000 s"),
        "{details}"
    );
    assert!(
        details.contains("READERS    claude-code 12\n           codex 7\n"),
        "{details}"
    );
}

/// On a color terminal the headline carries the state's color and the
/// running stage's name and estimate are bold.
#[test]
fn color_marks_the_state_and_the_running_stage() {
    let mut status = answer();
    status.caught_up = false;
    status.work = vec![ends(
        rated(
            stage(stages::PARSING, Unit::Files, 5, 10, 2),
            1.,
            [300, 300],
        ),
        Missing::files(MissingKind::FilesNotRead, "codex", 5),
    )];
    let text = render(&status, &[], &view(TextStyle::Ansi));
    assert!(
        text.contains("\x1b[1;33m◐ catching up · about 5 min left\x1b[0m"),
        "{text:?}"
    );
    assert!(
        text.contains("\x1b[1mparsing stored files\x1b[0m"),
        "{text:?}"
    );
    assert!(text.contains("\x1b[1mabout 5 min left\x1b[0m"), "{text:?}");
    let caught_up = render(&answer(), &[], &view(TextStyle::Ansi));
    assert!(
        caught_up.contains("\x1b[1;32m✓ up to date\x1b[0m"),
        "{caught_up:?}"
    );
}

/// A thread is listed by default only when it has made no progress for a
/// while or runs a long statement.
#[test]
fn threads_are_listed_when_worth_a_look() {
    let thread = |name: &str, since: Option<f64>| polylogue_store::activity::Thread {
        name: name.into(),
        doing: vec![polylogue_store::activity::ThreadActivity {
            what: "parsing a file".into(),
            subject: Some("/p/a.jsonl".into()),
            seconds: 30.,
        }],
        seconds_since_progress: since,
        statements: Vec::new(),
        worker: None,
    };
    let mut status = answer();
    status.threads = vec![
        thread("polylogue-writer", Some(1.)),
        thread("polylogue-loop", Some(700.)),
    ];
    let text = plain(&status, &[]);
    assert!(
        text.contains(
            "THREADS    loop  parsing a file (/p/a.jsonl)  30s · stalled, no progress for 11m\n"
        ),
        "{text}"
    );
    assert!(!text.contains("writer  parsing"), "{text}");
}

/// Work with no stage running: a count computed from stored bytes and one
/// that stopped at its bound say so, and without a time for each the headline
/// has none.
#[test]
fn work_left_with_no_stage_running() {
    let mut status = answer();
    status.caught_up = false;
    let row = |name: &str, unit, total, missing| Stage {
        name: name.to_owned(),
        unit: Some(unit),
        total: Some(total),
        missing: vec![missing],
        ..Stage::default()
    };
    let parsing = Stage {
        done: 80_000,
        estimated: true,
        per_second: Some(600.),
        left_seconds: Some([720, 1_080]),
        ..row(
            stages::PARSING,
            Unit::Messages,
            600_000,
            Missing::files(MissingKind::FilesNotRead, "codex", 34_800),
        )
    };
    let search = Stage {
        at_least: true,
        ..row(
            stages::SEARCH,
            Unit::Texts,
            10_000,
            Missing::counted(MissingKind::SearchText, 10_000, true),
        )
    };
    status.work = vec![parsing, search];
    let text = plain(&status, &[]);
    for line in [
        "polylogue  ◐ catching up · not enough yet to say how long\n",
        "parsing stored files · work this run\n",
        "  13%  80,000 of about 600,000 messages · 600 messages/s · 12 to 18 min left\n",
        "  0%  0 of more than 10,000 texts · no estimate yet\n",
    ] {
        assert!(text.contains(line), "{line}\nis not in\n{text}");
    }
}

/// The line below the headline names the build revision and how the
/// previous run ended (operations.md, how each run ended).
#[test]
fn the_headline_names_the_revision_and_how_the_previous_run_ended() {
    let mut status = answer();
    status.version.revision = Some("4c811bb7ea".into());
    status.previous_run = Some(crate::protocol::status::RunEnd::Clean);
    status.archive = None;
    assert_eq!(
        plain(&status, &[]).lines().nth(1).unwrap(),
        "           daemon 4479 · up 17h 35m · polylogue 0.41.0 (4c811bb7ea) · previous run clean · prices synthetic prices"
    );
}

/// Slow reads show with `--details`, newest first, with each stage's time.
#[test]
fn slow_reads_show_their_stage_times_with_details() {
    let mut status = answer();
    status.slow_reads = vec![crate::protocol::status::SlowRead {
        at: Some(at(today(13, 9, 0))),
        operation: "rows".into(),
        request: "0123456789abcdef".into(),
        degraded: false,
        failed: false,
        milliseconds: 1520.0,
        sqlite_steps: 42,
        stages: vec![
            crate::protocol::status::StageTime {
                stage: "page".into(),
                milliseconds: 1400.0,
            },
            crate::protocol::status::StageTime {
                stage: "send".into(),
                milliseconds: 20.5,
            },
        ],
    }];
    assert!(!plain(&status, &[]).contains("SLOW READS"));
    let details = render(
        &status,
        &[],
        &View {
            details: true,
            ..view(TextStyle::Plain)
        },
    );
    assert!(
        details.contains("SLOW READS 13:09:00 · rows (0123456789abcdef) answered in 1520.0 ms, 42 SQLite steps | page 1400.0 ms, send 20.5 ms"),
        "{details}"
    );
}

#[test]
fn memory_shows_each_component_against_its_size_and_unknown_figures_as_unknown() {
    let mut status = answer();
    status.memory = Some(crate::protocol::status::Memory {
        components: vec![
            polylogue_store::memory::Component {
                name: "index writer page cache".into(),
                limit_bytes: Some(64 << 20),
                used_bytes: Some(48 << 20),
            },
            polylogue_store::memory::Component {
                name: "summary work in flight".into(),
                limit_bytes: Some(256 << 20),
                used_bytes: None,
            },
        ],
        process: polylogue_engine::resources::ProcessMemory {
            anonymous_bytes: Some(3 << 30),
            file_bytes: Some(512 << 20),
            swap_bytes: None,
            peak_resident_bytes: Some(5 << 30),
            cgroup: Some(polylogue_engine::resources::CgroupMemory {
                high_events: Some(4),
                max_events: Some(0),
                oom_events: Some(0),
                oom_kill_events: Some(0),
                pressure_some_avg10: Some(1.25),
                pressure_full_avg10: None,
            }),
        },
    });
    let details = render(
        &status,
        &[],
        &View {
            details: true,
            ..view(TextStyle::Plain)
        },
    );
    for line in [
        "index writer page cache · 48.0 MiB of 64.0 MiB",
        "summary work in flight · 256.0 MiB",
        "process · 3.0 GiB anonymous · 512.0 MiB file · unknown swap · 5.0 GiB peak resident",
        "cgroup · 4 high · 0 max · 0 oom · 0 oom kills · pressure 1.25% some, unknown full (10 s)",
    ] {
        assert!(details.contains(line), "{line} in {details}");
    }
}

/// `--details` shows the daemon process since it started: its CPU,
/// the stages' seconds, CPU per kind of thread and the index writer's work.
#[test]
fn details_show_the_process_counters() {
    use polylogue_store::timing::{ProcessCounters, ThreadKind};
    let thread = |kind: &str, started: u64, cpu: f64| ThreadKind {
        kind: kind.into(),
        started,
        running: started,
        seconds: 600.,
        cpu_seconds: Some(cpu),
        run_queue_seconds: None,
    };
    let mut status = answer();
    status.counters = Some(crate::protocol::status::Counters {
        process: ProcessCounters {
            stage_seconds: [("parse".to_owned(), 22.4), ("summarize".to_owned(), 0.)]
                .into_iter()
                .collect(),
            threads: vec![
                thread("polylogue-parse", 12, 4.76),
                thread("polylogue-writer", 1, 23.6),
            ],
            cpu_seconds: Some(40.),
            oldest_read: Some(polylogue_store::timing::OldestRead {
                thread: "polylogue-parse-3".into(),
                seconds: 61.,
            }),
            index_log_bytes: Some(3 << 29),
        },
        writer: polylogue_store::writer::WriterFacts {
            messages: 7,
            statements: 210,
            vm_steps: 20_797,
            pages_written: 14,
            ..Default::default()
        },
    });
    let mut wide = view(TextStyle::Plain);
    wide.width = 200;
    wide.details = true;
    let text = render(&status, &[], &wide);
    for expected in [
        "COUNTERS   process CPU 40 s",
        "           index log 1.5 GiB · oldest read open 61 s on polylogue-parse-3",
        "           stages parse 22 s",
        "           thread CPU writer 24 s · parse ×12 4.8 s",
        "           index writer 7 messages, 210 statements (30.0 per message), 20797 VM steps (2971 per message), 14 pages written (2.00 per message)",
    ] {
        assert!(text.contains(expected), "{expected}\nin\n{text}");
    }
    let at =
        |before_ms: i64| polylogue_model::Timestamp::from_unix_ms(wide.now_ms - before_ms).unwrap();
    status.loop_status.parse_wait = Some(polylogue_engine::ParseWait {
        reason: "backlog".into(),
        since: at(240_000),
    });
    status.loop_status.since_start.max_parse_wait_ms = Some(120_000);
    status.loop_status.since_start.max_parse_wait_reason = Some("reader".into());
    let waits = render(&status, &[], &wide);
    assert!(
        waits.contains("longest completed parse wait 2m (reader)"),
        "{waits}"
    );
    let expected = "longest wait to be parsed 4m so far (backlog)";
    assert!(waits.contains(expected), "{expected}\nin\n{waits}");
    status.counters.as_mut().unwrap().writer.messages = 0;
    let replay = render(&status, &[], &wide);
    assert!(
        replay
            .contains("index writer 0 messages, 210 statements, 20797 VM steps, 14 pages written")
    );
    assert!(!replay.contains("per message"));
    status.counters = None;
    assert!(!render(&status, &[], &wide).contains("COUNTERS"));
}

#[test]
fn historical_drive_gaps_are_visible_even_without_a_local_walk() {
    use crate::protocol::status::{DriveRevisions, SourceCoverage, SourceWalks};
    let mut status = answer();
    status.sources = Some(SourceCoverage {
        watching: true,
        walks: SourceWalks::NotObserved,
        drive_authorization_needed: false,
        drive_revisions: DriveRevisions::Observed { undownloadable: 2 },
    });
    let text = plain(&status, &[]);
    assert_eq!(
        text.matches("Drive declined to serve 2 historical AI Studio prompt revisions")
            .count(),
        1
    );
    assert!(!text.contains("PROBLEMS"));
    status.sources.as_mut().unwrap().drive_revisions =
        DriveRevisions::Observed { undownloadable: 0 };
    assert!(!plain(&status, &[]).contains("Drive declined"));
}

#[test]
fn walk_totals_survive_compaction_and_a_reported_root_error_appears_once() {
    use crate::protocol::status::{DriveRevisions, SourceCoverage};
    let mut status = answer();
    let failure = "source root /sample: permission denied";
    let root = |path, state, error, declined, unrecognized| {
        serde_json::json!({
            "path":path,"status":state,"error":error,"collected":0,"ignored":0,
            "declined":declined,"unrecognized":unrecognized,"unreadable":0
        })
    };
    status.sources = Some(SourceCoverage {
        watching: true,
        walks: serde_json::from_value(serde_json::json!({
            "state":"observed",
            "machines":[{"machine":"example","observed_at":"2026-03-01T10:00:00Z",
                "roots":[root("/sample","unavailable",Some(failure),0,0),
                         root("/other","accessible",Some("watch limit reached"),2,3),
                         root("/quiet","accessible",None,5,8)]}]
        }))
        .unwrap(),
        drive_authorization_needed: false,
        drive_revisions: DriveRevisions::NotObserved,
    });
    for width in [80, 120, usize::MAX] {
        let text = render(
            &status,
            &[failure.to_owned()],
            &View {
                width,
                ..view(TextStyle::Plain)
            },
        );
        assert!(
            text.contains("3 watched roots · 7 declined · 11 unrecognized"),
            "{text}"
        );
        assert_eq!(text.matches("permission denied").count(), 1);
        assert!(text.contains("watch limit reached"));
        assert!(!text.contains("/quiet"));
        assert!(text.contains("status --details"));
    }
    assert!(plain(&status, &[]).contains("permission denied"));
}

#[test]
fn status_separates_file_observations_from_indexed_activity() {
    use crate::protocol::status::{DriveRevisions, SourceCoverage, SourceWalks};
    let mut status = answer();
    status.sources = Some(SourceCoverage {
        watching: true,
        walks: SourceWalks::NotObserved,
        drive_authorization_needed: false,
        drive_revisions: DriveRevisions::NotObserved,
    });
    status.origins.push(polylogue_store::read::OriginSessions {
        origin: "claude-code".into(),
        state: "quiet".into(),
        ..Default::default()
    });
    status.origins.push(polylogue_store::read::OriginSessions {
        origin: "codex".into(),
        sessions: 1,
        newest_active: Some(at(today(13, 50, 2))),
        newest: Some(at(today(13, 59, 0))),
        state: "capturing".into(),
        ..Default::default()
    });
    status.files = Some(files(&[
        ("codex", FileState::NewLines, 3),
        ("claude-code", FileState::Growing, 1),
    ]));
    for n in 1..=20 {
        status.origins.push(polylogue_store::read::OriginSessions {
            origin: format!("settled-{n}"),
            state: "quiet".into(),
            ..Default::default()
        });
    }
    status.origins.push(polylogue_store::read::OriginSessions {
        origin: "unavailable-origin".into(),
        reason: Some("incomplete".into()),
        state: "degraded".into(),
        ..Default::default()
    });
    let text = plain(&status, &[]);
    assert!(!text.contains("settled-"));
    let details = render(
        &status,
        &[],
        &View {
            details: true,
            ..view(TextStyle::Plain)
        },
    );
    assert_eq!(details.matches("settled-").count(), 20);
    for expected in [
        "23 origins",
        "unavailable-origin · degraded (incomplete)",
        "polylogue status --details",
        "codex · capturing · observed 13:59:00 · indexed activity 13:50:02",
        "3 pending new lines",
        "claude-code · quiet · observed unknown · indexed activity unknown",
        "1 partial",
        "No source walk recorded",
    ] {
        assert!(text.contains(expected), "{expected} in {text}");
    }
}

#[test]
fn the_reason_survives_narrow_and_redirected_status_once() {
    let mut status = answer();
    let reason = format!(
        "embedding stopped: {} startup credential unavailable",
        "path/".repeat(34)
    );
    status.embedding = Some(crate::protocol::status::EmbeddingFill {
        provider: "example".into(),
        model: "vector".into(),
        state: "stopped".into(),
        reason: Some(reason.strip_prefix("embedding stopped: ").unwrap().into()),
        spending: None,
        vectors_stored: 0,
        texts_refused: 0,
        tokens_sent: 0,
        requests: 0,
    });
    status.prices.unpriced_models = (1..=12)
        .map(|count| polylogue_store::measure::UnpricedModel {
            model: format!("example-{count:02}"),
            reason: polylogue_model::price::Unpriced::UnknownModel,
            count,
            newest_at: None,
        })
        .collect();
    let reasons = [reason, "capture unavailable".into()];
    for width in [80, 120, usize::MAX] {
        let text = render(
            &status,
            &reasons,
            &View {
                width,
                ..view(TextStyle::Plain)
            },
        );
        assert!(
            text.lines().all(|l| l.chars().count() <= width.min(120)),
            "{text}"
        );
        let words = text.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(
            words.matches("startup credential unavailable").count(),
            1,
            "{text}"
        );
        assert_eq!(words.matches("capture unavailable").count(), 1);
        assert!(
            text.contains("78 responses")
                && text.contains("example-12")
                && !text.contains("example-09"),
            "{text}"
        );
        assert_eq!(text.matches("--details").count(), 1);
    }
    let full = render(
        &status,
        &reasons,
        &View {
            details: true,
            ..view(TextStyle::Plain)
        },
    );
    assert!(full.contains("example-01"));
}

#[test]
fn unavailable_measurements_have_one_owner() {
    let mut status = answer();
    status.totals_error = Some("missing totals".into());
    status.vectors_error = Some("missing vectors".into());
    status.notices = Some(Notices::Unavailable {
        error: "missing notices".into(),
    });
    status.running = Some(RunningSessions::Unavailable {
        error: "missing sessions".into(),
    });
    let problems = [
        "archive totals: missing totals",
        "vector counts: missing vectors",
        "notices: missing notices",
        "running sessions: missing sessions",
    ]
    .map(String::from);
    for details in [false, true] {
        let text = render(
            &status,
            &problems,
            &View {
                details,
                ..view(TextStyle::Plain)
            },
        );
        for problem in &problems {
            let (_, reason) = problem.split_once(": ").unwrap();
            assert_eq!(text.matches(reason).count(), 1, "{text}");
        }
    }
}

#[test]
fn terminal_home_keeps_actions_and_problem_states_distinct() {
    use crate::cli::home::render;
    use crate::protocol::status::{DriveRevisions, SourceCoverage, SourceWalks};
    use crate::test_daemon::{self, Call};
    use serde_json::json;
    let daemon = test_daemon::start("Review the parser");
    let result = Call::new("rows", json!({"selection":"sessions"})).answer(&daemon.daemon);
    let crate::protocol::line::LineAnswer::Listing(list) =
        crate::cli::run_line::decoded(&result).unwrap()
    else {
        panic!("expected sessions")
    };
    let mut rows = list.into_rows().unwrap();
    rows.rows[0].insert("title".into(), json!("Review parser\n\u{1b}hidden"));
    let mut status = answer();
    status.sources = Some(SourceCoverage {
        watching: false,
        walks: SourceWalks::NotObserved,
        drive_authorization_needed: false,
        drive_revisions: DriveRevisions::NotObserved,
    });
    for width in [40, 80, 120] {
        let home = render(&status, Ok(&rows), width, NOW);
        assert!(
            home.contains("Live capture off")
                && home.contains("Review")
                && home.contains("@1 read"),
            "{home}"
        );
        assert!(!home.contains('\u{1b}'));
        assert!(
            home.lines().count() <= 20
                && home
                    .lines()
                    .all(|l| polylogue_render::cut(l, width, false) == l),
            "{home}"
        );
    }
    rows.rows.clear();
    rows.references = None;
    status.store = Some(store(1, 1, 0, 0));
    let filtered = render(&status, Ok(&rows), 80, NOW);
    assert!(
        filtered.contains("No results for Recent")
            && !filtered.contains("help import")
            && !filtered.contains("@1 read")
    );
    status.store = Some(store(0, 0, 0, 0));
    let empty = render(&status, Ok(&rows), 80, NOW);
    assert!(
        empty.contains("No visible conversations")
            && empty.contains("help import")
            && !empty.contains("@1 read"),
        "{empty}"
    );
    status.caught_up = false;
    status.headline = crate::daemon::service::headline_of(&status, [], NOW);
    let filling = render(&status, Ok(&rows), 80, NOW);
    assert!(
        filling.contains("indexing") && !filling.contains("help import"),
        "{filling}"
    );
    let sources = status.sources.as_mut().unwrap();
    sources.watching = true;
    sources.walks=serde_json::from_value(json!({
        "state":"observed","machines":[{"machine":"example","observed_at":"2026-03-01T10:00:00Z",
            "roots":[{"path":"/broken","status":"unavailable","collected":0,"ignored":0,"declined":0,"unrecognized":0,"unreadable":0}]}]
    })).unwrap();
    status.writes_held = Some("check archive".into());
    status.running = Some(RunningSessions::Measured {
        waiting: 1,
        sessions: vec![polylogue_store::RunningSession {
            session: "codex:decision".into(),
            state: polylogue_model::live::LiveState::Waiting,
            since: Some(NOW - MINUTE),
            waiting_on: Some(polylogue_model::live::WaitingOn::Permission),
            stall: None,
            open_tool: None,
            task: None,
            edited_files: None,
            cwd: None,
        }],
    });
    let fault = format!("/{}: permission denied", "資料/".repeat(34));
    status.headline = crate::daemon::service::headline_of(&status, [fault], NOW);
    for width in [40, 80, 120] {
        let home = render(&status, Err("deadline"), width, NOW);
        assert_eq!(
            home.split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .matches("permission denied")
                .count(),
            1,
            "{home}"
        );
        assert!(
            home.lines()
                .all(|l| polylogue_render::cut(l, width, false) == l),
            "{home}"
        );
    }
    let home = render(&status, Err("deadline"), 80, NOW);
    for text in [
        "Source unavailable · /broken",
        "Write restriction · check archive",
        "help accept-writes",
        "Needs permission",
        "waiting pick read",
        "unavailable · deadline",
        "status --details",
    ] {
        assert!(home.contains(text), "{text}: {home}");
    }
    assert!(!home.contains("No visible conversations") && !home.contains("@1 read"));
}
