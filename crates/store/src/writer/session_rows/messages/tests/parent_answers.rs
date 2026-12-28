//! Whether a session states a message's parent, asked for many sessions with
//! what the first ones read kept, is what each question alone answers.
use super::super::*;
use crate::fixture::writer::{WriterArchive, message_in, sid};
use polylogue_model::{MessageRow, Output, Role, Session};
use proptest::prelude::*;

const SESSIONS: [&str; 4] = ["a", "b", "c", "d"];

/// How a message is named: by the provider, or after the session it was
/// first said in, which a copy's name follows.
#[derive(Debug, Clone, Copy)]
enum Name {
    Native,
    Content(usize),
    Scoped(usize),
}

impl Name {
    /// The ID and its kind as `session` states it. A name carries only its
    /// own session: in a fork's file it is an ID like any other.
    fn of(self, turn: usize, session: usize) -> (String, IdKind) {
        let (id, owner, kind) = match self {
            Self::Native => return (format!("claude-code:m{turn}"), IdKind::Native),
            Self::Content(owner) => (
                format!("claude-code:{}~{turn}", SESSIONS[owner]),
                owner,
                IdKind::Content,
            ),
            Self::Scoped(owner) => (
                format!("claude-code:1:{}#{turn}", SESSIONS[owner]),
                owner,
                IdKind::Scoped,
            ),
        };
        (
            id,
            if owner == session {
                kind
            } else {
                IdKind::Native
            },
        )
    }
}

/// One file: its session, the session it records as its copy, and the
/// turns it states, each with the parent it names. A parent need not be
/// stated anywhere.
#[derive(Debug, Clone)]
struct File {
    session: usize,
    copy: Option<usize>,
    turns: Vec<(Name, Option<Name>)>,
}

fn file(session: usize, copy: Option<usize>, turns: &[(Name, Option<Name>)]) -> File {
    File {
        session,
        copy,
        turns: turns.to_vec(),
    }
}

fn write(w: &mut WriterArchive, input: &str, file: &File) {
    let mut session = Session::new(sid(SESSIONS[file.session]), SessionKind::Main);
    session.aliases = file
        .copy
        .filter(|copy| *copy != file.session)
        .map(|copy| sid(SESSIONS[copy]))
        .into_iter()
        .collect();
    let messages = file
        .turns
        .iter()
        .enumerate()
        .map(|(turn, (name, parent))| {
            let (id, id_kind) = name.of(turn, file.session);
            let mut message = message_in(
                &format!("claude-code:{}", SESSIONS[file.session]),
                &id,
                Role::User,
                1000 * (turn as i64 + 1),
                vec![Block::Text {
                    text: format!("turn {turn}"),
                }],
            );
            message.parent = parent
                .filter(|_| turn > 0)
                .map(|name| MessageId::parse(&name.of(turn - 1, file.session).0).unwrap());
            MessageRow {
                offset: turn as u64,
                end: turn as u64 + 1,
                id_kind,
                page_text: false,
                response: None,
                message,
                attributes: Default::default(),
            }
        })
        .collect::<Vec<_>>();
    let records = messages.len() as u64;
    w.write_output(
        input,
        "claude-code",
        &format!("/p/{input}"),
        Output {
            sessions: vec![session],
            messages,
            ..Default::default()
        },
        records,
    );
}

/// The question asked alone: one search for each name and stated session.
fn asked_alone(tx: &Connection, session: &str, id: &str) -> bool {
    let mut ids = Identities::new(tx);
    let shown = ids.named_in(session, id).unwrap();
    for name in ids.stated_messages(&shown).unwrap() {
        if ids.named_in(session, &name).unwrap() != shown {
            continue;
        }
        for stated in ids.stated(session).unwrap() {
            if tx
                .exists(
                    "SELECT EXISTS(SELECT 1 FROM message_parse
                      WHERE message_id=?1 AND session_id=?2)",
                    params![name, stated],
                )
                .unwrap()
            {
                return true;
            }
        }
    }
    false
}

/// Every answer about `turns` turns, asked with what earlier questions read
/// kept, forwards and backwards, and compared with the question alone.
fn answers(w: &WriterArchive, turns: usize) -> BTreeMap<(String, String), bool> {
    let tx = Connection::open(w.archive.index_db()).unwrap();
    let names = std::iter::once(Name::Native)
        .chain((0..SESSIONS.len()).flat_map(|owner| [Name::Content(owner), Name::Scoped(owner)]));
    let mut asked: Vec<_> = names
        .flat_map(|name| (0..turns).map(move |turn| name.of(turn, 0).0))
        .flat_map(|id| SESSIONS.map(|session| (format!("claude-code:{session}"), id.clone())))
        .collect();
    let mut found = BTreeMap::new();
    for _ in 0..2 {
        let mut ids = Identities::new(&tx);
        let mut stating = HashMap::new();
        for (session, id) in &asked {
            let answer = parent_is_stated(&tx, &mut ids, &mut stating, session, id).unwrap();
            assert_eq!(
                answer,
                asked_alone(&tx, session, id),
                "{id} asked in {session}"
            );
            found.insert((session.clone(), id.clone()), answer);
        }
        asked.reverse();
    }
    found
}

#[test]
fn forks_copies_and_missing_parents_are_answered_as_they_stand() {
    let own = |owner| (Name::Content(owner), Some(Name::Content(owner)));
    let mut w = WriterArchive::new();
    // `b` is a fork of `a`: a session of its own that states the same turns.
    write(
        &mut w,
        "a",
        &file(0, None, &[(Name::Native, None), (Name::Native, None)]),
    );
    write(
        &mut w,
        "b",
        &file(1, None, &[(Name::Native, None), (Name::Native, None)]),
    );
    write(&mut w, "c", &file(2, None, &[own(2), own(2)]));
    let asked = |w: &WriterArchive, session: &str, id: &str| {
        answers(w, 3)[&(
            format!("claude-code:{session}"),
            format!("claude-code:{id}"),
        )]
    };
    for (session, id, stated) in [
        ("a", "m0", true),
        ("b", "m0", true),
        ("c", "m0", false),
        ("a", "m2", false),
        ("c", "c~0", true),
        ("d", "d~0", false),
        ("d", "c~0", false),
    ] {
        assert_eq!(asked(&w, session, id), stated, "{id} in {session}");
    }
    // `d` records `c` as its copy: what `c` states, `d` states too, by either name.
    write(&mut w, "d", &file(3, Some(2), &[]));
    assert!(asked(&w, "d", "d~0"));
    assert!(asked(&w, "d", "c~0"));
    assert!(!asked(&w, "d", "d~2"));
    assert!(!asked(&w, "a", "c~0"));
}

fn name() -> impl Strategy<Value = Name> {
    prop_oneof![
        Just(Name::Native),
        (0..SESSIONS.len()).prop_map(Name::Content),
        (0..SESSIONS.len()).prop_map(Name::Scoped),
    ]
}

fn files() -> impl Strategy<Value = Vec<File>> {
    let turns = proptest::collection::vec((name(), proptest::option::of(name())), 0..=3);
    let file = (
        0..SESSIONS.len(),
        proptest::option::of(0..SESSIONS.len()),
        turns,
    )
        .prop_map(|(session, copy, turns)| File {
            session,
            copy,
            turns,
        });
    proptest::collection::vec(file, 1..=6)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Forks, resumed sessions, contested copies and parents nobody states,
    /// after every file, in two orders of arrival. The final answers do not
    /// depend on the order.
    #[test]
    fn kept_sessions_answer_as_each_question_alone(
        (files, other) in files().prop_flat_map(|files| {
            let order = (0..files.len()).collect::<Vec<_>>();
            (Just(files), Just(order).prop_shuffle())
        }),
    ) {
        let arrive = |order: &[usize]| {
            let mut w = WriterArchive::new();
            let mut last = BTreeMap::new();
            for &n in order {
                write(&mut w, &format!("file-{n}"), &files[n]);
                last = answers(&w, 4);
            }
            last
        };
        let given: Vec<_> = (0..files.len()).collect();
        prop_assert_eq!(arrive(&given), arrive(&other));
    }
}
