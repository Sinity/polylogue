//! What resolving one session's root takes as the archive's graph grows
//! (docs/testing.md). The expected graph is walked over the generator's own
//! list of parents.
use super::*;
use polylogue_growth::{Control, Fails, Family, Growth, INSTRUCTIONS, Work};

const STEPS: &str = "sqlite_steps";
/// Sessions of one family, whose shape repeats.
const FAMILY: u64 = 10;

/// The parents each session of a family states, by its place in it: a chain
/// of five, a fork of its second, one whose parent the archive lacks, one
/// with two parents, and a fork of that one.
fn parents(n: u64) -> Vec<(LinkKind, String)> {
    let base = n - n % FAMILY;
    let at = |place: u64| format!("test:{}", base + place);
    match n % FAMILY {
        0 => vec![],
        place @ 1..=5 => vec![(LinkKind::Continuation, at(place - 1))],
        6 => vec![(LinkKind::Fork, at(2))],
        7 => vec![(LinkKind::Resume, format!("test:absent-{n}"))],
        8 => vec![(LinkKind::Spawn, at(1)), (LinkKind::Fork, at(3))],
        _ => vec![(LinkKind::Fork, at(8))],
    }
}

fn id(name: &str) -> SessionId {
    SessionId::parse(name).unwrap()
}

/// The answer, following the stated parents one by one.
fn expected(n: u64) -> SessionLineage {
    let unresolved = |issue, root_pending| SessionLineage {
        root: None,
        depth: None,
        root_pending,
        issue: Some(issue),
    };
    let (mut at, mut depth) = (n, 0);
    loop {
        let child = id(&format!("test:{at}"));
        match &parents(at)[..] {
            [] => return rooted(&format!("test:{at}"), depth),
            [(_, parent)] => {
                let Ok(next) = parent["test:".len()..].parse() else {
                    let parent = id(parent);
                    return unresolved(LineageIssue::MissingParent { child, parent }, true);
                };
                (at, depth) = (next, depth + 1);
            }
            several => {
                let parents = several.iter().map(|(_, parent)| id(parent)).collect();
                return unresolved(LineageIssue::ConflictingParents { child, parents }, false);
            }
        }
    }
}

fn archive(sessions: u64) -> WriterArchive {
    let mut f = WriterArchive::new();
    let output = Output {
        sessions: (0..sessions)
            .map(|n| session(&format!("test:{n}")))
            .collect(),
        links: (0..sessions)
            .flat_map(|n| {
                let child = format!("test:{n}");
                parents(n)
                    .into_iter()
                    .map(move |(kind, parent)| link(kind, &parent, &child))
            })
            .collect(),
        ..Output::default()
    };
    f.write_output("input-graph", "claude-code", "/p/graph", output, 1);
    f
}

/// Resolves each session of the last family with `resolve`, which counts
/// what it does on the connection.
fn resolve_last(
    size: u64,
    work: &mut Work,
    resolve: impl Fn(&Connection, SessionPk) -> SessionLineage,
) {
    let f = archive(size);
    let conn = db(&f);
    for n in size - FAMILY..size {
        let pk: SessionPk = conn
            .query_row(
                "SELECT pk FROM session WHERE id=?1",
                [format!("test:{n}")],
                |r| r.get(0),
            )
            .unwrap();
        let (found, steps) =
            work.measure(|| crate::fixture::steps(&conn, |conn| resolve(conn, pk)));
        work.count(STEPS, steps);
        work.answer(&found, &expected(n));
    }
}

fn compute(conn: &Connection, pk: SessionPk) -> SessionLineage {
    compute_lineage(conn, pk).unwrap().unwrap()
}

#[test]
fn resolving_one_session_among_many() {
    let family = Family {
        name: "lineage.root",
        size: "sessions in the archive",
        costs: &[(STEPS, Growth::Constant)],
    };
    family.check(
        |size, work| resolve_last(size, work, compute),
        &[
            Control {
                name: "reads every link for one session",
                fails: Fails::Grows(STEPS),
                run: &|size, work| {
                    resolve_last(size, work, |conn, pk| {
                        let mut all = conn
                            .prepare("SELECT parent_id, child_id FROM session_link")
                            .unwrap();
                        let links = all.query_map([], |r| r.get::<_, String>(0)).unwrap();
                        assert!(links.count() > 0);
                        compute(conn, pk)
                    });
                },
            },
            Control {
                name: "takes the first of two parents",
                fails: Fails::Answers,
                run: &|size, work| {
                    resolve_last(size, work, |conn, pk| {
                        let found = compute(conn, pk);
                        match &found.issue {
                            Some(LineageIssue::ConflictingParents { parents, .. }) => {
                                rooted(&parents[0].to_string(), 1)
                            }
                            _ => found,
                        }
                    });
                },
            },
        ],
    );
}

/// Statements of one spawn: `size` calls, each stated alike by two inputs,
/// the later first, and one statement of where the child branched off.
fn spawn_statements(size: u64) -> Vec<LinkStatement> {
    let statement = |point: Option<&str>, call: Option<String>, input_pk| LinkStatement {
        branch_point: point.map(str::to_owned),
        spawning_call: call,
        copies_prefix: input_pk == 1,
        evidence: format!("evidence-{input_pk}"),
        source_chain: 1,
        input_pk,
    };
    let mut statements = Vec::new();
    for input in [3, 2] {
        for n in 0..size {
            statements.push(statement(None, Some(format!("call-{n:06}")), input));
        }
    }
    statements.push(statement(Some("test:point"), None, 1));
    statements
}

/// One relation for each call, however often it is stated: it takes its
/// input from the first statement and its evidence from the least.
fn spawn_relations(size: u64) -> Vec<Relation> {
    (0..size)
        .map(|n| Relation {
            branch_point: Some("test:point".into()),
            spawning_call: Some(format!("call-{n:06}")),
            copies_prefix: true,
            evidence: "evidence-1".into(),
            source_chain: 1,
            input_pk: 3,
        })
        .collect()
}

#[test]
fn merging_the_statements_of_one_relation() {
    let family = Family {
        name: "lineage.merge",
        size: "calls, each stated twice",
        costs: &[(INSTRUCTIONS, Growth::Linear)],
    };
    family.check(
        |size, work| {
            let statements = spawn_statements(size);
            let found = work.measure(|| relations(&statements));
            work.answer(&found, &spawn_relations(size));
        },
        &[
            Control {
                name: "compares each statement with those before it",
                fails: Fails::Grows(INSTRUCTIONS),
                run: &|size, work| {
                    let statements = spawn_statements(size);
                    let found = work.measure(|| {
                        let again = (0..statements.len()).filter(|&at| {
                            let call = &statements[at].spawning_call;
                            statements[..at].iter().any(|s| s.spawning_call == *call)
                        });
                        std::hint::black_box(again.count());
                        relations(&statements)
                    });
                    work.answer(&found, &spawn_relations(size));
                },
            },
            Control {
                name: "keeps both statements of a call",
                fails: Fails::Answers,
                run: &|size, work| {
                    let statements = spawn_statements(size);
                    let mut found = work.measure(|| relations(&statements));
                    found.extend(relations(&statements));
                    work.answer(&found, &spawn_relations(size));
                },
            },
        ],
    );
}
