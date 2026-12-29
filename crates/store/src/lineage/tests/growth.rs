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

/// Resolves the last of `size` sessions, each of which continues the one
/// before it.
fn resolve_deep(
    size: u64,
    work: &mut Work,
    resolve: impl Fn(&Connection, SessionPk) -> SessionLineage,
) {
    let mut f = WriterArchive::new();
    let name = |n: u64| format!("test:{n}");
    let output = Output {
        sessions: (0..size).map(|n| session(&name(n))).collect(),
        links: (1..size)
            .map(|n| link(LinkKind::Continuation, &name(n - 1), &name(n)))
            .collect(),
        ..Output::default()
    };
    f.write_output("input-chain", "claude-code", "/p/chain", output, 1);
    let conn = db(&f);
    let last = "SELECT pk FROM session WHERE id=?1";
    let pk: SessionPk = conn
        .query_row(last, [name(size - 1)], |r| r.get(0))
        .unwrap();
    let (found, steps) = work.measure(|| crate::fixture::steps(&conn, |conn| resolve(conn, pk)));
    work.count(STEPS, steps);
    work.answer(&found, &rooted(&name(0), size - 1));
}

#[test]
fn resolving_a_session_with_many_ancestors() {
    // Each step also copies the path walked so far, to find a cycle. Steps
    // do not count those bytes, which grow with the square of the depth.
    let family = Family {
        name: "lineage.depth",
        size: "sessions from the root to the one resolved",
        costs: &[(STEPS, Growth::Linear)],
    };
    family.check(
        |size, work| resolve_deep(size, work, compute),
        &[
            Control {
                name: "resolves each ancestor too",
                fails: Fails::Grows(STEPS),
                run: &|size, work| {
                    resolve_deep(size, work, |conn, pk| {
                        let mut all = conn.prepare("SELECT pk FROM session").unwrap();
                        let each = all.query_map([], |r| r.get::<_, SessionPk>(0)).unwrap();
                        for ancestor in each {
                            compute(conn, ancestor.unwrap());
                        }
                        compute(conn, pk)
                    });
                },
            },
            Control {
                name: "does not count the root",
                fails: Fails::Answers,
                run: &|size, work| {
                    resolve_deep(size, work, |conn, pk| {
                        let mut found = compute(conn, pk);
                        found.depth = found.depth.map(|depth| depth - 1);
                        found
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

const CONFLICTS: Family<'_> = Family {
    name: "lineage.conflicts",
    size: "pairs of a branch point and a call",
    costs: &[(INSTRUCTIONS, Growth::Linear)],
};

/// Statements of `size` pairs of a branch point and a call, by input. Input
/// 1 states whole pairs, inputs 2 and 3 only the call or only the point of
/// each, and input 4 points nobody gives a call for.
fn conflicting_statements(size: u64) -> Vec<LinkStatement> {
    let mut statements = Vec::new();
    for n in 0..size {
        let point = || Some(format!("test:point-{n:06}"));
        let call = || Some(format!("call-{n:06}"));
        for (input_pk, branch_point, spawning_call) in [
            (4, Some(format!("test:lone-{n:06}")), None),
            (3, point(), None),
            (2, None, call()),
            (1, point(), call()),
        ] {
            statements.push(LinkStatement {
                branch_point,
                spawning_call,
                copies_prefix: input_pk == 1,
                evidence: format!("evidence-{input_pk}"),
                source_chain: 1,
                input_pk,
            });
        }
    }
    statements
}

/// What they give: with the whole pairs, a relation for each pair and each
/// lone point. Without them nothing says which point and call belong
/// together, so each stands by itself.
fn conflicting_relations(size: u64, whole_pairs: bool) -> Vec<Relation> {
    let of = |point: Option<&'static str>, call: bool, input_pk| {
        (0..size).map(move |n| Relation {
            branch_point: point.map(|name| format!("test:{name}-{n:06}")),
            spawning_call: call.then(|| format!("call-{n:06}")),
            copies_prefix: whole_pairs,
            evidence: format!("evidence-{}", if whole_pairs { 1 } else { 2 }),
            source_chain: 1,
            input_pk,
        })
    };
    let calls = of(None, true, 2).take(if whole_pairs { 0 } else { size as usize });
    calls
        .chain(of(Some("lone"), false, 4))
        .chain(of(Some("point"), whole_pairs, 3))
        .collect()
}

/// Merges all statements, then those left when input 1 is retracted.
fn merge_and_retract(
    size: u64,
    work: &mut Work,
    merge: impl Fn(&[LinkStatement]) -> Vec<Relation>,
) {
    let mut statements = conflicting_statements(size);
    let found = work.measure(|| merge(&statements));
    work.answer(&found, &conflicting_relations(size, true));
    statements.retain(|statement| statement.input_pk != 1);
    let found = work.measure(|| merge(&statements));
    work.answer(&found, &conflicting_relations(size, false));
}

/// Families that only the instructions can judge (docs/testing.md).
mod by_instructions {
    use super::*;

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

    #[test]
    fn merging_statements_that_conflict() {
        CONFLICTS.check(
            |size, work| merge_and_retract(size, work, relations),
            &[
                Control {
                    name: "looks for what completes a statement among all of them",
                    fails: Fails::Grows(INSTRUCTIONS),
                    run: &|size, work| {
                        merge_and_retract(size, work, |statements| {
                            let completed = statements.iter().filter(|part| {
                                statements.iter().any(|whole| {
                                    whole.spawning_call.is_some()
                                        && whole.branch_point == part.branch_point
                                })
                            });
                            std::hint::black_box(completed.count());
                            relations(statements)
                        });
                    },
                },
                Control {
                    name: "keeps a statement that another completes",
                    fails: Fails::Answers,
                    run: &|size, work| {
                        merge_and_retract(size, work, |statements| {
                            let mut found = relations(statements);
                            let partial = statements.iter().filter(|s| s.input_pk == 3);
                            found.extend(partial.map(|s| Relation {
                                branch_point: s.branch_point.clone(),
                                spawning_call: None,
                                copies_prefix: s.copies_prefix,
                                evidence: s.evidence.clone(),
                                source_chain: s.source_chain,
                                input_pk: s.input_pk,
                            }));
                            found
                        });
                    },
                },
            ],
        );
    }
}

#[test]
fn resolving_a_member_among_many_aliases() {
    use polylogue_model::annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink};
    use polylogue_model::{Reference, user::UserWrite};
    let run = |size: u64, work: &mut Work, passes, wrong: bool| {
        let mut w = WriterArchive::new();
        w.write("a", vec![]);
        w.write("b", vec![]);
        let alias = |n| format!("reviewer{n}");
        let annotations = (0..size)
            .map(|n| NewAnnotation {
                kind: AnnotationKind::Member,
                key: Some(alias(n)),
                value: None,
                valid_until: None,
                links: vec![NewAnnotationLink {
                    role: LinkRole::About,
                    reference: Reference::Session(id(if n == 0 {
                        "claude-code:a"
                    } else {
                        "claude-code:b"
                    })),
                }],
            })
            .collect();
        w.user(UserWrite::Assert { annotations }).unwrap();
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        let key = alias(if wrong { 0 } else { size - 1 });
        for _ in 0..passes {
            let (found, steps) = work.measure(|| {
                crate::fixture::steps(reader.conn().unwrap(), |_| {
                    reader.member_session(&key, None).unwrap()
                })
            });
            work.count(STEPS, steps);
            work.answer(&found, &id("claude-code:b"));
        }
    };
    Family {
        name: "lineage.alias",
        size: "member names",
        costs: &[(STEPS, Growth::Linear)],
    }
    .check(
        |n, w| run(n, w, 1, false),
        &[
            Control {
                name: "resolves twice",
                fails: Fails::CostsMore(STEPS),
                run: &|n, w| run(n, w, 2, false),
            },
            Control {
                name: "uses the first member",
                fails: Fails::Answers,
                run: &|n, w| run(n, w, 1, true),
            },
        ],
    );
}
