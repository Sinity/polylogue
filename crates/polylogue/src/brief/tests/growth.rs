//! What choosing a brief's entries takes as the candidates grow, and what
//! it chooses in every small case (docs/testing.md).
use super::*;
use crate::brief::PreparedBrief;
use polylogue_growth::{Control, Fails, Family, Growth, INSTRUCTIONS, Work};
use std::cell::Cell;

const READ: &str = "bodies_read";
const READ_BYTES: &str = "body_bytes_read";
const HEADER: &str = "delivery:d\n";
const CLOSING: &str = "the end";
const PULL: &str = "polylogue annotations";

/// A candidate as the test writes it: its line, the passage under it and
/// the evidence the passage cites.
struct Candidate {
    line: String,
    reference: String,
    body: String,
    evidence: String,
}

fn candidate(n: u64, body: usize) -> Candidate {
    Candidate {
        line: format!("claim {n:07}"),
        reference: format!("annotation:claim-{n}"),
        body: "b".repeat(body),
        evidence: format!("session:test:evidence-{n}"),
    }
}

/// The brief of `candidates` within `budget` tokens, counting the bodies
/// read. `eager` reads each before it is chosen.
fn brief(
    candidates: &[Candidate],
    budget: u64,
    eager: bool,
    work: &Cell<(u64, u64)>,
) -> Result<PreparedBrief, StoreError> {
    let mut fit = Fitter::new(budget, HEADER.into());
    fit.section(
        "Claims:",
        candidates.iter().map(|candidate| {
            let read = move || {
                let (bodies, bytes) = work.get();
                work.set((bodies + 1, bytes + candidate.body.len() as u64));
                Item::new(candidate.line.clone(), vec![candidate.reference.clone()]).quoting(
                    Quote {
                        text: candidate.body.clone(),
                        pull: PULL.into(),
                        refs: vec![candidate.evidence.clone()],
                        ..Quote::default()
                    },
                )
            };
            if eager {
                read()
            } else {
                Item::new(candidate.line.clone(), vec![candidate.reference.clone()])
                    .reading(move || Ok(read()))
            }
        }),
        "claims",
        PULL,
    );
    fit.finish(DeliveryEvent::SessionBrief, CLOSING)
}

/// What a reader of the text alone can tell about each candidate.
#[derive(Debug, PartialEq, Clone, Copy)]
enum Seen {
    Whole,
    Shortened,
    Omitted,
}

fn seen(text: &str, candidate: &Candidate) -> Seen {
    let Some((_, after)) = text.split_once(&format!("- {}\n", candidate.line)) else {
        return Seen::Omitted;
    };
    // Its passage runs to the next line that is not indented.
    let passage: usize = after
        .lines()
        .take_while(|line| line.starts_with("    "))
        .map(|line| line.matches('b').count() - line.matches("bytes").count())
        .sum();
    if passage == candidate.body.len() {
        Seen::Whole
    } else {
        Seen::Shortened
    }
}

/// Everything a brief promises, read back from its text: the budget, the
/// counts of its map, an order without holes and the evidence of exactly
/// the passages shown whole. Gives how many candidates it shows.
fn check(brief: &PreparedBrief, candidates: &[Candidate], budget: u64) -> Result<usize, String> {
    let text = &brief.text;
    if text.len() as u64 > budget * 4 {
        return Err(format!("{} bytes for {budget} tokens", text.len()));
    }
    let seen: Vec<_> = candidates.iter().map(|c| seen(text, c)).collect();
    let count = |state| seen.iter().filter(|seen| **seen == state).count();
    let shown = candidates.len() - count(Seen::Omitted);
    if seen[..shown].contains(&Seen::Omitted) {
        return Err(format!("a candidate is passed over: {seen:?}"));
    }
    let map = format!(
        "- claims: {} whole / {} shortened / {} omitted",
        count(Seen::Whole),
        count(Seen::Shortened),
        count(Seen::Omitted)
    );
    // Without candidates there is no section to count.
    if text.contains("- claims:") == candidates.is_empty() {
        return Err(format!("a map that does not fit its sections: {text}"));
    }
    if !candidates.is_empty() && !text.contains(&map) {
        return Err(format!("no line {map:?} in {text}"));
    }
    let mut cited = Vec::new();
    for (candidate, seen) in candidates.iter().zip(&seen) {
        if *seen != Seen::Omitted {
            cited.push(candidate.reference.clone());
        }
        if *seen == Seen::Whole {
            cited.push(candidate.evidence.clone());
        }
    }
    if brief.refs != cited {
        return Err(format!("cites {:?}, not {cited:?}", brief.refs));
    }
    Ok(shown)
}

/// The check fails for a brief above its budget, one that cites less than
/// it shows and one whose map counts an entry more.
fn rejects_what_is_wrong(brief: &mut PreparedBrief, candidates: &[Candidate], budget: u64) {
    let below = (brief.text.len() as u64 - 1) / 4;
    let error = check(brief, candidates, below).unwrap_err();
    assert!(
        error.contains(&format!("bytes for {below} tokens")),
        "{error}"
    );
    if let Some(cited) = brief.refs.pop() {
        let error = check(brief, candidates, budget).unwrap_err();
        assert!(error.starts_with("cites"), "{error}");
        brief.refs.push(cited);
    }
    if let Some(line) = brief.text.find("- claims:") {
        let count = line + brief.text[line..].find(" omitted").unwrap() - 1;
        brief.text.replace_range(count..=count, "9");
    } else {
        brief.text.push_str("- claims: 1 whole");
    }
    let error = check(brief, candidates, budget * 2).unwrap_err();
    assert!(
        error.contains("map") || error.starts_with("no line"),
        "{error}"
    );
}

/// Every body from one byte to past the first two forms, for up to three
/// candidates, at every budget.
#[test]
fn every_small_case_keeps_its_budget_order_and_evidence() {
    const BODIES: [usize; 4] = [1, 40, 200, 700];
    let mut cases = 0;
    for count in 0..=3_u32 {
        for choice in 0..BODIES.len().pow(count) {
            let candidates: Vec<_> = (0..count)
                .map(|n| {
                    let body = BODIES[choice / BODIES.len().pow(n) % BODIES.len()];
                    candidate(n.into(), body)
                })
                .collect();
            let mut last = None;
            for budget in (20..900).step_by(5) {
                let bodies: Vec<_> = candidates.iter().map(|c| c.body.len()).collect();
                match brief(&candidates, budget, false, &Cell::default()) {
                    Ok(mut brief) => {
                        let shown = check(&brief, &candidates, budget)
                            .unwrap_or_else(|e| panic!("{bodies:?} within {budget}: {e}"));
                        rejects_what_is_wrong(&mut brief, &candidates, budget);
                        last = Some(shown);
                    }
                    Err(StoreError::Refused(polylogue_model::Reason::BudgetTooSmall {
                        ..
                    })) => {
                        assert_eq!(last, None, "{bodies:?}: {budget} tokens are refused");
                    }
                    Err(error) => panic!("{bodies:?} within {budget}: {error}"),
                }
                cases += 1;
            }
            assert_eq!(last, Some(candidates.len()), "all fit at last");
        }
    }
    assert_eq!(cases, (1 + 4 + 16 + 64) * 176);
}

#[test]
fn a_fixed_budget_over_more_candidates() {
    const BUDGET: u64 = 400;
    let family = Family {
        name: "brief.fit",
        size: "candidates",
        costs: &[
            (READ, Growth::Constant),
            (READ_BYTES, Growth::Constant),
            (INSTRUCTIONS, Growth::Linear),
        ],
    };
    let run = |size, work: &mut Work, eager, cut: bool| {
        let candidates: Vec<_> = (0..size).map(|n| candidate(n, 300)).collect();
        let read = Cell::default();
        let mut brief = work
            .measure(|| brief(&candidates, BUDGET, eager, &read))
            .unwrap();
        if cut {
            brief.refs.pop();
        }
        work.count(READ, read.get().0);
        work.count(READ_BYTES, read.get().1);
        work.answer(
            &check(&brief, &candidates, BUDGET).map(|shown| shown > 0),
            &Ok::<_, String>(true),
        );
    };
    family.check(
        |size, work| run(size, work, false, false),
        &[
            Control {
                name: "reads each candidate before choosing",
                fails: Fails::Grows(READ),
                run: &|size, work| run(size, work, true, false),
            },
            Control {
                name: "leaves out the evidence of a passage it shows",
                fails: Fails::Answers,
                run: &|size, work| run(size, work, false, true),
            },
        ],
    );
}

/// The first hits of a search as the archive holds more that are weaker.
#[test]
fn the_best_hits_among_more_weaker_ones() {
    use super::ranking::{context_of, fused, lists_of, ranked};
    use polylogue_store::read::limit::ReadLimit;
    const STEPS: &str = "sqlite_steps";
    let family = Family {
        name: "brief.search",
        size: "weaker hits in the archive",
        costs: &[(STEPS, Growth::Linear)],
    };
    let run = |size: u64, work: &mut Work, one_query: bool, asked: &str| {
        let mut f = WriterArchive::new();
        // Of different lengths, so that they rank apart as real text does.
        let padding = |n: u64| "ordinary ".repeat(60 + n as usize % 400);
        let messages = (0..size)
            .map(|n| {
                (
                    format!("test:weak-{n:05}"),
                    format!("wombat burrow {}", padding(n)),
                )
            })
            .chain((0..5).map(|n| (format!("test:strong-{n}"), "wombat burrow".to_owned())))
            .map(|(id, said_text)| {
                said(
                    "test:s1",
                    &id,
                    Role::Assistant,
                    Some(T0),
                    vec![text(&said_text)],
                )
            })
            .collect();
        f.write_session(session_of("test:s1", None, None, Some(T0)), messages);
        let pool = f.reads().unwrap();
        let context = fixture_context(Timestamp::from_unix_ms(T0).unwrap());
        let limit = ReadLimit::without_deadline(Default::default()).with_statement_costs();
        let mut found = limit.scope(|| {
            let reader = pool.reader().unwrap();
            let brief = context_of(&reader, &context);
            let lists = lists_of(asked, None);
            work.measure(|| {
                if one_query {
                    fused(&brief, &lists)
                } else {
                    ranked(&brief, &lists)
                }
            })
        });
        work.count(STEPS, limit.statement_steps());
        found.truncate(5);
        found.sort();
        let strong: Vec<_> = (0..5).map(|n| format!("test:strong-{n}")).collect();
        work.answer(&found, &strong);
    };
    family.check(
        |size, work| run(size, work, false, "wombat burrow"),
        &[
            Control {
                name: "reads every row of every list to rank them",
                fails: Fails::CostsMore(STEPS),
                run: &|size, work| run(size, work, true, "wombat burrow"),
            },
            Control {
                name: "ranks the weaker hits first",
                fails: Fails::Answers,
                run: &|size, work| run(size, work, false, "ordinary"),
            },
        ],
    );
}
