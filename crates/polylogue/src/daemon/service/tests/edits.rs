use super::*;
use crate::protocol::line::{LineAnswer, StepAnswer, StepOutcome, StepsAnswer};
use polylogue_model::{
    Author,
    authorship::{Authorship, Channel},
};

fn command(d: &test_daemon::TestDaemon, text: &str) -> StepsAnswer {
    let (words, input) = crate::cli::line::tests::shell_arguments(text);
    let mut parsed = crate::cli::line::parse(&words, false).unwrap();
    crate::cli::run_line::read_stdin(&mut parsed, &mut std::io::Cursor::new(input)).unwrap();
    let request = parsed.sent().unwrap();
    let answer = crate::test_daemon::Call::from_request(&request)
        .authorship(Authorship {
            author: Author::Operator,
            via: Channel::Cli,
        })
        .answer(&d.daemon);
    let LineAnswer::Steps(steps) =
        serde_json::from_value(crate::test_answers::line(answer)).unwrap()
    else {
        panic!("expected steps")
    };
    steps
}

/// The one annotation a single-step line wrote.
fn written(answer: &StepsAnswer) -> String {
    match &answer.steps[0].outcome {
        StepOutcome::Done {
            reply: StepAnswer::Wrote(outcome),
            ..
        } => outcome.id.clone(),
        StepOutcome::Done {
            reply: StepAnswer::WroteEach(outcome),
            ..
        } => outcome.id.clone().expect("a note names what it wrote"),
        StepOutcome::Done {
            reply: StepAnswer::Revised(outcome),
            ..
        } => outcome.id.clone(),
        other => panic!("expected a write, got {other:?}"),
    }
}

#[test]
fn editing_several_rows_refuses_a_stale_row_alone_and_undoes_only_what_it_wrote() {
    let d = test_daemon::start("synthetic query target");
    let first = written(&command(
        &d,
        "polylogue --request-id first session:claude-code:s1 note 'first'",
    ));
    let second = written(&command(
        &d,
        "polylogue --request-id second session:claude-code:s1 note 'second'",
    ));
    let moved = written(&command(
        &d,
        &format!("polylogue --request-id moved annotation:{first}@{first} edit 'moved on'"),
    ));
    // The first row was selected at a revision that is no longer current.
    let answer = crate::test_daemon::Call::new(
        "rows",
        serde_json::json!({
            "references": [format!("annotation:{first}@{first}"), format!("annotation:{second}@{second}")],
            "steps": [{"verb": "edit", "text": "together"}],
        }),
    )
    .id("both")
    .authorship(Authorship {
        author: Author::Operator,
        via: Channel::Cli,
    })
    .answer(&d.daemon);
    let LineAnswer::Steps(both) =
        serde_json::from_value(crate::test_answers::line(answer)).unwrap()
    else {
        panic!("expected steps")
    };
    let StepOutcome::Done {
        reply: StepAnswer::Revised(report),
        undo,
    } = &both.steps[0].outcome
    else {
        panic!(
            "expected a revision report, got {:?}",
            both.steps[0].outcome
        )
    };
    assert_eq!(report.written, 1);
    assert_eq!(report.refused.len(), 1);
    assert_eq!(
        report.refused[0].reference,
        format!("annotation:{first}@{first}")
    );
    assert_eq!(
        report.refused[0].current,
        vec![format!("annotation:{first}@{moved}")]
    );
    // The undo names the one revision this write created.
    assert_eq!(undo.len(), 1);
    assert!(undo[0].arguments.to_string().contains(&second), "{undo:?}");
    assert!(!undo[0].arguments.to_string().contains(&moved), "{undo:?}");
}
