//! Representative wire values shared by decoding and archive round-trip tests.
use crate::{BlobHash, Json, annotation::AnnotationKind as K};

pub fn examples() -> Vec<(K, Option<&'static str>, Option<Json>)> {
    let text = Json::String("authored text".into());
    let mut cases: Vec<(K, Option<&str>, Option<Json>)> = vec![
        (
            K::Tag,
            Some("research"),
            Some(serde_json::json!({"value":"indexed","confidence":0.8})),
        ),
        (K::Highlight, Some("yellow"), None),
        (K::Outcome, None, Some(serde_json::json!("partial"))),
        (
            K::Forecast,
            Some("completion"),
            Some(
                serde_json::json!({"probability":0.5,"horizon":"2026-11-01T12:00:00Z","resolves_by":"the published result"}),
            ),
        ),
        (
            K::Judgment,
            Some("accepted"),
            Some(serde_json::json!({"reason":"supported"})),
        ),
        (
            K::Comparison,
            Some("clarity"),
            Some(serde_json::json!({"verdict":"tie"})),
        ),
        (
            K::Rubric,
            Some("clarity"),
            Some(
                serde_json::json!({"instructions":"Assess clarity","unit_query":"messages","fields":[{"name":"clear","value_type":"boolean"}],"abstain":true,"confidence":false}),
            ),
        ),
        (
            K::RubricRun,
            None,
            Some(
                serde_json::json!({"rubric":"annotation:rubric@revision","population":"result:population","counts":{"covered":2}}),
            ),
        ),
        (
            K::RubricValue,
            Some("clear"),
            Some(serde_json::json!({"value":true})),
        ),
        (
            K::Method,
            Some("check"),
            Some(
                serde_json::json!({"inputs":["archive"],"conditions":[{"name":"ready","check":{"query":"messages","expect":"rows"}}],"steps":["inspect"],"expected":"evidence","stop":["source unavailable"]}),
            ),
        ),
        (
            K::SavedQuery,
            Some("recent"),
            Some(serde_json::json!({"text":"messages","hash":BlobHash([2;32])})),
        ),
        (
            K::Signal,
            Some("changed"),
            Some(serde_json::json!({"name":"changed","query":"saved:recent"})),
        ),
        (
            K::Page,
            Some("project"),
            Some(serde_json::json!({"title":"Project","layout":"linear","brief":"contents"})),
        ),
        (
            K::Slot,
            None,
            Some(
                serde_json::json!({"parent":"annotation:evidence","position":"V","mode":"current","heading":{"text":"Findings","level":2}}),
            ),
        ),
        (K::Member, Some("reviewer"), None),
        (
            K::Role,
            Some("reviewer"),
            Some(serde_json::json!({"instructions":"Review the evidence","harness":"codex"})),
        ),
        (
            K::Message,
            None,
            Some(
                serde_json::json!({"text":"Please review","subject":"annotation:claim@revision","reply_to":{"page":"page:project","section":"Discussion"}}),
            ),
        ),
        (
            K::Seen,
            Some("session:codex:session"),
            Some(
                serde_json::json!({"position":{"item":"message:codex:item","at":"generation:2:3:4:5"}}),
            ),
        ),
        (
            K::Study,
            Some("morrow/tides"),
            Some(serde_json::json!({"question":"What moves the tide gauge?"})),
        ),
        (K::Withdrawal, None, None),
        (K::Hidden, None, Some(Json::String("duplicate".into()))),
        (
            K::Setting,
            Some("browser.actions"),
            Some(serde_json::json!({"machine":null,"value":{"type":"boolean","value":true}})),
        ),
    ];
    for kind in [
        K::Note,
        K::Title,
        K::Claim,
        K::Finding,
        K::Decision,
        K::Lesson,
        K::Question,
        K::Goal,
        K::Problem,
        K::Handoff,
        K::Correction,
        K::Memory,
    ] {
        cases.push((
            kind,
            if kind == K::Memory {
                Some("notes.md")
            } else {
                None
            },
            Some(text.clone()),
        ));
    }
    cases
}
