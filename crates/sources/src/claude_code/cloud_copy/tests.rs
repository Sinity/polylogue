use crate::claude_code::{ClaudeCode, File, ParserState};
use crate::parse::{Output, run};
use polylogue_model::{Json, LinkKind};
use serde_json::json;

const PAGE: &str = "https://claude.ai/code/session_01SyntheticTeleport";
const CLOUD: &str = "session_01SyntheticTeleport";

fn read(file: &str, records: &[Json]) -> Output {
    let parser = ClaudeCode {
        file: File::Main { stem: file.into() },
    };
    let bytes: String = records.iter().map(|record| format!("{record}\n")).collect();
    run(&parser, &mut ParserState::default(), bytes.as_bytes(), 0)
        .expect("a readable transcript")
        .output
}

fn said(session: &str, uuid: &str, parent: Option<&str>, text: &str) -> Json {
    json!({"type": "user", "uuid": uuid, "parentUuid": parent, "sessionId": session,
        "timestamp": "2026-03-04T09:00:00.000Z", "message": {"role": "user", "content": text}})
}

fn page(session: &str, uuid: &str, parent: &str, url: &str) -> Json {
    json!({"type": "attachment", "uuid": uuid, "parentUuid": parent, "sessionId": session,
        "timestamp": "2026-03-04T09:00:00.100Z",
        "attachment": {"type": "remote_session_change", "url": url}})
}

fn with(mut record: Json, key: &str, value: Json) -> Json {
    record[key] = value;
    record
}

fn copied(record: Json) -> Json {
    with(record, "remoteSourced", true.into())
}

/// Whose each message is, by its ID.
fn owners(output: &Output) -> Vec<(&str, &str)> {
    let messages = output.messages.iter().map(|row| &row.message);
    messages
        .map(|m| (m.id.native().as_str(), m.session.native().as_str()))
        .collect()
}

/// Which session claims which further names.
fn claims(output: &Output) -> Vec<(&str, &str)> {
    let mut claims: Vec<_> = output
        .sessions
        .iter()
        .flat_map(|session| {
            let names = session.aliases.iter();
            names.map(|name| (session.id.native().as_str(), name.native().as_str()))
        })
        .collect();
    claims.sort_unstable();
    claims.dedup();
    claims
}

#[test]
fn only_a_record_that_was_copied_says_whose_copy_it_is() {
    // A local session has a page of its own, and any text can name one.
    let other = "https://claude.ai/code/session_01SyntheticOther";
    let local = [
        said("local", "l1", None, &format!("Compare {PAGE} with this.")),
        page("local", "l0", "l1", other),
    ];
    let output = read("local", &local);
    assert_eq!(owners(&output), [("l1", "local")]);
    assert_eq!(claims(&output), []);
    assert_eq!(output.links, []);

    let copy = [
        copied(said(
            "local",
            "c1",
            None,
            &format!("Compare {other} with this."),
        )),
        copied(page("local", "c0", "c1", PAGE)),
        said("local", "l1", Some("c0"), "Go on here."),
        page("local", "l0", "l1", other),
    ];
    let output = read("local", &copy);
    assert_eq!(owners(&output), [("c1", "local~cloud"), ("l1", "local")]);
    assert_eq!(claims(&output), [(CLOUD, "local~cloud")]);
}

#[test]
fn a_copy_without_its_page_is_a_session_of_its_own() {
    let output = read(
        "local",
        &[
            copied(said("local", "c1", None, "Name the config file.")),
            said("local", "l1", Some("c1"), "Go on here."),
        ],
    );
    assert_eq!(owners(&output), [("c1", "local~cloud"), ("l1", "local")]);
    assert_eq!(claims(&output), []);
    let resumed = output
        .links
        .iter()
        .filter(|link| link.kind == LinkKind::Resume);
    let points: Vec<_> = resumed
        .map(|link| {
            assert_eq!(link.parent.native().as_str(), "local~cloud");
            assert_eq!(link.child.native().as_str(), "local");
            link.branch_point.as_ref().map(|at| at.native().as_str())
        })
        .collect();
    // The local session goes on after the last message of the copy.
    assert_eq!(points.last(), Some(&Some("c1")));
}

/// A fork repeats every record under a new ID and names the one it repeats.
#[test]
fn a_fork_repeats_records_of_the_cloud_session_and_of_the_local_one() {
    let repeats = |record: Json, uuid: &str| {
        let from = json!({"sessionId": "local", "messageUuid": uuid});
        with(record, "forkedFrom", from)
    };
    let output = read(
        "fork",
        &[
            copied(repeats(
                said("fork", "f1", None, "Name the config file."),
                "c1",
            )),
            copied(repeats(page("fork", "f0", "f1", PAGE), "c0")),
            repeats(said("fork", "f2", Some("f0"), "Go on here."), "l1"),
            said("fork", "f3", Some("f2"), "Go on elsewhere."),
        ],
    );
    assert_eq!(
        owners(&output),
        [("c1", "local~cloud"), ("l1", "local"), ("f3", "fork")]
    );
    assert_eq!(claims(&output), [(CLOUD, "local~cloud")]);
}
