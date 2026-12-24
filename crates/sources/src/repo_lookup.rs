//! Polylogue's repository lookup record: one JSON document per directory, written
//! by the engine from what `.git` says on this host: which checkout the
//! directory holds, or that it is outside any, from the first reading that
//! found so (`read_at`) to the last (`confirmed_at`). Storing the lookup as
//! an input keeps attribution a function of stored bytes, so a rebuild
//! gives every session the same repository. A document that changed is a
//! new chain of its input; the earlier chains stay statements of their time.

use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("repo-lookup", 2);

use crate::RecordOutcome;
use crate::document::Sink;
use crate::parse::{DocumentParser, Parse};
use polylogue_model::{DirectoryStatement, DirectoryWas, Json, RepositoryIdentity, Timestamp};
use std::path::Path;

pub const ORIGIN: &str = "polylogue-repo-lookup";

pub(crate) const LOCATIONS: &[&str] = &["polylogue/repo-lookup/*.json"];

/// The document Polylogue writes: `{"path": …, "remote": …, …}`, or
/// `{"path": …, "outside": true, …}`.
pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    let head = head.bytes;
    path.extension().is_some_and(|e| e == "json")
        && crate::document::first_key(head) == Some("path")
}

pub fn open(_path: &Path) -> Option<Parse> {
    Some(Parse::Document(Box::new(Lookup)))
}

pub(crate) struct Lookup;

impl DocumentParser for Lookup {
    fn document(&self, bytes: &[u8], sink: &mut Sink<'_>) {
        let v: Json = match serde_json::from_slice(bytes) {
            Ok(v) => v,
            Err(e) => {
                sink.records
                    .record("repo_lookup", &RecordOutcome::unreadable(e.to_string()));
                return;
            }
        };
        let Some(path) = v.text("path").map(str::to_owned) else {
            sink.records
                .record("repo_lookup", &RecordOutcome::unreadable("no path"));
            return;
        };
        // An empty list means no root commits were found, so a value that is
        // not a list of strings is unreadable rather than empty.
        // The first documents name one root, as `root_commit`.
        let roots = match v.get("root_commits") {
            None | Some(Json::Null) => Some(
                v.text("root_commit")
                    .map(str::to_owned)
                    .into_iter()
                    .collect(),
            ),
            Some(Json::Array(roots)) => roots
                .iter()
                .map(|root| root.as_str().map(str::to_owned))
                .collect::<Option<Vec<_>>>(),
            Some(_) => None,
        };
        let Some(root_commits) = roots else {
            sink.records.record(
                "repo_lookup",
                &RecordOutcome::unreadable("root_commits is not a list of strings"),
            );
            return;
        };
        let time = |key: &str| v.text(key).and_then(Timestamp::parse_rfc3339);
        let at = time("read_at");
        let was = if v.get("outside").and_then(Json::as_bool) == Some(true) {
            DirectoryWas::Outside
        } else {
            DirectoryWas::Checkout {
                repository: RepositoryIdentity {
                    remote: v.text("remote").map(str::to_owned),
                    root_commits,
                },
                main: v.text("main").map(str::to_owned),
            }
        };
        sink.out.directories.push(DirectoryStatement {
            path,
            at,
            // The end of a period needs its start.
            until: at.and_then(|at| time("confirmed_at").filter(|until| *until > at)),
            was,
        });
        sink.records.record("repo_lookup", &RecordOutcome::Used);
    }
}

#[cfg(test)]
mod tests;
