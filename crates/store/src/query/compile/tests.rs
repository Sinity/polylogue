//! Compiler tests that need the compiler's private state: its expression
//! lowering, a raw connection, the pull-request parser. The public
//! contract is tested in `crates/store-contract/tests/contract/query_compile.rs`.

use super::*;
use crate::fixture::query_archives::written;
use crate::fixture::writer::{WriterArchive, hook_event, message_in, prompt_in};
use polylogue_model::{Role, Session, SessionId, SessionKind};

fn session_of(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}

fn opts() -> Options {
    // 1_790_000_000_000 milliseconds, as `tests/extension_units.rs` `NOW`.
    crate::fixture::options::query_options(
        "2026-09-21T14:13:20Z",
        "Europe/Warsaw",
        4,
        &["claude-code", "codex"],
    )
}

/// The saved queries `name → text` that a test's queries name.
fn named(saved: &[(&str, &str)]) -> Bindings {
    Bindings {
        saved: crate::fixture::options::saved_bindings(saved),
        ..opts().bindings()
    }
}

/// Compiles `text` with the definitions it names.
fn compile_named(text: &str, bindings: &Bindings) -> Result<Program, QueryError> {
    lower(&polylogue_query::plan::prepare(text, bindings)?, &opts())
}

fn c(text: &str) -> Program {
    compile(text, &opts()).unwrap_or_else(|e| panic!("{text}: {e}"))
}

mod combine;
mod numeric;
mod titles;

#[test]
fn pull_request_filter_forms() {
    let repo = |name: &str| Some(name.to_owned());
    for (text, expected) in [
        ("42", Some((None, 42))),
        ("o/n#42", Some((repo("o/n"), 42))),
        ("https://github.com/o/n/pull/42", Some((repo("o/n"), 42))),
        (
            "https://github.com/o/n/pull/42/files",
            Some((repo("o/n"), 42)),
        ),
        (
            "https://github.com/o/n/pull/42#discussion_r1",
            Some((repo("o/n"), 42)),
        ),
        ("o/n#abc", None),
        ("https://github.com/o/n/issues/42", None),
    ] {
        assert_eq!(
            custom_fields::parse_forge_ref(text, "pull"),
            expected,
            "{text}"
        );
    }
}
