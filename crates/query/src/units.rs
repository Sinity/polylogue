//! Pure query units and relations. Store owns their row lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    Sessions,
    Documents,
    Messages,
    Blocks,
    ToolCalls,
    Files,
    Events,
    Annotations,
    Alternates,
    Queries,
    Runs,
    Results,
    SessionLinks,
    Turns,
    Deliveries,
    Feed,
    LiveIntervals,
    Processes,
    ImportJobs,
    ChatActions,
    Pages,
    Slots,
    Links,
}

impl Unit {
    /// Every unit, in the registry's order.
    pub fn all() -> impl Iterator<Item = Unit> {
        crate::units::UNITS.iter().map(|s| s.unit)
    }

    pub fn name(self) -> &'static str {
        crate::units::spec(self).name
    }

    pub fn from_name(name: &str) -> Option<Unit> {
        let name = name.to_ascii_lowercase();
        Unit::all().find(|u| u.name() == name)
    }
}

/// Unit names the design gives that this build has no producer for, with
/// the page that designs each. A query that starts with one as a bare word
/// is refused as `not_built` rather than searched for the word.
const UNBUILT_UNITS: &[(&str, &str)] = &[
    ("attachments", "query.md#units-and-fields"),
    ("pastes", "query.md#units-and-fields"),
    ("prices", "measures.md#the-price-catalog"),
    ("commits", "query.md#units-and-fields"),
];

/// The page that designs `word` when it names a unit this build lacks.
pub fn unbuilt(word: &str) -> Option<&'static str> {
    UNBUILT_UNITS
        .iter()
        .find(|(unit, _)| *unit == word)
        .map(|(_, page)| *page)
}

use crate::ColKind;
use crate::search::SnippetIndex;
use ColKind::*;
pub struct ColumnSpec {
    pub name: &'static str,
    pub kind: ColKind,
}
pub struct UnitSpec {
    pub unit: Unit,
    pub name: &'static str,
    pub in_session: bool,
    pub identity: &'static [&'static str],
    pub main_time: Option<&'static str>,
    pub columns: &'static [ColumnSpec],
    /// How search words find its rows (docs/search.md: Terms).
    pub words: Words,
    pub relations: &'static [Relation],
}
/// How search words find a unit's rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Words {
    /// Words do not search it.
    None,
    /// Hits in the full-text indexes: plain words search it when `plain`
    /// (otherwise only `output:` and `thinking:` do), and the hits of the
    /// `ranks` indexes rank its rows by relevance.
    Index {
        plain: bool,
        ranks: &'static [SnippetIndex],
    },
    /// Each word is a substring of a stored value; it filters and does not
    /// rank.
    Substring,
}
impl Words {
    /// Plain words search the unit.
    pub fn plain(self) -> bool {
        match self {
            Words::Index { plain, .. } => plain,
            Words::Substring => true,
            Words::None => false,
        }
    }
    /// The hits of `index` rank the unit's rows.
    pub fn ranks(self, index: SnippetIndex) -> bool {
        matches!(self, Words::Index { ranks, .. } if ranks.contains(&index))
    }
}
pub struct Relation {
    pub prefix: &'static str,
    pub target: Unit,
}
impl UnitSpec {
    pub fn relation(&self, prefix: &str) -> Option<&Relation> {
        self.relations.iter().find(|r| r.prefix == prefix)
    }
}
const fn column(name: &'static str, kind: ColKind) -> ColumnSpec {
    ColumnSpec { name, kind }
}
pub fn spec(unit: Unit) -> &'static UnitSpec {
    UNITS
        .iter()
        .find(|s| s.unit == unit)
        .expect("declared unit")
}
pub static UNITS: &[UnitSpec] = &[
    UnitSpec {
        unit: Unit::Sessions,
        name: "sessions",
        in_session: false,
        identity: &["id"],
        main_time: Some("last_active"),
        columns: &[
            column("id", Text),
            column("origin", Text),
            column("kind", Text),
            column("title", Text),
            column("started", Time),
            column("last_active", Time),
            column("cwd", Text),
            column("repo", Text),
        ],
        words: Words::Index {
            plain: true,
            ranks: &[SnippetIndex::Prose, SnippetIndex::Output],
        },
        relations: &[],
    },
    UnitSpec {
        unit: Unit::Documents,
        name: "documents",
        in_session: false,
        identity: &["id"],
        main_time: Some("source_time"),
        columns: &[
            column("id", Text),
            column("origin", Text),
            column("purpose", Text),
            column("title", Text),
            column("source_time", Time),
            column("authorship", Text),
        ],
        words: Words::Index {
            plain: true,
            ranks: &[SnippetIndex::Prose],
        },
        relations: &[],
    },
    UnitSpec {
        unit: Unit::Messages,
        name: "messages",
        in_session: true,
        identity: &["id"],
        main_time: Some("at"),
        columns: &[
            column("id", Text),
            column("session", Text),
            column("role", Text),
            column("written_by", Text),
            column("at", Time),
            column("model", Text),
        ],
        words: Words::Index {
            plain: true,
            ranks: &[SnippetIndex::Prose, SnippetIndex::Output],
        },
        relations: &[Relation {
            prefix: "session",
            target: Unit::Sessions,
        }],
    },
    UnitSpec {
        unit: Unit::Blocks,
        name: "blocks",
        in_session: true,
        identity: &["message", "idx"],
        main_time: Some("at"),
        columns: &[
            column("session", Text),
            column("message", Text),
            column("kind", Text),
            column("idx", Number),
            column("at", Time),
        ],
        words: Words::Index {
            plain: true,
            ranks: &[SnippetIndex::Prose, SnippetIndex::Output],
        },
        relations: &[
            Relation {
                prefix: "session",
                target: Unit::Sessions,
            },
            Relation {
                prefix: "message",
                target: Unit::Messages,
            },
            Relation {
                prefix: "call",
                target: Unit::ToolCalls,
            },
        ],
    },
    UnitSpec {
        unit: Unit::ToolCalls,
        name: "tool_calls",
        in_session: true,
        identity: &["message", "idx"],
        main_time: Some("at"),
        columns: &[
            column("session", Text),
            column("message", Text),
            column("tool", Text),
            column("action", Text),
            column("command", Text),
            column("path", Text),
            column("outcome", Text),
            column("exit_code", Number),
            column("at", Time),
        ],
        words: Words::Index {
            plain: false,
            ranks: &[SnippetIndex::Output],
        },
        relations: &[
            Relation {
                prefix: "session",
                target: Unit::Sessions,
            },
            Relation {
                prefix: "message",
                target: Unit::Messages,
            },
            Relation {
                prefix: "child",
                target: Unit::Sessions,
            },
            Relation {
                prefix: "next",
                target: Unit::ToolCalls,
            },
            Relation {
                prefix: "previous",
                target: Unit::ToolCalls,
            },
        ],
    },
    UnitSpec {
        unit: Unit::Files,
        name: "files",
        in_session: true,
        identity: &["session", "path"],
        main_time: Some("first_at"),
        columns: &[
            column("session", Text),
            column("path", Text),
            column("reads", Number),
            column("writes", Number),
            column("edits", Number),
            column("first_at", Time),
            column("last_at", Time),
        ],
        words: Words::None,
        relations: &[Relation {
            prefix: "session",
            target: Unit::Sessions,
        }],
    },
    UnitSpec {
        unit: Unit::Events,
        name: "events",
        in_session: true,
        identity: &["id"],
        main_time: Some("at"),
        columns: &[
            column("id", Text),
            column("session", Text),
            column("input", Text),
            column("source", Text),
            column("kind", Text),
            column("at", Time),
            column("data", Json),
        ],
        words: Words::None,
        relations: &[Relation {
            prefix: "session",
            target: Unit::Sessions,
        }],
    },
    UnitSpec {
        unit: Unit::Annotations,
        name: "annotations",
        in_session: false,
        identity: &["id", "root"],
        main_time: Some("created_at"),
        columns: &[
            column("id", Text),
            column("reference", Text),
            column("kind", Text),
            column("key", Text),
            column("value", Json),
            column("author", Text),
            column("created_at", Time),
            column("root", Text),
            column("about", Text),
        ],
        words: Words::Substring,
        relations: &[],
    },
    UnitSpec {
        unit: Unit::SessionLinks,
        name: "session_links",
        in_session: false,
        identity: &["parent", "child", "kind", "reason"],
        main_time: None,
        columns: &[
            column("parent", Text),
            column("child", Text),
            column("kind", Text),
            column("reason", Text),
            column("copies_prefix", Bool),
            column("evidence", Text),
            column("pending", Bool),
        ],
        words: Words::None,
        relations: &[
            Relation {
                prefix: "parent",
                target: Unit::Sessions,
            },
            Relation {
                prefix: "child",
                target: Unit::Sessions,
            },
        ],
    },
    UnitSpec {
        unit: Unit::Turns,
        name: "turns",
        in_session: true,
        identity: &["id"],
        main_time: Some("start"),
        columns: &[
            column("id", Text),
            column("session", Text),
            column("start", Time),
            column("end", Time),
            column("burst", Number),
            column("prompts", Text),
            column("slash_command", Bool),
            column("answer", Text),
            column("attempts", Number),
            column("path", Text),
            column("latency", Duration),
            column("tool_calls", Number),
            column("errors", Number),
            column("input_tokens", Number),
            column("output_tokens", Number),
            column("cost", Money),
            column("cost_complete", Bool),
            column("unpriced_responses", Number),
            column("abandoned", Bool),
        ],
        words: Words::None,
        relations: &[Relation {
            prefix: "session",
            target: Unit::Sessions,
        }],
    },
    UnitSpec {
        unit: Unit::Deliveries,
        name: "deliveries",
        in_session: true,
        identity: &["id"],
        main_time: Some("at"),
        columns: &[
            column("id", Text),
            column("recipient", Text),
            column("event", Text),
            column("outcome", Text),
            column("at", Time),
            column("bytes", Number),
        ],
        words: Words::None,
        relations: &[
            Relation {
                prefix: "session",
                target: Unit::Sessions,
            },
            Relation {
                prefix: "recipient",
                target: Unit::Sessions,
            },
        ],
    },
    UnitSpec {
        unit: Unit::LiveIntervals,
        name: "live_intervals",
        in_session: true,
        identity: &["session", "aspect", "start"],
        main_time: Some("start"),
        columns: &[
            column("session", Text),
            column("aspect", Text),
            column("value", Text),
            column("start", Time),
            column("end", Time),
            column("duration_ms", Number),
            column("closed_by", Text),
        ],
        words: Words::None,
        relations: &[Relation {
            prefix: "session",
            target: Unit::Sessions,
        }],
    },
    UnitSpec {
        unit: Unit::Processes,
        name: "processes",
        in_session: true,
        identity: &["session", "boot_id", "pid", "start"],
        main_time: Some("started_at"),
        columns: &[
            column("session", Text),
            column("boot_id", Text),
            column("pid", Number),
            column("start", Number),
            column("parent_pid", Number),
            column("comm", Text),
            column("argv", Text),
            column("cwd", Text),
            column("started_at", Time),
            column("ended_at", Time),
            column("role", Text),
            column("tool_call", Text),
        ],
        words: Words::None,
        relations: &[Relation {
            prefix: "session",
            target: Unit::Sessions,
        }],
    },
    UnitSpec {
        unit: Unit::Feed,
        name: "feed",
        in_session: false,
        identity: &["kind", "ref"],
        main_time: None,
        columns: &[
            column("kind", Text),
            column("ref", Text),
            column("seq", Number),
            column("live_changed", Number),
            column("annotation_kind", Text),
        ],
        words: Words::None,
        relations: &[],
    },
    UnitSpec {
        unit: Unit::Alternates,
        name: "alternates",
        in_session: false,
        identity: &["id"],
        main_time: Some("created_at"),
        columns: &[
            column("id", Text),
            column("root", Text),
            column("base", Text),
            column("source", Text),
            column("kind", Text),
            column("from_lang", Text),
            column("to_lang", Text),
            column("author", Text),
            column("via", Text),
            column("method", Text),
            column("created_at", Time),
        ],
        words: Words::Substring,
        relations: &[],
    },
    UnitSpec {
        unit: Unit::Queries,
        name: "queries",
        in_session: false,
        identity: &["query", "name"],
        main_time: Some("saved_at"),
        columns: &[
            column("query", Text),
            column("name", Text),
            column("revision", Text),
            column("text", Text),
            column("saved_at", Time),
            column("saved_result", Text),
            column("watched", Bool),
        ],
        words: Words::Substring,
        relations: &[],
    },
    UnitSpec {
        unit: Unit::Runs,
        name: "runs",
        in_session: false,
        identity: &["id"],
        main_time: Some("started_at"),
        columns: &[
            column("id", Text),
            column("query", Text),
            column("started_at", Time),
            column("finished_at", Time),
            column("read_position", Text),
            column("author", Text),
            column("via", Text),
            column("count", Number),
            column("exact", Bool),
            column("outcome", Json),
        ],
        words: Words::None,
        relations: &[],
    },
    UnitSpec {
        unit: Unit::Results,
        name: "results",
        in_session: false,
        identity: &["id"],
        main_time: Some("ran_at"),
        columns: &[
            column("id", Text),
            column("name", Text),
            column("query", Text),
            column("ran_at", Time),
            column("rows", Number),
        ],
        words: Words::None,
        relations: &[],
    },
    UnitSpec {
        unit: Unit::ImportJobs,
        name: "import_jobs",
        in_session: false,
        identity: &["id"],
        main_time: Some("created_at"),
        columns: &[
            column("id", Text),
            column("provider", Text),
            column("changed_since", Time),
            column("state", Text),
            column("listed", Number),
            column("captured", Number),
            column("unchanged", Number),
            column("failed", Number),
            column("position", Text),
            column("detail", Text),
            column("created_at", Time),
            column("updated_at", Time),
            column("claimed_by", Text),
        ],
        words: Words::None,
        relations: &[],
    },
    UnitSpec {
        unit: Unit::ChatActions,
        name: "chat_actions",
        in_session: false,
        identity: &["id"],
        main_time: Some("created_at"),
        columns: &[
            column("id", Text),
            column("provider", Text),
            column("conversation", Text),
            column("model", Text),
            column("text", Text),
            column("kind", Text),
            column("state", Text),
            column("phase", Text),
            column("needs_approval", Bool),
            column("created_at", Time),
            column("updated_at", Time),
            column("claimed_by", Text),
            column("detail", Text),
            column("attachments", Json),
        ],
        words: Words::Substring,
        relations: &[],
    },
    UnitSpec {
        unit: Unit::Pages,
        name: "pages",
        in_session: false,
        identity: &["root"],
        main_time: Some("last_change"),
        columns: &[
            column("name", Text),
            column("reference", Text),
            column("title", Text),
            column("layout", Text),
            column("brief", Text),
            column("template", Text),
            column("slots", Number),
            column("last_change", Time),
            column("root", Text),
        ],
        words: Words::Substring,
        relations: &[],
    },
    UnitSpec {
        unit: Unit::Slots,
        name: "slots",
        in_session: false,
        identity: &["id", "root"],
        main_time: Some("created_at"),
        columns: &[
            column("id", Text),
            column("reference", Text),
            column("page", Text),
            column("parent", Text),
            column("pos", Text),
            column("mode", Text),
            column("form", Text),
            column("shows", Text),
            column("shows_kind", Text),
            column("heading", Text),
            column("query", Text),
            column("x", Number),
            column("y", Number),
            column("w", Number),
            column("h", Number),
            column("author", Text),
            column("created_at", Time),
            column("root", Text),
        ],
        words: Words::Substring,
        relations: &[],
    },
    UnitSpec {
        unit: Unit::Links,
        name: "links",
        in_session: false,
        identity: &["record", "role", "target"],
        main_time: Some("at"),
        columns: &[
            column("record", Text),
            column("record_kind", Text),
            column("role", Text),
            column("target", Text),
            column("target_kind", Text),
            column("page", Text),
            column("author", Text),
            column("at", Time),
        ],
        words: Words::None,
        relations: &[],
    },
];
#[cfg(test)]
mod tests;
