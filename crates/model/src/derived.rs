//! Definitions and evidence for computed values, shared by help and readers.
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Validity {
    Exact,
    Parameterized,
    /// Read by declared patterns: its figures state how often they are right.
    Extracted,
}

#[derive(Clone, Copy, Debug, Serialize, schemars::JsonSchema)]
pub struct Parameter {
    pub name: &'static str,
    pub value: i64,
    pub unit: &'static str,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Construct {
    pub name: &'static str,
    pub represents: &'static str,
    pub reads: &'static [&'static str],
    pub unit: &'static str,
    pub denominator: Option<&'static str>,
    pub unknown: &'static str,
    pub parameters: &'static [Parameter],
    validity: Validity,
    /// Where the construct is tested and measured: for the generated
    /// documentation, not for clients.
    #[serde(skip)]
    pub tests: &'static [&'static str],
    #[serde(skip)]
    pub figures: &'static [&'static str],
}

pub const CLUSTER_GAP_MS: i64 = 300_000;
pub const TIME_PARAMETERS: &[Parameter] = &[Parameter {
    name: "cluster_gap",
    value: CLUSTER_GAP_MS,
    unit: "milliseconds",
}];

pub const SESSION_SPAN: Construct = Construct {
    name: "session_span",
    represents: "Recorded session clocks, clustered intervals, tool intervals and the last recorded item",
    reads: &[
        "message.at",
        "message.written_by",
        "message.prompt_kind",
        "message.stop_reason",
        "message.on_active_path",
        "message.duplicate_of",
        "block.kind",
        "tool_call.at",
        "tool_call.result_message_id",
        "tool_call.outcome",
        "tool_call.command",
        "tool_call.command_norm",
        "tool_call.action",
        "tool_call.tool",
        "event.at",
        "event.item_time",
        "event.task_complete",
    ],
    unit: "milliseconds; prompts; tool calls",
    denominator: Some("one physical session, shown active-path messages"),
    unknown: "Absent clocks and durations are null; missing, equal and reversed tool times are counted separately",
    parameters: TIME_PARAMETERS,
    validity: Validity::Parameterized,
    tests: &[
        "span_and_parties_match_a_hand_computed_session",
        "tool_intervals_extend_clusters_and_share_overlap",
        "clustering_sensitivity_matches_the_morrow_shaped_sample",
    ],
    figures: &[
        "Morrow #2, 18 own messages: clustered 62 minutes at a 5-minute gap, 75 minutes at a 10-minute gap. Time per party at both gaps: tools 1704000 ms, model 2348000 ms, human 448000 ms (2026-10-28)",
    ],
};

pub const INTERVALS: Construct = Construct {
    name: "intervals",
    represents: "Wall span divided between tool commands, waiting for the model, waiting for the human and unattributed time",
    reads: SESSION_SPAN.reads,
    unit: "milliseconds",
    denominator: Some("session_span.wall_ms"),
    unknown: "Missing or reversed transitions are unattributed; a session without a clock has no time rows",
    parameters: &[],
    validity: Validity::Exact,
    tests: &[
        "span_and_parties_match_a_hand_computed_session",
        "tool_intervals_extend_clusters_and_share_overlap",
        "party_times_sum_to_wall_for_overlapping_intervals",
        "a_failed_compound_shell_call_keeps_its_whole_duration",
    ],
    figures: SESSION_SPAN.figures,
};

pub const SESSION_COUNTS: Construct = Construct {
    name: "session counts",
    represents: "Counts and prose words over a session's shown active-path rows",
    reads: &[
        "message.written_by",
        "message.prompt_kind",
        "message.words",
        "message.on_active_path",
        "message.duplicate_of",
        "block.kind",
        "tool_call.action",
        "tool_call.outcome",
        "tool_call.run_by_script",
        "event.kind",
    ],
    unit: "messages; prompts; words; tool calls; compactions",
    denominator: Some("one physical session"),
    unknown: "While a session's counts are pending, count fields compute current rows and aggregates report pending; a recorded empty session has zero counts",
    parameters: &[],
    validity: Validity::Exact,
    tests: &[
        "stored_counts_match_the_shown_path_and_action_population",
        "stored_counts_match_morrow_after_the_real_loop",
    ],
    figures: &[],
};

/// Who wrote a prompt is told from the text's own markers, since a harness
/// and other agents also write user messages.
pub const PROMPT_COUNT: Construct = Construct {
    name: "prompt count",
    represents: "A session's shown active-path messages that a person wrote as prose",
    reads: &[
        "message.written_by",
        "message.prompt_kind",
        "message.on_active_path",
        "message.duplicate_of",
    ],
    unit: "prompts",
    denominator: SESSION_COUNTS.denominator,
    unknown: SESSION_COUNTS.unknown,
    parameters: &[],
    validity: Validity::Extracted,
    tests: SESSION_COUNTS.tests,
    figures: &[
        "Precision 0.97 (95% interval 0.94 to 0.99): of 200 rows drawn at random from one real archive, 3 held no text and 191 of the other 197 were written or pasted by a person; the 6 others were another agent's messages. Judged by one agent reading each row (2026-12-22)",
    ],
};

pub const OUTLOOK: Construct = Construct {
    name: "billing-cycle outlook",
    represents: "Projected cycle usage under dated, explicitly configured plan terms",
    reads: &[
        "setting.set_at",
        "setting.value",
        "message.at",
        "message cost priced on read",
        "message.provider_cost_nusd",
        "message token kinds",
        "usage_report",
    ],
    unit: "nano-USD; tokens",
    denominator: Some(
        "one UTC billing cycle, split at each plan change; responses and recorded reports apart",
    ),
    unknown: "Each unit counts known and unknown items; absent usage stays null; untimed items stay outside the cycle",
    parameters: &[Parameter {
        name: "trailing_observed_days",
        value: 7,
        unit: "observed UTC days (trailing-7d-mean method only)",
    }],
    validity: Validity::Parameterized,
    tests: &[
        "projections_preserve_history_zero_elapsed_and_recent_spike",
        "grouped_billing_keeps_nano_usd_unknowns_and_future_rows_apart",
        "a_plan_change_splits_the_cycle_and_prices_only_its_own_span",
    ],
    figures: &[
        "Ten synthetic observed days, nine at 0 then 700: projected 2700 with the trailing-7d-mean method, 2100 with the linear method (used divided by elapsed days, times cycle days), for a 30-day cycle at day 10 (2026-10-28)",
    ],
};

pub const FACETS: Construct = Construct {
    name: "facet counts",
    represents: "Selected and default-population session counts by value, with IDF and lift",
    reads: &[
        "session recorded columns",
        "message.model",
        "message.written_by",
        "block.kind",
        "tool_call.action",
        "note tags",
        "session_span.ends_with",
    ],
    unit: "physical sessions",
    denominator: Some("selected sessions and the same unit's defaults"),
    unknown: "Null is its own bucket; absent weights have a null denominator; pending session endings are counted",
    parameters: &[],
    validity: Validity::Exact,
    tests: &[
        "facets_group_distinct_sessions_and_compute_idf_and_lift_at_read",
        "facets_use_the_selection_units_default_population",
        "time_comparison_and_facets_page_with_the_query_cursor",
    ],
    figures: &[],
};

pub const CONTRAST: Construct = Construct {
    name: "session contrast",
    represents: "Recorded fields side by side, with varying fields and unknown counts over the whole selection",
    reads: &[
        "session count columns",
        "session_span",
        "intervals",
        "message cost priced on read",
    ],
    unit: "field values per physical session",
    denominator: Some("the full selected population, before paging"),
    unknown: "Missing values remain null and are counted by field; sessions whose stored products are not yet derived are counted as pending and show no value",
    parameters: TIME_PARAMETERS,
    validity: Validity::Exact,
    tests: &[
        "comparisons_use_recorded_fields_and_keep_missing_values",
        "comparisons_keep_whole_selection_differences_on_every_page",
        "cost_comparison_keeps_integer_nano_usd_and_unknown_totals",
    ],
    figures: &[],
};

/// Query names and stored columns of the session count construct.
pub const COUNT_FIELDS: &[(&str, &str)] = &[
    ("messages", "message_count"),
    ("human_prompts", "human_prompt_count"),
    ("human_commands", "human_command_count"),
    ("words", "word_count"),
    ("human_words", "human_word_count"),
    ("model_words", "model_word_count"),
    ("thinking_messages", "thinking_count"),
    ("compactions", "compaction_count"),
    ("tool_calls", "tool_call_count"),
    ("errors", "error_count"),
];

/// How a session ended and went, from its own rows; what annotations say and
/// how it compares with its repository's sessions are joined on read.
pub const SESSION_TRIAGE: Construct = Construct {
    name: "open and triage facts",
    represents: "What a session left open or failing, and whether its cost or duration is at least three times its repository's median",
    reads: &[
        "message.written_by",
        "message.prompt_kind",
        "message.on_active_path",
        "message.duplicate_of",
        "tool_call.result_message_id",
        "tool_call.command_norm",
        "tool_call.outcome",
        "tool_call.exit_code",
        "message cost priced under the reader's catalog",
        "session_span.wall_ms",
        "session.last_active_at",
        "session.repo_root",
        "session.repo",
        "current annotations",
    ],
    unit: "sessions; commands; runs; annotations",
    denominator: Some(
        "one physical session; for the outlier, its repository's sessions of the 30 days before it",
    ),
    unknown: "While a session's facts are pending they are computed from its rows; an unknown cost or duration is left out of the medians and is never an outlier",
    parameters: &[
        Parameter {
            name: "outlier_window",
            value: 30,
            unit: "days",
        },
        Parameter {
            name: "outlier_factor",
            value: 3,
            unit: "times the median",
        },
    ],
    validity: Validity::Exact,
    tests: &[
        "stored_facts_equal_the_rules_over_morrow_after_notes_and_an_append",
        "an_outlier_is_three_times_its_repositorys_median_of_the_thirty_days_before",
        "outliers_follow_the_readers_prices",
    ],
    figures: &[],
};

/// Exact structural ancestry excludes references and physical copy observations.
pub const SESSION_LINEAGE: Construct = Construct {
    name: "logical session",
    represents: "The root and depth of explicit provider ancestry",
    reads: &[
        "session.id",
        "session.has_transcript",
        "session_link.parent_id",
        "session_link.child_id",
        "session_link.kind",
    ],
    unit: "session; parent steps",
    denominator: Some("one physical session"),
    unknown: "Missing parents, conflicting parents and cycles have no root or depth; missing parents set root_pending",
    parameters: &[],
    validity: Validity::Exact,
    tests: &["arrival_order_permutation_oracle", "depth_cycle_reported"],
    figures: &[],
};

/// Stored and read-time products in the public reference.
pub const PRODUCTS: &[Construct] = &[
    SESSION_LINEAGE,
    SESSION_COUNTS,
    PROMPT_COUNT,
    SESSION_SPAN,
    INTERVALS,
    SESSION_TRIAGE,
    OUTLOOK,
    FACETS,
    CONTRAST,
];

#[cfg(test)]
mod tests;
