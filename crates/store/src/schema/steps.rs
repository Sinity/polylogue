//! In-place steps for the index: plain SQL that brings a group's stored
//! tables to its declared SQL without recomputing its rows (a rename, an added
//! or dropped column, a new index). Each runs once, recorded by name in meta
//! `in_place_steps`, and is deleted from this list in the first change after
//! the deploy that applied it. A step never touches an archive file: those
//! change only by additions ([`super::ArchiveFile`]).

/// One in-place step of one index group.
pub struct InPlaceStep {
    pub name: &'static str,
    pub group: &'static str,
    /// An index created after this step can have its result without a receipt.
    pub unless_present: Option<SchemaElement>,
    pub sql: &'static str,
}

pub enum SchemaElement {
    Object(&'static str),
    Column {
        table: &'static str,
        name: &'static str,
    },
}

pub const STEPS: &[InPlaceStep] = &[
    // No query reads message parses by their content hash alone, and each
    // entry was a page of its own written per message.
    InPlaceStep {
        name: "drop message_parse_hash",
        group: "parse",
        unless_present: None,
        sql: "DROP INDEX IF EXISTS message_parse_hash;",
    },
    InPlaceStep {
        name: "identify asset sidecars by original container and blob",
        group: "parse",
        unless_present: Some(SchemaElement::Object("import_asset_metadata_container")),
        sql: "ALTER TABLE import_asset_metadata ADD COLUMN container BLOB;
              ALTER TABLE import_asset_metadata ADD COLUMN blob BLOB;
              CREATE INDEX import_asset_metadata_container ON import_asset_metadata(container, source_id) WHERE container IS NOT NULL;",
    },
    InPlaceStep {
        name: "index session period lengths for time bounds",
        group: "session",
        unless_present: Some(SchemaElement::Object("session_last_active_period")),
        sql: "CREATE INDEX session_started_period ON session(started_until - started_at) WHERE started_until IS NOT NULL;
              CREATE INDEX session_last_active_period ON session(last_active_until - last_active_at) WHERE last_active_until IS NOT NULL;",
    },
    InPlaceStep {
        name: "index exact field shape occurrences",
        group: "parse",
        unless_present: Some(SchemaElement::Object("field_shape_occurrence_lookup")),
        sql: "CREATE INDEX field_shape_occurrence_lookup ON field_shape_occurrence(input_pk, chain, parser_version, occurrence);",
    },
    InPlaceStep {
        name: "drop the redundant event placement index",
        group: "session",
        unless_present: None,
        sql: "DROP INDEX IF EXISTS event_placement;",
    },
    InPlaceStep {
        name: "index failed tool calls by time",
        group: "session",
        unless_present: Some(SchemaElement::Object("tool_call_failure_time")),
        sql: "CREATE INDEX tool_call_failure_time ON tool_call((result_message_id IS NULL), at)
              WHERE NULLIF(outcome, 'unknown') IN ('error');",
    },
    InPlaceStep {
        name: "keep pending session recomputes",
        group: "session",
        unless_present: Some(SchemaElement::Object("session_recompute")),
        sql: super::groups::SESSION_RECOMPUTE,
    },
    InPlaceStep {
        name: "store the failure counts by tool",
        group: "session",
        unless_present: Some(SchemaElement::Column { table: "session", name: "tool_error_counts" }),
        sql: "ALTER TABLE session ADD COLUMN tool_error_counts TEXT;",
    },
    InPlaceStep {
        name: "index transcript call lines directly",
        group: "summary",
        unless_present: Some(SchemaElement::Object("transcript_line_call")),
        sql: "CREATE INDEX transcript_line_call ON transcript_line(session_pk, call_id, position, class)
                WHERE call_id IS NOT NULL;
              DROP TABLE transcript_call;",
    },
    InPlaceStep {
        name: "keep text keys with their parse",
        group: "parse",
        unless_present: Some(SchemaElement::Column { table: "message_parse", name: "text_keys" }),
        sql: concat!(
            include_str!("index/pack_parse_text.sql"),
            "\n",
            include_str!("index/parse_text_holds.sql"),
        ),
    },
    InPlaceStep {
        name: "index only distinct source block positions",
        group: "session",
        unless_present: Some(SchemaElement::Object("block_sparse_source_position")),
        sql: "CREATE INDEX block_sparse_source_position ON block(message_pk, source_position)
                WHERE source_position IS NOT NULL AND source_position IS NOT CAST(position AS TEXT);
              DROP INDEX block_source_position;",
    },
    InPlaceStep {
        name: "keep message byte ranges on their parse",
        group: "session",
        unless_present: Some(SchemaElement::Column { table: "message", name: "source_message_id" }),
        sql: include_str!("index/message_source.sql"),
    },
    InPlaceStep {
        name: "store complete source block layouts as counts",
        group: "parse",
        unless_present: Some(SchemaElement::Column { table: "message_parse", name: "block_shape" }),
        sql: "ALTER TABLE message_parse ADD COLUMN block_shape ANY NOT NULL DEFAULT 0;
              UPDATE message_parse SET block_shape = CASE
                WHEN json_extract(CAST(layout AS TEXT), '$[0]') =
                     json_array_length(CAST(layout AS TEXT), '$[1]')
                THEN json_extract(CAST(layout AS TEXT), '$[0]')
                ELSE layout END;
              ALTER TABLE message_parse DROP COLUMN layout;",
    },
    InPlaceStep {
        name: "read displayed block ordinals from the blocks",
        group: "session",
        unless_present: Some(SchemaElement::Column { table: "message", name: "original_blocks" }),
        sql: "ALTER TABLE message ADD COLUMN original_blocks TEXT;
              UPDATE message SET original_blocks = CAST(layout AS TEXT) -> '$[0]'
                WHERE layout IS NOT NULL;
              ALTER TABLE message DROP COLUMN layout;",
    },
];
