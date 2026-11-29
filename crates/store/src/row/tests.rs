use super::*;
use polylogue_model::{Role, SessionId};
use proptest::prelude::*;

row! {
    /// An input reference, inserted and read back through declared statements.
    struct InputRefRow {
        pk: InputPk,
        id: String,
        origin: String,
        route: polylogue_model::Route,
    }
    statements {
        const INSERT = "INSERT INTO input_key(pk, id, origin, route) VALUES (?1, ?2, ?3, ?4)";
        const ALL = "SELECT pk, id, origin, route FROM input_key ORDER BY pk";
    }
}

row! {
    /// A row naming its columns in a different order than its fields.
    struct SwappedRow {
        id: String,
        pk: InputPk,
    }
    statements {
        const READ = "SELECT pk, id FROM input_key";
        const INSERT = "INSERT INTO input_key(pk, id) VALUES (?1, ?2)";
    }
}

#[test]
fn every_declared_statement_prepares_and_names_its_struct_fields() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = crate::Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut check = Check {
        conn: reader.conn().unwrap(),
        checked: 0,
        failures: Vec::new(),
    };
    check.row::<InputRefRow>();
    crate::read::declared_rows(&mut check);
    crate::parse_state::declared_rows(&mut check);
    crate::lineage::declared_rows(&mut check);
    crate::documents::declared_rows(&mut check);
    crate::commit_positions::declared_rows(&mut check);
    crate::text_rows::declared_rows(&mut check);
    crate::archive::writer::agreement::declared_rows(&mut check);
    crate::summary::lines::declared_rows(&mut check);
    crate::archive::writer::declared_after_rows(&mut check);
    crate::archive::writer::captured::declared_rows(&mut check);
    crate::blobs::declared_rows(&mut check);
    crate::session_bundle::declared_rows(&mut check);
    crate::verify::declared_rows(&mut check);
    crate::assets::declared_rows(&mut check);
    crate::annotations::declared_rows(&mut check);
    crate::authored_records::declared_rows(&mut check);
    crate::import_jobs::declared_rows(&mut check);
    crate::tool_databases::declared_rows(&mut check);

    // The vector statements name `vectors.<table>`: the file is attached
    // under that name on a `:memory:` main, as the vector handle opens it.
    let vectors_file = dir.path().join("vectors.db");
    rusqlite::Connection::open(&vectors_file)
        .unwrap()
        .execute_batch(include_str!("../schema/vectors.sql"))
        .unwrap();
    let embeddings = rusqlite::Connection::open_in_memory().unwrap();
    embeddings
        .execute(
            "ATTACH DATABASE ?1 AS vectors",
            [vectors_file.to_string_lossy().as_ref()],
        )
        .unwrap();
    let mut embedding_check = Check {
        conn: &embeddings,
        checked: 0,
        failures: Vec::new(),
    };
    crate::vectors::declared_rows(&mut check, &mut embedding_check);

    use crate::python_polylogue::fixture::{
        ADDRESSED_META_SQL, BY_MESSAGE_META_SQL, VECTOR_BACKING_SQL,
    };
    let addressed = rusqlite::Connection::open_in_memory().unwrap();
    addressed.execute_batch(VECTOR_BACKING_SQL).unwrap();
    addressed.execute_batch(ADDRESSED_META_SQL).unwrap();
    addressed
        .execute_batch("ALTER TABLE message_embeddings_meta ADD COLUMN request_text TEXT")
        .unwrap();
    let by_message = rusqlite::Connection::open_in_memory().unwrap();
    by_message.execute_batch(BY_MESSAGE_META_SQL).unwrap();
    let mut addressed_check = Check {
        conn: &addressed,
        checked: 0,
        failures: Vec::new(),
    };
    let mut by_message_check = Check {
        conn: &by_message,
        checked: 0,
        failures: Vec::new(),
    };
    crate::python_polylogue::vectors::declared_rows(&mut addressed_check, &mut by_message_check);
    check.failures.extend(embedding_check.failures);
    check.failures.extend(addressed_check.failures);
    check.failures.extend(by_message_check.failures);
    assert!(check.failures.is_empty(), "{:#?}", check.failures);
    assert!(check.checked > 2);
}

#[test]
fn a_statement_whose_columns_differ_from_its_fields_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = crate::Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let pool = crate::ReadPool::open(&archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut check = Check {
        conn: reader.conn().unwrap(),
        checked: 0,
        failures: Vec::new(),
    };
    check.row::<SwappedRow>();
    assert_eq!(
        check.failures,
        [
            "SwappedRow::READ reads columns [\"pk\", \"id\"], but its row has fields [\"id\", \"pk\"]",
            "SwappedRow::INSERT inserts columns [\"pk\", \"id\"], but its row has fields [\"id\", \"pk\"]",
        ]
    );
}

#[test]
fn a_row_inserted_through_its_statement_reads_back_equal() {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE TABLE input_key (pk INTEGER PRIMARY KEY, id TEXT NOT NULL, origin TEXT NOT NULL,
         route TEXT NOT NULL) STRICT",
    )
    .unwrap();
    let rows = [
        InputRefRow {
            pk: InputPk(7),
            id: "input:a".into(),
            origin: "codex".into(),
            route: polylogue_model::Route::Live,
        },
        InputRefRow {
            pk: InputPk(9),
            id: "input:b".into(),
            origin: String::new(),
            route: polylogue_model::Route::Export,
        },
    ];
    for row in &rows {
        conn.insert(&InputRefRow::INSERT, row).unwrap();
    }
    assert_eq!(conn.all(&InputRefRow::ALL, []).unwrap(), rows);
    assert_eq!(
        conn.maybe(&InputRefRow::ALL, []).unwrap().as_ref(),
        Some(&rows[0])
    );
    assert_eq!(
        conn.value::<InputPk>("SELECT max(pk) FROM input_key", [])
            .unwrap(),
        Some(InputPk(9))
    );
}

#[test]
fn a_stored_value_the_field_cannot_hold_names_the_field() {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE TABLE input_key (pk INTEGER, id TEXT, origin TEXT, route TEXT);
         INSERT INTO input_key VALUES (1, 'input:a', 'codex', 'sideways');",
    )
    .unwrap();
    let error = conn.all(&InputRefRow::ALL, []).unwrap_err();
    assert_eq!(
        error.to_string(),
        StoreError::stored(3, "field route: unknown stored name \"sideways\"").to_string()
    );
}

row! {
    /// One field of every kind a column can be declared as.
    struct EveryKind {
        signed: i64,
        small: i32,
        count: u64,
        narrow: u32,
        flag: bool,
        real: f64,
        text: String,
        bytes: Vec<u8>,
        hash: [u8; 32],
        maybe_text: Option<String>,
        maybe_number: Option<i64>,
        session_pk: SessionPk,
        role: Role,
        session: SessionId,
        at: Timestamp,
        json: Json<Vec<String>>,
    }
}

fn every_kind() -> impl Strategy<Value = EveryKind> {
    (
        (
            any::<i64>(),
            any::<i32>(),
            0..=i64::MAX as u64,
            any::<u32>(),
            any::<bool>(),
        ),
        (
            -1e300f64..1e300,
            ".*",
            prop::collection::vec(any::<u8>(), 0..64),
        ),
        (
            any::<[u8; 32]>(),
            any::<Option<String>>(),
            any::<Option<i64>>(),
            any::<i64>(),
        ),
        (
            prop::sample::select(Role::ALL.to_vec()),
            "[a-z]{1,8}",
            -62_000_000_000_000i64..250_000_000_000_000,
            prop::collection::vec(".*", 0..4),
        ),
    )
        .prop_map(
            |(
                (signed, small, count, narrow, flag),
                (real, text, bytes),
                (hash, maybe_text, maybe_number, key),
                (role, native, ms, json),
            )| EveryKind {
                signed,
                small,
                count,
                narrow,
                flag,
                real,
                text,
                bytes,
                hash,
                maybe_text,
                maybe_number,
                session_pk: SessionPk(key),
                role,
                session: SessionId::parse(&format!("codex:{native}")).unwrap(),
                at: Timestamp::from_unix_ms(ms).unwrap(),
                json: Json(json),
            },
        )
}

proptest! {
    #[test]
    fn rows_read_back_from_their_byte_form_and_from_sqlite(rows in prop::collection::vec(every_kind(), 1..8)) {
        let mut bytes = Vec::new();
        for row in &rows {
            row.to_bytes(&mut bytes);
        }
        let mut input = bytes.as_slice();
        let mut read = Vec::new();
        while !input.is_empty() {
            read.push(EveryKind::from_bytes(&mut input).unwrap());
        }
        prop_assert_eq!(&read, &rows);

        let conn = rusqlite::Connection::open_in_memory().unwrap();
        conn.execute_batch(&format!(
            "CREATE TABLE every_kind ({})",
            EveryKind::FIELDS.join(",")
        ))
        .unwrap();
        let insert = Statement::<EveryKind>::built(format!(
            "INSERT INTO every_kind({}) VALUES ({})",
            EveryKind::FIELDS.join(","),
            vec!["?"; EveryKind::FIELDS.len()].join(",")
        ));
        for row in &rows {
            conn.insert(&insert, row).unwrap();
        }
        let select = Statement::<EveryKind>::built(format!(
            "SELECT {} FROM every_kind ORDER BY rowid",
            EveryKind::FIELDS.join(",")
        ));
        prop_assert_eq!(conn.all(&select, []).unwrap(), rows);
    }
}

#[test]
fn a_truncated_byte_form_is_refused() {
    let row = InputRefRow {
        pk: InputPk(300),
        id: "input:a".into(),
        origin: "codex".into(),
        route: polylogue_model::Route::Live,
    };
    let mut bytes = Vec::new();
    row.to_bytes(&mut bytes);
    for end in 0..bytes.len() {
        assert!(
            InputRefRow::from_bytes(&mut &bytes[..end]).is_err(),
            "{end}"
        );
    }
    assert_eq!(InputRefRow::from_bytes(&mut bytes.as_slice()).unwrap(), row);
}

mod columns;
