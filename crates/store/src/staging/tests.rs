use super::*;
use crate::{Archive, Batch, Change, InputKey, Observation, Writer};

#[test]
fn encoding_scratch_is_seekable_and_unlinked() {
    use std::io::{Read as _, Seek as _, Write as _};
    use std::os::unix::fs::MetadataExt as _;

    let directory = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
    let bytes = b"source bytes stay readable through the seekable encoding";

    let mut spool = encoding_file(&archive.root).unwrap();
    assert_eq!(spool.metadata().unwrap().nlink(), 0);
    spool.write_all(bytes).unwrap();
    spool.rewind().unwrap();
    let mut body = Vec::new();
    spool.read_to_end(&mut body).unwrap();
    assert_eq!(body, bytes);

    let (prepared, ()) = archive
        .prepare_stream(&bytes[..], |reader| {
            let mut decoded = Vec::new();
            reader.read_to_end(&mut decoded)?;
            assert_eq!(decoded, bytes);
            Ok(())
        })
        .unwrap();
    assert_eq!(prepared.hash(), BlobHash::of(bytes));
    drop(prepared);
    assert!(
        std::fs::read_dir(archive.staging_dir())
            .unwrap()
            .next()
            .is_none()
    );
}

/// The writer copies a staged encoding into the segment as it is: it checks
/// the encoding's length and digest against the descriptor its preparation
/// computed, and never reads the staged bytes back to decode them. A staged
/// file replaced by same-length bytes that are no encoding at all, with a
/// descriptor naming them, is therefore stored; only a later read, which
/// decodes, finds it invalid.
#[test]
fn writer_never_decodes_staged_input() {
    let directory = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(directory.path()).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let bytes = b"source bytes the writer stores without decoding them\n";
    let (new_blob, file) = archive.prepare_blob(bytes).unwrap();
    let mut file = file.expect("a new blob has a staged file");
    let undecodable = vec![0xa5u8; usize::try_from(file.descriptor.stored_len).unwrap()];
    file.replace_encoding(&undecodable);
    file.descriptor.encoded_hash = hashed_blobs::Hash::of(&undecodable);
    let batch = Batch {
        input: InputKey {
            id: "staged".into(),
            format: "test-bytes".into(),
            route: polylogue_model::Route::Live,
        },
        change: Change::First,
        observation: Some(Observation {
            machine: "test-machine".into(),
            host: "test-host".into(),
            path: "/home/op/staged".into(),
            path_bytes: b"/home/op/staged".to_vec(),
            facts: None,
            seen_at_ms: 1,
            import: None,
            container: None,
            database: None,
        }),
        continues: false,
        new_blob: Some(new_blob),
        blobs: Vec::new(),
        length: bytes.len() as u64,
        parse: Vec::new(),
        capture_read: None,
        release: Default::default(),
    };
    let results = writer
        .store_group(vec![PreparedBatch {
            batch,
            files: vec![file],
        }])
        .unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(
        results[0].as_ref().unwrap().stored.length,
        bytes.len() as u64
    );
    let read = archive
        .blobs()
        .unwrap()
        .read(&hashed_blobs::Hash::of(bytes))
        .and_then(|mut reader| {
            let mut out = Vec::new();
            std::io::Read::read_to_end(&mut reader, &mut out)?;
            Ok(out)
        });
    assert!(read.is_err(), "{read:?}");
}
