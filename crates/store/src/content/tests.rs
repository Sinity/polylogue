use super::*;

fn index() -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    crate::schema::create_index(&conn).unwrap();
    conn
}

#[test]
fn pieces_lie_one_after_another_in_groups_and_a_long_piece_is_alone() {
    let mut packer = Packer::default();
    let short: Vec<Vec<u8>> = (0..40)
        .map(|n| format!("{{\"synthetic\":{n},\"walrus\":\"counted the tide\"}}").into_bytes())
        .collect();
    let long = vec![b'x'; GROUP_BYTES + 1];
    let mut placed = Vec::new();
    for (n, piece) in short.iter().enumerate() {
        placed.push(packer.add(piece).unwrap());
        if n == 19 {
            placed.push(packer.add(&long).unwrap());
        }
    }
    let empty = packer.add(b"").unwrap();
    let groups = packer.finish().unwrap();
    // Twenty pieces, then the long one alone, then the other twenty and the
    // empty one.
    assert_eq!(groups.0.len(), 3);
    assert_eq!(placed[0].group, 0);
    assert_eq!(placed[19].group, 0);
    assert_eq!((placed[20].group, placed[20].start), (1, 0));
    assert_eq!((placed[21].group, placed[21].start), (2, 0));
    assert_eq!(placed[1].start, placed[0].length);
    assert_eq!(empty.group, 2);
    let mut pieces: Vec<&[u8]> = short.iter().map(Vec::as_slice).collect();
    pieces.insert(20, &long);
    for (piece, placed) in pieces.iter().zip(&placed) {
        assert_eq!(groups.read(*placed).unwrap(), *piece);
    }
    assert_eq!(groups.read(empty).unwrap(), b"");
}

#[test]
fn a_group_alone_holding_an_empty_piece_is_made() {
    let mut packer = Packer::default();
    let placed = packer.add(b"").unwrap();
    let groups = packer.finish().unwrap();
    assert_eq!(groups.0.len(), 1);
    assert_eq!(groups.read(placed).unwrap(), b"");
}

#[test]
fn parts_read_back_as_written_and_damaged_parts_refuse() {
    let parts: [&[u8]; 4] = [b"{\"head\":1}", b"", &[b'a'; 300], b"[]"];
    let joined = join_parts(&parts);
    let ranges = super::parts(&joined).unwrap();
    assert_eq!(ranges.len(), 4);
    for (part, range) in parts.iter().zip(ranges) {
        assert_eq!(&joined[range], *part);
    }
    assert!(super::parts(&joined[..joined.len() - 1]).is_err());
    let mut longer = joined.clone();
    longer.push(0);
    assert!(super::parts(&longer).is_err());
    assert!(super::parts(&[]).is_err());
}

#[test]
fn a_stored_group_is_one_row_per_body_and_leaves_once_nothing_names_it() {
    let conn = index();
    let mut packer = Packer::default();
    let placed = packer.add(b"{\"fields\":true}").unwrap();
    let groups = packer.finish().unwrap();
    let first = StoredGroupRows::new(&groups).place(&conn, placed).unwrap();
    let again = StoredGroupRows::new(&groups).place(&conn, placed).unwrap();
    assert_eq!(first, again);
    let count = |conn: &Connection| -> i64 {
        conn.query_row("SELECT count(*) FROM content_group", [], |r| r.get(0))
            .unwrap()
    };
    assert_eq!(count(&conn), 1);
    let mut reader = Reader::default();
    assert_eq!(reader.bytes(&conn, first).unwrap(), b"{\"fields\":true}");
    // A text names its group: it stays.
    conn.execute(
        "INSERT INTO text(hash,group_id,start,length) VALUES (x'00',?1,0,1)",
        [first.group],
    )
    .unwrap();
    release(&conn, first.group).unwrap();
    assert_eq!(count(&conn), 1);
    conn.execute("DELETE FROM text", []).unwrap();
    release(&conn, first.group).unwrap();
    assert_eq!(count(&conn), 0);
    // The key of a removed group is never given to another.
    let mut packer = Packer::default();
    let placed = packer.add(b"{\"other\":true}").unwrap();
    let groups = packer.finish().unwrap();
    let second = StoredGroupRows::new(&groups).place(&conn, placed).unwrap();
    assert!(second.group > first.group);
}

fn disk_index(path: &Path, workers: usize) -> Connection {
    let conn = crate::archive::open_write(path, 8).unwrap();
    crate::schema::create_index(&conn).unwrap();
    register_group_writer(&conn, workers).unwrap();
    conn
}

#[test]
fn content_streams_publish_their_bytes_with_the_index_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("index.db");
    let mut writer = disk_index(&path, 8);
    let reader = crate::archive::open_read(&path).unwrap();
    let tx = writer.transaction().unwrap();
    let mut placed = Vec::new();
    // The first bytes of these hashes assign the groups to distinct files.
    let groups: Vec<_> = (0..files::STREAMS)
        .map(|lane| {
            (0..)
                .map(|n| {
                    let message = format!("synthetic group in stream {lane}, variant {n}");
                    let group = Group::compress(message.as_bytes()).unwrap();
                    (message, group)
                })
                .find(|(_, group)| group.hash[0] as usize % files::STREAMS == lane)
                .unwrap()
        })
        .collect();
    for (message, group) in &groups {
        let id = store(&tx, group).unwrap();
        let piece = ContentRange {
            group: id,
            start: 0,
            length: message.len() as i64,
        };
        placed.push(piece);
    }
    // Composition can read just-placed groups before commit.
    for ((message, _), &piece) in groups.iter().zip(&placed) {
        assert_eq!(
            Reader::default().bytes(&tx, piece).unwrap(),
            message.as_bytes()
        );
    }
    assert_eq!(
        reader
            .query_row("SELECT count(*) FROM content_group", [], |row| row
                .get::<_, i64>(0))
            .unwrap(),
        0,
    );
    tx.commit().unwrap();
    for (stream, ((message, group), piece)) in groups.iter().zip(placed).enumerate() {
        let bytes = std::fs::read(files::path(&path, stream)).unwrap();
        assert_eq!(bytes, group.body);
        assert_eq!(
            Reader::default().bytes(&reader, piece).unwrap(),
            message.as_bytes()
        );
    }
}

#[cfg(feature = "faults")]
#[test]
fn aborted_content_publication_leaves_no_index_reference_and_retries() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("aborted-content-publication.db");
    let mut writer = disk_index(&path, 4);
    let group = Group::compress(b"test group after interrupted publish").unwrap();
    let tx = writer.transaction().unwrap();
    store(&tx, &group).unwrap();
    crate::fault::arm(
        "content.before_publish",
        "aborted-content-publication.db",
        crate::fault::Action::Fail,
        0,
        1,
    );
    assert!(tx.commit().is_err());
    drop(writer);

    let mut writer = crate::archive::open_write(&path, 8).unwrap();
    assert_eq!(
        writer
            .query_row("SELECT count(*) FROM content_group", [], |row| row
                .get::<_, i64>(0))
            .unwrap(),
        0,
    );
    let tx = writer.transaction().unwrap();
    let id = store(&tx, &group).unwrap();
    tx.commit().unwrap();
    let piece = ContentRange {
        group: id,
        start: 0,
        length: 36,
    };
    assert_eq!(
        Reader::default().bytes(&writer, piece).unwrap(),
        b"test group after interrupted publish"
    );
}

#[test]
fn a_pinned_content_reader_keeps_the_open_index_files() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("index.db");
    let writer = disk_index(&path, 8);
    let group = Group::compress(b"original content").unwrap();
    let id = store(&writer, &group).unwrap();
    drop(writer);

    let reader = crate::archive::open_read(&path).unwrap();
    reader.execute_batch("BEGIN").unwrap();
    reader
        .query_row(
            "SELECT id, pl_pin_content() FROM content_group",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap();
    crate::index::file::remove_database(&path).unwrap();

    let writer = disk_index(&path, 8);
    store(&writer, &Group::compress(b"replacement content").unwrap()).unwrap();
    let piece = ContentRange {
        group: id,
        start: 0,
        length: 16,
    };
    assert_eq!(
        Reader::default().bytes(&reader, piece).unwrap(),
        b"original content"
    );
}

#[test]
fn write_connections_append_after_one_another_in_the_same_content_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("index.db");
    let first = disk_index(&path, 8);
    let second = crate::archive::open_write(&path, 8).unwrap();
    let groups: Vec<_> = (0..)
        .map(|n| {
            let value = format!("same stream, different piece {n}");
            let group = Group::compress(value.as_bytes()).unwrap();
            (value, group)
        })
        .filter(|(_, group)| (group.hash[0] as usize).is_multiple_of(files::STREAMS))
        .take(3)
        .collect();
    // The first connection must refresh its offset after the second writes.
    let ids = [
        store(&first, &groups[0].1).unwrap(),
        store(&second, &groups[1].1).unwrap(),
        store(&first, &groups[2].1).unwrap(),
    ];
    for ((value, _), id) in groups.iter().zip(ids) {
        let piece = ContentRange {
            group: id,
            start: 0,
            length: value.len() as i64,
        };
        assert_eq!(
            Reader::default().bytes(&second, piece).unwrap(),
            value.as_bytes()
        );
    }
}
