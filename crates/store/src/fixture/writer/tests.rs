use super::*;

#[test]
fn fixture_keeps_each_inputs_stored_bytes_and_committed_parse_position() {
    let mut fixture = WriterArchive::new();
    fixture.write("alpha", prose("alpha", 1, 1_000, "first"));
    fixture.write("beta", prose("beta", 1, 2_000, "other input"));
    fixture.write("alpha", prose("alpha", 2, 3_000, "appended"));
    let pool = ReadPool::open(&fixture.archive).unwrap();
    let reader = pool.reader().unwrap();
    let blobs = reader.blob_reader().unwrap();
    for (input, expected) in [("input-alpha", &b"r\nr\n"[..]), ("input-beta", &b"r\n"[..])] {
        let position = reader.latest_chain(input).unwrap().unwrap();
        assert_eq!(position.state.parsed_to(), expected.len() as u64);
        assert_eq!(position.stored, expected.len() as u64);
        let chain = reader
            .stored_chain(input, position.chain, position.stored)
            .unwrap();
        assert_eq!(
            chain.read_range(&blobs, 0, position.stored).unwrap(),
            expected
        );
    }
    assert_eq!(
        reader
            .messages(&sid("alpha"), false)
            .unwrap()
            .iter()
            .map(Message::text)
            .collect::<Vec<_>>(),
        ["first", "appended"]
    );
    assert_eq!(
        reader.messages(&sid("beta"), false).unwrap()[0].text(),
        "other input"
    );
}

#[test]
fn grouped_inputs_can_be_reparsed_and_extended_independently() {
    let mut fixture = WriterArchive::new();
    let session = |id: &str| Session::new(sid(id), SessionKind::Main);
    fixture.write_many(vec![
        (session("alpha"), prose("alpha", 1, 1_000, "first")),
        (session("beta"), prose("beta", 1, 2_000, "second")),
    ]);
    fixture.reparse_session(
        "input-alpha",
        session("alpha"),
        prose("alpha", 1, 1_000, "revised"),
    );
    fixture.write("beta", prose("beta", 2, 3_000, "appended"));
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let texts = |id| {
        reader
            .messages(&sid(id), false)
            .unwrap()
            .iter()
            .map(Message::text)
            .collect::<Vec<_>>()
    };
    assert_eq!(texts("alpha"), ["revised"]);
    assert_eq!(texts("beta"), ["second", "appended"]);
}
