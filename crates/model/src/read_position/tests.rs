use super::*;

#[test]
fn the_text_form_round_trips_and_refuses_other_text() {
    let position = ReadPosition::parse("i1:7:40:3:12").unwrap();
    assert_eq!(position.inputs, 40);
    assert_eq!(position.to_string(), "i1:7:40:3:12");
    for bad in [
        "",
        "i1:7:40",
        "i1:7:40:3:12:9",
        ":1:2:3:4",
        "i1:-1:2:3:4",
        "i 1:1:2:3:4",
    ] {
        assert_eq!(ReadPosition::parse(bad), None, "{bad}");
    }
}

#[test]
fn the_json_form_accepts_what_the_text_form_accepts_and_nothing_else() {
    let json = |instance: &str, index: i64| {
        serde_json::json!({
            "index_instance": instance, "index": index,
            "inputs": 40, "authored": 3, "queries": 12,
        })
    };
    let read: ReadPosition = serde_json::from_value(json("i1", 7)).unwrap();
    assert_eq!(read, ReadPosition::parse("i1:7:40:3:12").unwrap());
    assert_eq!(
        serde_json::from_value::<ReadPosition>(serde_json::to_value(&read).unwrap()).unwrap(),
        read
    );
    for (instance, index) in [("i1", -1), ("", 7), ("i 1", 7), ("i:1", 7)] {
        assert!(
            serde_json::from_value::<ReadPosition>(json(instance, index)).is_err(),
            "{instance:?} {index}"
        );
    }
}
