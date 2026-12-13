use super::*;

#[test]
fn split_read_items_compare_content_and_keep_the_source() {
    fn pages(cursor: &str, source: &str) -> [Value; 2] {
        let item = json!({
            "source": {"ref": source},
            "kind": {"kind": "indicator", "text": "źródło", "expand": {
                "request_id": cursor, "arguments": {"steps": [{"cursor": cursor}]}
            }}
        })
        .to_string();
        let hash = blake3::hash(item.as_bytes()).to_hex().to_string();
        let split = item.find(cursor).unwrap() + 2;
        let (head, tail) = item.split_at(split);
        let total = item.chars().count();
        let part = |text: &str, from, until| {
            json!({"items": [{"source": {"ref": "reading"}, "kind": {
                "kind": "fragment", "text": text, "until": until, "total": total,
                "position": {"item_hash": hash, "character": from}
            }}]})
        };
        [
            part(head, 0, head.chars().count()),
            part(tail, head.chars().count(), total),
        ]
    }

    let read = |pages: [Value; 2]| -> Result<Vec<Value>, String> {
        let mut pending = None;
        pages
            .iter()
            .map(|page| page_content(page, &mut pending))
            .collect()
    };
    let first = read(pages("aaaa", "message:a")).unwrap();
    assert_eq!(first, read(pages("bbbb", "message:a")).unwrap());
    assert_ne!(first, read(pages("bbbb", "message:b")).unwrap());

    let mut incomplete = pages("aaaa", "message:a");
    incomplete[1]["items"][0]["kind"]["position"]["character"] = json!(0);
    assert!(read(incomplete).is_err());

    let mut corrupt = pages("aaaa", "message:a");
    let text = &mut corrupt[1]["items"][0]["kind"]["text"];
    let mut tail = text.as_str().unwrap().chars();
    assert_ne!(tail.next(), Some('!'));
    *text = json!(format!("!{}", tail.as_str()));
    assert!(read(corrupt).is_err());
}
