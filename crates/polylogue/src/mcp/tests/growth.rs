use super::*;
use polylogue_growth::{Control, Fails, Family, Growth, Work};

#[test]
fn linked_attachments_in_structured_results() {
    let run = |size: u64, work: &mut Work, passes: u64, inline: bool| {
        let expected = json!({
            "caption": "a quote \" and a line\nλ".repeat(size as usize),
            "attachment": {"ref": "attachment:synthetic", "bytes": size * 4096},
        });
        let mut value = expected.clone();
        if inline {
            value["attachment"]["body"] = "x".repeat(size as usize * 4096).into();
        }
        for _ in 0..passes {
            let answer = Answer::ok(value.clone());
            let wire = work.measure(|| {
                let result =
                    tool_result(Ok((String::new(), answer)), command_surface::Format::Json);
                serde_json::to_vec(&result).unwrap()
            });
            work.count("wire_bytes", wire.len() as u64);
            let result: Value = serde_json::from_slice(&wire).unwrap();
            work.answer(&result["structuredContent"]["value"], &expected);
        }
    };
    Family {
        name: "encode.mcp",
        size: "caption lines beside a linked attachment",
        costs: &[("wire_bytes", Growth::Linear)],
    }
    .check(
        |n, w| run(n, w, 1, false),
        &[
            Control {
                name: "serializes each reply twice",
                fails: Fails::CostsMore("wire_bytes"),
                run: &|n, w| run(n, w, 2, false),
            },
            Control {
                name: "inlines the attachment in the descriptor",
                fails: Fails::Answers,
                run: &|n, w| run(n, w, 1, true),
            },
        ],
    );
}
