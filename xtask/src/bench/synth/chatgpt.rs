//! A ChatGPT export: a zip holding `conversations.json`, an array of
//! conversations whose `mapping` is a tree of nodes from an empty root, each
//! message a node whose parent is the one before. The array is streamed into
//! the zip one conversation at a time.
use super::{Component, Input, Out, Plan, Rng, civil, text};
use crate::bench::sample::Part;
use serde_json::{Map, json};
use std::io::Write;

pub(super) fn write(plan: &Plan, chats: &[&Component], out: &mut Out) -> Result<(), String> {
    let last = chats
        .iter()
        .flat_map(|c| &c.sessions)
        .map(|s| s.start_ms)
        .max()
        .unwrap_or(0);
    let ((y, m, d), ..) = civil(last);
    let rel = format!("exports/chatgpt-{y:04}-{m:02}-{d:02}-synthetic.zip");
    let path = out.path(&rel)?;
    let failed = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let file = std::fs::File::create(&path).map_err(|e| failed(&e))?;
    let mut zip = zip::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default()
        .last_modified_time(zip::DateTime::default())
        .large_file(true);
    zip.start_file("conversations.json", options)
        .map_err(|e| failed(&e))?;
    let mut logical = 0u64;
    let mut put = |zip: &mut zip::ZipWriter<std::fs::File>, bytes: &[u8]| {
        logical += bytes.len() as u64;
        zip.write_all(bytes).map_err(|e| failed(&e))
    };
    put(&mut zip, b"[")?;
    for (n, session) in chats.iter().flat_map(|c| &c.sessions).enumerate() {
        if n > 0 {
            put(&mut zip, b",")?;
        }
        let mut rng = Rng::new(plan.seed, &format!("chatgpt/{}", session.native));
        let root = rng.uuid('4');
        let mut mapping = Map::new();
        let mut previous = root.clone();
        let mut ids = vec![root.clone()];
        let sizes = {
            let weights: Vec<f64> = (0..session.messages)
                .map(|_| text::exponential(&mut rng))
                .collect();
            text::split(session.text_bytes, &weights)
        };
        let mut at = session.start_ms as f64 / 1000.0;
        let mut nodes = Vec::new();
        for (i, size) in sizes.into_iter().enumerate() {
            let id = rng.uuid('4');
            at += 5.0 + rng.below(120) as f64;
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            let words = text::prose(&mut rng, size as usize);
            nodes.push(json!({"id": id, "message": {
                "id": id, "author": {"role": role, "name": null, "metadata": {}},
                "create_time": at, "update_time": null,
                "content": {"content_type": "text", "parts": [words]},
                "status": "finished_successfully", "end_turn": (role == "assistant").then_some(true),
                "weight": 1.0, "metadata": if role == "assistant" { json!({"model_slug": "gpt-6"}) } else { json!({}) },
                "recipient": "all", "channel": null}, "parent": previous, "children": []}));
            previous = id.clone();
            ids.push(id);
        }
        mapping.insert(
            root.clone(),
            json!({"id": root, "message": null, "parent": null, "children": []}),
        );
        for node in nodes {
            mapping.insert(node["id"].as_str().unwrap_or_default().to_owned(), node);
        }
        for pair in ids.windows(2) {
            mapping[&pair[0]]["children"] = json!([pair[1]]);
        }
        let title = text::prose(&mut rng, 24);
        let conversation = json!({
            "id": session.native, "conversation_id": session.native, "title": title.trim(),
            "create_time": session.start_ms as f64 / 1000.0, "update_time": at,
            "current_node": previous, "default_model_slug": "gpt-6",
            "is_archived": false, "is_starred": null, "mapping": mapping,
        });
        put(&mut zip, conversation.to_string().as_bytes())?;
    }
    put(&mut zip, b"]")?;
    zip.finish().map_err(|e| failed(&e))?;
    out.record(
        &rel,
        logical,
        false,
        Input {
            origin: "chatgpt",
            walked: "export",
            at_ms: last,
            part: Part::Export,
        },
    )
}
