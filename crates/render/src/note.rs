//! An authored record as the notes it holds, in text: what a reader asks a
//! note for is its words and what it links to, not the request that wrote it.
//! The JSON formats and the web page's stored record keep the whole request.
use serde_json::{Map, Value};

/// The facts beside a record that are kept by annotation.
const BESIDE: [&str; 4] = ["methods", "resolutions", "registrations", "checks"];

/// The notes a record holds, or the one of them the reader asked for.
/// `None` when it holds none.
pub(crate) fn text(type_name: &str, data: &Value) -> Option<String> {
    let record = &data["record"];
    let notes: Vec<&Value> = match type_name {
        "authored" => record["prepared"]["effect"]["annotations"]
            .as_array()?
            .iter()
            .collect(),
        "annotation" => vec![&record["annotation"]],
        _ => return None,
    };
    if notes.is_empty() || notes.iter().any(|note| !note["kind"].is_string()) {
        return None;
    }
    let selected = data["selection"]["selected"].as_str();
    let asked = notes.iter().find(|note| {
        let id = note["id"].as_str();
        selected
            .and_then(|selected| selected.rsplit_once('@'))
            .is_some_and(|(_, revision)| Some(revision) == id)
    });
    let shown = match asked {
        Some(note) => std::slice::from_ref(note),
        None => notes.as_slice(),
    };
    let texts: Vec<String> = shown.iter().map(|note| one(note, data)).collect();
    Some(texts.join("\n\n"))
}

fn one(note: &Value, data: &Value) -> String {
    let word = |name: &str| note[name].as_str();
    let mut heading = word("kind").unwrap_or_default().to_owned();
    if let Some(key) = word("key") {
        heading.push(' ');
        heading.push_str(key);
    }
    for (before, name) in [(" · ", "author"), (" · ", "created_at")] {
        if let Some(value) = word(name) {
            heading.push_str(before);
            heading.push_str(value);
        }
    }
    if let Some(root) = data["concurrent_roots"][word("id").unwrap_or_default()].as_str() {
        heading.push_str(&format!(" · concurrent head of annotation:{root}"));
    }
    let mut parts = vec![heading];
    parts.extend(Some(value(&note["value"])).filter(|value| !value.is_empty()));
    let mut lines: Vec<String> = note["links"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|link| {
            Some(format!(
                "{}: {}",
                link["role"].as_str()?.replace('_', " "),
                link["reference"].as_str()?
            ))
        })
        .collect();
    if let Some(until) = word("valid_until") {
        lines.push(format!("valid until: {until}"));
    }
    let id = word("id").unwrap_or_default();
    for name in BESIDE {
        let fact = &data[name][id];
        if !fact.is_null() {
            lines.push(format!("{name}: {fact}"));
        }
    }
    if let Some(root) = word("root") {
        lines.push(format!(
            "what was said about it: polylogue 'annotations where links_to:annotation:{root}'"
        ));
    }
    parts.push(lines.join("\n"));
    parts.join("\n\n")
}

/// The note's words first, then its other values by name.
fn value(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        Value::Object(fields) => object(fields),
        other => other.to_string(),
    }
}

fn object(fields: &Map<String, Value>) -> String {
    let words = ["text", "question"]
        .into_iter()
        .find(|name| fields.get(*name).is_some_and(Value::is_string));
    let mut out: Vec<String> = words
        .and_then(|name| fields[name].as_str())
        .map(str::to_owned)
        .into_iter()
        .collect();
    let rest: Vec<String> = fields
        .iter()
        .filter(|(name, value)| Some(name.as_str()) != words && !value.is_null())
        .map(|(name, value)| match value {
            Value::String(text) => format!("{name}: {text}"),
            other => format!("{name}: {other}"),
        })
        .collect();
    if !rest.is_empty() {
        out.push(rest.join("\n"));
    }
    out.join("\n\n")
}
