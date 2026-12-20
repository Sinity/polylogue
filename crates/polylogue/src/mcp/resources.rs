//! Resource templates name single references. They never accept a query.
use super::*;
use polylogue_model::Reference;
use rmcp::model::{ReadResourceResult, ResourceContents, ResourceTemplate};

pub(super) const MANUAL: &str = "polylogue://manual";

pub(super) fn templates() -> Vec<ResourceTemplate> {
    ["session", "annotation", "result"]
        .into_iter()
        .map(|kind| {
            ResourceTemplate::new(format!("polylogue://{kind}/{{id}}"), kind)
                .with_mime_type("text/markdown")
        })
        .chain([
            ResourceTemplate::new("polylogue://page/{id}/contents", "page contents")
                .with_mime_type("text/markdown"),
        ])
        .collect()
}

fn arguments(uri: &str) -> Option<Value> {
    let (kind, encoded) = uri.strip_prefix("polylogue://")?.split_once('/')?;
    let encoded = if kind == "page" {
        encoded.strip_suffix("/contents")?
    } else {
        encoded
    };
    if encoded.is_empty() || encoded.contains(['/', '?', '#']) {
        return None;
    }
    let id = percent_encoding::percent_decode_str(encoded)
        .decode_utf8()
        .ok()?;
    let reference = Reference::parse(&format!("{kind}:{id}")).ok()?;
    match (kind, &reference) {
        ("session", Reference::Session(_)) | ("annotation", Reference::Annotation(_)) => {
            Some(json!({"references":[reference.to_string()],"steps":[{"verb":"read"}]}))
        }
        ("page", Reference::Page(_)) => Some(
            json!({"references":[reference.to_string()],"steps":[{"verb":"read","view":"contents"}]}),
        ),
        ("result", Reference::Result { row: None, .. }) => {
            Some(json!({"selection":reference.to_string()}))
        }
        _ => None,
    }
}

pub(super) async fn read(
    server: &Server,
    uri: String,
    context: RequestContext<RoleServer>,
) -> Result<ReadResourceResult, McpError> {
    let mut result = ReadResourceResult::new(vec![]).with_ttl_ms(0);
    let text = if uri == MANUAL {
        crate::explain::text()
    } else {
        let rows = arguments(&uri)
            .ok_or_else(|| McpError::resource_not_found("unknown Polylogue resource", None))?;
        let connection = Arc::default();
        let (text, answer) = answer_call(
            &server.target,
            "polylogue_read",
            Map::from_iter([("arguments".into(), rows)]),
            deadline_ms(&context),
            &context.ct,
            context
                .meta
                .get("claudecode/toolUseId")
                .and_then(Value::as_str)
                .map(str::to_owned),
            &connection,
        )
        .await
        .map_err(|error| McpError::invalid_params(error, None))?;
        if let Some(failure) = answer.failure() {
            return Err(McpError::new(
                ErrorCode::INTERNAL_ERROR,
                text,
                Some(json!(failure)),
            ));
        }
        if !context.ct.is_cancelled()
            && let Some(tag) = connection.reply_id()
        {
            result
                .meta
                .get_or_insert_default()
                .insert(DISPLAY_TAG.into(), json!(tag));
            server.displays.locked().insert(context.id, connection);
        }
        text
    };
    result
        .contents
        .push(ResourceContents::text(text, uri).with_mime_type("text/markdown"));
    Ok(result)
}
