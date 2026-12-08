//! HTTP links derived from the request and its operation declaration.
use command_surface::{Access, Failure, FailureKind, OperationDeclarations, RunnableRequest};
use serde_json::Value;

/// Where a person follows a ready call in the web reader: the reader's
/// page for a line (an operation with declared steps), at its HTTP route
/// without the `/api/v1` prefix; the API route for anything else. A call
/// that writes has no link.
pub fn reader_url(
    declarations: &OperationDeclarations,
    request: &RunnableRequest,
) -> Result<String, Failure> {
    if !only_reads(request) {
        return Err(Failure::new(
            FailureKind::BadRequest,
            "a link runs only a line whose steps read",
        ));
    }
    let url = http_url(declarations, request)?;
    Ok(
        match (
            declarations.steps(&request.operation, "steps"),
            url.strip_prefix("/api/v1"),
        ) {
            (Some(_), Some(page)) => page.to_owned(),
            _ => url,
        },
    )
}

/// A GET carries a line whose steps only read (docs/web.md, routes); any
/// other call is shown as its command, never as a link the reader would
/// refuse.
fn only_reads(request: &RunnableRequest) -> bool {
    request
        .arguments
        .get("steps")
        .and_then(Value::as_array)
        .is_none_or(|steps| {
            steps
                .iter()
                .all(|step| matches!(step["verb"].as_str(), Some("read" | "brief")))
        })
}

/// Encode the operation's complete HTTP form; no cursor parsing, target
/// selection or option defaults occur here. Complex fields use JSON.
pub fn http_url(
    declarations: &OperationDeclarations,
    request: &RunnableRequest,
) -> Result<String, Failure> {
    let operation = declarations
        .descriptions()
        .iter()
        .find(|description| description.spec.name == request.operation)
        .ok_or_else(|| Failure::new(FailureKind::BadRequest, "unknown operation"))?;
    let path = operation
        .spec
        .http_route
        .as_deref()
        .ok_or_else(|| Failure::new(FailureKind::BadRequest, "operation has no HTTP route"))?;
    if operation.spec.access != Access::Read
        || !path.starts_with('/')
        || path.starts_with("//")
        || path.contains(['?', '#'])
        || !crate::html::safe_url(path)
    {
        return Err(Failure::new(
            FailureKind::BadRequest,
            "read navigation requires a local GET operation",
        ));
    }
    let arguments = serde_json::to_value(request)
        .map_err(|error| Failure::new(FailureKind::BadRequest, error.to_string()))?;
    let fields = arguments.as_object().ok_or_else(|| {
        Failure::new(
            FailureKind::BadRequest,
            "read HTTP arguments must be an object",
        )
    })?;
    let mut url = path.to_owned();
    let mut first = true;
    for (name, value) in fields {
        // Null is a supplied wire value; only an absent field selects defaults.
        let values = match value {
            Value::Array(values) => values.as_slice(),
            _ => std::slice::from_ref(value),
        };
        for value in values {
            let value = match value {
                Value::String(value) => value.clone(),
                _ => value.to_string(),
            };
            url.push(if first { '?' } else { '&' });
            first = false;
            url.push_str(&crate::html::encode_path_segment(name));
            url.push('=');
            url.push_str(&crate::html::encode_path_segment(&value));
        }
    }
    Ok(url)
}

#[cfg(test)]
mod tests;
