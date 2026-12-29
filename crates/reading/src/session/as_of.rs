//! A transcript's cutoff is a capture boundary. Context and message
//! selections still name their own anchor independently of annotation time.
use super::*;
use polylogue_store::read::CapturedRevision;

fn describe(revision: CapturedRevision) -> String {
    let point = revision.point;
    let at = revision
        .seen_at
        .and_then(polylogue_model::Timestamp::from_unix_ms)
        .map_or_else(|| "time unknown".into(), |at| at.to_string());
    format!(
        "chain {} revision {} ({} bytes, captured {at})",
        point.chain, point.number, point.length
    )
}

pub(super) fn open<'a>(
    reader: &'a Reader<'_>,
    services: &impl ReadServices,
    request: &ReadRequest,
    scope: &Scope,
) -> Result<(Option<Reader<'a>>, Vec<String>), Error> {
    let Some(at) = &request.options.at else {
        return Ok((None, Vec::new()));
    };
    if request.options.view != View::Transcript || scope.logical || scope.range.is_some() {
        return Ok((None, Vec::new()));
    }
    let captures = reader.transcript_captures(&scope.session, at)?;
    if captures.is_empty() {
        return Err(Error::not_found(format!(
            "no recorded source for session {}",
            scope.session
        )));
    }
    if captures.iter().any(|capture| capture.undated) {
        return Err(Error::not_yet_available(
            "A capture time is unknown. Use a local read position to select the transcript.",
        ));
    }
    let mut notices = Vec::new();
    for capture in &captures {
        let chosen = capture.prefixes.last().map_or_else(
            || format!("no revision at or before {at}"),
            |(revision, _)| describe(*revision),
        );
        let successor = capture
            .successor
            .map_or_else(|| "none recorded".into(), describe);
        notices.push(format!(
            "Input {} at {at}: {chosen}. Successor: {successor}.",
            capture.input
        ));
    }
    if captures.iter().all(|capture| capture.prefixes.is_empty()) {
        return Err(Error::not_found(notices.join("\n")));
    }
    let past = services.replay_transcript(reader, captures)?;
    if past.session(&scope.session)?.is_none() {
        return Err(Error::not_found(format!(
            "Session {} was not stated by the selected captures.\n{}",
            scope.session,
            notices.join("\n")
        )));
    }
    Ok((Some(past), notices))
}
