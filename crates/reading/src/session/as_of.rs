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

/// Coverage and the advertised position belong to the pinned archive.
/// Only transcript composition and layout run on the selected prefixes.
pub(super) struct Boundary<'a, 'pool> {
    pub source: &'a Reader<'pool>,
    past: Option<Reader<'a>>,
    pub version: Option<polylogue_model::BlobHash>,
}

impl Boundary<'_, '_> {
    pub fn reader(&self) -> &Reader<'_> {
        self.past.as_ref().unwrap_or(self.source)
    }
}

pub(super) fn open<'a, 'pool>(
    reader: &'a Reader<'pool>,
    services: &impl ReadServices,
    request: &ReadRequest,
    scope: &Scope,
) -> Result<(Boundary<'a, 'pool>, Vec<String>), Error> {
    let mut boundary = Boundary {
        source: reader,
        past: None,
        version: None,
    };
    let Some(at) = request.options.at.as_ref().filter(|_| {
        request.options.view == View::Transcript && !scope.logical && scope.range.is_none()
    }) else {
        return Ok((boundary, Vec::new()));
    };
    let through = bind::session_read(request).and_then(|bound| bound.successors_through);
    let captures = reader.transcript_captures(&scope.session, at, through)?;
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
    // A replay starts with fresh rewrite counters. Bind the actual selected
    // revisions, so a late capture within the cutoff invalidates the cursor
    // but a later successor outside it does not.
    let selected: Vec<_> = captures
        .iter()
        .map(|capture| {
            (
                &capture.input,
                capture
                    .prefixes
                    .iter()
                    .map(|(r, _)| r.point.number)
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let version = polylogue_model::BlobHash::of(
        &serde_json::to_vec(&selected).expect("revision numbers encode"),
    );
    let past = services.replay_transcript(reader, captures)?;
    if past.session(&scope.session)?.is_none() {
        return Err(Error::not_found(format!(
            "Session {} was not stated by the selected captures.\n{}",
            scope.session,
            notices.join("\n")
        )));
    }
    boundary.past = Some(past);
    boundary.version = Some(version);
    Ok((boundary, notices))
}
