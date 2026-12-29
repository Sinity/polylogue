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
        let today = request.options.at.is_some() && request.options.view != View::Raw;
        let notice = today.then(|| layout_facts::TODAY.to_owned());
        return Ok((boundary, notice.into_iter().collect()));
    };
    let through = bind::session_read(request).and_then(|bound| bound.successors_through);
    let captures = reader.transcript_captures(&scope.session, at, through)?;
    let inputs = &captures.inputs;
    if inputs.is_empty() {
        return Err(Error::not_found(format!(
            "no recorded source for session {}",
            scope.session
        )));
    }
    if inputs.iter().any(|capture| capture.undated) {
        return Err(Error::not_yet_available(
            "A capture time is unknown. Use a local read position to select the transcript.",
        ));
    }
    let notices: Vec<(String, String)> = inputs
        .iter()
        .map(|capture| {
            let chosen = capture.prefixes.last().map_or_else(
                || format!("no revision at or before {at}"),
                |(revision, _)| describe(*revision),
            );
            let successor = capture
                .successor
                .map_or_else(|| "none recorded".into(), describe);
            let text = format!(
                "Input {} at {at}: {chosen}. Successor: {successor}.",
                capture.input
            );
            (capture.input.clone(), text)
        })
        .collect();
    let all = || {
        let texts: Vec<_> = notices.iter().map(|(_, text)| text.as_str()).collect();
        texts.join("\n")
    };
    if inputs.iter().all(|capture| capture.prefixes.is_empty()) {
        return Err(Error::not_found(all()));
    }
    // A replay starts with fresh rewrite counters. Bind the actual selected
    // revisions, so a late capture within the cutoff invalidates the cursor
    // but a later successor outside it does not.
    let selected: Vec<_> = inputs
        .iter()
        .map(|capture| {
            let numbers = capture.prefixes.iter().map(|(r, _)| r.point.number);
            (&capture.input, numbers.collect::<Vec<_>>())
        })
        .collect();
    let version = polylogue_model::BlobHash::of(
        &serde_json::to_vec(&selected).expect("revision numbers encode"),
    );
    let (past, gaps) = services.replay_transcript(reader, captures)?;
    if past.session(&scope.session)?.is_none() {
        return Err(Error::not_found(format!(
            "Session {} was not stated by the selected captures.\n{}",
            scope.session,
            all()
        )));
    }
    // A session can have hundreds of inputs beside its transcript: file
    // history, tool output, task lists.
    let spoken = past.inputs_with_messages()?;
    let (mut lines, others): (Vec<_>, Vec<_>) = notices
        .into_iter()
        .partition(|(input, _)| spoken.contains(input));
    if !others.is_empty() {
        let text = format!("{} other inputs supply no messages.", others.len());
        lines.push((String::new(), text));
    }
    let notices = lines
        .into_iter()
        .map(|(_, text)| text)
        .chain(gaps)
        .collect();
    boundary.past = Some(past);
    boundary.version = Some(version);
    Ok((boundary, notices))
}
