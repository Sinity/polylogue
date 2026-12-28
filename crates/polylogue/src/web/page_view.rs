//! `/page/NAME`: a page read in full, drawn as its address says
//! (docs/web-views.md). The read is the line every client sends, followed
//! to its last page; the look and the selection are the browser's alone and
//! never reach it.
use super::*;
use crate::protocol::line::{LineAnswer, StepAnswer, StepOutcome};
use command_surface::{Failure, FailureKind};
use polylogue_model::page::look::Look;
use polylogue_model::read::{ItemKind, ReadItem, ReadPage};
use serde::Deserialize as _;

/// How often a page that changes while it is read is started again.
const STARTS: usize = 3;

pub(super) async fn page(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    UrlPath(name): UrlPath<String>,
    Query(parameters): Query<Vec<(String, String)>>,
) -> HttpResponse {
    let target = format!("page:{name}");
    let (mut levels, mut kept, mut selected, mut reads) = (Vec::new(), Vec::new(), None, false);
    for (name, value) in &parameters {
        match name.as_str() {
            "selected" => selected = Some(value.as_str()),
            "at" => kept.push((name.clone(), value.clone())),
            name if Look::is_dimension(name) => levels.push((name, value.as_str())),
            _ => reads = true,
        }
    }
    // Any other argument is the read's own (`view=contents`, a cursor), and
    // so is the reading it asks for. One that no read has is refused there.
    if reads {
        return reader::object(&web, &lifetime, target, parameters).await;
    }
    let request = match api::object_request(target, &kept) {
        Ok(request) => request,
        Err(failure) => {
            return failed_with(&web, &status_strip(&web, &lifetime).await, failure);
        }
    };
    let (strip, usual, read) = tokio::join!(
        status_strip(&web, &lifetime),
        usual_look(&web),
        whole(&web, &lifetime, &request)
    );
    let root = &web.daemon.archive.root;
    let cli = crate::protocol::person_line(&request);
    let query = request.arguments["selection"].as_str().unwrap_or_default();
    let (usual, chosen) = match usual {
        Ok(usual) => usual,
        Err(failure) => return failed_with(&web, &strip, failure),
    };
    let look = match levels
        .into_iter()
        .try_fold(usual, |look, (name, level)| look.with(name, level))
    {
        Ok(look) => look,
        Err(error) => {
            let failure = Failure::new(FailureKind::BadRequest, error.to_string());
            return failed_with(&web, &strip, failure);
        }
    };
    let (answer, document) = match read {
        Ok((answer, page)) => (browser_response(answer, root), page.document),
        Err(answer) => {
            let answer = browser_response(*answer, root);
            return answer_page_keeping(&strip, &[(&answer, &cli)], query, "", no_view);
        }
    };
    let mut document = serde_json::to_value(document).expect("a reading serializes");
    hide_archive(&mut document, root);
    let document = serde_json::from_value(document).expect("a scrubbed reading deserializes");
    let declarations = crate::commands::declarations();
    let address = polylogue_render::web::page_view::Address {
        page: &name,
        kept: &kept,
        look,
        usual,
        chosen,
        selected,
    };
    match polylogue_render::web::page_view::body(&document, &address, declarations) {
        Ok(body) => answer_page_keeping(&strip, &[(&answer, &cli)], query, "", || {
            let title = document.header.title.value().unwrap_or(&name);
            pages::Page::new(title, query, &cli, body)
                .with_tool_call(polylogue_render::web::tool_call(declarations, &request))
        }),
        Err(failure) => failed_with(&web, &strip, failure),
    }
}

/// The look of an address that names none, and whether it was set here.
async fn usual_look(web: &Arc<Web>) -> Result<(Look, bool), Failure> {
    let daemon = Arc::clone(&web.daemon);
    tokio::task::spawn_blocking(move || {
        let setting = daemon
            .reads
            .reader()
            .and_then(|reader| reader.settings_catalog(daemon.config.requests.machine()))
            .map_err(|error| crate::daemon::Failure::store(&error).error)?
            .into_iter()
            .find(|setting| setting.key == "page.look")
            .expect("page.look is declared");
        let chosen = setting.authored.is_some();
        polylogue_model::settings::Snapshot::new([setting])
            .page_look()
            .map(|look| (look, chosen))
            .map_err(|error| Failure::new(FailureKind::BadRequest, error.to_string()))
    })
    .await
    .unwrap_or_else(|_| {
        Err(Failure::new(
            FailureKind::Internal,
            "the settings were not read",
        ))
    })
}

/// Every slot of the page, whole, with the first answer's notes. A page
/// that changes meanwhile is read again from its start.
async fn whole(
    web: &Arc<Web>,
    lifetime: &Lifetime,
    request: &RunnableRequest,
) -> Result<(Answer<Value>, ReadPage), Box<Answer<Value>>> {
    // Only JSON gives a slot too large for one reply whole: cut along its
    // encoding, in pieces that join to the same item.
    let mut first = crate::protocol::printing(request, polylogue_render::Format::Json);
    if let Some(step) = first.arguments["steps"][0].as_object_mut() {
        step.insert("budget".into(), Value::Null);
    }
    let mut starts = 0;
    'start: loop {
        starts += 1;
        let mut items = Items::default();
        let mut opened: Option<(Answer<Value>, ReadPage)> = None;
        let mut next = Some(first.clone());
        while let Some(request) = next {
            let answer = finite(web, request, read_caller(web, lifetime)).await;
            let page = match read_page(&answer) {
                Some(Ok(page)) => page,
                Some(Err(failure)) => return Err(Box::new(Answer::error(failure))),
                None if starts < STARTS && stale(&answer) => continue 'start,
                None => return Err(Box::new(alone(answer))),
            };
            if let Err(failure) = items.extend(&page.document.items) {
                return Err(Box::new(Answer::error(failure)));
            }
            next = page
                .document
                .footer
                .next
                .as_ref()
                .map(|call| call.request.clone());
            opened.get_or_insert((answer, page));
        }
        let (answer, mut page) = opened.expect("a read answers at least one page");
        page.document.items = items.whole;
        return Ok((answer, page));
    }
}

/// Why an answer failed. A failed step answers with the steps' report
/// beside its error.
fn failure<T>(answer: &Answer<T>) -> Option<&Failure> {
    use command_surface::Outcome;
    match &answer.outcome {
        Outcome::Error(failure) | Outcome::ErrorAfter { error: failure, .. } => Some(failure),
        _ => None,
    }
}

/// A failed answer without the steps' report, which draws nothing here.
fn alone(mut answer: Answer<Value>) -> Answer<Value> {
    if let Some(failure) = failure(&answer).cloned() {
        answer.outcome = command_surface::Outcome::Error(failure);
    }
    answer
}

fn stale(answer: &Answer<Value>) -> bool {
    failure(answer).is_some_and(|failure| {
        failure.code.as_deref() == Some(polylogue_model::Code::StaleCursor.as_str())
    })
}

/// The read page an answer holds; `None` for a failed answer.
fn read_page(answer: &Answer<Value>) -> Option<Result<ReadPage, Failure>> {
    if failure(answer).is_some() {
        return None;
    }
    let line = match answer.value().map(LineAnswer::deserialize)? {
        Ok(line) => line,
        Err(error) => return Some(Err(Failure::new(FailureKind::Internal, error.to_string()))),
    };
    if let LineAnswer::Steps(mut steps) = line
        && let Some(step) = steps.steps.pop()
        && let StepOutcome::Done {
            reply: StepAnswer::Read(page),
            ..
        } = step.outcome
    {
        return Some(Ok(*page));
    }
    Some(Err(Failure::new(
        FailureKind::Internal,
        "a page read answered with something else",
    )))
}

/// Items as they arrive, with one that was cut over several pages put
/// together again.
#[derive(Default)]
struct Items {
    whole: Vec<ReadItem>,
    open: String,
}

impl Items {
    fn extend(&mut self, items: &[ReadItem]) -> Result<(), Failure> {
        for item in items {
            match &item.kind {
                ItemKind::Fragment {
                    text, until, total, ..
                } => {
                    self.open.push_str(text);
                    if until == total {
                        let whole = std::mem::take(&mut self.open);
                        self.whole
                            .push(serde_json::from_str(&whole).map_err(|error| {
                                Failure::new(FailureKind::Internal, error.to_string())
                            })?);
                    }
                }
                ItemKind::TextPiece { .. } => {
                    return Err(Failure::new(
                        FailureKind::Internal,
                        "a slot arrived cut along its text",
                    ));
                }
                _ => self.whole.push(item.clone()),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
