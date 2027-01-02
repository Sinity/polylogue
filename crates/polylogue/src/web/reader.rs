//! The reader routes: a line given as query values (`/rows?selection=…&steps=read`)
//! or a stable object URL (`/s/ID`, `/d/ID`, `/m/ID`, `/a/REFERENCE`) is
//! answered as a typed line and rendered as HTML: a read page in the
//! reader, any other line as its text in the frame.
use super::*;
use crate::protocol::line::{LineAnswer, StepAnswer, StepOutcome};
use command_surface::{Failure, FailureKind};
use serde::Deserialize;

pub(super) async fn rows(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    Query(parameters): Query<Vec<(String, String)>>,
) -> HttpResponse {
    render(&web, &lifetime, api::get_request(line_row(), &parameters)).await
}

pub(super) async fn render(
    web: &Arc<Web>,
    lifetime: &Lifetime,
    request: Result<RunnableRequest, Failure>,
) -> HttpResponse {
    let mut request = match request {
        Ok(request) => request,
        Err(failure) => return failed_with(web, &status_strip(web, lifetime).await, failure),
    };
    let caller = read_caller(web, lifetime);
    let root = &web.daemon.archive.root;
    // Keep the original for execution. The browser copy supplies all
    // rendered text, form values and alternate calls.
    let original = crate::protocol::printing(&request, polylogue_render::Format::Html);
    access::scrub_value(&mut request.arguments, root);
    request.request_id = access::scrub(&request.request_id, root);
    request.cursor = request.cursor.map(|cursor| access::scrub(&cursor, root));
    let rows = match Rows::deserialize(&request.arguments) {
        Ok(rows) => rows,
        Err(error) => {
            return failed_with(
                web,
                &status_strip(web, lifetime).await,
                Failure::new(FailureKind::BadRequest, error.to_string()),
            );
        }
    };
    let execute = async {
        if crate::daemon::service::line::streams(&rows) {
            api::execute(web, original, caller).await
        } else {
            api::HttpReply::Answer(Box::new(finite(web, original, caller).await))
        }
    };
    let (strip, reply) = tokio::join!(status_strip(web, lifetime), execute);
    let answer = match reply {
        api::HttpReply::Answer(answer) => browser_response(*answer, root),
        api::HttpReply::Stream(response) => return response,
    };
    let line = match answer.value().map(LineAnswer::deserialize).transpose() {
        Ok(line) => line,
        Err(error) => {
            return failed_with(
                web,
                &strip,
                Failure::new(FailureKind::Internal, error.to_string()),
            );
        }
    };
    let declarations = crate::commands::declarations();
    let cli = crate::protocol::person_line(&request);
    let asked = rows.selection.as_deref().unwrap_or_default();
    if let Some(LineAnswer::Steps(steps)) = &line
        && steps.steps.len() == 1
        && let StepOutcome::Done {
            reply: StepAnswer::Read(page),
            ..
        } = &steps.steps[0].outcome
    {
        let rendered = crate::daemon::verbs::read::views::calls(&web.daemon, page, &request, &rows)
            .and_then(|views| polylogue_render::web::read(page, declarations, &request, &views));
        return match rendered {
            Ok(mut page) => {
                page.command = cli.clone();
                answer_page_keeping(&strip, &[(&answer, &cli)], asked, "", || page)
            }
            Err(failure) => failed_with(web, &strip, failure),
        };
    }
    answer_page_keeping(&strip, &[(&answer, &cli)], asked, "", || {
        if let (Some(listing @ (LineAnswer::Listing(_) | LineAnswer::Discovery(_))), Some(value)) =
            (&line, answer.value())
        {
            let report = match listing {
                LineAnswer::Listing(answer)
                    if !matches!(answer.as_ref(), crate::protocol::query::Answer::Rows(_)) =>
                {
                    crate::print::query(answer, command_surface::TextStyle::Plain)
                }
                _ => String::new(),
            };
            return pages::search(
                asked,
                &value["reply"],
                match listing {
                    LineAnswer::Discovery(found) => Some(found),
                    _ => None,
                },
                &answer.envelope.next,
                &answer.envelope.notes,
                &report,
                &cli,
            )
            .with_tool_call(polylogue_render::web::tool_call(declarations, &request));
        }
        let text = line
            .as_ref()
            .map(|line| crate::print::line(line, command_surface::TextStyle::Plain))
            .unwrap_or_default();
        pages::layout(
            "Polylogue",
            asked,
            &cli,
            &format!("<pre>{}</pre>", polylogue_render::html::escape(&text)),
        )
    })
}

pub(super) async fn object(
    web: &Arc<Web>,
    lifetime: &Lifetime,
    target: String,
    parameters: Vec<(String, String)>,
) -> HttpResponse {
    render(web, lifetime, api::object_request(target, &parameters)).await
}

pub(super) async fn session(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    UrlPath(id): UrlPath<String>,
    Query(parameters): Query<Vec<(String, String)>>,
) -> HttpResponse {
    object(&web, &lifetime, format!("session:{id}"), parameters).await
}
pub(super) async fn document(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    UrlPath(id): UrlPath<String>,
    Query(parameters): Query<Vec<(String, String)>>,
) -> HttpResponse {
    object(&web, &lifetime, format!("document:{id}"), parameters).await
}
pub(super) async fn message(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    UrlPath(id): UrlPath<String>,
    Query(parameters): Query<Vec<(String, String)>>,
) -> HttpResponse {
    object(
        &web,
        &lifetime,
        polylogue_model::message_reference(&id),
        parameters,
    )
    .await
}

pub(super) async fn annotation(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    UrlPath(reference): UrlPath<String>,
    Query(parameters): Query<Vec<(String, String)>>,
) -> HttpResponse {
    match polylogue_model::Reference::parse(&reference) {
        Ok(reference @ polylogue_model::Reference::Annotation(_)) => {
            object(&web, &lifetime, reference.to_string(), parameters).await
        }
        Ok(_) => failed(
            &status_strip(&web, &lifetime).await,
            StatusCode::BAD_REQUEST,
            "bad_request",
            "an annotation URL requires its natural reference",
        ),
        Err(error) => failed(
            &status_strip(&web, &lifetime).await,
            StatusCode::BAD_REQUEST,
            "bad_request",
            &access::scrub(&error.to_string(), &web.daemon.archive.root),
        ),
    }
}

#[cfg(test)]
mod tests;
