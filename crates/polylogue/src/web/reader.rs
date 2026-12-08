//! The reader routes: a line given as query values (`/rows?selection=…&steps=read`)
//! or a stable object URL (`/s/ID`, `/d/ID`, `/m/ID`, `/a/REFERENCE`) is
//! answered as a typed line and rendered as HTML: a read page in the
//! reader, any other line as its text in the frame.
use super::*;
use crate::daemon::service::line::Line;
use crate::protocol::line::{LineAnswer, Rows, Step, StepAnswer, StepOutcome};
use command_surface::{Failure, FailureKind, OperationDeclarations, RunnableRequest};
use polylogue_model::read::View;
use serde::Deserialize;

/// The row a reader route reads through.
fn row() -> &'static crate::commands::Command {
    crate::daemon::handler::row_of::<Line>().expect("the line has a row")
}

pub(super) async fn rows(
    State(web): State<Arc<Web>>,
    Extension(lifetime): Extension<Lifetime>,
    Query(parameters): Query<Vec<(String, String)>>,
) -> HttpResponse {
    render(&web, &lifetime, &parameters, None).await
}

/// Answers the line `parameters` give and renders it. `trail` is where a
/// page of search results sits among the pages read before it, which only
/// the search URL carries.
pub(super) async fn render(
    web: &Arc<Web>,
    lifetime: &Lifetime,
    parameters: &[(String, String)],
    trail: Option<pages::Paging>,
) -> HttpResponse {
    let row = row();
    let request = match super::api::get_request(row, parameters) {
        Ok(request) => request,
        Err(failure) => return failed_with(&status_strip(web, lifetime).await, &failure),
    };
    let caller = lifetime.caller(
        &Default::default(),
        lifetime.authorship(&web.daemon.callers, false),
    );
    let (strip, reply) = tokio::join!(
        status_strip(web, lifetime),
        super::api::execute(web, request.clone(), caller)
    );
    let strip = &strip;
    let (answer, step_status) = match reply {
        super::api::HttpReply::Answer(answer, step_status) => (*answer, step_status),
        super::api::HttpReply::Stream(response) => return response,
    };
    let declarations = crate::commands::declarations();
    let mut answer = browser_response(answer, &web.daemon.archive.root);
    let line = match answer.value().map(LineAnswer::deserialize).transpose() {
        Ok(line) => line,
        Err(error) => {
            return failed_with(
                strip,
                &Failure::new(FailureKind::Internal, error.to_string()),
            );
        }
    };
    // A single failed step is the failure of this view, with the line's details.
    if let Some(LineAnswer::Steps(steps)) = &line
        && steps.steps.len() == 1
        && let StepOutcome::Failed { error } = &steps.steps[0].outcome
    {
        answer.outcome = command_surface::Outcome::Error(error.clone());
    }
    let cli = crate::protocol::person_line(&request);
    // A failed view keeps what was asked in the query field.
    let asked = polylogue_model::JsonExt::str(&request.arguments, "selection")
        .unwrap_or_default()
        .to_owned();
    if let Some(LineAnswer::Steps(steps)) = &line
        && steps.steps.len() == 1
        && let StepOutcome::Done {
            reply: StepAnswer::Read(page),
            ..
        } = &steps.steps[0].outcome
    {
        let rows: Rows = match Rows::deserialize(&request.arguments) {
            Ok(rows) => rows,
            Err(error) => {
                return failed_with(
                    strip,
                    &Failure::new(FailureKind::Internal, error.to_string()),
                );
            }
        };
        // A page past the start names where it starts, so another view of
        // the same reading opens at the same place.
        let continued = request.cursor.is_some()
            || matches!(rows.steps.as_slice(), [Step::Read(read)] if read.cursor.is_some());
        let place = continued
            .then(|| {
                page.document
                    .items
                    .iter()
                    .find_map(|item| item.source.message.as_ref())
            })
            .flatten()
            .map(|message| polylogue_model::message_reference(&message.to_string()));
        return match polylogue_render::web::read(page, declarations, &request, |view| {
            view_url(declarations, &request, rows.clone(), view, place.as_deref())
        }) {
            Ok(mut page) => {
                page.command = cli.clone();
                answer_page_keeping(strip, &[(&answer, &cli)], &asked, "", || page)
            }
            Err(failure) => {
                answer.outcome = command_surface::Outcome::Error(failure);
                answer_page_keeping(strip, &[(&answer, &cli)], &asked, "", no_view)
            }
        };
    }
    let rendered = declarations.render_text(row.name, &answer, command_surface::TextStyle::Plain);
    match rendered {
        Ok(text) => {
            // A listing is the search page's table, with its row links; any
            // other line is its text.
            // Its pages continue in the search page, which asks with the
            // options a cursor is bound to (`why`, the chosen fields).
            let listing = match (&line, Rows::deserialize(&request.arguments)) {
                (Some(LineAnswer::Listing(_)), Ok(rows)) => {
                    rows.selection.map(|selection| {
                        // A continued listing reached without its trail
                        // knows neither the pages before it nor how many
                        // rows they held.
                        let paging = trail.clone().unwrap_or(pages::Paging {
                            why: rows.why,
                            page_size: rows.page_size.map(std::num::NonZeroU64::get),
                            fields: rows.fields.clone(),
                            cut: request.cursor.is_some(),
                            cursor: request.cursor.clone(),
                            ..Default::default()
                        });
                        (selection, paging)
                    })
                }
                _ => None,
            };
            let mut response =
                answer_page_keeping(strip, &[(&answer, &cli)], &asked, "", || match &listing {
                    Some((selection, paging)) => pages::search(
                        selection,
                        &answer.value().unwrap()["reply"],
                        paging,
                        &text,
                        &cli,
                    )
                    .with_tool_call(polylogue_render::web::tool_call(declarations, &request)),
                    None => pages::layout(
                        "Polylogue",
                        "",
                        &cli,
                        &format!("<pre>{}</pre>", polylogue_render::html::escape(&text)),
                    ),
                });
            if let Some(status) = step_status {
                *response.status_mut() = status;
            }
            response
        }
        Err(failure) => {
            answer.outcome = command_surface::Outcome::Error(failure);
            answer_page_keeping(strip, &[(&answer, &cli)], &asked, "", no_view)
        }
    }
}

/// Change only the read step, with a fresh identity and no continuation.
/// `place` is the message a continued page starts at: a view that shows
/// messages in order starts there (`--from`), and a view of the whole
/// session (overview, tree, live) takes no range.
fn view_url(
    declarations: &OperationDeclarations,
    request: &RunnableRequest,
    mut rows: Rows,
    view: View,
    place: Option<&str>,
) -> Result<String, Failure> {
    let [Step::Read(read)] = rows.steps.as_mut_slice() else {
        return Err(Failure::new(
            FailureKind::Internal,
            "a read page needs a read step",
        ));
    };
    read.options
        .set_view(view)
        .map_err(|error| Failure::new(FailureKind::BadRequest, error.to_string()))?;
    if matches!(view, View::Overview | View::Tree | View::Live) {
        read.options.from = None;
        read.options.until = None;
        read.options.first = None;
        read.options.last = None;
        read.options.around = None;
    } else if let Some(place) = place {
        read.options.from = Some(place.to_owned());
    }
    read.cursor = None;
    let arguments = serde_json::to_value(rows)
        .map_err(|error| Failure::new(FailureKind::Internal, error.to_string()))?;
    polylogue_render::ready::reader_url(
        declarations,
        &RunnableRequest {
            arguments,
            cursor: None,
            request_id: polylogue_store::user_writes::new_request_id(),
            ..request.clone()
        },
    )
}

/// The reader for one object: its reference as the selection, read with
/// the options the URL gives.
async fn object(
    web: &Arc<Web>,
    lifetime: &Lifetime,
    target: String,
    parameters: Vec<(String, String)>,
) -> HttpResponse {
    if parameters
        .iter()
        .any(|(name, _)| matches!(name.as_str(), "target" | "selection" | "steps"))
    {
        return failed(
            &status_strip(web, lifetime).await,
            StatusCode::BAD_REQUEST,
            "bad_request",
            "the object URL already supplies selection and its read step",
        );
    }
    let mut line = vec![
        ("selection".to_owned(), target),
        ("steps".to_owned(), "read".to_owned()),
    ];
    line.extend(parameters);
    render(web, lifetime, &line, None).await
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
            &error.to_string(),
        ),
    }
}

#[cfg(test)]
mod tests;
