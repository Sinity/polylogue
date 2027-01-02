//! Maud fragments shared by the web reader and script-free HTML exports.
use crate::encode::{attachment_notes, value_text};
use crate::live;
use command_surface::{Failure, FailureKind, OperationDeclarations};
use maud::{Markup, PreEscaped, html};
use polylogue_model::read::*;
use std::fmt::Display;
use web_shell::encode_url_component;

pub(crate) mod page;

pub fn escape(text: &str) -> String {
    maud::html! { (text) }.into_string()
}
/// Only web URLs and local references may enter an href. Control
/// characters and protocol-relative URLs are refused before scheme checks.
pub(crate) fn safe_url(url: &str) -> bool {
    if url.is_empty()
        || url.chars().any(|c| c.is_control() || c.is_whitespace())
        || url.starts_with("//")
        || url.contains('\\')
    {
        return false;
    }
    match url.split_once(':') {
        Some((scheme, _)) => matches!(
            scheme.to_ascii_lowercase().as_str(),
            "http" | "https" | "mailto"
        ),
        None => true,
    }
}
pub(crate) fn value<T: Display>(state: &ValueState<T>) -> Markup {
    let name = match state {
        ValueState::Value { .. } => "known",
        ValueState::Unknown { .. } => "unknown",
        ValueState::NotRecorded => "not-recorded",
        ValueState::NotApplicable => "not-applicable",
        ValueState::Partial { .. } => "partial",
        ValueState::Inferred { .. } => "inferred",
        ValueState::Pending => "pending",
        ValueState::Deferred { .. } => "deferred",
        ValueState::Error { .. } => "error",
        ValueState::Unavailable { .. } => "unavailable",
        ValueState::Stale { .. } => "stale",
        ValueState::Inherited { .. } => "inherited",
    };
    html! { span class="value-state" data-state=(name) { (value_text(state)) } }
}

pub(crate) fn header(header: &ReadHeader) -> Markup {
    visible_controls(header_markup(header, false))
}
/// `reader` is the web reader's page. There a reading of a query's rows
/// is headed by the question, whose reference is the page's handle beside
/// the footer line (`web::read`), and a session is named by its short
/// reference, the full one being its title. An export names the full
/// reference.
fn header_markup(header: &ReadHeader, reader: bool) -> Markup {
    let query = match &header.kind {
        HeaderKind::Query { query } if reader => Some(query),
        _ => None,
    };
    // The short reference heads the facts, so the list does not repeat it.
    let short = header
        .figures
        .iter()
        .find(|figure| figure.name == SHORT_REFERENCE)
        .and_then(|figure| figure.value.value())
        .and_then(|value| value.as_str())
        .filter(|_| reader);
    let listed: Vec<Figure> = header
        .figures
        .iter()
        .filter(|figure| short.is_none() || figure.name != SHORT_REFERENCE)
        .cloned()
        .collect();
    html! { header class="read-header" { h1 { @if let Some(title) = header.title.value() { (title) } @else if let Some(query) = query { code { (query) } } @else { (&header.target) } } p class="meta" { @if let Some(short) = short { code title=(&header.target) { (short) } " · " } @else if query.is_none() { code { (&header.target) } " · " } (header.view) } @if let Some(line) = crate::encode::logical_line(&header.kind) { p class="meta" { (line) } } @if let Some(line) = crate::encode::saved_query_header_line(&header.kind) { p { (line) } } @if reader && !listed.is_empty() && matches!(header.kind, HeaderKind::Session { .. } | HeaderKind::Logical { .. }) {
            details class="meta" { summary { "Timing, cost and provenance" } (figures(&listed)) }
        } @else { (figures(&listed)) } }
    }
}
/// The header figure that holds a session's short reference.
const SHORT_REFERENCE: &str = "short_reference";
/// Named figures as a definition list, each value with its state.
fn figures(figures: &[Figure]) -> Markup {
    html! { dl { @for figure in figures { dt { (figure.name.replace('_', " ")) } dd { (figure_value(figure)) } } } }
}
/// A figure's value as a page reads it: text as written, a list's items
/// joined, a time to the minute with the whole value as its title, a span
/// of milliseconds as a duration, an amount in dollars. A value that is
/// not simply known keeps its state.
fn figure_value(figure: &Figure) -> Markup {
    use serde_json::Value;
    let unit = figure.unit.as_deref();
    let plain = |value: &Value| match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    match (figure.value.value(), unit) {
        (Some(Value::Number(ms)), Some("ms")) if ms.is_u64() => {
            html! { (crate::duration(ms.as_u64().unwrap_or_default(), crate::DurationUnit::Second)) }
        }
        (Some(Value::Number(usd)), Some("USD")) => {
            match polylogue_model::money::nusd_from_usd(&usd.to_string()) {
                Some(nusd) => html! { (polylogue_model::money::usd_display(nusd)) },
                None => html! { (usd) " USD" },
            }
        }
        (Some(Value::String(text)), None) if crate::results::minute(text) != text.as_str() => {
            html! { time title=(text) { (crate::results::minute(text).replace('T', " ")) } }
        }
        (Some(Value::Array(items)), _) if items.is_empty() => html! { "none" },
        (Some(Value::Array(items)), _) => {
            html! { (items.iter().map(plain).collect::<Vec<_>>().join(", ")) }
        }
        (Some(known), _) => html! { (plain(known)) @if let Some(unit) = unit { " " (unit) } },
        (None, _) => html! { (value(&figure.value)) @if let Some(unit) = unit { " " (unit) } },
    }
}
/// Archived Markdown is parsed with raw HTML disabled and link destinations
/// checked. Images become links so an export never fetches archive text URLs.
/// A destination no browser follows from here (`sandbox:`, `attachment:`, a
/// control character) makes no link: the text is shown with the destination
/// beside it, since a link to `#` would be a control that does nothing.
pub(crate) fn markdown(text: &str) -> Markup {
    use pulldown_cmark::{CowStr, Event, Options, Parser, Tag, TagEnd};
    let text = &crate::terminal::escape(text);
    // The unsupported destination of each open link or image, innermost last.
    let mut open: Vec<Option<String>> = Vec::new();
    let events = Parser::new_ext(
        text,
        Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS,
    )
    .map(move |event| match event {
        Event::Html(text) | Event::InlineHtml(text) => Event::Text(text),
        Event::Start(
            Tag::Link {
                link_type,
                dest_url,
                title,
                id,
            }
            | Tag::Image {
                link_type,
                dest_url,
                title,
                id,
            },
        ) => {
            if safe_url(&dest_url) {
                open.push(None);
                Event::Start(Tag::Link {
                    link_type,
                    dest_url,
                    title,
                    id,
                })
            } else {
                open.push(Some(dest_url.to_string()));
                Event::InlineHtml(CowStr::Borrowed("<span class=\"unlinked\">"))
            }
        }
        Event::End(TagEnd::Link | TagEnd::Image) => match open.pop().flatten() {
            Some(destination) if destination.is_empty() => {
                Event::InlineHtml(CowStr::Borrowed("</span>"))
            }
            Some(destination) => Event::InlineHtml(
                format!(
                    "</span> <code class=\"unlinked-target\">{}</code>",
                    escape(&destination)
                )
                .into(),
            ),
            None => Event::End(TagEnd::Link),
        },
        other => other,
    });
    let mut output = String::new();
    pulldown_cmark::html::push_html(&mut output, events);
    PreEscaped(output)
}
/// A fixed stream announces its sessions before their cards arrive. A query
/// stream does not, so it cannot promise a forward link to another session.
/// Repeated readings share the first heading's fragment.
#[derive(Default)]
pub struct Export<'a> {
    sessions: std::collections::HashMap<String, std::cell::Cell<bool>>,
    /// Sessions written to other files of the same export.
    pub(crate) files: Option<&'a SessionFiles>,
}

/// The file of each session of an export, as a URL relative to the files
/// that link to it, by its reference.
pub type SessionFiles = std::collections::BTreeMap<String, String>;

impl<'a> Export<'a> {
    pub(crate) fn from_header(header: &ReadHeader) -> Self {
        use polylogue_model::bundle::BundleSelection;
        if header.view.takes_message_range()
            && let Some(snapshot) = &header.snapshot
            && let BundleSelection::Fixed { references, .. } = &snapshot.selection
        {
            return Self::sessions(references.iter().filter_map(|reference| match reference {
                polylogue_model::Reference::Session(id) => Some(id),
                _ => None,
            }));
        }
        Self::default()
    }

    pub(crate) fn sessions<'s>(ids: impl Iterator<Item = &'s polylogue_model::SessionId>) -> Self {
        Self {
            sessions: ids
                .map(|id| (format!("session:{id}"), std::cell::Cell::new(false)))
                .collect(),
            files: None,
        }
    }

    fn anchor(&self, id: &polylogue_model::SessionId) -> Option<String> {
        let target = format!("session:{id}");
        (!self.sessions.get(&target)?.replace(true)).then_some(target)
    }

    /// Where the export itself holds what `call` reads.
    pub(crate) fn link(&self, call: &ReadyCall) -> Option<String> {
        let request = &call.request;
        let selection = request.arguments.get("selection")?.as_str()?;
        let [step] = request.arguments.get("steps")?.as_array()?.as_slice() else {
            return None;
        };
        if request.operation != "rows"
            || step["verb"] != "read"
            || request.cursor.is_some()
            || step.get("cursor").is_some()
            || step.get("fixed_run").is_some()
        {
            return None;
        }
        if self.sessions.contains_key(selection) {
            return Some(format!("#{}", encode_url_component(selection)));
        }
        self.files?.get(selection).cloned()
    }
}

/// What a fragment is rendered for.
#[derive(Clone, Copy)]
pub(crate) struct Rendering<'a> {
    pub zone: &'a jiff::tz::TimeZone,
    pub commands: Option<&'a OperationDeclarations>,
    /// Only the web reader can navigate live routes or use scripted controls.
    pub export: Option<&'a Export<'a>>,
}

impl Rendering<'_> {
    fn in_reader(&self) -> bool {
        self.export.is_none()
    }

    fn link(&self, call: &ReadyCall) -> Option<String> {
        match self.export {
            Some(export) => export.link(call),
            None => crate::ready::reader_url(self.commands?, &call.request).ok(),
        }
    }
}

/// The web reader's page for a reference: its object URL where it has one,
/// else its reading as a line, or its rows for a saved result. `None` for a
/// reference nothing reads.
pub fn reference_url(reference: &str) -> Option<String> {
    use polylogue_model::Reference;
    Some(match Reference::parse(reference).ok()? {
        Reference::Session(id) => format!("/s/{}", encode_url_component(&id.to_string())),
        Reference::Document(id) => format!("/d/{}", encode_url_component(&id.to_string())),
        Reference::Message(id) => format!("/m/{}", encode_url_component(&id.to_string())),
        Reference::Annotation(_) => format!("/a/{}", encode_url_component(reference)),
        Reference::Page(page) => format!("/page/{}", encode_url_component(&page.to_string())),
        // A saved result is its rows: it lists, and has no reading of its own.
        result @ Reference::Result { .. } => {
            format!(
                "/search?q={}",
                encode_url_component(&result.selection_text())
            )
        }
        item if item.is_message_item()
            || matches!(
                item,
                Reference::MessageRange { .. }
                    | Reference::Event(_)
                    | Reference::Run(_)
                    | Reference::Request(_)
                    | Reference::Query { .. }
                    | Reference::Study(_)
                    | Reference::Delivery(_)
            ) =>
        {
            format!(
                "/rows?selection={}&steps=read",
                encode_url_component(reference)
            )
        }
        _ => return None,
    })
}
/// A reference as text, linked to its page in the web reader.
fn reference(text: &str, rendering: &Rendering<'_>) -> Markup {
    html! { @if let Some(url) = reference_url(text).filter(|_| rendering.in_reader()) { a href=(url) { (text) } } @else { (text) } }
}
/// A message's page with one more option of `read` (`show=tools:full`).
fn message_url(message: &polylogue_model::MessageId, option: &str) -> String {
    format!("/m/{}?{option}", encode_url_component(&message.to_string()))
}
fn ready(call: &ReadyCall, rendering: &Rendering<'_>) -> Result<Markup, Failure> {
    let commands = rendering.commands.ok_or_else(|| {
        Failure::new(
            FailureKind::BadRequest,
            "rendering a ready call requires operation declarations",
        )
    })?;
    let cli = crate::web::cli_command(commands, &call.request)?;
    let link = rendering.link(call);
    Ok(
        html! { @if let Some(url) = link { a class="ready-call" href=(url) { (cli) } } @else { code class="ready-call" { (cli) } } },
    )
}
fn edit(edit: &EditView) -> Markup {
    html! { section class="edit" { h3 { (&edit.path) } p { (crate::encode::edit_status(edit)) } pre { (value_text(&edit.diff)) } } }
}
/// A note as it is read: its kind and author, then its text as the
/// Markdown it was written in. A value that is not text shows its fields.
fn note_value(value: &serde_json::Value) -> Markup {
    use serde_json::Value;
    html! { @match value {
        Value::Null => {},
        Value::String(text) => { div class="archived-text" { (markdown(text)) } },
        Value::Object(fields) => { dl { @for (name, value) in fields { dt { (name) } dd { @match value { Value::String(text) => { (text) }, Value::Null => { "–" }, other => { (other.to_string()) } } } } } },
        other => { p { (other.to_string()) } },
    } }
}
/// A note shown beside what it is about, with the way to its own page.
fn annotation(mark: &AnnotationMark, rendering: &Rendering<'_>) -> Markup {
    html! { aside class="note" {
        p class="meta" { "◆ " (&mark.kind) @if let Some(root) = &mark.concurrent_root { " · concurrent head of annotation:" (root) } @if let Some(key) = &mark.key { " " (key) } " · " (mark.author.to_string()) @if let Some(url) = reference_url(&mark.reference).filter(|_| rendering.in_reader()) { " · " a href=(url) { "open note" } } }
        (note_value(&mark.value))
    } }
}
/// The annotations an authored record or an annotation record holds, as the
/// notes they are: kind, text, author and time, each linked reference, and
/// the listing of the note's revisions. `None` when the record holds none.
fn notes(type_name: &str, data: &serde_json::Value, rendering: &Rendering<'_>) -> Option<Markup> {
    let record = &data["record"];
    let annotations: Vec<&serde_json::Value> = match type_name {
        "authored" => record["prepared"]["effect"]["annotations"]
            .as_array()?
            .iter()
            .collect(),
        "annotation" => vec![&record["annotation"]],
        _ => return None,
    };
    if annotations.is_empty() || annotations.iter().any(|note| !note["kind"].is_string()) {
        return None;
    }
    let selected = data["selection"]["selected"].as_str();
    Some(html! { @for note in annotations {
        @let id = note["id"].as_str().unwrap_or_default();
        @let current = selected.is_some_and(|selected| selected.ends_with(&format!("@{id}")));
        article class="note" aria-current=[current.then_some("true")] {
            p class="meta" {
                "◆ " (note["kind"].as_str().unwrap_or_default())
                @if let Some(key) = note["key"].as_str() { " " (key) }
                @if let Some(root) = data["concurrent_roots"][id].as_str() { " · concurrent head of annotation:" (root) }
                @if let Some(author) = note["author"].as_str() { " · " (author) }
                @if let Some(via) = note["via"].as_str() { " via " (via) }
                @if let Some(at) = note["created_at"].as_str() { " · " @match serde_json::from_value::<polylogue_model::Timestamp>(note["created_at"].clone()) { Ok(at) => { time { (polylogue_model::local_minute(at, rendering.zone)) } }, Err(_) => { (at) } } }
            }
            (note_value(&note["value"]))
            @if let Some(state)=data["methods"][id]["state"].as_str(){
                p class="meta" {"Method · " (state)}
                @if let Some(conditions)=data["methods"][id]["conditions"].as_object(){
                    ul { @for (name,result) in conditions { li {(name) " · " (result["state"].as_str().unwrap_or_default())
                        @if let Some(reason)=result["reason"].as_str() {" · " (reason)}
                    }}}
                }
            }
            @if let Some(state)=data["resolutions"][id]["state"].as_str(){
                p class="meta" { "Calibration · " (state) }
            }
            @if let Ok(registration) = serde_json::from_value::<polylogue_model::saved_queries::Registration>(data["registrations"][id].clone()) {
                p class="meta" { (registration) }
            }
            @if let Some(state) = data["checks"][id]["state"].as_str() {
                p class="meta" { "Check · " (state) }
                @if let Some(rows) = data["checks"][id]["rows"].as_array() {
                    @for row in rows { pre { (row) } }
                    @if data["checks"][id]["more"] == true { p { "More rows available" } }
                }
            }
            @if let Some(links) = note["links"].as_array().filter(|links| !links.is_empty()) {
                ul class="note-links" { @for link in links { @if let Some(target) = link["reference"].as_str() { li { (link["role"].as_str().unwrap_or("about")) " " (reference(target, rendering)) } } } }
            }
            @if let Some(root) = note["root"].as_str().filter(|_| rendering.in_reader()) {
                p class="meta" { a href=(format!("/search?q={}", encode_url_component(&format!("annotations where root:{root}")))) { "Revisions of this note" } }
                @let revision = format!("annotation:{root}@{id}");
                @if selected == Some(revision.as_str()) && note["kind"] != "withdrawal" {
                    (local_action("Withdraw this revision", &revision, "withdraw"))
                }
            }
        }
    } })
}
/// A saved query's item with its references linked in the web reader.
fn saved_query_item(item: &SavedQueryItem, rendering: &Rendering<'_>) -> Result<Markup, Failure> {
    let zone = rendering.zone;
    Ok(html! {
        @if rendering.in_reader() { @match item {
            SavedQueryItem::Revision(revision) => {
                p { "Revision " (revision.revision) ": " (revision.standing.as_str()) " · " (reference(&revision.reference, rendering)) " · " (reference(&revision.hash, rendering)) " · " (&revision.author) " · " (revision.saved_at.map_or_else(|| "time unknown".into(), |at| polylogue_model::local_minute(at, zone))) }
                p { a href=(format!("/search?q={}", encode_url_component(&revision.text))) { code { (&revision.text) } } }
            },
            SavedQueryItem::SavedResult(kept) => { p { "Saved result: " (reference(&kept.result, rendering)) " · " (kept.rows) " rows · " (polylogue_model::local_minute(kept.at, zone)) } @if let Some(evidence)=&kept.registration { p { (evidence) } } },
            SavedQueryItem::Watch { reference: watch } => { p { "Watch: " @if let Some(watch) = watch { (reference(watch, rendering)) } @else { "none" } } },
            SavedQueryItem::Dependent { reference: dependent, .. } => { p { "Dependent: " (reference(dependent, rendering)) } },
        } } @else { @for line in crate::encode::saved_query_item_lines(item, zone) { p { (line) } } }
        @if let SavedQueryItem::Dependent { resave, .. } = item { @for call in resave { (ready(call, rendering)?) } }
    })
}
fn card(card: &Card, rendering: &Rendering<'_>) -> Result<Markup, Failure> {
    let zone = rendering.zone;
    Ok(html! { section class="read-card" { @match card {
        Card::SavedQuery { item } => { (saved_query_item(item, rendering)?) },
        Card::Trace(card) => { @for line in crate::encode::trace_lines(card) {p {(line)} } },
        Card::Run { query_id,read_position,author,count,exact,outcome } => { @for line in crate::encode::run_lines(query_id.as_ref(), read_position, author, *count, *exact, outcome.as_ref()) { p { (line) } } },
        Card::Interval { interval } => { p { (crate::encode::interval_line(interval)) } },
        Card::Fields { title,figures: shown } => { h3 { (title) } (figures(shown)) },
        Card::Session { session,open,lineage_complete,annotations } => { @if lineage_complete == &ValueState::known(false) { p class="lineage-incomplete" { "Parents incomplete" } } @if rendering.in_reader() && open.is_none() {
            details class="meta" { summary { "Session context" } @for line in crate::encode::session_lines(session, zone) { p { (line) } } }
        } @else { h3 id=[rendering.export.filter(|_|open.is_none()).and_then(|export|export.anchor(&session.id))] { (crate::encode::session_heading(session)) } @for line in crate::encode::session_lines(session, zone) { p { (line) } } } @for mark in annotations { (annotation(mark, rendering)) } @if let Some(call)=open { (ready(call, rendering)?) } },
        Card::LinkNode { reference,lineage,title,parents,own_messages,inherited_messages,own_cost,tree_cost,asked,open } => { h3 id=[(!rendering.in_reader()).then_some(reference)] { @if *asked { "▶ " } (reference) " · " (value(title)) } p { "parents: " (parents.join(", ")) } @if let Some(lineage)=lineage { p { (crate::encode::lineage_text(lineage)) } } p { (value(own_messages)) " own + " (value(inherited_messages)) " inherited · cost " (value(own_cost)) " own / " (value(tree_cost)) " tree" } @if let Some(call)=open { (ready(call, rendering)?) } },
        Card::LinkEdge { from,to,relation,reason,branch_point,spawning_call,copies_prefix,cross_link } => {
            // Stable session object URLs keep recorded references without wrapping
            // them in an execution call.
            @let href = |reference: &str| match polylogue_model::Reference::parse(reference) {
                Ok(polylogue_model::Reference::Session(_)) if !rendering.in_reader() => Some(format!("#{}",encode_url_component(reference))),
                Ok(polylogue_model::Reference::Session(id)) => Some(format!("/s/{}", encode_url_component(&id.to_string()))),
                _ => None,
            };
            p {
                @if let Some(url)=href(from) { a href=(url) { code { (from) } } } @else { code { (from) } }
                " → "
                @if let Some(url)=href(to) { a href=(url) { code { (to) } } } @else { code { (to) } }
                " · " (relation) @if let Some(reason)=reason { " (" (reason) ")" } @if *copies_prefix { " · copied prefix" } @if let Some(at)=branch_point { " · at " code { (at) } } @if let Some(call)=spawning_call { " · call " code { (call) } } @if *cross_link { " · cross-link" }
            }
        },
        Card::Change { edit:e } => { (edit(e)) },
        Card::Live(card) => { dl { dt { "State" } dd { (value(&live::state(card, zone))) } dt { "Waits on" } dd { (value(&live::waits_on(card))) } dt { "Call" } dd { (value(&live::call(card))) } dt { "Task" } dd { (value(&card.task)) } } p { "Peers: " (card.peers.join(", ")) } ul { @for process in &card.processes { @let (name, parent) = live::process_name(process); li { code { (name) } " (parent " (parent) ") · " (value(&process.command)) " · " (value(&live::process_state(process, card.at))) " · " (crate::encode::process_use(&process.used)) } } } },
        Card::Delegation { card } => { h3 { "→ " (&card.child) } dl { dt { "Objective" } dd { (value(&card.objective)) } dt { "Result" } dd { (value(&card.result)) } dt { "Duration (ms)" } dd { (value(&card.duration_ms)) } dt { "Cost" } dd { (value(&card.cost)) } dt { "Result use" } dd { (value(&card.result_use)) } } p { "Retries: " (card.retries.join(", ")) } @if let Some(call)=&card.open { (ready(call, rendering)?) } },
    } } })
}
impl Export<'_> {
    /// A script-free fragment with only local reading links.
    pub fn item(
        &self,
        item: &ReadItem,
        zone: &jiff::tz::TimeZone,
        commands: Option<&OperationDeclarations>,
    ) -> Result<Markup, Failure> {
        let rendering = Rendering {
            zone,
            commands,
            export: Some(self),
        };
        Ok(visible_controls(item_markup(item, &rendering, None)?))
    }
}
/// The line of a tool call: its tool, target, outcome, exit and duration.
fn call_line(call: &CallItem) -> Markup {
    html! { "▸ " (crate::encode::call_label(call)) "  " code { @if let Some(target) = call.target.value() { (crate::encode::cut_target(target)) } @else { (value(&call.target)) } } "  " (value(&call.outcome)) @for part in [crate::encode::call_exit(call), crate::encode::call_duration(call)].into_iter().flatten() { "  " (part) } }
}
/// The message a header item names.
fn header_message(item: &ReadItem) -> Option<polylogue_model::MessageId> {
    match polylogue_model::Reference::parse(&item.source.reference) {
        Ok(polylogue_model::Reference::Message(id)) => Some(id),
        _ => item.source.message.clone(),
    }
}
/// Keep the action on the exact message or annotation revision. The reader
/// cannot choose a local archive or authorize a write on the user's behalf.
fn local_action(label: &str, reference: &str, action: &str) -> Markup {
    let command = format!(
        "polylogue --corpus CHOOSE {} {action}",
        crate::shell_quote(reference)
    );
    html! { details { summary { (label) }
        p { "Replace " code { "--corpus CHOOSE" } " with this archive's corpus or " code { "--archive PATH" } "." }
        code class="ready-call" { (command) }
        @if action == "note -" {
            p { "Type your note in the terminal, then press Ctrl-D on a new line. Find it under Notes." }
        }
    } }
}
/// The web reader's controls on a message header: its own page, the
/// messages around it, and its text, reference and command to copy.
fn message_controls(item: &ReadItem, text: &str) -> Markup {
    let Some(message) = header_message(item) else {
        return html! {};
    };
    let reference = &item.source.reference;
    let mut forms = Vec::new();
    if !text.is_empty() {
        forms.push(web_shell::protocol::CopyForm {
            label: "text".into(),
            text: text.into(),
        });
    }
    forms.push(web_shell::protocol::CopyForm {
        label: "reference".into(),
        text: reference.clone(),
    });
    forms.push(web_shell::protocol::CopyForm {
        label: "command".into(),
        text: format!(
            "polylogue --corpus CHOOSE {} read",
            crate::shell_quote(reference)
        ),
    });
    let copy = web_shell::protocol::CopyTarget {
        label: "Message".into(),
        forms,
    };
    html! { nav class="message-controls" aria-label="Message" {
        a href=(format!("/m/{}", encode_url_component(&message.to_string()))) title=(reference) { "Permalink" }
        " " a href=(message_url(&message, "around=3")) { "In conversation" }
        " " (copy.render(html! {}))
        (local_action("Add note", &format!("message:{message}"), "note -"))
    } }
}
fn item_markup(
    item: &ReadItem,
    rendering: &Rendering<'_>,
    controls: Option<Markup>,
) -> Result<Markup, Failure> {
    Ok(
        html! { section class="read-item" data-row="" tabindex="-1" data-reference=(&item.source.reference) data-block=[item.source.block] { (item_content(item, rendering, controls)?) } },
    )
}
fn item_content(
    item: &ReadItem,
    rendering: &Rendering<'_>,
    controls: Option<Markup>,
) -> Result<Markup, Failure> {
    let zone = rendering.zone;
    // Where the web reader shows what a collapsed item holds.
    let expanded = |option: &str| {
        item.source
            .message
            .as_ref()
            .filter(|_| rendering.in_reader())
            .map(|message| message_url(message, option))
    };
    Ok(
        // `item_markup` puts the section around it.
        html! { @match &item.kind {
            // The web reader's header reads as time, who, model: the time's
            // recorded quality is its title, and the message's reference is
            // in its controls, where an export prints both.
            ItemKind::MessageHeader { header } => { h2 { @if rendering.in_reader() { @let (clock, quality) = crate::encode::message_clock(&header.time, zone); time title=[quality] { (clock) } } @else { time { (crate::encode::message_time(&header.time, zone, false)) } } " " (value(&header.author)) @if let Some(model)=header.model.value() { " · " (model) } @if header.inherited { " · inherited" } @if let Some(context) = &header.context { " · " span class="context" { (crate::encode::context_note(context)) } } @if let Some(note) = crate::encode::branch_note(&header.branch) { " · " (note) } @if let Some(alternate)=&header.alternate { " · ≈ " (&alternate.key) @if alternate.stale { " (stale)" } @if let Some(call)=&alternate.show_original { " " (ready(call, rendering)?) } } } @if !rendering.in_reader() { code { (&item.source.reference) } } @if let Some(controls) = controls { (controls) } @for mark in &header.annotations { (annotation(mark, rendering)) } },
            ItemKind::ProviderCitation { title,url } => { p class="citation" { "Source · " @if let Some(title) = title { (title) " · " } @if safe_url(url) && (url.starts_with("https://") || url.starts_with("http://")) { a href=(url) rel="noreferrer" { (url) } } @else { (url) } } },
            ItemKind::Text { text } => { div class="archived-text" { (markdown(text)) } },
            ItemKind::Thinking { words,content } => { @match content {
                ThinkingContent::Text { text } => { details class="thinking" { summary { "thinking (" (value(words)) " words)" } pre { (text) } } },
                ThinkingContent::Summary { text } => { details class="thinking" { summary { "thinking summary (" (value(words)) " words)" } pre { (text) } } },
                ThinkingContent::CollapsedSummary => { p class="thinking" { "thinking summary (" (value(words)) " words)" @if let Some(url) = expanded("show=thinking") { " " a href=(url) { "show" } } } },
                ThinkingContent::Collapsed => { p class="thinking" { "thinking (" (value(words)) " words)" @if let Some(url) = expanded("show=thinking") { " " a href=(url) { "show" } } } },
                ThinkingContent::Encrypted => { p class="thinking" { "thinking (encrypted)" } }, ThinkingContent::Redacted => { p class="thinking" { "thinking (redacted)" } }, ThinkingContent::Absent { blocks } => { p class="thinking" { "thinking absent · " (blocks) " blocks" } }
            } },
            // A call with nothing under its line is the line alone: a
            // disclosure there would open onto nothing.
            ItemKind::Call { call } if call.input.is_none() && call.output.is_none() && call.output_excerpt.is_none() && call.error_line.is_none() && call.edit.is_none() && call.child.is_none() => { p class="tool-call" { (call_line(call)) @if let Some(url) = expanded("show=tools%3Afull") { "  " a href=(url) { "input and output" } } } },
            ItemKind::Call { call } => { details class="tool-call" open[call.input.is_some() || call.output.is_some()] { summary { (call_line(call)) } @if let Some(error)=&call.error_line { p class="error" { (error) } } @if let Some(input)=&call.input { pre class="input" { (serde_json::to_string_pretty(input).expect("JSON serializes")) } } @if let Some(file)=&call.output_file { p class="output-file" { (crate::encode::output_file_line(file)) } } @if let Some(output)=&call.output { pre class="output" { (output) } } @if let Some(excerpt)=&call.output_excerpt { @for part in &excerpt.parts { @match part { OutputPart::Text {text,..}=>{ pre { (text) } }, OutputPart::Omission {lines,characters,..}=>{ p class="omission" { (crate::encode::skipped_text(*lines, *characters)) } } } } @if let Some(open)=&excerpt.open { (ready(open, rendering)?) } } @if let Some(e)=&call.edit { (edit(e)) } @if let Some(child)=&call.child { (card(&Card::Delegation { card:child.clone() }, rendering)?) } } },
            ItemKind::Attachment { attachment,supplied_by,availability,link,inline_bytes,verified_hash,open } => { @if let Some(src)=inline_image(attachment,inline_bytes.as_deref(),verified_hash.as_ref()) { img src=(src) alt=(attachment.name.as_deref().unwrap_or("attachment")); } p class="attachment" { "▣ " @if let Some(url)=link.as_deref().filter(|url|safe_url(url)) { a href=(url) { (attachment.name.as_deref().unwrap_or("attachment")) } } @else { (attachment.name.as_deref().unwrap_or("attachment")) } " (" (crate::encode::attachment_details(attachment)) ")" @for note in attachment_notes(supplied_by, availability) { " · " (note) } @if let Some(open)=open { " " (ready(open, rendering)?) } } },
            ItemKind::LinkIssue { issue } => { aside class="indicator link-issue" { "Parents incomplete: " (issue) } },
            ItemKind::Comparison{prompt,columns} => {
                table { @if let Some(prompt)=prompt { caption { (prompt) } }
                    thead { tr { @for column in columns { th { (&column.label) } } } }
                    tbody { tr { @for column in columns { td { pre { (column.answer.as_deref().unwrap_or("No answer recorded")) } } } } }
                }
            },
            ItemKind::Other { type_name,data } => { @match notes(type_name, data, rendering) {
                Some(notes) => { (notes) details { summary { "Stored record" } pre { (serde_json::to_string_pretty(data).expect("JSON serializes")) } } },
                None => { details { summary { (type_name) } pre { (serde_json::to_string_pretty(data).expect("JSON serializes")) } } },
            } },
            ItemKind::Indicator { time,indicator,text,expand } => { aside class="indicator" data-kind=(indicator.as_str()) { @if let Some(time)=time { @let (clock,quality) = crate::encode::message_clock(time,zone); time title=[quality] { (clock) } " " } (crate::encode::indicator_line(*indicator, text)) @if let Some(call)=expand { " " (ready(call, rendering)?) } } },
            ItemKind::Omission { count,unit,why,continue_call } => { aside class="omission" { @let line = crate::encode::omission(&crate::encode::value_text(count), unit, why);
                @if let Some(prefix) = line.strip_suffix(&item.source.reference).filter(|_| rendering.in_reader()) {
                    (prefix) (reference(&item.source.reference, rendering))
                } @else { (line) }
                @if let Some(call)=continue_call { " " (ready(call, rendering)?) } } },
            ItemKind::Card { card:c } => { (card(c, rendering)?) },
            ItemKind::Slot { slot } => { (page::slot(item, slot, rendering)?) },
            ItemKind::Raw { record } => { p { (crate::encode::raw_line(record)) } @if let Ok(text)=std::str::from_utf8(&record.bytes) { pre { (text) } } @else { @let encoded = { use base64::Engine; base64::engine::general_purpose::STANDARD.encode(&record.bytes) }; p { "binary bytes (base64)" } pre { (encoded) } } },
            // A piece that starts inside a code fence or a table is read after the lines that opened it.
            ItemKind::TextPiece { text,position,until,total,opens_inside,heading } => { @if let Some(heading) = heading { (item_content(&ReadItem { source: item.source.clone(), kind: (**heading).clone() }, &Rendering { export: Some(&Export::default()), ..*rendering }, None)?) } @if position.character > 0 { p class="fragment-position" { (crate::encode::text_came_before(position.character)) } } @if !crate::encode::piece_is_markdown(heading.as_deref()) { pre class="archived-text" { (text) } } @else { div class="archived-text" { @match opens_inside { Some(opening) => { (markdown(&format!("{opening}{text}"))) }, None => { (markdown(text)) } } } } @if until < total { p class="fragment-position" { (crate::encode::text_follows(total - until)) } } },
            ItemKind::Fragment { position,until,total,.. } => { p class="fragment-position" { (crate::encode::fragment_heading(position, *until, *total)) } },
        } },
    )
}
/// What the reading left out and what cites it. Paging links are the
/// surrounding page's (`web::read`).
fn footer(footer: &ReadFooter, rendering: &Rendering<'_>) -> Result<Markup, Failure> {
    Ok(visible_controls(footer_markup(footer, rendering)?))
}
/// The block every reading ends with, under one heading in every format.
pub(crate) fn cited_and_linked(
    footer: &ReadFooter,
    rendering: &Rendering<'_>,
) -> Result<Markup, Failure> {
    Ok(visible_controls(
        html! { @if !footer.referenced_by.is_empty() { h2 { (crate::encode::CITED_AND_LINKED) } @for reference in &footer.referenced_by { p { code { @if let Some(url) = reference_url(&reference.reference).filter(|_| rendering.in_reader()) { a href=(url) { (&reference.reference) } } @else { (&reference.reference) } } " · " (&reference.role) @if let Some(call)=&reference.open { " " (ready(call, rendering)?) } } } } },
    ))
}
fn footer_markup(footer: &ReadFooter, rendering: &Rendering<'_>) -> Result<Markup, Failure> {
    Ok(
        html! { footer class="read-footer" { @for coverage in &footer.coverage { p { (coverage.omitted) " " (coverage.target.as_str()) " omitted from " (coverage.view) } } (cited_and_linked(footer, rendering)?) } },
    )
}
/// The text of the message whose header is `items[at]`, as its text items
/// on this page give it.
fn message_text(items: &[ReadItem], at: usize) -> String {
    items[at + 1..]
        .iter()
        .take_while(|item| !matches!(item.kind, ItemKind::MessageHeader { .. }))
        .filter_map(|item| match &item.kind {
            ItemKind::Text { text }
            | ItemKind::TextPiece {
                text,
                heading: None,
                ..
            } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}
/// The items of a page of the web reader, each as its section: references
/// link to the reader's routes, a message header carries its controls, and
/// a collapsed item links to its message read in full.
pub fn reader_items(
    document: &ReadDocument,
    commands: Option<&OperationDeclarations>,
) -> Result<Vec<Markup>, Failure> {
    let zone = crate::encode::header_zone(&document.header);
    let rendering = Rendering {
        zone: &zone,
        commands,
        export: None,
    };
    document
        .items
        .iter()
        .enumerate()
        .map(|(at, item)| {
            let controls = matches!(item.kind, ItemKind::MessageHeader { .. })
                .then(|| message_controls(item, &message_text(&document.items, at)));
            Ok(visible_controls(item_markup(item, &rendering, controls)?))
        })
        .collect()
}
/// A page of the web reader. `places` is what the page puts under its
/// header, before the reading (the ways around it).
pub(crate) fn document(
    document: &ReadDocument,
    commands: Option<&OperationDeclarations>,
    places: Markup,
) -> Result<Markup, Failure> {
    let zone = crate::encode::header_zone(&document.header);
    let mut days = crate::encode::Days::default();
    let sections = reader_items(document, commands)?;
    // A message is one card: its header and the items of that message
    // after it. A day line, and an item of no message, stand between cards.
    let mut pieces: Vec<Markup> = Vec::new();
    let mut card: Option<(
        Option<polylogue_model::MessageId>,
        Option<String>,
        Vec<Markup>,
    )> = None;
    let close = |card: &mut Option<(_, Option<String>, Vec<Markup>)>, pieces: &mut Vec<Markup>| {
        if let Some((_, author, sections)) = card.take() {
            pieces.push(html! { article class="message" data-author=[author] { @for section in sections { (section) } } });
        }
    };
    for (item, section) in document.items.iter().zip(sections) {
        if let Some(day) = days.announce(item, &zone) {
            close(&mut card, &mut pieces);
            pieces.push(html! { p class="day" { (day) } });
        }
        match &item.kind {
            ItemKind::MessageHeader { header } => {
                close(&mut card, &mut pieces);
                card = Some((
                    header_message(item),
                    header.author.value().cloned(),
                    vec![section],
                ));
            }
            _ => match &mut card {
                Some((message, _, sections))
                    if message.is_some() && item.source.message == *message =>
                {
                    sections.push(section);
                }
                _ => {
                    close(&mut card, &mut pieces);
                    pieces.push(section);
                }
            },
        }
    }
    close(&mut card, &mut pieces);
    Ok(
        html! { article class="read-document" { (visible_controls(header_markup(&document.header, true))) (places) @for piece in pieces { (piece) } (footer(&document.footer, &Rendering { zone: &zone, commands, export: None })?) } },
    )
}
/// Shared design tokens are embedded directly in the export. This is the same
/// stylesheet served by web-shell, obtained through its pure asset adapter.
pub(crate) fn export_css() -> String {
    let request = http::Request::get("/assets/tokens.css")
        .body(())
        .expect("constant request");
    let response = web_shell::assets::serve(&request);
    let mut css = String::from_utf8(response.into_body()).expect("shared CSS is UTF-8");
    // Exports use system fonts; shared @font-face URLs belong to the web host.
    if let Some(start) = css.find(":root{") {
        css = css[start..].to_owned();
    }
    css.push_str("body{font-family:system-ui,sans-serif;color:var(--ink);background:var(--ground);max-width:80rem;margin:auto;padding:2rem}pre,code{font-family:monospace}pre{white-space:pre-wrap;overflow-wrap:anywhere}h2{font-size:1rem;border-top:1px solid var(--line);padding-top:1rem}.read-item{margin-block:1rem}.unknown,.omission,.meta{color:var(--muted-ink)}.value-state[data-state=unknown]{text-decoration:underline dotted}.read-card{border:1px solid var(--line);padding:1rem}dt{font-weight:bold}dd{margin-bottom:.5rem}");
    css
}

/// The largest single image inlined as a data URI in HTML, per attachment.
const INLINE_IMAGE_BYTES: usize = 10 * 1024 * 1024;

/// Raster types permitted in an archive HTML image data URL.
pub fn inline_media_type(mime: &str) -> bool {
    matches!(
        mime,
        "image/png" | "image/jpeg" | "image/gif" | "image/webp" | "image/avif"
    )
}

fn inline_image(
    attachment: &polylogue_model::Attachment,
    bytes: Option<&[u8]>,
    verified_hash: Option<&polylogue_model::BlobHash>,
) -> Option<String> {
    let bytes = bytes?;
    let mime = attachment.media_type.as_deref()?;
    if bytes.len() > INLINE_IMAGE_BYTES
        || !inline_media_type(mime)
        || attachment
            .blob
            .as_ref()
            .zip(verified_hash)
            .is_some_and(|(source, verified)| source != verified)
        || attachment.blob.as_ref().or(verified_hash) != Some(&polylogue_model::BlobHash::of(bytes))
    {
        return None;
    }
    use base64::Engine;
    Some(format!(
        "data:{mime};base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    ))
}

fn visible_controls(markup: Markup) -> Markup {
    PreEscaped(crate::terminal::escape(&markup.into_string()))
}

#[cfg(test)]
mod tests;
