//! A page in the web reader (`/page/NAME`). The same statements and cited
//! words are organized by section, by time or as a list beside the evidence;
//! a [`Look`] says which, and the address carries it with the selected
//! statement. Nothing here is stored, and every link works without a script.
use crate::encode::page::{absent_text, tracked_change};
use crate::html::{Rendering, reference_url, value};
use command_surface::{Failure, OperationDeclarations};
use maud::{Markup, html};
use polylogue_model::annotation::TargetState;
use polylogue_model::markdown::{first_words, shown_citations};
use polylogue_model::page::look::{DIMENSIONS, Dimension, Look};
use polylogue_model::quotation::is_cited;
use polylogue_model::read::{
    CapturedPlace, Citation, ItemKind, PageReview, ReadDocument, ReadItem, SlotContent, SlotItem,
    StatementFacts, ValueState,
};
use polylogue_model::{Author, Reference, Timestamp, local_clock, local_day, local_minute};
use std::collections::BTreeSet;
use web_shell::encode_url_component;

mod split;
mod strip;
mod themes;
mod timeline;

/// What the address of a page view says.
pub struct Address<'a> {
    /// The page as its reference names it, `flaky-ci` or `flaky-ci@REVISION`.
    pub page: &'a str,
    /// Arguments of the read (`at`), kept by every link.
    pub kept: &'a [(String, String)],
    pub look: Look,
    /// The look of an address that names none.
    pub usual: Look,
    /// Whether `usual` is the operator's setting rather than the built-in.
    pub chosen: bool,
    /// The selected statement, by the ID of its slot.
    pub selected: Option<&'a str>,
}

impl Address<'_> {
    /// This view with another look or selection. Only what differs from the
    /// usual look is written out.
    fn url(&self, look: Look, selected: Option<&str>) -> String {
        let pair = |name: &str, value: &str| format!("{name}={}", encode_url_component(value));
        let pairs = self
            .kept
            .iter()
            .map(|(name, value)| pair(name, value))
            .chain(
                look.differs(&self.usual)
                    .map(|(name, level)| pair(name, level)),
            )
            .chain(selected.map(|id| pair("selected", id)))
            .collect::<Vec<_>>()
            .join("&");
        let mut url = format!("/page/{}", encode_url_component(self.page));
        if !pairs.is_empty() {
            url.push('?');
            url.push_str(&pairs);
        }
        if let Some(id) = selected {
            url.push('#');
            url.push_str(&encode_url_component(id));
        }
        url
    }

    fn selecting(&self, id: &str) -> String {
        self.url(self.look, Some(id))
    }
}

/// The words a statement rests on, or a cited place without any.
struct Evidence<'a> {
    /// Its number under the statement, from 1.
    number: usize,
    reference: &'a str,
    state: TargetState,
    quote: Option<&'a str>,
    now: Option<&'a str>,
    reason: Option<&'a str>,
    author: Option<&'a ValueState<String>>,
    session: Option<&'a str>,
    at: Option<Timestamp>,
}

impl<'a> Evidence<'a> {
    fn cited(number: usize, citation: &'a Citation) -> Self {
        let place: Option<&CapturedPlace> = citation.place.as_deref();
        Self {
            number,
            reference: &citation.reference,
            state: citation.state,
            quote: citation.quote.as_deref(),
            now: citation.now.as_deref(),
            reason: citation.reason.as_deref(),
            author: place.map(|place| &place.author),
            session: place.map(|place| place.session.as_str()),
            at: place.and_then(|place| place.time.at),
        }
    }
    /// Whether the source no longer reads as it was cited.
    fn moved(&self) -> bool {
        !matches!(self.state, TargetState::Current | TargetState::Outside)
    }
}

/// One slot that is not a heading.
struct Statement<'a> {
    id: &'a str,
    item: &'a ReadItem,
    slot: &'a SlotItem,
    /// The heading it stands under, as an index into [`View::sections`].
    section: usize,
    evidence: Vec<Evidence<'a>>,
}

impl Statement<'_> {
    fn facts(&self) -> Option<&StatementFacts> {
        match &self.slot.shows {
            SlotContent::Text { facts, .. } => facts.as_deref(),
            _ => None,
        }
    }
    fn review(&self) -> Option<PageReview> {
        match &self.slot.shows {
            SlotContent::Text { review, .. } => *review,
            _ => None,
        }
    }
    /// What it is, in the word its author or its form gives.
    fn kind(&self) -> &str {
        match &self.slot.shows {
            SlotContent::Text {
                annotation_kind, ..
            } => annotation_kind,
            other => crate::encode::page::slot_content_kind(other),
        }
    }
    /// A few words that name it in a list.
    fn name(&self) -> String {
        let words = match &self.slot.shows {
            SlotContent::Text { text, .. } => first_words(text),
            SlotContent::Excerpt { text, .. } => format!("“{}”", text.trim()),
            SlotContent::Query { query, .. } => query.clone(),
            _ => self.slot.caption.clone().unwrap_or_default(),
        };
        if words.is_empty() {
            self.item.source.reference.clone()
        } else {
            words
        }
    }
    /// The first recorded time among what it rests on.
    fn first_at(&self) -> Option<Timestamp> {
        self.evidence.iter().filter_map(|one| one.at).min()
    }
}

struct Section<'a> {
    /// `None` for what stands before the first heading.
    heading: Option<(&'a str, u8, &'a str)>,
}

/// A page read in full, as the arrangements draw it.
struct View<'a> {
    address: &'a Address<'a>,
    sections: Vec<Section<'a>>,
    statements: Vec<Statement<'a>>,
    selected: Option<usize>,
    /// How many characters of a session's ID its shortened name keeps.
    kept_of_id: usize,
    rendering: Rendering<'a>,
}

fn slot_id(slot: &SlotItem) -> &str {
    slot.slot.strip_prefix("annotation:").unwrap_or(&slot.slot)
}

fn evidence_of(shows: &SlotContent, reference: &str) -> Vec<Citation> {
    match shows {
        SlotContent::Text {
            citations, facts, ..
        } => {
            let mut all = citations.clone();
            for source in facts.iter().flat_map(|facts| &facts.evidence) {
                if !all.iter().any(|one| one.reference == source.reference) {
                    all.push(source.clone());
                }
            }
            all
        }
        SlotContent::Excerpt {
            text,
            author,
            session,
            time,
            state,
        } => vec![Citation {
            reference: reference.to_owned(),
            state: *state,
            quote: Some(text.clone()),
            now: None,
            cited_under: None,
            read_under: None,
            reason: None,
            place: session.as_ref().map(|session| {
                Box::new(CapturedPlace {
                    author: author.clone(),
                    session: session.clone(),
                    time: time.clone(),
                })
            }),
        }],
        _ => Vec::new(),
    }
}

/// The page's body in the look its address names. `document` holds every
/// slot whole.
pub fn body(
    document: &ReadDocument,
    address: &Address<'_>,
    commands: &OperationDeclarations,
) -> Result<Markup, Failure> {
    let zone = crate::encode::header_zone(&document.header);
    let slots = || {
        document.items.iter().filter_map(|item| match &item.kind {
            ItemKind::Slot { slot } => Some((item, slot.as_ref())),
            _ => None,
        })
    };
    let sources: Vec<Vec<Citation>> = slots()
        .map(|(item, slot)| evidence_of(&slot.shows, &item.source.reference))
        .collect();
    let mut sections = vec![Section { heading: None }];
    let mut statements = Vec::new();
    for ((item, slot), sources) in slots().zip(&sources) {
        if let SlotContent::Heading { text, level } = &slot.shows {
            sections.push(Section {
                heading: Some((text, *level, slot_id(slot))),
            });
            continue;
        }
        statements.push(Statement {
            id: slot_id(slot),
            item,
            slot,
            section: sections.len() - 1,
            evidence: (1..)
                .zip(sources)
                .map(|(number, source)| Evidence::cited(number, source))
                .collect(),
        });
    }
    let asked = address.selected;
    let selected = asked.and_then(|id| statements.iter().position(|one| one.id == id));
    let view = View {
        address,
        sections,
        kept_of_id: telling_apart(
            statements
                .iter()
                .flat_map(|statement| &statement.evidence)
                .filter_map(|source| source.session),
        ),
        statements,
        selected,
        rendering: Rendering {
            zone: &zone,
            commands: Some(commands),
            export: None,
        },
    };
    let look = &address.look;
    let arrangement = match look.level("arrange") {
        "timeline" => timeline::draw(&view)?,
        "split" => split::draw(&view)?,
        _ => themes::draw(&view)?,
    };
    Ok(html! {
        article class="page-view" data-arrange=(look.level("arrange")) data-evidence=(look.level("evidence"))
            data-density=(look.level("density")) data-page=(address.page) {
            (view.head(document))
            @if let Some(id) = asked && selected.is_none() {
                p class="indicator" { "The statement selected before, " code { (id) } ", is not on this page as it reads now." }
            }
            (view.controls())
            @if look.is("strip", "shown") { (strip::draw(&view)) }
            @if view.statements.is_empty() {
                p class="indicator" { "Nothing is written on this page yet. Add to it with " code { "polylogue --corpus CHOOSE page:" (address.page) " note 'TEXT'" } "." }
            }
            (arrangement)
        }
        script type="module" src="/assets/page.js" {}
    })
}

/// `1 statement`, `3 statements`.
fn counted(count: usize, one: &str, many: &str) -> String {
    format!("{count} {}", if count == 1 { one } else { many })
}

impl<'a> View<'a> {
    fn look(&self) -> &Look {
        &self.address.look
    }

    fn head(&self, document: &ReadDocument) -> Markup {
        let header = &document.header;
        let evidence = || self.statements.iter().flat_map(|one| &one.evidence);
        let moved = evidence().filter(|one| one.moved()).count();
        let bare = self
            .statements
            .iter()
            .filter(|one| {
                matches!(one.slot.shows, SlotContent::Text { .. }) && one.evidence.is_empty()
            })
            .count();
        let proposed = self
            .statements
            .iter()
            .filter(|one| one.review() == Some(PageReview::Proposed))
            .count();
        let mut counts = vec![
            counted(self.statements.len(), "statement", "statements"),
            counted(evidence().count(), "cited place", "cited places"),
        ];
        for (count, one, many) in [
            (
                moved,
                "source no longer reads as cited",
                "sources no longer read as cited",
            ),
            (bare, "statement cites nothing", "statements cite nothing"),
            (proposed, "proposed by an agent", "proposed by agents"),
        ] {
            if count > 0 {
                counts.push(counted(count, one, many));
            }
        }
        // The record's figures that change how the page is to be read.
        let standing = header
            .figures
            .iter()
            .filter(|figure| {
                matches!(
                    figure.name.as_str(),
                    "at" | "state" | "unreadable" | "renamed"
                )
            })
            .filter_map(|figure| Some((figure.name.as_str(), figure.value.value()?)));
        html! { header class="page-head" {
            h1 { @match header.title.value() { Some(title) => { (title) }, None => { (&header.target) } } }
            p class="meta" { code { (&header.target) } " · " (counts.join(" · ")) }
            @for (name, value) in standing {
                p class="indicator" { @if name == "at" { "As it stood at " } (value.as_str().map_or_else(|| value.to_string(), str::to_owned)) }
            }
        } }
    }

    /// The arrangements as links, then every other respect in which the
    /// page can be drawn, each level a link to it.
    fn controls(&self) -> Markup {
        let [arrange, others @ ..] = &DIMENSIONS;
        let look = self.look();
        let selected = self.selected.map(|at| self.statements[at].id);
        let link = |dimension: &Dimension, level: &str, says: Option<&str>| {
            let there = look
                .with(dimension.name, level)
                .expect("a declared dimension and level");
            html! { a href=(self.address.url(there, selected)) data-keeps-selection
            aria-current=[(there == *look).then_some("true")] title=[says] { (level) } }
        };
        let changed: Vec<String> = look
            .differs(&self.address.usual)
            .map(|(name, level)| format!("{name} {level}"))
            .collect();
        let whose = if self.address.chosen {
            "your usual look"
        } else {
            "the built-in look"
        };
        html! {
            nav class="look" aria-label="How this page is drawn" {
                span class="arrangements" { @for (level, says) in arrange.levels { (link(arrange, level, Some(says))) } }
                details class="look-choices" {
                    summary { @if changed.is_empty() { "Drawn in " (whose) } @else { "Differs from " (whose) ": " (changed.join(", ")) } }
                    table {
                        thead { tr { th { "Aspect" } th { "What it decides" } th { "Choices" } } }
                        tbody { @for dimension in others {
                            @let applies = dimension.within.contains(&look.level("arrange"));
                            tr data-applies=(applies) {
                                th scope="row" { (dimension.name) }
                                td { (dimension.decides) @if !applies { span class="meta" { " · changes nothing here" } } }
                                td class="levels" { @for (level, says) in dimension.levels {
                                    span { (link(dimension, level, None)) " " span class="meta" { (says) } }
                                } }
                            }
                        } }
                    }
                    @if changed.is_empty() {
                        p class="meta" { "Every page opens this way unless its address says otherwise. " code { "polylogue --corpus CHOOSE set page.look" } " shows who chose it and when." }
                    } @else {
                        form class="usual-look" data-usual-look=(look) data-former-look=(self.address.usual) {
                            button { "Open every page this way" }
                            " or run " code { "polylogue --corpus CHOOSE set page.look '" (look) "'" }
                            " · " a href=(self.address.url(self.address.usual, selected)) data-keeps-selection { "back to " (whose) }
                            output {}
                        }
                    }
                }
            }
        }
    }

    fn is_selected(&self, index: usize) -> bool {
        self.selected == Some(index)
    }

    /// Where a statement stands on the page, as a link to its section.
    fn section_name(&self, section: usize) -> Option<&'a str> {
        self.sections[section].heading.map(|(text, ..)| text)
    }

    /// The line over a statement: what it is, who wrote it and how it stands.
    fn statement_head(&self, statement: &Statement<'_>, section: bool) -> Markup {
        let written = statement.facts().and_then(|facts| facts.written_at);
        let author = match &statement.slot.shows {
            SlotContent::Text { author, .. } => author,
            _ => &statement.slot.author,
        };
        let by = match author {
            Author::Operator => "operator".to_owned(),
            author if author.is_agent() => "agent".to_owned(),
            other => other.to_string(),
        };
        let full = match written {
            Some(at) => format!("{author}, {}", local_minute(at, self.rendering.zone)),
            None => author.to_string(),
        };
        html! { p class="statement-head" {
            span class="kind" { (statement.kind()) }
            @if section && let Some(name) = self.section_name(statement.section) { " · " (name) }
            " · by " span title=(full) { (by) }
            @if let Some(review) = statement.review() { " · " span class="review" { (review.label()) } }
            " " a class="permalink" href=(self.address.selecting(statement.id)) aria-label="Select this statement" { "#" }
        } }
    }

    /// The statement's own words. An excerpt has none beside its evidence.
    fn statement_text(&self, statement: &Statement<'_>) -> Result<Markup, Failure> {
        let markdown = |text: &str| {
            let text = shown_citations(text, |written, quotation| {
                let source = statement.evidence.iter().find(|one| {
                    Reference::parse(one.reference)
                        .is_ok_and(|stored| is_cited(&stored, one.quote, written, quotation))
                })?;
                let anchor = encode_url_component(&evidence_id(statement, source));
                Some((source.number, format!("#{anchor}")))
            });
            html! { div class="archived-text statement-text" { (crate::html::markdown(&text)) } }
        };
        Ok(match &statement.slot.shows {
            SlotContent::Text { text, review, .. } if *review == Some(PageReview::Rejected) => {
                html! { details { summary { "Show the rejected text" } (markdown(text)) } }
            }
            SlotContent::Text {
                text,
                accepted: Some(prior),
                ..
            } => html! {
                p class="meta" { "Proposed change to " code { (&prior.annotation) } }
                pre class="archived-text" { (tracked_change(&prior.text, text)) }
            },
            SlotContent::Text { text, .. } => markdown(text),
            SlotContent::Excerpt { .. } => html! {
                @if let Some(caption) = &statement.slot.caption { p class="caption" { (caption) } }
            },
            _ => crate::html::page::slot(statement.item, statement.slot, &self.rendering)?,
        })
    }

    /// What a decision was chosen over and what would reverse it, then its
    /// relations to other notes.
    fn context(&self, statement: &Statement<'_>) -> Markup {
        let Some(facts) = statement.facts() else {
            return html! {};
        };
        let mut parts = Vec::new();
        for (count, one, many) in [
            (facts.alternatives.len(), "alternative", "alternatives"),
            (facts.constraints.len(), "constraint", "constraints"),
        ] {
            if count > 0 {
                parts.push(counted(count, one, many));
            }
        }
        parts.extend(
            facts
                .reverse_if
                .iter()
                .map(|_| "what would reverse it".into()),
        );
        let list = |name: &str, values: &[String]| {
            html! { @if !values.is_empty() { dt { (name) } dd { ul { @for value in values { li { (value) } } } } } }
        };
        let decided = html! { dl class="decided" {
            (list("Instead of", &facts.alternatives))
            (list("Given that", &facts.constraints))
            @if let Some(reason) = &facts.reverse_if { dt { "Reversed if" } dd { (reason) } }
        } };
        html! {
            @if !parts.is_empty() {
                @if self.look().is("alternatives", "folded") { details class="decided-fold" { summary { (parts.join(", ")) } (decided) } }
                @else { (decided) }
            }
            @if !facts.relations.is_empty() {
                ul class="relations" { @for relation in &facts.relations { li {
                    (relation.role.as_str().replace('_', " ")) " "
                    @match reference_url(&relation.reference) { Some(url) => { a href=(url) { (&relation.reference) } }, None => { (&relation.reference) } }
                } } }
            }
        }
    }

    /// One cited place: its words, who wrote them, where and when, and
    /// whether the source still reads so.
    fn evidence(&self, statement: &Statement<'_>, source: &Evidence<'_>, anchor: bool) -> Markup {
        let zone = self.rendering.zone;
        html! { figure class="evidence" id=[anchor.then(|| evidence_id(statement, source))] data-state=(source.state.as_str()) {
            @if let Some(quote) = source.quote.filter(|quote| !quote.is_empty()) { blockquote { (quote) } }
            @if let Some(now) = source.now { p class="now" { "Reads now: " q { (now) } } }
            figcaption {
                span class="number" { (source.number) }
                @if let Some(author) = source.author { " " (value(author)) " ·" }
                @if let Some(at) = source.at { " " time title=(local_minute(at, zone)) { (local_day(at, zone)) " " (local_clock(at, zone)) } " ·" }
                " " @match reference_url(source.reference) {
                    Some(url) => { a href=(url) title=(source.reference) { @if let Some(session) = source.session { (short_session(session, self.kept_of_id)) } @else { (source.reference) } } },
                    None => { @match source.reference.strip_prefix("url:").filter(|url| crate::html::safe_url(url)) {
                        Some(url) => { a href=(url) rel="noreferrer" { (url) } },
                        None => { code { (source.reference) } },
                    } },
                }
                " " span class="standing" { (absent_text(source.state)) }
                @if let Some(reason) = source.reason { ": " (reason) }
            }
        } }
    }

    /// The evidence of a statement in the place the look gives it.
    fn evidence_block(&self, statement: &Statement<'_>, sources: &[&Evidence<'_>]) -> Markup {
        let all = html! { @for source in sources { (self.evidence(statement, source, true)) } };
        html! {
            @if sources.is_empty() {
            } @else if self.look().is("evidence", "folded") && !self.look().is("arrange", "split")
                && !matches!(statement.slot.shows, SlotContent::Excerpt { .. }) {
                details class="evidence-list" { summary { (counted(sources.len(), "cited place", "cited places")) } (all) }
            } @else {
                div class="evidence-list" { (all) }
            }
        }
    }

    /// A statement as one block, its words or its evidence first.
    fn statement(
        &self,
        index: usize,
        head: Markup,
        evidence: Markup,
        after: Markup,
    ) -> Result<Markup, Failure> {
        let statement = &self.statements[index];
        let words = html! { div class="said" { (self.statement_text(statement)?) (self.context(statement)) (after) } };
        Ok(html! {
            article class="statement" id=(statement.id) data-row data-statement=(statement.id) data-kind=(statement.kind())
                tabindex="-1" aria-current=[self.is_selected(index).then_some("true")] {
                (head)
                div class="statement-body" {
                    @if self.look().is("lead", "evidence") { (evidence) (words) } @else { (words) (evidence) }
                }
            }
        })
    }
}

fn evidence_id(statement: &Statement<'_>, source: &Evidence<'_>) -> String {
    format!("{}~{}", statement.id, source.number)
}

/// The fewest characters of their IDs, from 8, that give each of these
/// sessions a shortened name of its own.
fn telling_apart<'a>(sessions: impl Iterator<Item = &'a str>) -> usize {
    let sessions: BTreeSet<&str> = sessions.collect();
    let longest = sessions.iter().map(|one| one.chars().count()).max();
    (8..longest.unwrap_or(8))
        .find(|kept| {
            let names: BTreeSet<_> = sessions
                .iter()
                .map(|one| short_session(one, *kept))
                .collect();
            names.len() == sessions.len()
        })
        .unwrap_or(longest.unwrap_or(8).max(8))
}

/// `claude-code:01a27b66…` of a session reference: its origin and the first
/// `kept` characters of its ID, or all of an ID hardly longer than that.
fn short_session(reference: &str, kept: usize) -> String {
    let id = reference.strip_prefix("session:").unwrap_or(reference);
    match id.split_once(':') {
        Some((origin, native)) if native.chars().count() > kept + 4 => {
            format!(
                "{origin}:{}…",
                native.chars().take(kept).collect::<String>()
            )
        }
        _ => id.to_owned(),
    }
}

/// At most `most` characters of a text on one line, for a title.
fn clipped(text: &str, most: usize) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() <= most {
        return line;
    }
    format!(
        "{}…",
        line.chars().take(most).collect::<String>().trim_end()
    )
}

#[cfg(test)]
mod tests;
