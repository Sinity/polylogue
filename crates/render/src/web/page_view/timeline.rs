//! The page by when its evidence was written. A statement stands at the
//! first words it rests on; later words link back to it.
use super::*;

/// The words cited at one place, and every statement that rests on them.
struct Moment<'v, 'a> {
    at: Timestamp,
    rests: Vec<(usize, &'v Evidence<'a>)>,
}

fn moments<'v, 'a>(view: &'v View<'a>) -> Vec<Moment<'v, 'a>> {
    let mut cited: Vec<(Timestamp, usize, &Evidence<'_>)> = Vec::new();
    for (index, statement) in view.statements.iter().enumerate() {
        for source in &statement.evidence {
            cited.extend(source.at.map(|at| (at, index, source)));
        }
    }
    cited.sort_by_key(|(at, ..)| *at);
    let mut moments: Vec<Moment<'_, '_>> = Vec::new();
    for (at, index, source) in cited {
        let same = moments
            .iter_mut()
            .rev()
            .take_while(|moment| moment.at == at)
            .find(|moment| moment.rests[0].1.reference == source.reference);
        match same {
            Some(moment) => moment.rests.push((index, source)),
            None => moments.push(Moment {
                at,
                rests: vec![(index, source)],
            }),
        }
    }
    moments
}

pub(super) fn draw(view: &View<'_>) -> Result<Markup, Failure> {
    let zone = view.rendering.zone;
    let mut moments = moments(view);
    // The moment each statement stands at, whichever way the page runs.
    let mut stands = vec![None; view.statements.len()];
    for (at, moment) in moments.iter().enumerate() {
        for (index, _) in &moment.rests {
            stands[*index].get_or_insert(at);
        }
    }
    let count = moments.len();
    let newest = view.look().is("order", "newest");
    if newest {
        moments.reverse();
    }
    let mut parts: Vec<Markup> = Vec::new();
    let mut day: Option<jiff::civil::Date> = None;
    for (shown, moment) in moments.iter().enumerate() {
        let at = if newest { count - 1 - shown } else { shown };
        let date = jiff::Timestamp::from(moment.at)
            .to_zoned(zone.clone())
            .date();
        if day != Some(date) {
            let gap = day.map_or(0, |before| {
                before.until(date).map_or(0, |span| span.get_days().abs())
            });
            parts.push(html! { li class="day-mark" {
                @if gap > 1 { p class="gap" { (counted(gap as usize - 1, "day", "days")) " without cited words" } }
                h2 { time { (date.strftime("%A, %Y-%m-%d")) } }
            } });
            day = Some(date);
        }
        parts.push(draw_moment(view, moment, |index| {
            stands[index] == Some(at)
        })?);
    }
    let undated: Vec<usize> = (0..stands.len())
        .filter(|at| stands[*at].is_none())
        .collect();
    let empty: Vec<_> = (0..view.sections.len())
        .filter(|at| view.statements.iter().all(|one| one.section != *at))
        .filter_map(|at| view.section_name(at))
        .collect();
    let mut without = Vec::new();
    for index in undated {
        let statement = &view.statements[index];
        let sources: Vec<_> = statement.evidence.iter().collect();
        without.push(view.statement(
            index,
            view.statement_head(statement, true),
            view.evidence_block(statement, &sources),
            html! {},
        )?);
    }
    Ok(html! { div class="timeline" {
        @if !parts.is_empty() {
            p class="meta" { "Each statement stands at the first words it rests on. Later words link back to it." }
            ol class="moments" { @for part in parts { (part) } }
        }
        @if !without.is_empty() { section class="undated" {
            h2 { "Without a time" }
            p class="meta" { (counted(without.len(), "statement rests", "statements rest")) " on nothing with a recorded time, in the order of the page." }
            @for statement in without { (statement) }
        } }
        @if !empty.is_empty() { p class="meta" { "Nothing is written under: " (empty.join(", ")) "." } }
    } })
}

fn draw_moment(
    view: &View<'_>,
    moment: &Moment<'_, '_>,
    here: impl Fn(usize) -> bool,
) -> Result<Markup, Failure> {
    let zone = view.rendering.zone;
    let mut statements = Vec::new();
    let mut back = Vec::new();
    for (index, source) in &moment.rests {
        let statement = &view.statements[*index];
        // A statement that cites the same words twice is drawn once.
        if !here(*index) {
            back.push((statement, *source));
            continue;
        }
        let sources: Vec<_> = statement
            .evidence
            .iter()
            .filter(|one| one.reference == source.reference || one.at.is_none())
            .collect();
        let later: Vec<_> = statement
            .evidence
            .iter()
            .filter(|one| one.reference != source.reference && one.at.is_some())
            .collect();
        let after = html! { @if !later.is_empty() { p class="also" {
            "Also rests on words of "
            @for (at, one) in later.iter().enumerate() {
                @if at > 0 { ", " }
                a href={ "#" (encode_url_component(&evidence_id(statement, one))) } { (local_day(one.at.expect("dated"), zone)) " " (local_clock(one.at.expect("dated"), zone)) }
            }
        } } };
        statements.push(view.statement(
            *index,
            view.statement_head(statement, true),
            view.evidence_block(statement, &sources),
            after,
        )?);
    }
    Ok(html! { li class="moment" {
        time class="clock" title=(local_minute(moment.at, zone)) { (local_clock(moment.at, zone)) }
        div class="moment-body" {
            @for statement in &statements { (statement) }
            @for (statement, source) in &back {
                div class="again" id=(evidence_id(statement, source)) {
                    @if statements.is_empty() { (view.evidence(statement, source, false)) }
                    p { "Supports " a href=(view.address.selecting(statement.id)) data-selects=(statement.id) { (clipped(&statement.name(), 120)) } }
                }
            }
        }
    } })
}
