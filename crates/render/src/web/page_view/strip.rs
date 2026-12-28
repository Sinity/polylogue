//! All cited words on one line of time: a row per session, a column per day
//! with any, a mark per cited place. Days without any have no column, so
//! distance is order, not duration.
use super::*;
use std::collections::BTreeMap;

pub(super) fn draw(view: &View<'_>) -> Markup {
    let zone = view.rendering.zone;
    let mut cited: Vec<(Timestamp, usize, &Evidence<'_>)> = Vec::new();
    for (index, statement) in view.statements.iter().enumerate() {
        for source in &statement.evidence {
            if let (Some(at), Some(_)) = (source.at, source.session) {
                cited.push((at, index, source));
            }
        }
    }
    cited.sort_by_key(|(at, ..)| *at);
    let mut days: Vec<jiff::civil::Date> = Vec::new();
    // Sessions in the order of their first cited words.
    let mut sessions: Vec<&str> = Vec::new();
    let mut marks: BTreeMap<(usize, usize), Vec<_>> = BTreeMap::new();
    for (at, index, source) in cited {
        let date = jiff::Timestamp::from(at).to_zoned(zone.clone()).date();
        if days.last() != Some(&date) {
            days.push(date);
        }
        let session = source.session.expect("kept above");
        let row = sessions
            .iter()
            .position(|one| *one == session)
            .unwrap_or_else(|| {
                sessions.push(session);
                sessions.len() - 1
            });
        marks
            .entry((row, days.len() - 1))
            .or_default()
            .push((at, index, source));
    }
    if sessions.is_empty() {
        return html! {};
    }
    let moved = marks.values().flatten().any(|(.., source)| source.moved());
    let mark = |(at, index, source): &(Timestamp, usize, &Evidence<'_>)| {
        let statement = &view.statements[*index];
        let standing = if source.moved() {
            format!(" ({})", absent_text(source.state))
        } else {
            String::new()
        };
        let says = format!(
            "{} {}{standing}: {}",
            local_clock(*at, zone),
            clipped(source.quote.unwrap_or(source.reference), 100),
            clipped(&statement.name(), 100)
        );
        html! { a class="mark" href=(view.address.selecting(statement.id)) data-selects=(statement.id) data-moved[source.moved()]
        aria-current=[view.is_selected(*index).then_some("true")] title=(says) aria-label=(says) {} }
    };
    html! { figure class="strip" {
        div class="strip-scroll" tabindex="0" role="group" aria-label="Cited words by session and day" { table {
            thead { tr { th { "Session" } @for (at, day) in days.iter().enumerate() {
                @let year = at == 0 || days[at - 1].year() != day.year();
                th scope="col" { time title=(day) { (day.strftime(if year { "%b %-d, %Y" } else { "%b %-d" })) } }
            } } }
            tbody { @for (row, session) in sessions.iter().enumerate() { tr {
                th scope="row" { @match reference_url(session) { Some(url) => { a href=(url) title=(session) { (short_session(session, view.kept_of_id)) } }, None => { (short_session(session, view.kept_of_id)) } } }
                @for column in 0..days.len() { td { @for one in marks.get(&(row, column)).into_iter().flatten() { (mark(one)) } } }
            } } }
        } }
        figcaption class="meta" { "One mark for each cited place, in order; days without any are left out."
            @if moved { " A hollow mark is a source that no longer reads as cited." } }
    } }
}
