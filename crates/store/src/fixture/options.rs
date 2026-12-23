//! Query options for tests: a fixed clock and day setting, the origins a
//! test reads, and every other choice left at its default.
use polylogue_query::Options;
use query_language::time::{Clock, DaySetting};

/// Options at `now` (RFC 3339) in `zone`, whose day starts at `day_start`
/// o'clock, over `origins`. Tests set the fields they need on the result.
pub fn query_options(now: &str, zone: &str, day_start: i8, origins: &[&str]) -> Options {
    Options {
        clock: Clock::new(
            now.parse().expect("an RFC 3339 instant"),
            DaySetting::new(
                jiff::tz::TimeZone::get(zone).expect("a known time zone"),
                jiff::civil::time(day_start, 0, 0, 0),
            )
            .expect("a valid day start"),
        ),
        origins: origins.iter().map(|origin| (*origin).into()).collect(),
        page_size: None,
        random_seed: None,
        embeddings: false,
        self_session: None,
        here: None,
        seen_marks_of: None,
        saved: Default::default(),
        fields: vec![],
        saved_results: Default::default(),
        conversation_session: None,
    }
}

/// Saved queries `name → text`, each prepared through the production plan
/// factory once the names it uses are bound; a definition that never
/// prepares stays as unparsed text.
pub fn saved_bindings(
    definitions: &[(&str, &str)],
) -> std::collections::BTreeMap<String, Vec<polylogue_query::SavedQuery>> {
    let mut bindings = polylogue_query::Bindings::default();
    for (name, text) in definitions {
        bindings.saved.insert(
            (*name).into(),
            vec![polylogue_query::SavedQuery {
                text: (*text).into(),
                revision: format!("{name}-revision"),
                root: format!("{name}-first"),
                hash: query_language::identity::QueryId([0; 32]),
                denominator: None,
                conflicts: vec![],
                body: polylogue_query::SavedQueryBody::Available {
                    object: None,
                    syntax: (*text).into(),
                    parsed: None,
                },
            }],
        );
    }
    for _ in 0..definitions.len() {
        for (name, text) in definitions {
            if let Ok(plan) = polylogue_query::plan::prepare(text, &bindings) {
                bindings.saved.remove(*name);
                bindings
                    .add_saved(
                        name,
                        &plan,
                        &format!("{name}-revision"),
                        &format!("{name}-first"),
                    )
                    .unwrap();
            }
        }
    }
    bindings.saved
}

/// The current alternates into `language` whose text holds `words`, found by
/// the product's own query.
pub fn alternates_holding(
    reader: &crate::Reader<'_>,
    words: &str,
    language: &str,
) -> Vec<polylogue_model::Alternate> {
    let mut options = query_options("2026-01-01T00:00:00Z", "UTC", 0, &[]);
    options.fields = vec!["id".into()];
    let program = crate::query::compile(
        &format!("alternates where \"{words}\" to_lang:{language}"),
        &options,
    )
    .expect("a valid query");
    reader
        .query_rows(&program)
        .expect("the alternates")
        .iter()
        .map(|row| {
            let id = row["id"].as_str().expect("an alternate's ID");
            crate::alternates::get_record(reader.conn().expect("a connection"), id)
                .expect("a readable alternate")
                .expect("a stored alternate")
        })
        .collect()
}
