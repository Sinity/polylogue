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
