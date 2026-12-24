//! `share(CONDITION)` over rows whose condition is true, false and unknown.
use super::*;
use polylogue_model::MessageId;

fn session(id: &str, kind: SessionKind) -> Session {
    Session::new(SessionId::parse(id).unwrap(), kind)
}

/// Ten sessions, of which two have no known directory and three of the known
/// ones are in `/wanted`.
fn ten_sessions() -> WriterArchive {
    let mut f = WriterArchive::new();
    for n in 0..10 {
        let id = format!("test:s{n}");
        let mut one = session(
            &id,
            if n < 4 {
                SessionKind::Main
            } else {
                SessionKind::Subagent
            },
        );
        if n < 8 {
            one.offer_cwd(if n < 3 { "/wanted" } else { "/other" });
        }
        let at = 1_000 * (n + 1);
        let message = MessageId::parse(&format!("test:m{n}")).unwrap().to_string();
        f.write_session(one, vec![prompt(&id, &message, at)]);
    }
    f
}

#[test]
fn a_share_counts_known_rows_and_bounds_the_unknown_ones() {
    let f = ten_sessions();
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    // Three of eight known; two unknown could all be false or all true.
    let all = &group_rows(
        &r,
        "sessions where kind:* | agg count(), share(cwd = \"/wanted\") as wanted",
    )[0];
    assert_eq!(all["count"], 10);
    assert_eq!(all["wanted"], 0.375);
    assert_eq!(all["wanted_low"], 0.3);
    assert_eq!(all["wanted_high"], 0.5);
    assert_eq!(all["wanted_unknown"], 2);
    let main = group_rows(
        &r,
        "sessions where kind:* | group by kind | agg share(cwd = \"/wanted\") as wanted | where kind = main",
    );
    assert_eq!(main[0]["wanted"], 0.75);
    assert_eq!(main[0]["wanted_unknown"], 0);
}
