//! The parents home, read after the real engine has stored its files.
use polylogue_model::{SessionId, SessionKind, WrittenBy};
use polylogue_store::query::{Options, compile};
use polylogue_testkit::{Morrow, MorrowSet};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

const L1: &str = "claude-code:7f3a2c10-0101-4000-8000-000000000101";
const L1_SIDE: &str =
    "claude-code:7f3a2c10-0101-4000-8000-000000000101~side-d1500000-0000-4000-8000-000000000001";
const L4: &str = "claude-code:agent-a7f3a2c1000000104";
const L5: &str = "claude-code:7f3a2c10-0105-4000-8000-000000000105";

fn assert_fact<T: std::fmt::Debug + PartialEq>(id: &str, fact: &str, actual: T, expected: T) {
    assert_eq!(actual, expected, "{fact}: {id}");
}

#[test]
fn parents_set_lineage_matches_morrow_facts() {
    // FACTS.md: the second home holds #1–#4 plus L1–L8, L1-side and 0199.
    // Each row gives the session kind, own messages, messages with parents,
    // and human prompts from the corresponding table row.
    let expected = [
        (
            "claude-code:7f3a2c10-0001-4000-8000-000000000001",
            SessionKind::Main,
            12,
            12,
            3,
        ),
        (
            "claude-code:7f3a2c10-0002-4000-8000-000000000002",
            SessionKind::Main,
            18,
            18,
            3,
        ),
        (
            "claude-code:agent-a7f3a2c1000000003",
            SessionKind::Subagent,
            6,
            10,
            0,
        ),
        (
            "claude-code:7f3a2c10-0004-4000-8000-000000000004",
            SessionKind::Main,
            11,
            29,
            3,
        ),
        (L1, SessionKind::Main, 10, 10, 2),
        (L1_SIDE, SessionKind::Sidechain, 2, 2, 0),
        (
            "claude-code:agent-a7f3a2c1000000102",
            SessionKind::Subagent,
            6,
            6,
            0,
        ),
        (
            "claude-code:agent-a7f3a2c1000000103",
            SessionKind::Subagent,
            4,
            4,
            0,
        ),
        (L4, SessionKind::Subagent, 4, 8, 0),
        (L5, SessionKind::Main, 8, 12, 2),
        (
            "claude-code:agent-a7f3a2c1000000106",
            SessionKind::Subagent,
            4,
            4,
            0,
        ),
        (
            "claude-code:agent-a7f3a2c1000000107",
            SessionKind::Subagent,
            5,
            5,
            0,
        ),
        (
            "claude-code:7f3a2c10-0108-4000-8000-000000000108",
            SessionKind::Main,
            3,
            6,
            0,
        ),
        (
            "claude-code:7f3a2c10-0199-4000-8000-000000000199",
            SessionKind::Main,
            3,
            3,
            2,
        ),
    ];
    let w = Morrow::build(MorrowSet::Parents);
    let catalog: polylogue_model::Catalog = serde_json::from_slice(
        &std::fs::read(polylogue_testkit::morrow_dir().join("prices.json")).unwrap(),
    )
    .unwrap();
    let pool = polylogue_store::ReadPool::observe_with_budget(
        &polylogue_store::paths::HomePaths::of(&w.root),
        1,
        w.config().reader_memory_bytes,
        catalog.into(),
    )
    .unwrap();
    let reader = pool.reader().unwrap();
    let options = Options {
        clock: query_language::time::Clock::new(
            "2026-10-08T12:00:00Z".parse().unwrap(),
            query_language::time::DaySetting::new(
                jiff::tz::TimeZone::UTC,
                jiff::civil::time(0, 0, 0, 0),
            )
            .unwrap(),
        ),
        origins: vec!["claude-code".into()],
        page_size: None,
        random_seed: None,
        embeddings: false,
        self_session: None,
        here: None,
        seen_marks_of: None,
        fields: [
            "id",
            "messages",
            "cost",
            "tree_cost",
            "subagent_cost",
            "cost_complete",
        ]
        .map(str::to_owned)
        .to_vec(),
        conversation_session: None,
    };
    let program = compile("sessions where physical:true | sort by id", &options).unwrap();
    let rows = reader.query_rows(&program).unwrap();
    let mut expected_ids: Vec<_> = expected.iter().map(|row| row.0).collect();
    expected_ids.sort();
    assert_eq!(
        rows.iter()
            .map(|row| row["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        expected_ids,
        "parents home sessions"
    );
    let mut links = BTreeSet::new();
    let mut own_ids = Vec::new();
    let mut shown_ids = BTreeMap::new();
    for (id, kind, own, shown, human) in expected {
        let sid = SessionId::parse(id).unwrap();
        assert_eq!(
            reader.session(&sid).unwrap().unwrap().kind,
            kind,
            "session kind: {id}"
        );
        let messages = reader.messages(&sid, false).unwrap();
        assert_fact(id, "own messages", messages.len(), own);
        assert_fact(
            id,
            "human prompts",
            messages
                .iter()
                .filter(|m| WrittenBy::of(m) == WrittenBy::Human)
                .count(),
            human,
        );
        own_ids.extend(messages.iter().map(|m| m.id.clone()));
        let selected = reader.select_messages(&sid, true).unwrap();
        let mut ids = Vec::new();
        selected
            .visit(Default::default(), |m| {
                ids.push(m.id);
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(ids.len(), shown, "messages with parents: {id}");
        shown_ids.insert(id, ids);
        let row = rows.iter().find(|row| row["id"] == id).unwrap();
        assert_fact(
            id,
            "session message count",
            row["messages"].as_u64(),
            Some(own as u64),
        );
        assert_eq!(
            row["cost_complete"].as_i64(),
            Some(1),
            "own cost complete: {id}"
        );
        for link in reader.links(&sid).unwrap() {
            links.insert((
                link.parent.to_string(),
                link.child.to_string(),
                link.kind.as_str().to_owned(),
                link.call_id,
                link.reason.map(|reason| reason.as_str().to_owned()),
            ));
        }
    }
    // FACTS.md: provider links table, excluding the Codex pair absent here;
    // copied history creates no provider link, and the briefing is in the hook spool.
    let mut expected_links: BTreeSet<_> = [
        (1, 2, "spawn", Some("toolu_0203")),
        (4, 5, "spawn", Some("toolu_1102")),
        (4, 6, "spawn", Some("toolu_1101")),
        (6, 7, "spawn", Some("toolu_1201")),
        (4, 9, "fork", None),
        (9, 10, "spawn", Some("toolu_1501")),
        (9, 11, "spawn", Some("toolu_1502")),
    ]
    .map(|(p, c, kind, call)| {
        (
            expected[p].0.to_owned(),
            expected[c].0.to_owned(),
            kind.to_owned(),
            call.map(str::to_owned),
            None,
        )
    })
    .into_iter()
    .collect();
    // FACTS.md: reference links table.
    expected_links.insert((
        expected[3].0.to_owned(),
        expected[1].0.to_owned(),
        "reference".to_owned(),
        None,
        Some("mention".to_owned()),
    ));
    assert_eq!(links, expected_links, "provider and reference links");
    // FACTS.md: a copied message is stored once; L4 and L5 have four copies,
    // #4 has eighteen, and L8 has three copies belonging to 0199.
    // #3's fork-context-ref names #2's prefix through its fourth message.
    let unique: BTreeSet<_> = own_ids.iter().collect();
    assert_eq!(
        unique.len(),
        own_ids.len(),
        "messages stored once across sessions"
    );
    for (child, parent, copies) in [(2, 1, 4), (3, 1, 18), (8, 6, 4), (9, 4, 4), (12, 13, 3)] {
        assert_fact(
            expected[child].0,
            "copied message identities",
            &shown_ids[expected[child].0][..copies],
            &shown_ids[expected[parent].0][..copies],
        );
    }
    // FACTS.md, in the session order above. Only spawn edges contribute.
    let costs: [(i64, i64, i64); 14] = [
        (1_262_000_000, 1_262_000_000, 0),           // #1
        (2_850_000_000, 3_010_600_000, 160_600_000), // #2
        (160_600_000, 160_600_000, 0),               // #3
        (1_590_000_000, 1_590_000_000, 0),           // #4
        (760_000_000, 936_400_000, 176_400_000),     // L1
        (30_400_000, 30_400_000, 0),                 // L1-side
        (97_200_000, 146_000_000, 48_800_000),       // L2
        (48_800_000, 48_800_000, 0),                 // L3
        (48_800_000, 48_800_000, 0),                 // L4
        (595_500_000, 662_700_000, 67_200_000),      // L5
        (33_600_000, 33_600_000, 0),                 // L6
        (33_600_000, 33_600_000, 0),                 // L7
        (240_671_500, 240_671_500, 0),               // L8
        (120_328_500, 120_328_500, 0),               // 0199
    ];
    for ((id, ..), (own, tree, subagents)) in expected.iter().zip(costs) {
        let row = rows.iter().find(|row| row["id"] == *id).unwrap();
        for (field, amount) in [
            ("cost", own),
            ("tree_cost", tree),
            ("subagent_cost", subagents),
        ] {
            assert_fact(id, field, row[field].as_i64(), Some(amount));
        }
    }
}

#[test]
fn morrow_unknown_prices_count_original_responses_and_keep_cost_unknown() {
    use polylogue_model::{Catalog, price::Unpriced};
    use polylogue_store::measure::{Selection, unpriced_models_since, usage};

    let w = Morrow::build(MorrowSet::Parents);
    let catalog: Catalog = serde_json::from_str(r#"{"version":"missing","models":{}}"#).unwrap();
    let pool = polylogue_store::ReadPool::observe_with_budget(
        &polylogue_store::paths::HomePaths::of(&w.root),
        1,
        w.config().reader_memory_bytes,
        catalog.into(),
    )
    .unwrap();
    let reader = pool.reader().unwrap();
    // Seven days to Oct 8 noon UTC. Two of the 17 Opus rows repeat L2.
    let missing = unpriced_models_since(&reader, 1_790_856_000_000).unwrap();
    let opus = missing
        .iter()
        .find(|row| row.model == "claude-opus-5-5")
        .unwrap();
    assert_eq!(opus.reason, Unpriced::UnknownModel);
    assert_eq!(opus.count, 15);
    // L7's last response, Oct 8 at 07:12 UTC.
    let last = 1_791_443_520_000;
    assert_eq!(opus.newest_at, Some(last));
    let mut selection = Selection::default();
    selection.since = Some(last);
    selection.until = Some(last + 1);
    let report = usage(&reader, &selection).unwrap();
    assert_eq!(report.api_cost.known, None);
    assert_eq!(report.api_cost.unpriced_messages, 1);
    assert_eq!(report.unpriced_models[0].model, "claude-opus-5-5");
    assert_eq!(report.unpriced_models[0].reason, Unpriced::UnknownModel);
}
