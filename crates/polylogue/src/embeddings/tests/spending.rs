use super::*;
use crate::embeddings::spending::Tokens;
use crate::test_daemon::embeddings::SyntheticProvider;
use polylogue_store::vectors::Vectors;

/// A Voyage provider with model calls on whose key goes to `origin`, with
/// the given settings beside the defaults.
fn voyage(origin: &str, settings: &[(&str, &str)]) -> Provider {
    use polylogue_model::settings::{self, SettingMode, SettingValue, Snapshot};
    let mut keys: Vec<&str> = settings::CATALOG
        .iter()
        .map(|spec| spec.key)
        .filter(|key| !key.ends_with('*'))
        .collect();
    keys.extend(settings.iter().map(|(key, _)| *key));
    keys.sort_unstable();
    keys.dedup();
    let snapshot = Snapshot::new(keys.into_iter().map(|key| {
        let spec = settings::declaration(key).unwrap();
        let stored = match key {
            "embed.provider" => Some("voyage"),
            "embed.calls" => Some("on"),
            key => settings
                .iter()
                .find(|(set, _)| *set == key)
                .map(|(_, value)| *value),
        };
        SettingValue {
            key: key.into(),
            kind: spec.kind,
            default: None,
            scope: spec.scope,
            value: settings::current(key, stored, SettingMode::Standalone).unwrap(),
            authored: None,
            conflicts: Vec::new(),
        }
    }));
    Provider::from_settings(&snapshot, &Credentials::for_synthetic_voyage(origin))
        .unwrap()
        .unwrap()
}

fn store(dir: &std::path::Path) -> (polylogue_store::ArchiveLock, Vectors) {
    let (archive, lock) = polylogue_store::Archive::open_or_create(dir).unwrap();
    (lock, Vectors::writer(&archive, 256).unwrap())
}

#[test]
fn free_tokens_are_assumed_only_for_the_two_models_sent_to_by_default() {
    let free = |provider: &Provider| {
        provider
            .models
            .iter()
            .map(|model| {
                (
                    model.name.clone(),
                    model.free_tokens,
                    model.free_tokens_stated,
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        free(&voyage("http://127.0.0.1:1", &[])),
        [
            ("voyage-4-large".to_owned(), 200_000_000, false),
            ("voyage-4-lite".to_owned(), 200_000_000, false),
        ]
    );
    // The series' first model may have been used before the archive counted:
    // nothing is assumed for it until the operator states what is left.
    assert_eq!(
        free(&voyage(
            "http://127.0.0.1:1",
            &[("embed.model", "voyage-4")]
        )),
        [
            ("voyage-4".to_owned(), 0, false),
            ("voyage-4-lite".to_owned(), 200_000_000, false),
        ]
    );
    assert_eq!(
        free(&voyage(
            "http://127.0.0.1:1",
            &[
                ("embed.model", "voyage-4"),
                ("embed.free_tokens.voyage-4", "150000000"),
                ("embed.free_tokens.voyage-4-lite", "0"),
            ]
        )),
        [
            ("voyage-4".to_owned(), 150_000_000, true),
            ("voyage-4-lite".to_owned(), 0, true),
        ]
    );
}

#[test]
fn a_limit_of_zero_sends_free_tokens_and_never_a_paid_one() {
    let synthetic = SyntheticProvider::start();
    let provider = voyage(
        &synthetic.origin,
        &[
            ("embed.monthly_limit_usd", "0"),
            ("embed.free_tokens.voyage-4-large", "100"),
            ("embed.free_tokens.voyage-4-lite", "0"),
        ],
    );
    let dir = tempfile::tempdir().unwrap();
    let (_lock, store) = store(dir.path());
    let clock = now();
    let spending = Spending::default();
    let (large, lite) = (&provider.models[0], &provider.models[1]);
    // 40 bytes are at most 72 tokens by the bound; the provider counts 11.
    let text = "x".repeat(40);
    assert_eq!(
        spending
            .room(&store, &provider, large, Tokens::Paid, &clock)
            .unwrap(),
        100
    );
    for left in [89, 78] {
        let bought = spending
            .buy(
                &store,
                &provider,
                large,
                Tokens::Paid,
                std::slice::from_ref(&text),
                false,
                &clock,
            )
            .unwrap();
        let call = bought.call.clone().unwrap();
        assert_eq!((call.tokens, call.reported), (11, true));
        // Until the request is recorded its bound holds its room.
        assert_eq!(
            spending
                .room(&store, &provider, large, Tokens::Paid, &clock)
                .unwrap(),
            left + 11 - 72
        );
        store.record_call(&call, &clock).unwrap();
        drop(bought);
        assert_eq!(
            spending
                .room(&store, &provider, large, Tokens::Paid, &clock)
                .unwrap(),
            left
        );
    }
    // 78 free tokens are left; a request that could take 82 is not sent.
    let longer = "x".repeat(50);
    let refused = spending.buy(
        &store,
        &provider,
        large,
        Tokens::Paid,
        &[longer],
        false,
        &clock,
    );
    assert!(
        matches!(&refused, Err(EmbedError::Paused(reason)) if reason == "the free tokens of `voyage-4-large` are used up and `embed.monthly_limit_usd` is 0"),
        "{:?}",
        refused.err()
    );
    // A model without free tokens is sent nothing at all.
    assert!(matches!(
        spending.buy(
            &store,
            &provider,
            lite,
            Tokens::Paid,
            &["x".into()],
            true,
            &clock
        ),
        Err(EmbedError::Paused(_))
    ));
    assert_eq!(synthetic.requests().len(), 2);
    let account = spending.account(&store, &provider, &clock).unwrap();
    assert_eq!(account.spent.nusd(), 0);
    assert_eq!(
        account
            .models
            .iter()
            .map(|model| (model.tokens_sent, model.free_tokens_left))
            .collect::<Vec<_>>(),
        [(22, 78), (0, 0)]
    );
}

#[test]
fn a_request_whose_answer_is_lost_is_counted_at_its_bound() {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        // A valid answer without usage stays at its bound until recorded.
        let (peer, _) = listener.accept().unwrap();
        crate::test_daemon::embeddings::serve_request(
            peer,
            200,
            r#"{"data":[{"index":0,"embedding":[1.0,0.0]}]}"#,
        );
        let (peer, _) = listener.accept().unwrap();
        crate::test_daemon::embeddings::serve_request(peer, 200, r#"{"data":{}}"#);
        // A refusal says the request was not counted.
        let (peer, _) = listener.accept().unwrap();
        crate::test_daemon::embeddings::serve_request(peer, 503, "{}");
    });
    let provider = voyage(
        &origin,
        &[
            ("embed.free_tokens.voyage-4-large", "72"),
            ("embed.monthly_limit_usd", "0.000018"),
        ],
    );
    let dir = tempfile::tempdir().unwrap();
    let (_lock, store) = store(dir.path());
    let clock = now();
    let spending = Spending::default();
    let large = &provider.models[0];
    let text = "x".repeat(40);
    let buy = || {
        spending.buy(
            &store,
            &provider,
            large,
            Tokens::Paid,
            std::slice::from_ref(&text),
            false,
            &clock,
        )
    };
    let pending = buy().unwrap();
    for expected in ["invalid embedding response: missing data array", "HTTP 503"] {
        let failed = buy().err().unwrap();
        assert!(
            matches!(&failed, EmbedError::Transport(problem) if problem == expected),
            "{failed:?}"
        );
    }
    server.join().unwrap();
    // The lost answer consumed all 72 free tokens. The 503 released
    // its reservation. Only the pending call still needs 72 paid tokens.
    let account = spending.account(&store, &provider, &clock).unwrap();
    assert_eq!(account.models[0].tokens_sent, 72);
    assert_eq!(account.spent.nusd(), 8_640);
    pending.count(&store, &clock);
    let account = spending.account(&store, &provider, &clock).unwrap();
    assert_eq!(account.models[0].tokens_sent, 144);
    assert_eq!(account.spent.nusd(), 8_640);
}

#[test]
fn overlapping_requests_cannot_spend_the_same_free_tokens_twice() {
    let synthetic = SyntheticProvider::with_usage(|_| 200, |text| text.len() as u64 + 32);
    let provider = voyage(
        &synthetic.origin,
        &[
            ("embed.model", "voyage-4-lite"),
            ("embed.free_tokens.voyage-4-lite", "400"),
            ("embed.monthly_limit_usd", "0.000020"),
        ],
    );
    let clock = now();
    for reverse in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let (_lock, store) = store(dir.path());
        let spending = Spending::default();
        let buy = |bytes, query| {
            spending.buy(
                &store,
                &provider,
                &provider.models[0],
                Tokens::Paid,
                &["x".repeat(bytes)],
                query,
                &clock,
            )
        };
        let first = buy(368, false).unwrap();
        let second = buy(368, true).unwrap();
        let (early, late) = if reverse {
            (second, first)
        } else {
            (first, second)
        };
        early.count(&store, &clock);

        // Either answer uses the 400 free tokens. The other needs 8,000
        // nano-USD even if it was admitted first. Only 600 more tokens fit.
        assert!(matches!(buy(968, true), Err(EmbedError::Paused(_))));
        let spent = || {
            spending
                .account(&store, &provider, &clock)
                .unwrap()
                .spent
                .nusd()
        };
        assert_eq!(spent(), 8_000, "reverse={reverse}");
        buy(568, true).unwrap().count(&store, &clock);
        assert_eq!(spent(), 20_000);
        late.count(&store, &clock);
        assert_eq!(spent(), 20_000);
    }
    assert_eq!(synthetic.requests().len(), 6);
}

#[test]
fn a_cheaper_call_can_take_the_allowance_before_a_dearer_one() {
    let synthetic = SyntheticProvider::with_usage(|_| 200, |text| text.len() as u64 + 32);
    let terms = |price| {
        voyage(
            &synthetic.origin,
            &[
                ("embed.model", "voyage-4-lite"),
                ("embed.price_per_mtok", price),
                ("embed.free_tokens.voyage-4-lite", "100"),
                ("embed.monthly_limit_usd", "0.000010"),
            ],
        )
    };
    let dear = terms("0.1");
    let cheap = terms("0.02");
    let clock = now();
    for reverse in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let (_lock, store) = store(dir.path());
        let spending = Spending::default();
        let buy = |provider: &Provider, bytes| {
            spending.buy(
                &store,
                provider,
                &provider.models[0],
                Tokens::Paid,
                &["x".repeat(bytes)],
                true,
                &clock,
            )
        };
        let first = buy(&dear, 68).unwrap();
        // If the cheap call commits first, even one extra token costs
        // another 20 nano-USD on top of the first call's possible 10,000.
        assert!(matches!(buy(&cheap, 69), Err(EmbedError::Paused(_))));
        let second = buy(&cheap, 68).unwrap();
        let spent = || {
            spending
                .account(&store, &cheap, &clock)
                .unwrap()
                .spent
                .nusd()
        };
        assert_eq!(spent(), 10_000);
        let (early, late) = if reverse {
            (second, first)
        } else {
            (first, second)
        };
        early.count(&store, &clock);
        let expected = if reverse { 10_000 } else { 2_000 };
        assert_eq!(spent(), expected);
        late.count(&store, &clock);
        assert_eq!(spent(), expected);
    }
    assert_eq!(synthetic.requests().len(), 4);
}

#[test]
fn a_failed_write_keeps_its_bound_across_other_models_and_smaller_answers() {
    use polylogue_store::fault::{self, Action};
    let synthetic = SyntheticProvider::start();
    let provider = voyage(
        &synthetic.origin,
        &[
            ("embed.free_tokens.voyage-4-large", "100"),
            ("embed.free_tokens.voyage-4-lite", "0"),
            ("embed.monthly_limit_usd", "0.000009"),
        ],
    );
    let dir = tempfile::tempdir().unwrap();
    let (_lock, store) = store(dir.path());
    let clock = now();
    let spending = Spending::default();
    let buy = |index: usize, bytes| {
        spending.buy(
            &store,
            &provider,
            &provider.models[index],
            Tokens::Paid,
            &["x".repeat(bytes)],
            false,
            &clock,
        )
    };
    let held = buy(0, 68).unwrap();
    fault::arm("vectors.call", "voyage-4-large", Action::Fail, 0, 1);
    held.count(&store, &clock);
    // 72 more tokens fit even at 120 nano-USD each. The answer uses 11,
    // displacing 11 of the unrecorded 100 from the free allowance.
    buy(0, 40).unwrap().count(&store, &clock);
    // The other model has no allowance and costs 20 nano-USD per token.
    buy(1, 40).unwrap().count(&store, &clock);
    let account = spending.account(&store, &provider, &clock).unwrap();
    assert_eq!(
        (
            account.models[0].tokens_sent,
            account.models[0].free_tokens_left
        ),
        (11, 0)
    );
    assert_eq!(account.spent.nusd(), 1_540);
    assert_eq!(
        spending
            .room(&store, &provider, &provider.models[1], Tokens::Paid, &clock)
            .unwrap(),
        373
    );
}

#[test]
fn fractional_prices_allow_for_rounding_each_call_separately() {
    let synthetic = SyntheticProvider::with_usage(|_| 200, |text| text.len() as u64 + 32);
    let provider = voyage(
        &synthetic.origin,
        &[
            ("embed.model", "voyage-4-lite"),
            ("embed.free_tokens.voyage-4-lite", "0"),
            ("embed.price_per_mtok", "0.0005"),
            ("embed.monthly_limit_usd", "0.000001"),
        ],
    );
    let dir = tempfile::tempdir().unwrap();
    let (_lock, store) = store(dir.path());
    let clock = now();
    let spending = Spending::default();
    let buy = |bytes| {
        spending.buy(
            &store,
            &provider,
            &provider.models[0],
            Tokens::Paid,
            &["x".repeat(bytes)],
            true,
            &clock,
        )
    };
    // 999 and 1001 tokens together would cost 1000 nano-USD, but
    // independently they round to 500 and 501.
    let first = buy(967).unwrap();
    assert!(matches!(buy(969), Err(EmbedError::Paused(_))));
    buy(967).unwrap().count(&store, &clock);
    first.count(&store, &clock);
    assert_eq!(
        spending
            .account(&store, &provider, &clock)
            .unwrap()
            .spent
            .nusd(),
        1_000
    );
}
