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
        let (peer, _) = listener.accept().unwrap();
        crate::test_daemon::embeddings::serve_request(peer, 200, r#"{"data":{}}"#);
        // A refusal says the request was not counted.
        let (peer, _) = listener.accept().unwrap();
        crate::test_daemon::embeddings::serve_request(peer, 503, "{}");
    });
    let provider = voyage(&origin, &[("embed.free_tokens.voyage-4-large", "1000")]);
    let dir = tempfile::tempdir().unwrap();
    let (_lock, store) = store(dir.path());
    let clock = now();
    let spending = Spending::default();
    let large = &provider.models[0];
    let text = "x".repeat(40);
    for expected in ["invalid embedding response: missing data array", "HTTP 503"] {
        let failed = spending
            .buy(
                &store,
                &provider,
                large,
                Tokens::Paid,
                std::slice::from_ref(&text),
                false,
                &clock,
            )
            .err()
            .unwrap();
        assert!(
            matches!(&failed, EmbedError::Transport(problem) if problem == expected),
            "{failed:?}"
        );
    }
    server.join().unwrap();
    let account = spending.account(&store, &provider, &clock).unwrap();
    assert_eq!(
        (
            account.models[0].tokens_sent,
            account.models[0].free_tokens_left
        ),
        (72, 928)
    );
}
