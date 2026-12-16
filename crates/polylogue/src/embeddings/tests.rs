use super::fill::*;
use super::*;
use command_surface::Answer as Answered;
use polylogue_store::vectors::Vector;
use std::time::Instant;

/// A clock for a preview's month.
fn now() -> polylogue_model::WallClock {
    polylogue_model::WallClock::new(jiff::Timestamp::now)
}

#[test]
fn long_texts_are_chunked_and_normalized() {
    let short = chunks("cafe\u{301}");
    assert_eq!(short, ["café"]);
    let long = "x".repeat(CHUNK_CHARS * 2 + 5);
    assert_eq!(chunks(&long).len(), 3);
    let v = unit(vec![3.0, 4.0]).unwrap();
    assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
}

mod cancellation;
mod proxy;

#[test]
fn provider_consumes_typed_settings_and_captured_credentials() {
    use polylogue_model::settings::{self, SettingMode, SettingValue, Snapshot};
    let snapshot_with = |provider: &str, endpoint: Option<&str>| {
        Snapshot::new(
            settings::CATALOG
                .iter()
                .filter(|spec| !spec.key.ends_with('*'))
                .map(|spec| SettingValue {
                    key: spec.key.into(),
                    kind: spec.kind,
                    default: None,
                    scope: spec.scope,
                    value: settings::current(
                        spec.key,
                        match spec.key {
                            "embed.provider" => Some(provider),
                            "embed.endpoint" => endpoint,
                            _ => None,
                        },
                        SettingMode::Standalone,
                    )
                    .unwrap(),
                    authored: None,
                    conflicts: Vec::new(),
                })
                .collect::<Vec<_>>(),
        )
    };
    let snapshot = |provider: &str| snapshot_with(provider, None);
    let credentials = Credentials::new(Some("synthetic-secret".into()));
    assert!(!format!("{credentials:?}").contains("synthetic-secret"));
    assert!(
        Provider::from_settings(&snapshot("off"), &credentials)
            .unwrap()
            .is_none()
    );
    let local = Provider::from_settings(&snapshot("local"), &credentials)
        .unwrap()
        .unwrap();
    assert_eq!(local.endpoint, "http://127.0.0.1:11434/v1");
    assert_eq!(
        local.models[0].price_per_mtok,
        Some(polylogue_model::Rate::ZERO)
    );
    let voyage = Provider::from_settings(&snapshot("voyage"), &credentials)
        .unwrap()
        .unwrap();
    // The document model, then the cheapest model of its space.
    assert_eq!(
        voyage
            .models
            .iter()
            .map(|model| model.name.as_str())
            .collect::<Vec<_>>(),
        ["voyage-4-large", "voyage-4-lite"]
    );
    assert_eq!(voyage.monthly_limit, Amount(2_000_000_000));
    assert!(!format!("{voyage:?}").contains("synthetic-secret"));
    assert_eq!(
        Provider::from_settings(&Snapshot::new(Vec::new()), &credentials).unwrap_err(),
        "the typed settings snapshot lacks embed.provider"
    );
    // A Voyage provider never points its key at another origin.
    let elsewhere = Provider::from_settings(
        &snapshot_with("voyage", Some("http://127.0.0.1:11434/v1")),
        &credentials,
    )
    .unwrap_err();
    assert!(elsewhere.contains("not Voyage's origin"), "{elsewhere}");
    assert!(
        Provider::from_settings(
            &snapshot_with("voyage", Some("https://api.voyageai.com/v1")),
            &credentials,
        )
        .unwrap()
        .is_some()
    );
}

#[test]
fn embedding_selection_refuses_aggregate_and_disabled_semantic_search() {
    use polylogue_model::authorship::{Author, Authorship, Channel};
    let daemon = crate::test_daemon::start("synthetic selected text");
    let operation = daemon
        .daemon
        .operation_context(&Authorship {
            author: Author::Operator,
            via: Channel::Cli,
        })
        .unwrap();
    let reader = daemon.daemon.reads.reader().unwrap();
    let selected = query_sessions(&reader, "sessions", &operation).unwrap();
    assert_eq!(selected, ["claude-code:s1"]);
    for (query, expected) in [
        ("sessions | group by origin | count", "bad_request"),
        (
            "sessions where similar:\"synthetic selected text\"",
            "embeddings_off",
        ),
    ] {
        let response = query_sessions(&reader, query, &operation).unwrap_err();
        assert!(response.code() == expected, "{query}: {response:?}");
    }
}

mod batch;
mod command;
mod spending;

#[test]
fn only_voyages_own_origin_counts_as_voyage() {
    assert!(is_voyage_origin("https://api.voyageai.com/v1"));
    assert!(is_voyage_origin("https://api.voyageai.com:443/v1/"));
    assert!(!is_voyage_origin("http://api.voyageai.com/v1"));
    assert!(!is_voyage_origin("https://api.voyageai.com.example.net/v1"));
    assert!(!is_voyage_origin("https://api.voyageai.com:8443/v1"));
    assert!(!is_voyage_origin("http://127.0.0.1:11434/v1"));
    assert!(!is_voyage_origin("not a url"));
}

#[test]
fn a_voyage_provider_pointed_elsewhere_sends_no_key() {
    use std::io::Read;
    use std::net::TcpListener;
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let provider = Provider {
        kind: ProviderKind::Voyage,
        credentials: Credentials::new(Some("synthetic-voyage-key".into())),
        ..Provider::local(
            format!("http://{}/v1", listener.local_addr().unwrap()),
            "voyage-4",
        )
    };
    let error = provider.embed(&["text".into()], false).unwrap_err();
    assert!(matches!(error, EmbedError::Config(_)), "{error:?}");
    // The refusal happens before any connection: nothing reached the
    // listener, so no request could have carried the key.
    match listener.accept() {
        Ok((mut stream, _)) => {
            let mut received = String::new();
            stream
                .read_to_string(&mut received)
                .expect("read unexpected provider request");
            panic!("the provider connected to a non-Voyage origin: {received:?}");
        }
        Err(error) => assert_eq!(error.kind(), std::io::ErrorKind::WouldBlock),
    }
}

#[test]
fn the_local_provider_only_uses_loopback_addresses() {
    assert!(is_loopback("http://127.0.0.1:11434/v1"));
    assert!(is_loopback("http://127.8.9.10:80/v1"));
    assert!(is_loopback("http://[::1]:11434/v1"));
    assert!(is_loopback("http://[::ffff:127.0.0.1]:11434/v1"));
    assert!(!is_loopback("http://[::ffff:192.0.2.1]:11434/v1"));
    assert!(is_loopback("http://localhost:11434/v1"));
    assert!(!is_loopback("http://192.168.1.5:11434/v1"));
    assert!(!is_loopback("https://example.com/v1"));
    assert!(!is_loopback("http://localhost.example.com/v1"));
    assert!(!is_loopback("not a url"));
    let provider = Provider::local("http://192.0.2.1:11434/v1".into(), "synthetic");
    let error = provider.embed(&["private text".into()], false).unwrap_err();
    assert!(matches!(error, EmbedError::Config(_)), "{error:?}");
}

#[test]
fn the_purchase_estimate_uses_the_exact_price() {
    let price = |text: &str| {
        polylogue_model::Rate::try_from(text.parse::<serde_json::Number>().unwrap()).unwrap()
    };
    // $0.02 per million tokens: 1 234 567 tokens are $0.02469134.
    assert_eq!(
        purchase_estimate(1_234_567, price("0.02")),
        Some(24_691_340)
    );
    // $0.0005 per million: 3 tokens are 1.5 nano-USD, rounded once to 2.
    assert_eq!(purchase_estimate(3, price("0.0005")), Some(2));
    assert_eq!(purchase_estimate(5, polylogue_model::Rate::ZERO), Some(0));
}
