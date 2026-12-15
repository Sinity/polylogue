use super::*;

#[test]
fn unknown_token_kinds_stay_unknown() {
    let u = Usage::default();
    assert!(u.is_empty());
    assert_eq!(u.total_input(), None);
    // A reported zero is a known count, not an absent one.
    assert!(
        !Usage {
            input: Some(0),
            ..Usage::default()
        }
        .is_empty()
    );
    assert!(
        !Usage {
            speed: Some("fast".into()),
            ..Usage::default()
        }
        .is_empty()
    );
    assert!(
        !Usage {
            cache_write_long: Some(1),
            ..Usage::default()
        }
        .is_empty()
    );
    assert_eq!(
        Usage {
            input: Some(0),
            ..Usage::default()
        }
        .total_input(),
        Some(0)
    );
    let u = Usage {
        input: Some(3),
        cached_input: Some(10),
        ..Usage::default()
    };
    assert_eq!(u.total_input(), Some(13));
}

#[test]
fn an_input_total_too_large_to_count_is_unknown() {
    let u = Usage {
        input: Some(u64::MAX),
        cached_input: Some(1),
        ..Usage::default()
    };
    assert_eq!(u.total_input(), None);
    let u = Usage {
        input: Some(u64::MAX - 1),
        cache_write: Some(1),
        ..Usage::default()
    };
    assert_eq!(u.total_input(), Some(u64::MAX));
}

#[test]
fn a_reported_total_including_cache_stands_in_when_uncached_input_is_unknown() {
    let split_unknown = Usage {
        input: Usage::uncached_input(Some(100), None),
        input_including_cache: Some(100),
        ..Usage::default()
    };
    assert_eq!(split_unknown.input, None);
    assert_eq!(split_unknown.total_input(), Some(100));
    // A known split sums its parts, the same as the reported total.
    let split_known = Usage {
        input: Usage::uncached_input(Some(100), Some(60)),
        cached_input: Some(60),
        input_including_cache: Some(100),
        ..Usage::default()
    };
    assert_eq!(split_known.total_input(), Some(100));
}
