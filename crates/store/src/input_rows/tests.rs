use super::*;

#[test]
fn stored_observation_columns_read_back_and_impossible_ones_are_refused() {
    for effect in [
        ObservationEffect::Stored {
            produced: RevisionKind::Appended,
            revision: 2,
            length: 0,
        },
        ObservationEffect::Back {
            revision: 1,
            length: 7,
        },
        ObservationEffect::Prefix {
            chain: 1,
            length: 3,
        },
        ObservationEffect::Deleted,
    ] {
        let (class, revision, chain, length) = effect.columns().unwrap();
        assert_eq!(
            ObservationEffect::from_columns(class.as_str(), revision, chain, length).unwrap(),
            effect
        );
    }
    for (class, revision, chain, length) in [
        ("back", Some(1), None, Some(-1)),
        ("first", Some(1), None, Some(-1)),
        ("back", None, Some(1), Some(-1)),
        ("back", Some(0), None, Some(1)),
        ("back", None, Some(0), Some(1)),
        ("deleted", None, None, Some(0)),
    ] {
        assert!(
            matches!(
                ObservationEffect::from_columns(class, revision, chain, length),
                Err(crate::StoreError::StoredValue { .. })
            ),
            "{class} {revision:?} {chain:?} {length:?}"
        );
    }
}
