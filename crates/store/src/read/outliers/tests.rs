use super::*;

#[test]
fn rolling_medians_match_fresh_sorts() {
    for width in [1, 7, 32, 513] {
        let values = (0_i64..513)
            .map(|i| match i % 11 {
                0 | 1 => None,
                2 => Some(i64::MAX),
                3..=6 => Some(7),
                _ => Some(i * 43 % 101),
            })
            .collect::<Vec<_>>();
        let mut window = Window::default();
        for end in 0..=values.len() + width {
            let start = end.saturating_sub(width);
            if start > 0 {
                window.remove(values[start - 1]);
            }
            if end > 0 && end <= values.len() {
                window.add(values[end - 1]);
            }
            let mut sorted = values[start..end.min(values.len())]
                .iter()
                .flatten()
                .copied()
                .collect::<Vec<_>>();
            sorted.sort_unstable();
            let n = sorted.len();
            let expected = match n {
                0 => None,
                n if n % 2 == 1 => Some(sorted[n / 2] as f64),
                n => Some(sorted[n / 2 - 1] as f64 / 2.0 + sorted[n / 2] as f64 / 2.0),
            };
            assert_eq!(window.median(), expected, "width {width}, end {end}");
        }
    }
}

#[test]
fn waiting_for_a_comparison_preserves_each_readers_limit() {
    let cache = Cache::default();
    let state = Arc::new(crate::read::scope::ReadScopeState::default());
    let scope = state.token().unwrap();
    let computing = cache.acquire(&scope).unwrap();
    let limit = ReadLimit::new(std::time::Duration::from_millis(5), Default::default());
    assert!(matches!(
        limit.scope(|| cache.acquire(&scope)),
        Err(crate::StoreError::ReadDeadlineExceeded)
    ));
    let stopped = ReadLimit::without_deadline(Default::default());
    stopped.cancellation.cancel();
    assert!(stopped.scope(|| cache.acquire(&scope)).is_err());
    drop(computing);
    assert!(cache.acquire(&scope).is_ok());
}
