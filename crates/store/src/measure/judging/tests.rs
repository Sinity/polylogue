use super::*;
fn item(id: &str) -> Reference {
    Reference::parse(&format!("session:test:{id}")).unwrap()
}

#[test]
fn ranking_matches_bradley_terry_fit() {
    let mut sample = Sample::default();
    let [a, b, c, d] = ["a", "b", "c", "d"].map(item);
    sample.add(&[a.clone(), b.clone()], &Verdict::Tie);
    sample.add(&[c.clone(), d.clone()], &Verdict::Prefer(c.clone()));
    sample.add(&[c.clone(), d.clone()], &Verdict::Abstain);
    let groups = sample.fit(&|| Ok(())).unwrap();
    assert_eq!(groups.len(), 2);
    let equal = &groups[0].rows;
    assert_eq!(equal[0].strength, Some(1.0));
    assert_eq!(equal[1].win_rate, Some(0.5));
    let winner = &groups[1].rows[0];
    assert_eq!(winner.reference, c);
    assert_eq!(winner.counts.abstain, 1);
    assert_eq!(winner.comparisons, 1);
    // Symmetry gives log strengths x and -x. With one win and
    // log-strength prior variance four, x/4 = 1/(1+exp(2x)).
    let x = winner.strength.unwrap().ln();
    assert!((x / 4.0 - 1.0 / (1.0 + (2.0 * x).exp())).abs() < 1e-7);
}

#[test]
fn ranking_lists_uncertain_pairs_as_judge_lines() {
    let mut sample = Sample::default();
    let [a, b, c] = ["a", "b", "c"].map(item);
    for _ in 0..2 {
        sample.add(&[a.clone(), b.clone()], &Verdict::Tie);
    }
    sample.add(&[b.clone(), c.clone()], &Verdict::Tie);
    let groups = sample.fit(&|| Ok(())).unwrap();
    let pairs = &groups[0].uncertain;
    assert_eq!(pairs.len(), 2);
    assert_eq!(pairs[0].references, [b, c]);
    assert_eq!(pairs[0].comparisons, 1);
    assert_eq!(pairs[1].comparisons, 2);
}
