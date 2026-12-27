//! Comparing a sample's distributions with its population's.
//!
//! A numeric distribution is compared by the two-sample Kolmogorov-Smirnov
//! distance, the largest gap between the two cumulative shares, against the
//! critical distance at 1% for the two effective sizes, and by its upper
//! quantiles. Weighted forms (each session counted by its messages, say)
//! use Kish's effective size, so a distribution dominated by a few heavy
//! items is not judged as if it had many. Items are drawn in clusters (the
//! sessions and inputs of one unit come together), so the effective size
//! is counted over clusters, each weighing what its items do together. A
//! categorical distribution is compared by the total variation distance of
//! the shares.
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// The quantiles reported for each numeric distribution.
pub const QUANTILES: [f64; 6] = [0.5, 0.9, 0.99, 0.999, 0.9999, 1.0];
/// c(α) of the two-sample test at α = 0.01.
const KS_C: f64 = 1.628;
/// Values with their weights and the cluster each was drawn in.
#[derive(Debug, Clone, Default)]
pub struct Weighted(pub Vec<(f64, f64, usize)>);

impl Weighted {
    pub fn unclustered(values: impl IntoIterator<Item = (f64, f64)>) -> Self {
        Self(
            values
                .into_iter()
                .enumerate()
                .map(|(i, (v, w))| (v, w, i))
                .collect(),
        )
    }

    fn sorted(&self) -> Vec<(f64, f64)> {
        let mut values: Vec<_> = self
            .0
            .iter()
            .filter(|(_, w, _)| *w > 0.0)
            .map(|(v, w, _)| (*v, *w))
            .collect();
        values.sort_by(|a, b| a.0.total_cmp(&b.0));
        values
    }

    /// Kish's effective sample size over clusters, (ΣW)² / ΣW², where W is
    /// a cluster's total weight. Where some items stand for others (weight
    /// above 1), clusters taken for themselves alone (weight at most 1)
    /// carry no sampling error and are left out.
    pub fn effective_size(&self) -> f64 {
        let drawn = self.0.iter().any(|(_, w, _)| *w > 1.0);
        let mut clusters: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
        for (_, w, c) in &self.0 {
            if !drawn || *w > 1.0 {
                *clusters.entry(*c).or_default() += w;
            }
        }
        effective(clusters.values().copied())
    }

    /// The smallest value whose cumulative share reaches `q`.
    pub fn quantile(&self, q: f64) -> Option<f64> {
        self.quantiles(&[q]).first().map(|(_, v)| *v)
    }

    /// `quantile` for each of `qs`, which are in order. Empty without values.
    pub fn quantiles(&self, qs: &[f64]) -> Vec<(f64, f64)> {
        let values = self.sorted();
        let total: f64 = values.iter().map(|(_, w)| w).sum();
        let (mut seen, mut i) = (0.0, 0);
        qs.iter()
            .filter_map(|&q| {
                while i + 1 < values.len() && seen + values[i].1 < q * total - 1e-9 * total {
                    seen += values[i].1;
                    i += 1;
                }
                values.get(i).map(|(v, _)| (q, *v))
            })
            .collect()
    }
}

/// Kish's effective number of clusters with these total weights.
pub fn effective(totals: impl Iterator<Item = f64>) -> f64 {
    let (sum, squares) = totals.fold((0.0, 0.0), |(s, q), w| (s + w, q + w * w));
    if squares == 0.0 {
        0.0
    } else {
        sum * sum / squares
    }
}

/// The Kolmogorov-Smirnov distance between two weighted distributions.
pub fn ks_distance(a: &Weighted, b: &Weighted) -> f64 {
    let (a, b) = (a.sorted(), b.sorted());
    let total = |v: &[(f64, f64)]| v.iter().map(|(_, w)| w).sum::<f64>();
    let (ta, tb) = (total(&a), total(&b));
    if ta == 0.0 || tb == 0.0 {
        return if ta == tb { 0.0 } else { 1.0 };
    }
    let (mut i, mut j, mut ca, mut cb, mut d) = (0, 0, 0.0, 0.0, 0.0f64);
    while i < a.len() || j < b.len() {
        let x = match (a.get(i), b.get(j)) {
            (Some(p), Some(q)) => p.0.min(q.0),
            (Some(p), None) => p.0,
            (None, Some(q)) => q.0,
            (None, None) => break,
        };
        while i < a.len() && a[i].0 <= x {
            ca += a[i].1;
            i += 1;
        }
        while j < b.len() && b[j].0 <= x {
            cb += b[j].1;
            j += 1;
        }
        d = d.max((ca / ta - cb / tb).abs());
    }
    d
}

/// The distance two samples of these effective sizes stay under at α = 0.01
/// when drawn from one distribution.
pub fn ks_limit(n: f64, m: f64) -> f64 {
    if n <= 0.0 || m <= 0.0 {
        return 1.0;
    }
    KS_C * ((n + m) / (n * m)).sqrt()
}

/// One numeric distribution of the sample against the population's.
pub fn compare_numeric(name: &str, population: &Weighted, sample: &Weighted) -> Value {
    let d = ks_distance(population, sample);
    // The population is enumerated whole: its size is its number of items.
    // The sample is part of it; testing it as an independent draw is
    // conservative.
    let (n, m) = (sample.effective_size(), population.0.len() as f64);
    let limit = ks_limit(n, m);
    let quantiles: Vec<Value> = QUANTILES
        .iter()
        .map(|q| json!({"q": q, "population": population.quantile(*q), "sample": sample.quantile(*q)}))
        .collect();
    json!({
        "name": name, "kind": "numeric",
        "ks": d, "ks_limit": limit, "pass": d <= limit,
        "effective_size": {"population": m, "sample": n},
        "quantiles": quantiles,
    })
}

/// One categorical distribution (shares of a total by category).
pub fn compare_shares(
    name: &str,
    population: &BTreeMap<String, f64>,
    sample: &BTreeMap<String, f64>,
    limit: f64,
) -> Value {
    let total = |m: &BTreeMap<String, f64>| m.values().sum::<f64>().max(f64::MIN_POSITIVE);
    let (tp, ts) = (total(population), total(sample));
    let mut keys: Vec<&String> = population.keys().chain(sample.keys()).collect();
    keys.sort();
    keys.dedup();
    let mut tv = 0.0;
    let mut shares = serde_json::Map::new();
    for key in keys {
        let p = population.get(key).copied().unwrap_or(0.0) / tp;
        let s = sample.get(key).copied().unwrap_or(0.0) / ts;
        tv += (p - s).abs() / 2.0;
        shares.insert(key.clone(), json!({"population": p, "sample": s}));
    }
    json!({"name": name, "kind": "shares", "tv": tv, "tv_limit": limit,
           "pass": tv <= limit, "shares": shares})
}
