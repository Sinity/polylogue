//! Compare the actual copied inputs with the discovery population.
use super::{Candidate, Listed, Value, json};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Default)]
struct Totals {
    files: u64,
    bytes: u64,
    largest_bytes: u64,
}

impl Totals {
    fn add(&mut self, size: u64) {
        self.files += 1;
        self.bytes += size;
        self.largest_bytes = self.largest_bytes.max(size);
    }

    fn json(&self) -> Value {
        json!({"files": self.files, "bytes": self.bytes, "largest_bytes": self.largest_bytes})
    }
}

fn format(path: &Path, database: bool) -> &'static str {
    if database {
        return "sqlite";
    }
    match path.extension().and_then(|extension| extension.to_str()) {
        Some("gz") => "gzip",
        Some("zst" | "zstd") => "zstd",
        Some("xz") => "xz",
        Some("jsonl" | "ndjson") => "jsonl",
        Some("json") => "json",
        _ => "other",
    }
}

pub(super) fn compare(population: &[Listed], sample: &[Candidate]) -> Value {
    let copied: BTreeMap<_, _> = sample.iter().map(|file| (&file.rel, file.size)).collect();
    let mut by_kind: BTreeMap<_, (Totals, Totals)> = BTreeMap::new();
    let mut by_size: BTreeMap<_, (Totals, Totals)> = BTreeMap::new();
    for input in population {
        let kind = format(&input.layout, input.database);
        let size_band = input.bytes.checked_ilog2();
        let (all, selected) = by_kind.entry((input.origin.as_str(), kind)).or_default();
        all.add(input.bytes);
        if let Some(&bytes) = copied.get(&input.layout) {
            selected.add(bytes);
        }
        by_size
            .entry((input.origin.as_str(), size_band))
            .or_default()
            .0
            .add(input.bytes);
        if let Some(&bytes) = copied.get(&input.layout) {
            by_size
                .entry((input.origin.as_str(), bytes.checked_ilog2()))
                .or_default()
                .1
                .add(bytes);
        }
    }
    let by_kind: Vec<_> = by_kind.into_iter().map(|((origin, format), (all, selected))| {
        json!({"origin": origin, "format": format, "population": all.json(), "sample": selected.json()})
    }).collect();
    let by_size: Vec<_> = by_size.into_iter().map(|((origin, band), (all, selected))| {
        let minimum_bytes = band.map_or(0, |exponent| 1u64 << exponent);
        json!({"origin": origin, "minimum_bytes": minimum_bytes, "population": all.json(), "sample": selected.json()})
    }).collect();
    json!({"by_origin_and_format": by_kind, "by_origin_and_size": by_size})
}
