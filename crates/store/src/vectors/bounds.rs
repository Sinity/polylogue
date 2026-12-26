//! Compact upper bounds for the best-text plan. A bound can admit a text
//! to the page query, but only the original f32 values rank a row.

/// Above this dimension admit every candidate. Up to here the
/// integer dot product fits i32 (8192 * 127 * 2047).
pub(super) const MAX_DIMS: usize = 8192;

pub(super) struct Quantized<T> {
    values: Vec<T>,
    scale: f32,
    norm: f32,
    error: f32,
}

fn quantize<T>(values: &[f32], limit: f32, encode: impl Fn(f32) -> T) -> Quantized<T> {
    let largest = values.iter().fold(0f32, |m, x| m.max(x.abs()));
    let scale = (largest / limit).max(f32::MIN_POSITIVE);
    let mut norm = 0.0;
    let mut error = 0.0;
    let values = values
        .iter()
        .map(|&x| {
            let q = (x / scale).round().clamp(-limit, limit);
            let x = f64::from(x);
            norm += x * x;
            let delta = x - f64::from(q) * f64::from(scale);
            error += delta * delta;
            encode(q)
        })
        .collect();
    Quantized {
        values,
        scale,
        norm: norm.sqrt() as f32,
        error: error.sqrt() as f32,
    }
}

pub(super) fn write(values: &[f32], out: &mut Vec<u8>) {
    let q = quantize(values, 127., |x| (x as i8).cast_unsigned());
    out.extend(q.scale.to_le_bytes());
    out.extend(q.norm.to_le_bytes());
    out.extend(q.error.to_le_bytes());
    out.extend(q.values);
}

pub(super) fn query(values: &[f32]) -> Quantized<i16> {
    quantize(values, 2047., |x| x as i16)
}

impl Quantized<i16> {
    pub fn upper(&self, bytes: &[u8]) -> f32 {
        let component = |at: usize| {
            f64::from(f32::from_le_bytes(
                bytes[at..at + 4].try_into().expect("4 bytes"),
            ))
        };
        let scale = component(0);
        let norm = component(4);
        let error = component(8);
        let dot: i32 = bytes[12..]
            .iter()
            .zip(&self.values)
            .map(|(x, q)| i32::from(x.cast_signed()) * i32::from(*q))
            .sum();
        let approx = f64::from(dot) * scale * f64::from(self.scale);
        // x.q - X.Q = (x-X).q + X.(q-Q), where capitals are quantized.
        // Cauchy bounds both terms. Allow also for sequential f32 products
        // and sums (gamma_{n+1}), rounded norms and the final conversion.
        // Outside ordinary embedding magnitudes keep the candidate.
        let q = f64::from(self.norm);
        if !(1e-12..=1e12).contains(&norm) || !(1e-12..=1e12).contains(&q) {
            return f32::INFINITY;
        }
        let residual = error * q + (norm + error) * f64::from(self.error);
        let slack = (self.values.len() as f64 + 16.) * f64::from(f32::EPSILON);
        (approx + residual + slack * (norm * q + residual)) as f32
    }
}
