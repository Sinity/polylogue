use serde::{Deserialize, Serialize};

/// Token counts for one model response or recorded usage observation, by kind: uncached input, cached
/// input, output and reasoning, plus cache writes. A count the source did
/// not report is `None`, never 0.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Usage {
    /// Input tokens not served from a cache.
    pub input: Option<u64>,
    /// Input tokens read from a cache.
    pub cached_input: Option<u64>,
    /// Input tokens written to a cache, billed apart from plain input.
    pub cache_write: Option<u64>,
    /// Output tokens, never including reasoning: a source that counts
    /// reasoning inside its output total has it subtracted here, so the two
    /// counts add up to what the response produced.
    pub output: Option<u64>,
    /// Reasoning tokens, when the source reports them.
    pub reasoning: Option<u64>,
    /// The part of `cache_write` written with the vendor's longer lifetime,
    /// billed at a higher rate than the default writes: Anthropic's one-hour
    /// writes (the default is five minutes) and OpenAI's 12-hour writes (the
    /// default is 30 minutes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_long: Option<u64>,
    // The provider's service tier as recorded. A tier other than standard is
    // priced by the model's rate for it; without one the cost is unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// A generation mode priced differently from the standard one, as the
    /// tool records it (`fast`, `standard`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<String>,
    /// The input total the source reported, cached and cache-written parts
    /// included, for a source that reports input that way. It keeps the
    /// context size known when a missing cache count leaves `input` unknown;
    /// the cost stays unknown then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_including_cache: Option<u64>,
}

impl Usage {
    /// The input not served from a cache, from a total that includes the
    /// cached part. A cache count the source did not report leaves the split,
    /// and so the uncached input, unknown: it is never taken as zero. A
    /// cached count above the total is inconsistent and also unknown.
    pub fn uncached_input(including_cache: Option<u64>, cached: Option<u64>) -> Option<u64> {
        including_cache?.checked_sub(cached?)
    }

    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Sum of the input counts, or `None` when none was reported or the sum
    /// does not fit in a `u64`, so an unknown total is never a clamped one.
    /// With the uncached part unknown, the reported total including cache.
    pub fn total_input(&self) -> Option<u64> {
        if self.input.is_none()
            && let Some(total) = self.input_including_cache
        {
            return Some(total);
        }
        let mut reported = [self.input, self.cached_input, self.cache_write]
            .into_iter()
            .flatten();
        let first = reported.next()?;
        reported.try_fold(first, u64::checked_add)
    }
}

#[cfg(test)]
mod tests;
