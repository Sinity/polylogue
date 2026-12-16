//! Recorded usage is independent of output-item membership. The producer
//! persists items before completion and can retry without writing a boundary.

use super::*;
use polylogue_model::JsonExt;
use polylogue_model::UsageReport;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Counters {
    input: u64,
    cached: u64,
    output: u64,
    reasoning: u64,
    total: u64,
}

impl Counters {
    fn read(value: &Json) -> Option<Self> {
        let counters = Self {
            input: value.u64("input_tokens")?,
            cached: value.u64("cached_input_tokens")?,
            output: value.u64("output_tokens")?,
            reasoning: value.u64("reasoning_output_tokens")?,
            total: value.u64("total_tokens")?,
        };
        (counters.cached <= counters.input
            && counters.reasoning <= counters.output
            && counters
                .input
                .checked_add(counters.output)
                .is_some_and(|sum| sum <= counters.total))
        .then_some(counters)
    }

    fn consistent(self) -> bool {
        self.cached <= self.input
            && self.reasoning <= self.output
            && self.input.checked_add(self.output) == Some(self.total)
            && self.total > 0
    }

    fn dominates(self, previous: Self) -> bool {
        self.input >= previous.input
            && self.cached >= previous.cached
            && self.output >= previous.output
            && self.reasoning >= previous.reasoning
            && self.total >= previous.total
    }

    fn follows(self, previous: Self, last: Self) -> bool {
        previous.input.checked_add(last.input) == Some(self.input)
            && previous.cached.checked_add(last.cached) == Some(self.cached)
            && previous.output.checked_add(last.output) == Some(self.output)
            && previous.reasoning.checked_add(last.reasoning) == Some(self.reasoning)
            && previous.total.checked_add(last.total) == Some(self.total)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(super) struct Observer {
    observed: Option<Counters>,
    report: Option<String>,
    recorded: Option<String>,
    consumed: Option<Counters>,
    continuous: bool,
    /// The rollout records each response's own usage
    /// (`token_usage_record`), so a running-total report would count the
    /// same responses a second time.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    per_response: bool,
}

impl Observer {
    /// A rollout read from its first byte starts from zero counters.
    pub(super) fn start(&mut self) {
        self.observed = Some(Counters::default());
        self.continuous = true;
    }

    /// One response's own usage (`token_usage_record`), named by its
    /// response ID: every copy of the record in a fork's inherited history
    /// is the same report, so each response is counted once. From here on
    /// the rollout's running-total reports add nothing.
    pub(super) fn record(
        &mut self,
        p: &Json,
        model: Option<String>,
        tier: Option<String>,
    ) -> Option<UsageReport> {
        let response = p.str("response_id").filter(|id| !id.is_empty())?;
        let raw = p.get("usage").filter(|usage| usage.is_object())?;
        let (usage, input, output) = counted(raw, tier)?;
        self.per_response = true;
        Some(UsageReport {
            report_id: format!("response:{response}"),
            usage,
            model: p
                .str("model")
                .filter(|model| !model.is_empty())
                .map(str::to_owned)
                .or(model),
            response: None,
            measured_completion: Some(true),
            measured_at: None,
            input_including_cache: input,
            output_including_reasoning: output,
        })
    }

    pub(super) fn read(
        &mut self,
        info: &Json,
        report_id: String,
        model: Option<String>,
        tier: Option<String>,
    ) -> Option<UsageReport> {
        let total = info.get("total_token_usage").and_then(Counters::read);
        let last_value = info.get("last_token_usage");
        let last = last_value.and_then(Counters::read);
        let previous = self.observed;
        // An orphan still advances the observed baseline. Missing/malformed
        // state invalidates it instead of keeping a stale associated one.
        self.observed = total;
        if let Some(total) = total
            && [previous, self.consumed]
                .into_iter()
                .flatten()
                .any(|p| !total.dominates(p))
        {
            // A lower state does not prove a new counter epoch. Subsequent
            // numeric reports remain available without charging a replay.
            self.continuous = false;
        }
        let report = crate::content_ids::untagged_hash(info);
        if self.report.replace(report.clone()).as_ref() == Some(&report) || self.per_response {
            return None;
        }
        if total.is_some() && total == previous && last.is_some_and(Counters::consistent) {
            return None;
        }
        let raw = last_value.filter(|value| value.is_object())?;
        // These helpers put context size only in total, with the other
        // counters zero. They are not measured usage or completion reports.
        if last.is_some_and(|last| last.input == 0 && last.output == 0 && last.total > 0) {
            return None;
        }
        if self.recorded.as_ref() == Some(&report_id) {
            return None;
        }
        let (usage, input, output) = counted(raw, tier)?;
        let completion = match (total, previous, last) {
            (Some(total), Some(previous), Some(last)) => {
                self.continuous
                    && last.consistent()
                    && total.follows(previous, last)
                    && self.consumed != Some(total)
            }
            _ => false,
        };
        if completion {
            self.consumed = total;
        }
        self.recorded = Some(report_id.clone());
        Some(UsageReport {
            report_id,
            usage,
            model,
            response: None,
            measured_completion: completion.then_some(true),
            measured_at: None,
            input_including_cache: input,
            output_including_reasoning: output,
        })
    }
}

/// One counters object as usage by token kind, with the reported inclusive
/// input and output; None when it reports no token kind at all.
fn counted(raw: &Json, tier: Option<String>) -> Option<(Usage, Option<u64>, Option<u64>)> {
    let n = |key: &str| raw.u64(key);
    let input = n("input_tokens");
    let output = n("output_tokens");
    let cached =
        n("cached_input_tokens").filter(|cached| input.is_none_or(|input| *cached <= input));
    let reported_reasoning = n("reasoning_output_tokens");
    let reasoning =
        reported_reasoning.filter(|reasoning| output.is_none_or(|output| *reasoning <= output));
    let usage = Usage {
        input: Usage::uncached_input(input, cached),
        cached_input: cached,
        // OpenAI does not bill cache writes. Codex's token event
        // keeps any supplied field without inventing a charged token kind.
        cache_write: None,
        // Output excludes reasoning. Unreported reasoning leaves reasoning
        // unknown and output whole; reasoning above output leaves output
        // unknown.
        output: match (output, reported_reasoning) {
            (Some(output), Some(reasoning)) => output.checked_sub(reasoning),
            (output, None) => output,
            (None, Some(_)) => None,
        },
        reasoning,
        service_tier: tier,
        ..Usage::default()
    };
    if [
        usage.input,
        usage.cached_input,
        usage.cache_write,
        usage.output,
        usage.reasoning,
        input,
        output,
    ]
    .iter()
    .all(Option::is_none)
    {
        return None;
    }
    Some((usage, input, output))
}
