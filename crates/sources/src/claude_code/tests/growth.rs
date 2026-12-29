use super::*;
use polylogue_growth::{Control, Fails, Family, Growth, INSTRUCTIONS, Work};

/// Counts reported by Claude Code are evidence separate from the
/// presentation estimate. Unknown, contradictory and explicit zero amounts
/// must stay distinct as the number of observations grows.
#[test]
fn reported_tokens_with_partial_counters() {
    const COUNTS: &str = "observations_read";
    let inputs = [
        json!({"input_tokens":3,"cache_read_input_tokens":100,"cache_creation_input_tokens":900,
               "output_tokens":305,"output_tokens_details":{"thinking_tokens":100}}),
        json!({"output_tokens":0}),
        json!({}),
        json!({"output_tokens":10,"thinking_tokens":11}),
    ];
    let expected = [
        (Some(1003), Some(205), Some(100)),
        (None, Some(0), None),
        (None, None, None),
        (None, None, Some(11)),
    ];
    let run = |size: u64, work: &mut Work, passes: u64, zero: bool| {
        let observations = inputs
            .iter()
            .cycle()
            .take(size as usize)
            .collect::<Vec<_>>();
        for _ in 0..passes {
            let totals = work.measure(|| {
                observations
                    .iter()
                    .map(|record| {
                        let u = usage(record);
                        (
                            u.total_input(),
                            if zero { u.output.or(Some(0)) } else { u.output },
                            u.reasoning,
                        )
                    })
                    .collect::<Vec<_>>()
            });
            work.count(COUNTS, totals.len() as u64);
            for (at, total) in totals.iter().enumerate() {
                work.answer(total, &expected[at % expected.len()]);
            }
        }
    };
    Family {
        name: "tokens.reported",
        size: "Claude Code usage observations",
        costs: &[(COUNTS, Growth::Linear), (INSTRUCTIONS, Growth::Linear)],
    }
    .check(
        |n, w| run(n, w, 1, false),
        &[
            Control {
                name: "decodes each observation twice",
                fails: Fails::CostsMore(COUNTS),
                run: &|n, w| run(n, w, 2, false),
            },
            Control {
                name: "counts missing output as zero",
                fails: Fails::Answers,
                run: &|n, w| run(n, w, 1, true),
            },
        ],
    );
}
