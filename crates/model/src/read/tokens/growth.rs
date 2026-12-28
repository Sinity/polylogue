//! What estimating a text's tokens takes as the text grows
//! (docs/testing.md). The estimates are worked out by hand for one phrase.
use super::estimate_tokens;
use polylogue_growth::{
    ALLOCATED, Allocations, Control, Fails, Family, Growth, INSTRUCTIONS, Work,
};

#[global_allocator]
static ALLOCATIONS: Allocations = Allocations;

/// 48 bytes, so 12 tokens. Its words weigh 1, 1, 1 and, for 26 letters, 4:
/// 7, and 7 * 13 / 10 is less than 12.
const LONG_WORDS: &str = "say naïve 日本語 internationalization-ready ";
/// 6 bytes and three words: 3 * 13 / 10 tokens, more than 6 / 4.
const SHORT_WORDS: &str = "a b c ";

fn check(work: &mut Work, size: u64, estimate: impl Fn(&str) -> usize) {
    let long = LONG_WORDS.repeat(size as usize);
    let short = SHORT_WORDS.repeat(size as usize);
    let found = work.measure(|| [estimate(&long), estimate(&short)]);
    work.answer(
        &found,
        &[12 * size as usize, (39 * size as usize).div_ceil(10)],
    );
}

/// Families that only the instructions can judge (docs/testing.md).
mod by_instructions {
    use super::*;

    #[test]
    fn estimating_a_long_text() {
        let family = Family {
            name: "tokens.estimate",
            size: "repeated phrases",
            costs: &[
                (INSTRUCTIONS, Growth::Linear),
                (ALLOCATED, Growth::Constant),
            ],
        };
        family.check(
            |size, work| check(work, size, estimate_tokens),
            &[
                Control {
                    name: "estimates again from the start at every hundredth word",
                    fails: Fails::Grows(INSTRUCTIONS),
                    run: &|size, work| {
                        check(work, size, |text| {
                            for (at, _) in text.match_indices(' ').step_by(100) {
                                std::hint::black_box(estimate_tokens(&text[..at]));
                            }
                            estimate_tokens(text)
                        });
                    },
                },
                Control {
                    name: "lists the words",
                    fails: Fails::Grows(ALLOCATED),
                    run: &|size, work| {
                        check(work, size, |text| {
                            std::hint::black_box(text.split_whitespace().collect::<Vec<_>>());
                            estimate_tokens(text)
                        });
                    },
                },
                Control {
                    name: "counts letters instead of bytes",
                    fails: Fails::Answers,
                    run: &|size, work| check(work, size, |text| text.chars().count().div_ceil(4)),
                },
            ],
        );
    }
}
