use super::*;

const TEXT: &str = "Intro line.\n\n```rust\nlet a = 1;\n\nlet b = 2;\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n\nLast paragraph.\nIts second line.\n";

fn at(needle: &str) -> usize {
    TEXT.find(needle).unwrap()
}

#[test]
fn a_piece_inside_a_fence_or_a_table_opens_with_the_lines_that_opened_it() {
    let lines = Lines::within(TEXT, 0..TEXT.len());
    assert_eq!(lines.opening(TEXT, 0), None);
    assert_eq!(lines.opening(TEXT, at("```rust")), None);
    assert_eq!(lines.opening(TEXT, at("let a")), Some("```rust\n"));
    // Mid-line, and at the closing fence, the piece is still inside.
    assert_eq!(lines.opening(TEXT, at("b = 2")), Some("```rust\n"));
    assert_eq!(lines.opening(TEXT, at("```\n\n| a")), Some("```rust\n"));
    assert_eq!(lines.opening(TEXT, at("| a | b |")), None);
    assert_eq!(lines.opening(TEXT, at("|---|")), Some("| a | b |\n"));
    assert_eq!(
        lines.opening(TEXT, at("| 3 | 4 |")),
        Some("| a | b |\n|---|---|\n")
    );
    assert_eq!(lines.opening(TEXT, at("Last paragraph")), None);
    assert_eq!(lines.opening(TEXT, at("Its second")), None);
}

#[test]
fn a_cut_prefers_the_start_of_a_block_then_a_line_outside_a_construct() {
    let lines = Lines::within(TEXT, 0..TEXT.len());
    // The blank line inside the fence starts no block: the last block start
    // before the table's rows is the table's header.
    assert_eq!(lines.end_before(0, at("| 3 | 4 |")), Some(at("| a | b |")));
    // With only fence lines to choose from, any line start.
    assert_eq!(
        lines.end_before(at("let a"), at("b = 2")),
        Some(at("let b"))
    );
    // A line outside every construct before a line inside one.
    assert_eq!(
        lines.end_before(at("| 3 | 4 |"), at("second line")),
        Some(at("Last paragraph"))
    );
    assert_eq!(
        lines.end_before(at("Last paragraph"), at("second line")),
        Some(at("Its second"))
    );
    // No line starts inside the range.
    assert_eq!(lines.end_before(at("Last"), at("paragraph")), None);
    // Backward: the first block start from the place on.
    assert_eq!(
        lines.start_after(at("let a"), at("Last paragraph") + 1),
        Some(at("| a | b |"))
    );
    assert_eq!(lines.start_after(at("b = 2"), at("```\n\n| a")), None);
}

#[test]
fn a_tilde_fence_closes_only_on_its_own_mark_and_length() {
    let text = "~~~~\n```\nstill code\n~~~\n~~~~\nprose\n";
    let lines = Lines::within(text, 0..text.len());
    assert_eq!(
        lines.opening(text, text.find("still").unwrap()),
        Some("~~~~\n")
    );
    assert_eq!(
        lines.opening(text, text.find("~~~\n~~~~").unwrap()),
        Some("~~~~\n")
    );
    assert_eq!(lines.opening(text, text.find("prose").unwrap()), None);
}

#[test]
fn a_deep_piece_preserves_its_opening_without_retaining_the_prefix() {
    let text = "intro\n".repeat(10000) + TEXT;
    let from = text.find("| 3 | 4 |").unwrap();
    let lines = Lines::within(&text, from..from + 5);
    assert_eq!(lines.opening(&text, from), Some("| a | b |\n|---|---|\n"));
    assert_eq!(lines.0.len(), 1);
}
