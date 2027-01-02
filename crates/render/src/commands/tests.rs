use super::{Target, line};

#[test]
fn shell_line_keeps_selectors_and_literal_arguments_separate() {
    let archive = Target::Archive("/a reader's | polylogue archive".into());
    let corpus = Target::Corpus("lab".into());
    assert_eq!(line(None, ["sessions"]), "polylogue sessions");
    assert_eq!(
        line(Some(&corpus), ["--", "polylogue", "|", ""]),
        "polylogue --corpus lab -- polylogue '|' ''"
    );
    assert_eq!(
        line(Some(&archive), ["--", "it's | polylogue data"]),
        r"polylogue --archive '/a reader'\''s | polylogue archive' -- 'it'\''s | polylogue data'"
    );
}
