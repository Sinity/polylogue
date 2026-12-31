use super::naming;

#[test]
fn a_command_names_its_corpus_and_quoted_text_stays() {
    for (line, expected) in [
        ("polylogue sessions", "polylogue --corpus lab sessions"),
        ("polylogue", "polylogue --corpus lab"),
        (
            "printf '%s\\n' 'a | polylogue b' | polylogue --request-id r - read",
            "printf '%s\\n' 'a | polylogue b' | polylogue --corpus lab --request-id r - read",
        ),
        (
            "polylogue 'it'\\''s | polylogue x' polylogue",
            "polylogue --corpus lab 'it'\\''s | polylogue x' polylogue",
        ),
        ("polylogue-other x", "polylogue-other x"),
    ] {
        assert_eq!(naming(line, "--corpus", "lab"), expected);
    }
    assert_eq!(
        naming("polylogue sessions", "--corpus", "/data/my lab"),
        "polylogue --corpus '/data/my lab' sessions"
    );
}
