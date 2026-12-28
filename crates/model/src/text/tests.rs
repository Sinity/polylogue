use super::*;

#[test]
fn strokes_fold_like_accents() {
    assert_eq!(key("Łódź"), "lodz");
    assert_eq!(key("łódź"), "lodz");
    assert_eq!(key("Straße"), "strasse");
    assert_eq!(fold("Ørsted"), "Orsted");
    // docs/search.md: every stroke letter folds to its base letter.
    for (input, base) in [
        ("đ", "d"),
        ("Đ", "d"),
        ("ħ", "h"),
        ("Ħ", "h"),
        ("ı", "i"),
        ("ŧ", "t"),
        ("Ŧ", "t"),
        ("ẞ", "ss"),
    ] {
        assert_eq!(key(input), base, "{input}");
    }
    // A capital folds to the capital of the same base letter as its small
    // form, so the tokenizer's case fold brings both to one key.
    for (capital, small, base) in [
        ("Ƀ", "ƀ", "b"),
        ("Ɨ", "ɨ", "i"),
        ("Ʉ", "ʉ", "u"),
        ("Ƶ", "ƶ", "z"),
        ("Ɉ", "ɉ", "j"),
        ("Ɍ", "ɍ", "r"),
        ("Ǥ", "ǥ", "g"),
    ] {
        assert_eq!(key(capital), base);
        assert_eq!(key(small), base);
    }
}

#[test]
fn tokens_split_on_anything_but_letters_and_digits() {
    let t = "weekday_offset() in 2026, café";
    let words: Vec<&str> = tokens(t).into_iter().map(|(s, e)| &t[s..e]).collect();
    assert_eq!(words, ["weekday", "offset", "in", "2026", "café"]);
    // A combining mark stays inside the run it follows.
    let decomposed = "cafe\u{301} x";
    let words: Vec<&str> = tokens(decomposed)
        .into_iter()
        .map(|(s, e)| &decomposed[s..e])
        .collect();
    assert_eq!(words, ["cafe\u{301}", "x"]);
    assert_eq!(key("cafe\u{301}"), "cafe");
}

#[test]
fn private_use_characters_stay_inside_a_token() {
    let t = "build\u{E0B0}done next";
    let words: Vec<&str> = tokens(t).into_iter().map(|(s, e)| &t[s..e]).collect();
    assert_eq!(words, ["build\u{E0B0}done", "next"]);
    assert_eq!(
        fts_phrase("build\u{E0B0}done").as_deref(),
        Some("\"build\u{E0B0}done\"")
    );
    assert_eq!(key("ƚ"), "l");
}

#[test]
fn a_term_becomes_a_phrase_or_nothing() {
    assert_eq!(
        fts_phrase("weekday_offset()").as_deref(),
        Some("\"weekday offset\"")
    );
    assert_eq!(fts_phrase("refactor*").as_deref(), Some("\"refactor\"*"));
    assert_eq!(fts_phrase("Łódź").as_deref(), Some("\"Lódź\""));
    assert_eq!(fts_phrase("->"), None);
    assert_eq!(fts_phrase("say \"hi\"").as_deref(), Some("\"say hi\""));
}

/// The index of tool calls holds keys, and a search that ignores only case
/// reads it as well: letters that differ by case alone have one key.
#[test]
fn a_letter_and_its_lower_case_have_one_key() {
    for c in char::MIN..=char::MAX {
        let written = c.to_string();
        assert_eq!(key(&written), key(&written.to_lowercase()), "{c:?}");
    }
}

/// ASCII text takes a shorter way to the same key, whatever its length and
/// characters, and one letter outside ASCII is enough to leave it.
#[test]
fn ascii_text_has_the_key_that_text_in_any_script_has() {
    let ascii: String = (0..=127u8).map(char::from).collect();
    assert_eq!(key(&ascii), key_of_any(&ascii));
    assert_eq!(key("A Path/To\u{0}\u{7f}\t"), "a path/to\u{0}\u{7f}\t");
    for length in 0..=ascii.len() {
        for start in [0, 1, 31, 64, 127] {
            let text: String = ascii.chars().cycle().skip(start).take(length).collect();
            assert_eq!(key(&text), key_of_any(&text), "{text:?}");
            let accented = format!("{text}\u{c9}");
            assert_eq!(key(&accented), format!("{}e", text.to_ascii_lowercase()));
        }
    }
}

proptest::proptest! {
    #[test]
    fn any_ascii_text_has_one_key(text in "[\\x00-\\x7f]{0,400}") {
        proptest::prop_assert_eq!(key(&text), key_of_any(&text));
    }
}
