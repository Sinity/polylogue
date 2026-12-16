use super::*;

#[test]
fn excerpt_trim_narrows_multibyte_text_without_guessing() {
    for (unit, end, expected) in [("c", 8, "5-7"), ("u16", 9, "6-8"), ("b", 12, "8-11")] {
        let source = Reference::parse(&format!("span:message:codex:one#{unit}=4-{end}")).unwrap();
        let text = "🚀éxy";
        assert_eq!(
            narrow(&source, text, "éx").unwrap().to_string(),
            format!("span:message:codex:one#{unit}={expected}")
        );
        assert!(narrow(&source, text, "new").is_err());
        assert!(narrow(&source, "aaa", "aa").is_err());
    }
}
