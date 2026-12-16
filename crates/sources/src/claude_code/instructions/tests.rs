use super::*;

#[test]
fn included_files_need_a_complete_reminder_and_retain_their_original_whitespace() {
    let reminder = "<system-reminder>\nContext\n\nContents of /home/example/CLAUDE.md (global):\n\nA  \n\nContents of /work/a (b)/CLAUDE.md (project):\n\nB\n\n</system-reminder>";
    let message =
        |text: &str| serde_json::json!({"role":"user","content":[{"type":"text","text":text}]});
    let input = message(reminder);
    let files = included_files(&input);
    assert_eq!(files.len(), 2);
    assert_eq!((files[0].scope, files[0].body), ("global", "A  "));
    assert_eq!(
        (files[1].path, files[1].body),
        ("/work/a (b)/CLAUDE.md", "B\n")
    );
    assert!(included_files(&message(&format!("I found {reminder}"))).is_empty());
    let mut reply = input;
    reply["role"] = serde_json::json!("assistant");
    assert!(included_files(&reply).is_empty());
}
