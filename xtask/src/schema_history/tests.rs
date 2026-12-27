use super::*;

fn layouts(files: &[(&str, &str)], rules: &[(&str, u64)]) -> Layouts {
    Layouts {
        files: files
            .iter()
            .map(|(path, sql)| ((*path).to_owned(), words(sql)))
            .collect(),
        rules: rules
            .iter()
            .map(|(name, n)| ((*name).to_owned(), *n))
            .collect(),
    }
}

#[test]
fn a_numbered_file_is_never_edited_or_removed() {
    let base = layouts(
        &[
            ("inputs/0001.sql", "CREATE TABLE a (b); -- one"),
            ("inputs/0002.sql", "CREATE TABLE c (d);"),
            ("index/parse/0001.sql", "CREATE TABLE e (f);"),
        ],
        &[("parse", 6)],
    );
    let head = layouts(
        &[
            ("inputs/0001.sql", "CREATE TABLE a (b, c);"),
            ("index/parse/0001.sql", "CREATE TABLE e (g);"),
        ],
        &[("parse", 5)],
    );
    assert_eq!(
        steps_back(&base, &head),
        [
            "the rule of index group `parse` went from 6 to 5",
            "inputs/0001.sql was edited: add the next numbered file",
            "inputs/0002.sql was removed",
        ]
    );
    let same_rule = layouts(
        &[("index/parse/0001.sql", "CREATE TABLE e (g);")],
        &[("parse", 6)],
    );
    assert_eq!(steps_back(&base, &same_rule).len(), 3);
}

/// Another comment changes no layout, a later file adds to one, and a raised
/// rule makes the group's tables again. A tree from before numbered files
/// declares nothing to keep.
#[test]
fn a_later_file_a_raised_rule_and_another_comment_go_forward() {
    let base = layouts(
        &[
            ("inputs/0001.sql", "CREATE TABLE a (b); -- one"),
            ("index/parse/0001.sql", "CREATE TABLE e (f);"),
        ],
        &[("parse", 6), ("live", 1)],
    );
    assert!(steps_back(&base, &base.clone()).is_empty());
    let head = layouts(
        &[
            ("inputs/0001.sql", "-- the first\nCREATE TABLE a (b);"),
            ("inputs/0002.sql", "CREATE TABLE c (d);"),
            ("index/parse/0001.sql", "CREATE TABLE e (g);"),
        ],
        &[("parse", 7), ("search", 1)],
    );
    assert!(steps_back(&base, &head).is_empty());
    assert!(steps_back(&Layouts::default(), &head).is_empty());
}

#[test]
fn a_staging_batch_checks_intermediate_schema_transitions() {
    let fixture = tempfile::tempdir().unwrap();
    let root = fixture.path();
    git(root, &["init", "-q"]).unwrap();
    let commit = |rule, author| {
        let schema = root.join(SCHEMA);
        std::fs::create_dir_all(schema.join("index/parse")).unwrap();
        std::fs::write(schema.join(RULES), format!(r#"{{"parse": {rule}}}"#)).unwrap();
        std::fs::write(
            schema.join("index/parse/0001.sql"),
            format!("CREATE TABLE made_by_{rule} (a INTEGER);"),
        )
        .unwrap();
        git(root, &["add", "."]).unwrap();
        git(
            root,
            &[
                "-c",
                "user.name=Example",
                "-c",
                "user.email=example@example.invalid",
                "commit",
                "--no-gpg-sign",
                "--author",
                author,
                "-qm",
                "record parse rule",
            ],
        )
        .unwrap();
        git(root, &["rev-parse", "HEAD"]).unwrap().trim().to_owned()
    };
    let base = commit(1, "Example <example@example.invalid>");
    let queue = format!("Landing queue <{QUEUE_AUTHOR}>");
    let raised = commit(3, &queue);
    check_staging(root).unwrap();

    let lowered = commit(2, &queue);
    let final_head = commit(4, &queue);
    check_transition(root, &base, &final_head).unwrap();
    let error = check_staging(root).unwrap_err();
    assert!(error.contains(&lowered), "{error}");
    assert!(error.contains(&raised), "{error}");
}
