use super::*;

fn link(role: LinkRole, reference: &str, quote: Option<&str>, form: Option<&str>) -> TextLink {
    TextLink {
        role,
        reference: Reference::parse(reference).unwrap(),
        quotes: quote.map(str::to_owned).into_iter().collect(),
        form: form.map(str::to_owned),
    }
}

#[test]
fn reference_links_keep_text_order_and_each_role_once() {
    let text = "[message](message:codex:m) <sinex:ev/opaque> \
                [again](message:codex:m) ![card](message:codex:m \"card\") \
                ![again](message:codex:m \"excerpt\")";
    assert_eq!(
        links(text).unwrap(),
        [
            link(LinkRole::Mentions, "message:codex:m", None, None),
            link(LinkRole::Mentions, "sinex:ev/opaque", None, None),
            link(LinkRole::Embeds, "message:codex:m", None, Some("card")),
        ],
    );
}

#[test]
fn external_urls_keep_their_spelling_and_other_markdown_stays_plain() {
    assert_eq!(
        links(
            "[web](HTTPS://Example.test/a?utm_source=x) [local](guide.md) \
               [mail](mailto:operator@example.test) ![diagram](image.png \"not a form\")"
        )
        .unwrap(),
        [link(
            LinkRole::Mentions,
            "url:HTTPS://Example.test/a?utm_source=x",
            None,
            None,
        )],
    );
}

#[test]
fn an_external_url_reference_is_the_written_text_unchanged() {
    let found = links("[web](HTTPS://Example.test/a?utm_source=x)").unwrap();
    assert_eq!(
        found[0].reference,
        Reference::Url("HTTPS://Example.test/a?utm_source=x".into())
    );
}

#[test]
fn code_never_supplies_reference_links() {
    let text = "`[inline](block:codex:m#bad)`\n\n\
                ```query\n[block](message:codex:ignored)\n```\n\n\
                [real](message:codex:kept)";
    assert_eq!(
        links(text).unwrap(),
        [link(LinkRole::Mentions, "message:codex:kept", None, None)],
    );
}

#[test]
fn footnotes_cite_with_the_first_straight_or_curly_quote() {
    let text = "One.[^one] Two.[^two]\n\n\
                [^one]: “retained *words*” <span:message:codex:m#c=0-14>\n\
                [^two]: <span:message:codex:other#c=0-5> \"after the reference\" and \"not this\"\n";
    assert_eq!(
        links(text).unwrap(),
        [
            link(
                LinkRole::Cites,
                "span:message:codex:m#c=0-14",
                Some("retained words"),
                None,
            ),
            link(
                LinkRole::Cites,
                "span:message:codex:other#c=0-5",
                Some("after the reference"),
                None,
            ),
        ],
    );
}

#[test]
fn a_mention_and_a_citation_remain_distinct_and_repeated_cites_keep_each_quote() {
    let text = "[message](message:codex:m). One.[^one] Two.[^two]\n\n\
                [^one]: \"first\" <span:message:codex:m#c=0-5>\n\
                [^two]: \"second\" <span:message:codex:m#c=0-5>\n";
    assert_eq!(
        links(text).unwrap(),
        [
            link(LinkRole::Mentions, "message:codex:m", None, None),
            TextLink {
                quotes: vec!["first".into(), "second".into()],
                ..link(LinkRole::Cites, "span:message:codex:m#c=0-5", None, None)
            },
        ],
    );
}

#[test]
fn footnote_link_labels_do_not_make_quotation_claims() {
    let text = "One.[^one] Two.[^two]\n\n\
                [^one]: [\"different label\"](span:message:codex:m#c=0-5)\n\
                [^two]: [\"source label\"](span:message:codex:other#c=0-5) \"actual quote\"\n";
    assert_eq!(
        links(text).unwrap(),
        [
            link(LinkRole::Cites, "span:message:codex:m#c=0-5", None, None),
            link(
                LinkRole::Cites,
                "span:message:codex:other#c=0-5",
                Some("actual quote"),
                None,
            ),
        ],
    );
}

#[test]
fn embeds_accept_the_declared_forms_and_report_unknown_forms() {
    for form in [
        "card",
        "excerpt",
        "text",
        "full",
        "table",
        "list",
        "count",
        "value",
        "chart",
        "compare",
        "live value",
    ] {
        assert_eq!(
            links(&format!("![caption](message:codex:m \"{form}\")")).unwrap(),
            [link(LinkRole::Embeds, "message:codex:m", None, Some(form))],
        );
    }
    assert_eq!(
        links("![caption](message:codex:m \"thumbnail\")"),
        Err(TextError::Form {
            written: "thumbnail".into(),
        }),
    );
}

#[test]
fn query_values_and_session_citations_name_the_unbuilt_behavior() {
    for form in ["value", "live value"] {
        assert_eq!(
            links(&format!("![amount](query:report \"{form}\")")),
            Err(TextError::NotBuilt {
                what: "values kept in sentences",
            }),
        );
    }
    assert_eq!(
        links("A source.[^one]\n\n[^one]: \"words\" <session:codex:thread>"),
        Err(TextError::NotBuilt {
            what: "citing a session by quote",
        }),
    );
    assert_eq!(
        links("![report](query:report \"card\")").unwrap(),
        [link(LinkRole::Embeds, "query:report", None, Some("card"))],
    );
}

#[test]
fn a_message_citation_keeps_the_words_to_locate_at_write_time() {
    assert_eq!(
        links("A source.[^one]\n\n[^one]: \"words\" <message:codex:m>").unwrap(),
        [link(
            LinkRole::Cites,
            "message:codex:m",
            Some("words"),
            None
        )],
    );
    // Without a quote a message is cited as written.
    assert_eq!(
        links("A source.[^one]\n\n[^one]: <message:codex:m>").unwrap(),
        [link(LinkRole::Cites, "message:codex:m", None, None)],
    );
}

#[test]
fn an_unclosed_footnote_quote_is_refused_with_its_position() {
    // "One.[^one]" is 10 bytes, the blank line 2 and "[^one]: " 8, so the
    // quote after "see " is at byte 24.
    let text = "One.[^one]\n\n[^one]: see \"unfinished <span:message:codex:m#c=0-5>";
    assert_eq!(links(text), Err(TextError::UnclosedQuote { position: 24 }));
    let curly = "One.[^one]\n\n[^one]: see “unfinished <span:message:codex:m#c=0-5>";
    assert_eq!(links(curly), Err(TextError::UnclosedQuote { position: 24 }));
}

#[test]
fn malformed_known_references_report_the_written_destination() {
    let Err(TextError::Reference { written, .. }) = links("[bad](block:codex:m#bad)") else {
        panic!("a malformed block reference must refuse the text")
    };
    assert_eq!(written, "block:codex:m#bad");
    let Err(TextError::Reference {
        error: ReferenceError::SinexLocal { global, .. },
        ..
    }) = links("[event](ev:opaque)")
    else {
        panic!("a local Sinex reference must name its global form")
    };
    assert_eq!(global, "sinex:ev/opaque");
}

fn copy() -> WorkingCopy {
    WorkingCopy {
        page: "flaky-ci".into(),
        title: "Why is CI flaky?".into(),
        record: "page:p1@p1".into(),
        blocks: vec![
            Block {
                slot: Some("s1@s1".into()),
                body: BlockBody::Heading {
                    level: 2,
                    text: "Findings".into(),
                },
            },
            Block {
                slot: Some("s2@s3".into()),
                body: BlockBody::Text {
                    annotation: "annotation:n1@n2".into(),
                    label: "finding · by agent".into(),
                    // A slot comment inside a fence is content.
                    text: "It used `>=`.[^1]\n\n```\n<!-- slot x@y heading -->\n```\n\n[^1]: <span:message:codex:m1#c=0-4>".into(),
                },
            },
            Block {
                slot: Some("s4@s4".into()),
                body: BlockBody::Generated {
                    label: "excerpt".into(),
                    text: "> quoted".into(),
                },
            },
            Block {
                slot: Some("s5@s5".into()),
                body:BlockBody::Excerpt{source:"— user · message:codex:m · current".into(),text:"夏\nÅ".into()},
            },
        ],
    }
}

#[test]
fn a_working_copy_reads_back_as_it_was_printed() {
    let printed = print_working_copy(&copy());
    assert_eq!(parse_working_copy(&printed).unwrap(), copy());
    // Printing what was read prints the same file.
    assert_eq!(
        print_working_copy(&parse_working_copy(&printed).unwrap()),
        printed
    );
}

#[test]
fn working_copy_examples_and_generated_output_cannot_introduce_slots() {
    let mut page = copy();
    let BlockBody::Text { text, .. } = &mut page.blocks[1].body else {
        unreachable!()
    };
    *text = "````md\n```\n<!-- slot example@1 heading -->\n````\n\n~~~\n~~~rust\n<!-- slot example@2 text annotation:x@y -->\n~~~".into();
    let BlockBody::Generated { text, .. } = &mut page.blocks[2].body else {
        unreachable!()
    };
    *text = "<!-- slot included@1 text annotation:a@b -->\nIncluded text".into();
    page.blocks.push(page.blocks[0].clone());
    let file = print_working_copy(&page).replace('\n', "\r\n");
    assert_eq!(parse_working_copy(&file).unwrap(), page);
}

#[test]
fn text_without_a_slot_comment_is_new_and_a_bad_header_is_refused() {
    let printed =
        print_working_copy(&copy()).replace("## Findings\n", "## Findings\n\nA new paragraph.\n");
    let read = parse_working_copy(&printed).unwrap();
    assert_eq!(
        read.blocks[1].body,
        BlockBody::New {
            text: "A new paragraph.".into()
        }
    );
    assert!(matches!(
        parse_working_copy("---\npage: x\nshape: y\n---\n"),
        Err(TextError::WorkingCopy { line: 3, .. })
    ));
}

#[test]
fn marker_in_code_or_quote_ignored() {
    let source = r#"    ::note: indented

> ::note: quoted
::note: lazy continuation of the quote

~~~md
::note: fenced
~~~

\::note: escaped

`::note: inline`

   ::finding: retained
  second line

@[codex:abcd] delivery
::finding: retained
"#;
    let lines = marker_lines(source);
    assert_eq!(
        lines
            .iter()
            .map(|line| (line.head, line.occurrence))
            .collect::<Vec<_>>(),
        [
            ("::finding: retained", 0),
            ("@[codex:abcd] delivery", 0),
            ("::finding: retained", 1)
        ]
    );
    assert_eq!(lines[0].continuation, "second line");
    assert_eq!(lines[0].offset, source.find("::finding: retained").unwrap());
}

#[test]
fn wiki_titles_keep_distinct_letters_and_skip_examples() {
    let text = "[[Łódź]] [[東京|Tokyo]] and `[[Łódź]]`\n\n```\n[[東京]]\n```";
    assert_eq!(
        wiki_links(text),
        "[Łódź](page:łódź) [Tokyo](page:東京) and `[[Łódź]]`\n\n```\n[[東京]]\n```"
    );
    for title in ["Łódź", "東京"] {
        let name = page_name(title);
        assert!(crate::annotation::values::valid_page_name(&name));
        assert!(crate::Reference::parse(&format!("page:{name}")).is_ok());
    }
}

#[test]
fn a_footnote_that_cites_a_shown_place_becomes_its_link() {
    let shown = |reference: &Reference, quote: Option<&str>| match reference.to_string().as_str() {
        "message:codex:m1" if quote == Some("not") => Some((3, "#a~3".to_owned())),
        "message:codex:m1" => Some((1, "#a~1".to_owned())),
        "message:codex:m2" => Some((2, "#a~2".to_owned())),
        _ => None,
    };
    let rewritten = |source: &str| shown_citations(source, shown);
    assert_eq!(
        rewritten(
            "It used `>=`.[^1] Then not.[^both]\n\n[^1]: \"uses >=\" <message:codex:m1>\n\n\
             [^both]: <message:codex:m1> and <message:codex:m2>\n"
        )
        .trim_end(),
        "It used `>=`.[1](#a~1) Then not.[1](#a~1)[2](#a~2)"
    );
    // Two quotations of one message are two places.
    let twice = "Before[^a] and after[^b].\n\n[^a]: \"uses\" <message:codex:m1>\n\n[^b]: \"not\" <message:codex:m1>";
    assert_eq!(
        rewritten(twice).trim_end(),
        "Before[1](#a~1) and after[3](#a~3)."
    );
    let message = Reference::parse("message:codex:m1").unwrap();
    assert_eq!(
        cited_places(twice),
        [
            (message.clone(), Some("uses".to_owned())),
            (message, Some("not".to_owned()))
        ]
    );
    // A place the reader does not show, and a note without any, stay.
    for kept in [
        "Elsewhere.[^1]\n\n[^1]: <https://example.org/> and <message:codex:m1>",
        "An aside.[^1]\n\n[^1]: Said in passing.",
        "`[^1]` is code.",
    ] {
        assert_eq!(rewritten(kept), kept);
    }
}

#[test]
fn first_words_name_a_text_without_its_marks() {
    for (source, words) in [
        ("## The *parser*\n\nMore.", "The parser"),
        (
            "Uses `>=`\nhere.[^1]\n\nMore.\n\n[^1]: <url:https://example.org/>",
            "Uses >= here.",
        ),
        ("- first\n- second", "first"),
        ("", ""),
    ] {
        assert_eq!(first_words(source), words, "{source}");
    }
}
