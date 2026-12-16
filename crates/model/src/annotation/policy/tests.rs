use super::*;
fn r(text: &str) -> Reference {
    Reference::parse(text).unwrap()
}
fn check(kind: AnnotationKind, key: Option<&str>, links: &[(LinkRole, &str)]) -> Result<()> {
    let links: Vec<_> = links
        .iter()
        .map(|(role, reference)| (*role, r(reference)))
        .collect();
    validate_links(
        kind,
        key,
        links.iter().map(|(role, reference)| (*role, reference)),
    )
}

#[test]
fn saved_names_do_not_occupy_the_query_hash_namespace() {
    for key in ["deadbeef", "ABCDEF", "0123456789"] {
        assert_eq!(
            check(AnnotationKind::SavedQuery, Some(key), &[]),
            Err(InvalidAnnotation::Key {
                kind: AnnotationKind::SavedQuery,
                expected: "a name that is not entirely hexadecimal",
            }),
            "{key}"
        );
        let name = format!("{key}-query");
        assert_eq!(check(AnnotationKind::SavedQuery, Some(&name), &[]), Ok(()));
    }
    for key in ["research", "cost-30d", "a saved query"] {
        check(AnnotationKind::SavedQuery, Some(key), &[]).unwrap();
    }
}

#[test]
fn a_new_saved_query_name_is_one_query_name_can_say() {
    for name in [
        "research",
        "cost-30d",
        "v1-2-final",
        "a-b-c9",
        "a",
        "a0",
        "a-",
    ] {
        assert!(valid_saved_name(name), "{name}");
    }
    for name in [
        "",
        "two words",
        "v1.2_final",
        "A-b.c_9",
        "Research",
        "-leading",
        "1query",
        "a_underscore",
        "a(b)",
        "a,b",
        "a:b",
        "caf\u{e9}",
        "a|b",
        "\"quoted\"",
    ] {
        assert!(!valid_saved_name(name), "{name:?}");
    }
}

#[test]
fn authored_target_shapes_preserve_judgments_and_page_membership() {
    assert_eq!(
        check(
            AnnotationKind::Note,
            None,
            &[(LinkRole::About, "message:codex:m")]
        ),
        Ok(())
    );
    assert_eq!(
        check(AnnotationKind::Note, None, &[]),
        Err(InvalidAnnotation::About {
            kind: AnnotationKind::Note,
            expected: "one or more references"
        })
    );
    assert_eq!(
        check(
            AnnotationKind::Highlight,
            Some("yellow"),
            &[(LinkRole::About, "span:message:codex:m#b=0-4")]
        ),
        Ok(())
    );
    assert_eq!(
        check(
            AnnotationKind::Highlight,
            Some("yellow"),
            &[(LinkRole::About, "message:codex:m")]
        ),
        Err(InvalidAnnotation::About {
            kind: AnnotationKind::Highlight,
            expected: "exactly one span"
        })
    );
    assert_eq!(
        check(
            AnnotationKind::Title,
            None,
            &[(LinkRole::About, "session:codex:s")]
        ),
        Ok(())
    );
    assert_eq!(
        check(
            AnnotationKind::Title,
            None,
            &[(LinkRole::About, "message:codex:m")]
        ),
        Err(InvalidAnnotation::About {
            kind: AnnotationKind::Title,
            expected: "exactly one session"
        })
    );
    assert_eq!(
        check(
            AnnotationKind::Judgment,
            Some("accepted"),
            &[(LinkRole::About, "annotation:a@r1")]
        ),
        Ok(())
    );
    assert_eq!(
        check(
            AnnotationKind::Judgment,
            Some("accepted"),
            &[(LinkRole::About, "annotation:a")]
        ),
        Err(InvalidAnnotation::About {
            kind: AnnotationKind::Judgment,
            expected: "exactly one annotation revision"
        })
    );
    assert_eq!(
        check(
            AnnotationKind::Member,
            Some("reviewer"),
            &[
                (LinkRole::About, "session:codex:s"),
                (LinkRole::MemberOf, "page:p"),
                (LinkRole::RoleOf, "role:reviewer")
            ]
        ),
        Ok(())
    );
    assert_eq!(
        check(
            AnnotationKind::Member,
            Some("reviewer"),
            &[
                (LinkRole::About, "message:codex:m"),
                (LinkRole::MemberOf, "page:p"),
                (LinkRole::RoleOf, "role:reviewer")
            ]
        ),
        Err(InvalidAnnotation::About {
            kind: AnnotationKind::Member,
            expected: "exactly one session"
        })
    );
    assert_eq!(check(AnnotationKind::Page, Some("project"), &[]), Ok(()));
    assert_eq!(
        check(
            AnnotationKind::Page,
            Some("project"),
            &[(LinkRole::About, "session:codex:s")]
        ),
        Err(InvalidAnnotation::About {
            kind: AnnotationKind::Page,
            expected: "no reference"
        })
    );
    assert_eq!(
        check(AnnotationKind::Slot, None, &[(LinkRole::SlotOf, "page:p")]),
        Ok(())
    );
    assert_eq!(
        check(AnnotationKind::Slot, None, &[]),
        Err(InvalidAnnotation::SlotPage)
    );
    assert_eq!(
        check(
            AnnotationKind::Slot,
            None,
            &[(LinkRole::SlotOf, "page:p"), (LinkRole::SlotOf, "page:q")]
        ),
        Err(InvalidAnnotation::SlotPage)
    );
    assert_eq!(
        check(
            AnnotationKind::Note,
            None,
            &[
                (LinkRole::About, "session:codex:s"),
                (LinkRole::SlotOf, "page:p")
            ]
        ),
        Err(InvalidAnnotation::SlotOfRole)
    );
    assert_eq!(
        check(
            AnnotationKind::Comparison,
            Some("clarity"),
            &[
                (LinkRole::About, "message:codex:a"),
                (LinkRole::About, "message:codex:b")
            ]
        ),
        Ok(())
    );
    assert_eq!(
        check(
            AnnotationKind::Comparison,
            Some("clarity"),
            &[(LinkRole::About, "message:codex:a")]
        ),
        Err(InvalidAnnotation::About {
            kind: AnnotationKind::Comparison,
            expected: "at least two references"
        })
    );
}
#[test]
fn relation_shapes_allow_query_evidence_but_pin_authored_revisions() {
    let links = [
        (LinkRole::About, "message:codex:m"),
        (LinkRole::DerivedFrom, "result:population"),
        (LinkRole::Evidence, "query:abc"),
    ];
    assert_eq!(check(AnnotationKind::Finding, None, &links), Ok(()));
    let links = [
        (LinkRole::About, "message:codex:m"),
        (LinkRole::DerivedFrom, "annotation:rubric"),
    ];
    assert_eq!(
        check(AnnotationKind::RubricValue, Some("clarity"), &links),
        Err(InvalidAnnotation::Link {
            role: LinkRole::DerivedFrom,
            reference: r("annotation:rubric"),
        })
    );
    assert_eq!(
        check(
            AnnotationKind::RubricValue,
            Some("clarity"),
            &[
                (LinkRole::About, "message:codex:m"),
                (LinkRole::DerivedFrom, "annotation:rubric@r1")
            ]
        ),
        Ok(())
    );
    for role in [
        LinkRole::RepliesTo,
        LinkRole::Challenges,
        LinkRole::Supports,
        LinkRole::Qualifies,
        LinkRole::Corrects,
        LinkRole::Blocks,
    ] {
        assert_eq!(
            check(
                AnnotationKind::Claim,
                None,
                &[
                    (LinkRole::About, "message:codex:m"),
                    (LinkRole::About, "annotation:claim@r1"),
                    (role, "annotation:claim@r1")
                ]
            ),
            Ok(())
        );
        assert_eq!(
            check(
                AnnotationKind::Claim,
                None,
                &[
                    (LinkRole::About, "message:codex:m"),
                    (LinkRole::About, "annotation:claim"),
                    (role, "annotation:claim"),
                ]
            ),
            Err(InvalidAnnotation::Link {
                role,
                reference: r("annotation:claim")
            }),
            "{role:?}"
        );
        assert_eq!(
            check(
                AnnotationKind::Claim,
                None,
                &[
                    (LinkRole::About, "message:codex:m"),
                    (role, "annotation:claim@r1"),
                ]
            ),
            Err(InvalidAnnotation::RelationWithoutAbout {
                role,
                reference: r("annotation:claim@r1")
            }),
            "{role:?}"
        );
    }
}
#[test]
fn revisions_and_withdrawals_refuse_mixed_roots() {
    assert_eq!(
        check(
            AnnotationKind::Claim,
            None,
            &[
                (LinkRole::About, "message:codex:m"),
                (LinkRole::Revises, "annotation:a@left"),
                (LinkRole::Revises, "annotation:a@right")
            ]
        ),
        Ok(())
    );
    assert_eq!(
        check(
            AnnotationKind::Claim,
            None,
            &[
                (LinkRole::About, "message:codex:m"),
                (LinkRole::Revises, "annotation:a@left"),
                (LinkRole::Revises, "annotation:b@right")
            ]
        ),
        Err(InvalidAnnotation::RevisionFamilies)
    );
    assert_eq!(
        check(
            AnnotationKind::Withdrawal,
            None,
            &[
                (LinkRole::Withdraws, "annotation:family"),
                (LinkRole::Withdraws, "alternate:translation@r1")
            ]
        ),
        Ok(())
    );
    assert_eq!(
        check(AnnotationKind::Withdrawal, None, &[]),
        Err(InvalidAnnotation::NoWithdrawalTarget)
    );
    assert_eq!(
        check(
            AnnotationKind::Withdrawal,
            None,
            &[(LinkRole::Withdraws, "alternate:translation@r1")]
        ),
        Ok(())
    );
    assert_eq!(
        check(
            AnnotationKind::Withdrawal,
            None,
            &[(LinkRole::Withdraws, "alternate:translation@r1#0")]
        ),
        Err(InvalidAnnotation::Link {
            role: LinkRole::Withdraws,
            reference: r("alternate:translation@r1#0")
        })
    );
    assert_eq!(
        check(
            AnnotationKind::Claim,
            None,
            &[(LinkRole::About, "message:codex:m")]
        ),
        Ok(())
    );
    assert_eq!(
        check(
            AnnotationKind::Claim,
            None,
            &[
                (LinkRole::About, "message:codex:m"),
                (LinkRole::Withdraws, "annotation:a")
            ]
        ),
        Err(InvalidAnnotation::WithdrawalRole)
    );
    assert_eq!(
        check(
            AnnotationKind::Claim,
            None,
            &[
                (LinkRole::About, "message:codex:m"),
                (LinkRole::About, "message:codex:m")
            ]
        ),
        Err(InvalidAnnotation::DuplicateLink {
            role: LinkRole::About,
            reference: r("message:codex:m")
        })
    );
    assert_eq!(
        check(AnnotationKind::SavedQuery, Some("research"), &[]),
        Ok(())
    );
    assert_eq!(
        check(
            AnnotationKind::Title,
            None,
            &[(LinkRole::About, "session:codex:s")]
        ),
        Ok(())
    );
    assert_eq!(
        check(AnnotationKind::SavedQuery, None, &[]),
        Err(InvalidAnnotation::Key {
            kind: AnnotationKind::SavedQuery,
            expected: "nonempty"
        })
    );
    assert_eq!(
        check(AnnotationKind::SavedQuery, Some(""), &[]),
        Err(InvalidAnnotation::Key {
            kind: AnnotationKind::SavedQuery,
            expected: "nonempty"
        })
    );
    assert_eq!(
        check(
            AnnotationKind::Title,
            Some("unexpected"),
            &[(LinkRole::About, "session:codex:s")]
        ),
        Err(InvalidAnnotation::Key {
            kind: AnnotationKind::Title,
            expected: "absent"
        })
    );
}

#[test]
fn an_outcome_about_a_revision_must_answer_it() {
    let target = (LinkRole::About, "annotation:a@r1");
    assert!(matches!(
        check(AnnotationKind::Outcome, None, &[target]),
        Err(InvalidAnnotation::About { .. })
    ));
    assert_eq!(
        check(
            AnnotationKind::Outcome,
            None,
            &[target, (LinkRole::RepliesTo, target.1)]
        ),
        Ok(())
    );
}
