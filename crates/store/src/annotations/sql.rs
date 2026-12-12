//! SQL over the stored current-revision index (`revision_standing`), which the writer
//! keeps equal to the descendant rule for every root it touches.

pub fn current_annotation(row: &str) -> String {
    format!(
        "EXISTS (SELECT 1 FROM authored.revision_standing rs WHERE rs.kind='annotation' AND rs.id={row}.id AND rs.state='current')"
    )
}

pub fn withdrawn_annotation(row: &str) -> String {
    format!(
        "EXISTS (SELECT 1 FROM authored.revision_standing rs WHERE rs.kind='annotation' AND rs.id={row}.id AND rs.state='withdrawn')"
    )
}

/// Whether annotation `row` is in conflict: its family has several current
/// revisions, or another family holds one of its single-value slots with a
/// current revision (each written first where the other was not yet seen,
/// then merged by the stream or an import).
pub fn in_conflict(row: &str) -> String {
    let single_valued: Vec<String> = polylogue_model::annotation::AnnotationKind::ALL
        .iter()
        .filter(|kind| {
            kind.spec()
                .uniqueness
                .is_some_and(|uniqueness| uniqueness.when_held == authored::WhenHeld::Revise)
        })
        .map(|kind| format!("'{}'", kind.as_str()))
        .collect();
    format!(
        "((SELECT count(*) FROM authored.revision_standing ac WHERE ac.kind='annotation' AND ac.root={row}.root AND ac.state='current')>1 \
         OR ({row}.kind IN ({kinds}) AND EXISTS (SELECT 1 FROM authored.revision_standing oh \
           JOIN authored.annotation_key os ON os.id = oh.id \
           JOIN authored.annotation_key ts ON ts.key_hash = os.key_hash \
           JOIN authored.annotation ta ON ta.id = ts.id AND ta.root <> {row}.root \
           JOIN authored.revision_standing th ON th.kind='annotation' AND th.id = ts.id AND th.state='current' \
           WHERE oh.kind='annotation' AND oh.root = {row}.root AND oh.state='current')))",
        kinds = single_valued.join(",")
    )
}
