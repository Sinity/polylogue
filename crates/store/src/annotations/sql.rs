//! SQL over the stored current-revision index (`revision_standing`), which the writer
//! keeps equal to the descendant rule for every root it touches.

/// Use the same revision population for a hit and every link followed
/// from it. The history table already contains only annotation revisions.
pub(crate) fn revisions(at: Option<i64>) -> std::borrow::Cow<'static, str> {
    match at {
        None => "authored.revision_standing".into(),
        Some(cutoff) => format!("(SELECT 'annotation' AS kind,id,root,state FROM temp.annotation_history WHERE cutoff={cutoff})").into(),
    }
}

pub(crate) fn has_state(row: &str, state: &str, revisions: &str) -> String {
    format!(
        "EXISTS (SELECT 1 FROM {revisions} rs WHERE rs.kind='annotation' AND rs.id={row}.id AND rs.state='{state}')"
    )
}

pub fn current_annotation(row: &str) -> String {
    has_state(row, "current", &revisions(None))
}

pub fn withdrawn_annotation(row: &str) -> String {
    has_state(row, "withdrawn", &revisions(None))
}

/// Whether annotation `row` is in conflict: its family has several current
/// revisions, or another family holds one of its single-value slots with a
/// current revision (each written first where the other was not yet seen,
/// then merged by the stream or an import).
pub fn in_conflict(row: &str, revisions: &str) -> String {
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
        "((SELECT count(*) FROM {revisions} ac WHERE ac.kind='annotation' AND ac.root={row}.root AND ac.state='current')>1 \
         OR ({row}.kind IN ({kinds}) AND EXISTS (SELECT 1 FROM {revisions} oh \
           JOIN authored.annotation_key os ON os.id = oh.id \
           JOIN authored.annotation_key ts ON ts.key_hash = os.key_hash \
           JOIN authored.annotation ta ON ta.id = ts.id AND ta.root <> {row}.root \
           JOIN {revisions} th ON th.kind='annotation' AND th.id = ts.id AND th.state='current' \
           WHERE oh.kind='annotation' AND oh.root = {row}.root AND oh.state='current')))",
        kinds = single_valued.join(",")
    )
}

/// The roles by which a record rests on another: it was derived from it,
/// cites it, or names it as evidence. `supports` is not one: a record that
/// supports another does not fall with it.
const BASIS: &str = "('derived_from','cites','evidence')";

/// Whether the operator rejects revision `row`.
fn rejected(row: &str, revisions: &str) -> String {
    format!(
        "EXISTS(SELECT 1 FROM authored.annotation_link rjl JOIN authored.annotation rj ON rj.id=rjl.annotation \
         JOIN {revisions} rjs ON rjs.kind='annotation' AND rjs.id=rj.id AND rjs.state='current' \
         WHERE rjl.ref=pl_reference('annotation',{row}.root,{row}.id) AND rjl.role='about' \
           AND rj.kind='judgment' AND rj.author='operator' AND rj.key='rejected')"
    )
}

/// Whether a current record that the operator has not rejected challenges
/// or corrects revision `row`.
fn challenged(row: &str, revisions: &str) -> String {
    format!(
        "EXISTS(SELECT 1 FROM authored.annotation_link chl JOIN authored.annotation ch ON ch.id=chl.annotation \
         JOIN {revisions} chs ON chs.kind='annotation' AND chs.id=ch.id AND chs.state='current' \
         WHERE chl.ref=pl_reference('annotation',{row}.root,{row}.id) AND chl.role IN ('challenges','corrects') \
           AND NOT {})",
        rejected("ch", revisions)
    )
}

/// The revisions the ones in `seed` rest on, through any number of links. A
/// link that names no revision follows the record to its current one.
fn basis(seed: &str, revisions: &str) -> String {
    let step = |from: &str, of: &str| {
        format!(
            "SELECT bs.id FROM {from} JOIN authored.annotation_link bl ON bl.annotation={of} AND bl.role IN {BASIS} \
             JOIN {revisions} bs ON bs.kind='annotation' \
               AND (bs.id=pl_reference_revision(bl.ref) \
                 OR (bs.root=pl_reference_root(bl.ref) AND bs.state='current'))"
        )
    };
    format!(
        "WITH RECURSIVE basis(id) AS ({} UNION {}) SELECT id FROM basis",
        step(&format!("({seed}) seed"), "seed.id"),
        step("basis", "basis.id")
    )
}

/// How annotation revision `row` stands: whether it was replaced, withdrawn,
/// rejected or challenged, or rests on a record that was. Computed at each
/// read, so a refutation shows on everything built on it at once.
pub fn standing(row: &str, revisions: &str) -> String {
    format!(
        "CASE WHEN {withdrawn} THEN 'withdrawn' WHEN NOT {current} THEN 'replaced' \
         WHEN {rejected} THEN 'rejected' WHEN {challenged} THEN 'challenged' \
         WHEN EXISTS(SELECT 1 FROM authored.annotation fallen WHERE fallen.id IN ({basis}) \
           AND ({fallen_withdrawn} OR {fallen_rejected} OR {fallen_challenged})) THEN 'undermined' \
         ELSE 'stands' END",
        withdrawn = has_state(row, "withdrawn", revisions),
        current = has_state(row, "current", revisions),
        rejected = rejected(row, revisions),
        challenged = challenged(row, revisions),
        basis = basis(&format!("SELECT {row}.id AS id"), revisions),
        fallen_withdrawn = has_state("fallen", "withdrawn", revisions),
        fallen_rejected = rejected("fallen", revisions),
        fallen_challenged = challenged("fallen", revisions),
    )
}

/// The revisions that the record `reference`, a SQL value, rests on.
pub(crate) fn basis_of(reference: &str, revisions: &str) -> String {
    basis(
        &format!(
            "SELECT ts.id AS id FROM {revisions} ts WHERE ts.kind='annotation' \
         AND (ts.id=pl_reference_revision({reference}) \
           OR (ts.root=pl_reference_root({reference}) AND ts.state='current'))"
        ),
        revisions,
    )
}

/// The current revisions that rest on `reference`, a SQL value: directly
/// where `names` holds for a link's target, then through each other.
pub(crate) fn built_on(names: &str, revisions: &str) -> String {
    let current = format!(
        "JOIN {revisions} us ON us.kind='annotation' AND us.id=l.annotation AND us.state='current'"
    );
    let next = crate::session_sql::names_record("l.ref", "pl_reference('annotation',ub.root)");
    format!(
        "WITH RECURSIVE built(id) AS (SELECT l.annotation FROM authored.annotation_link l {current} \
           WHERE l.role IN {BASIS} AND {names} \
         UNION SELECT l.annotation FROM built JOIN authored.annotation ub ON ub.id=built.id \
           JOIN authored.annotation_link l ON {next} AND l.role IN {BASIS} {current}) SELECT id FROM built"
    )
}
