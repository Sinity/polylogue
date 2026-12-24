//! A study read whole: its question and the records that belong to it, in
//! the order an outline shows them. Nothing here is stored. Where a record
//! sits, what it says about its parent and how it stands follow from its
//! links at the moment of reading.
use crate::daemon::query::annotations;
use polylogue_model::annotation::{Annotation, AnnotationKind, LinkRole, values};
use polylogue_model::{Reference, RevisionReference};
use polylogue_store::annotations::StoredPage;
use polylogue_store::{Reader, StoreError};
use std::collections::HashMap;
use std::sync::Arc;

type Context = Arc<polylogue_reading::operation::Context>;

pub(crate) struct Study {
    pub name: String,
    pub root: String,
    pub record: Annotation,
    pub question: String,
    pub answer_shape: Option<String>,
    /// Reading order: a record is followed by what was said about it.
    pub entries: Vec<Entry>,
}

/// The part of the outline a record is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Part {
    Answers,
    Open,
    Questions,
    Records,
}

impl Part {
    pub const ALL: [Self; 4] = [Self::Answers, Self::Open, Self::Questions, Self::Records];
    pub const fn heading(self) -> &'static str {
        match self {
            Self::Answers => "Answers",
            Self::Open => "Open questions",
            Self::Questions => "Answered questions",
            Self::Records => "Other records",
        }
    }
}

pub(crate) struct Entry {
    pub annotation: Annotation,
    pub part: Part,
    /// How it stands (`annotations where standing:`).
    pub standing: String,
    pub open: bool,
    /// The entry it was placed under and the role that placed it there.
    pub under: Option<(LinkRole, usize)>,
    pub depth: usize,
    /// Of a run: how far its rows are answered.
    pub coverage: Option<Coverage>,
}

/// How far a run's rows are answered, or why that is not known.
pub(crate) enum Coverage {
    Rows {
        population: String,
        rows: usize,
        fields: Vec<polylogue_store::annotations::FieldCoverage>,
        /// Of rows dealt to arms: how, when, and the answers in each arm.
        arms: Option<Vec<String>>,
    },
    Unknown(String),
}

impl Coverage {
    fn of(
        reader: &Reader<'_>,
        annotation: &Annotation,
        context: &Context,
    ) -> Result<Option<Self>, StoreError> {
        let values::Value::Run(run) = annotation
            .fact
            .validate()
            .map_err(StoreError::stored_data)?
        else {
            return Ok(None);
        };
        let about = annotation
            .fact
            .links
            .iter()
            .find(|link| link.role == LinkRole::About)
            .map(|link| &link.reference)
            .ok_or_else(|| StoreError::stored_data("a run names no rows"))?;
        let population = about.to_string();
        Ok(Some(
            match annotations::rows_of(reader, &population, context) {
                Ok(rows) => Self::Rows {
                    population,
                    rows: rows.len(),
                    fields: reader.coverage(&run.fields, &rows)?,
                    arms: match about {
                        Reference::Result { id, row: None } => {
                            arms(reader, id, &run.fields, &rows, context)?
                        }
                        _ => None,
                    },
                },
                Err(failure) => Self::Unknown(format!("{population}: {}", failure.message)),
            },
        ))
    }

    /// One line for the rows and one for each field.
    pub fn lines(&self) -> Vec<String> {
        match self {
            Self::Unknown(why) => vec![format!("coverage not known: {why}")],
            Self::Rows {
                population,
                rows,
                fields,
                arms,
            } => std::iter::once(format!("over the {rows} rows of {population}"))
                .chain(fields.iter().map(|field| {
                    let authors = field
                        .authors
                        .iter()
                        .map(|author| {
                            let mut said = format!("{} by {}", author.answered, author.author);
                            for (count, what) in [
                                (author.cannot_say, "cannot say"),
                                (author.earlier, "under an earlier wording"),
                            ] {
                                if count > 0 {
                                    said.push_str(&format!(", {count} {what}"));
                                }
                            }
                            said
                        })
                        .collect::<Vec<_>>()
                        .join("; ");
                    format!(
                        "{}: {} of {rows} answered{}{authors}",
                        field.field,
                        field.rows,
                        if authors.is_empty() { "" } else { " · " },
                    )
                }))
                .chain(arms.iter().flatten().cloned())
                .collect(),
        }
    }
}

/// What an experiment reports of its arms, or nothing when no rule dealt the
/// rows. A unit without an answer stays in the total: its share is a range
/// from none of the unanswered to all of them.
fn arms(
    reader: &Reader<'_>,
    result: &str,
    fields: &[String],
    rows: &[Reference],
    context: &Context,
) -> Result<Option<Vec<String>>, StoreError> {
    let Some(assignment) = reader.assignment(result)? else {
        return Ok(None);
    };
    let mut units = Vec::new();
    for arm in &assignment.arms {
        let query = format!("result:{result} | where arm:\"{arm}\"");
        let rows = annotations::rows_of(reader, &query, context)
            .map_err(|failure| StoreError::stored_data(format!("{query}: {}", failure.message)))?;
        units.push((arm, rows));
    }
    let exposure = reader.exposure(rows, fields, assignment.at)?;
    let mut said = vec![
        format!(
            "dealt to {}: {}",
            assignment.how,
            units
                .iter()
                .map(|(arm, rows)| format!("{arm} {}", rows.len()))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        format!(
            "assigned before the work began {}, after {}, order unknown {}",
            exposure.before, exposure.after, exposure.unknown
        ),
    ];
    for field in fields {
        let mut counts = Vec::new();
        for (arm, rows) in &units {
            if let Some(answers) = reader.answer_counts(field, rows)? {
                counts.push((arm, rows.len() as u64, answers));
            }
        }
        let answers: std::collections::BTreeSet<&String> = counts
            .iter()
            .flat_map(|(_, _, answers)| answers.iter().map(|(answer, _)| answer))
            .collect();
        for answer in answers {
            let shares = counts
                .iter()
                .map(|(arm, units, answers)| {
                    let with = answers
                        .iter()
                        .find(|(given, _)| given == answer)
                        .map_or(0, |(_, count)| *count);
                    let known: u64 = answers.iter().map(|(_, count)| count).sum();
                    format!("{arm} {}", share(with, *units - known, *units))
                })
                .collect::<Vec<_>>()
                .join(", ");
            said.push(format!("{field}={answer}: {shares}"));
        }
    }
    Ok(Some(said))
}

/// `with` of `units`, and what it can become when the unknown are answered.
fn share(with: u64, unknown: u64, units: u64) -> String {
    let percent = |count: u64| (count as f64 * 100.0 / units.max(1) as f64).round();
    if unknown == 0 {
        format!("{with} of {units} ({}%)", percent(with))
    } else {
        let most = with + unknown;
        format!(
            "{with} to {most} of {units} ({} to {}%)",
            percent(with),
            percent(most)
        )
    }
}

/// The roles that place a record under another, strongest first.
const PLACING: [LinkRole; 8] = [
    LinkRole::RepliesTo,
    LinkRole::Challenges,
    LinkRole::Corrects,
    LinkRole::Qualifies,
    LinkRole::Supports,
    LinkRole::DerivedFrom,
    LinkRole::Blocks,
    LinkRole::About,
];

pub(crate) fn reference(root: &str) -> Reference {
    Reference::Study(RevisionReference {
        root: root.into(),
        revision: None,
    })
}

impl Study {
    pub fn load(
        reader: &Reader<'_>,
        asked: &RevisionReference,
        context: &Context,
    ) -> Result<Option<Self>, StoreError> {
        let Some(found) = reader.study_at(asked, None)? else {
            return Ok(None);
        };
        let name = found.name().to_owned();
        let StoredPage { root, record, .. } = found;
        let values::Value::Study(study) =
            record.fact.validate().map_err(StoreError::stored_data)?
        else {
            return Err(StoreError::stored_data("a study holds another value kind"));
        };
        let mut records = Vec::new();
        for (revision, standing, open) in annotations::standings(
            reader,
            &format!(
                "scope:{} current:true",
                annotations::quoted(&reference(&root).to_string())
            ),
            context,
        )? {
            let annotation = reader
                .annotation(&revision)?
                .ok_or_else(|| StoreError::NotFound(revision.to_string()))?;
            records.push((annotation, standing, open));
        }
        // Records of one request are numbered in the order they were written.
        records.sort_by_cached_key(|(annotation, _, _)| {
            let root = &annotation.fact.root;
            let number = root
                .rsplit_once('.')
                .and_then(|(_, number)| number.parse::<u64>().ok());
            (annotation.commit_number, number, root.clone())
        });
        let mut entries = arranged(&root, records);
        for entry in &mut entries {
            if entry.annotation.fact.kind == AnnotationKind::Run {
                entry.coverage = Coverage::of(reader, &entry.annotation, context)?;
            }
        }
        Ok(Some(Self {
            name,
            entries,
            root,
            record,
            question: study.question,
            answer_shape: study.answer_shape,
        }))
    }

    pub fn reference(&self) -> String {
        format!("study:{}", self.name)
    }

    pub fn count(&self, of: impl Fn(&Entry) -> bool) -> usize {
        self.entries.iter().filter(|entry| of(entry)).count()
    }

    /// Whether a rule dealt the rows that its runs answer. Without one, a
    /// difference between groups of rows is only observed.
    pub fn design(&self) -> Option<&'static str> {
        let mut design = None;
        for entry in &self.entries {
            match &entry.coverage {
                Some(Coverage::Rows { arms: Some(_), .. }) => {
                    return Some("experiment: rows were dealt to arms by a seed");
                }
                Some(_) => design = Some("observational: no rows were dealt to arms"),
                None => {}
            }
        }
        design
    }

    /// What an entry says about the one it is placed under, and how it
    /// stands when it does not simply stand.
    pub fn relation(&self, entry: &Entry) -> Option<String> {
        let mut said = Vec::new();
        if let Some((role, under)) = entry.under {
            let fact = &self.entries[under].annotation.fact;
            said.push(format!(
                "{} the {} “{}”",
                role.as_str().replace('_', " "),
                fact.kind.as_str(),
                opening(fact.text().unwrap_or_default())
            ));
        }
        if entry.standing != "stands" {
            said.push(match entry.standing.as_str() {
                "undermined" => {
                    "undermined: it rests on a record that was withdrawn, rejected or challenged"
                        .into()
                }
                standing => standing.to_owned(),
            });
        }
        let rests_on: Vec<String> = entry
            .annotation
            .fact
            .links
            .iter()
            .filter(|link| matches!(link.role, LinkRole::Evidence | LinkRole::DerivedFrom))
            .filter(|link| {
                entry.under.is_none_or(|(role, under)| {
                    role != link.role
                        || self.entries[under].annotation.fact.reference() != link.reference
                })
            })
            .map(|link| link.reference.to_string())
            .collect();
        if !rests_on.is_empty() {
            said.push(format!("rests on {}", rests_on.join(", ")));
        }
        if let Some(coverage) = &entry.coverage {
            said.extend(coverage.lines());
        }
        (!said.is_empty()).then(|| said.join(" · "))
    }
}

/// The first words of a text on one line.
pub(crate) fn opening(text: &str) -> String {
    const WORDS: usize = 12;
    let mut words = text.split_whitespace();
    let mut out = words.by_ref().take(WORDS).collect::<Vec<_>>().join(" ");
    if words.next().is_some() {
        out.push('…');
    }
    out
}

fn arranged(study: &str, records: Vec<(Annotation, String, bool)>) -> Vec<Entry> {
    let at: HashMap<String, usize> = records
        .iter()
        .enumerate()
        .map(|(index, (annotation, _, _))| (annotation.fact.root.clone(), index))
        .collect();
    let answers = |annotation: &Annotation| {
        annotation.fact.links.iter().any(|link| {
            link.role == LinkRole::RepliesTo
                && matches!(&link.reference, Reference::Study(named) if named.root == study)
        })
    };
    // A record goes under an earlier one only, so no chain of links can
    // close a circle.
    let under: Vec<Option<(LinkRole, usize)>> = records
        .iter()
        .enumerate()
        .map(|(index, (annotation, _, _))| {
            if answers(annotation) {
                return None;
            }
            PLACING.iter().find_map(|role| {
                annotation
                    .fact
                    .links
                    .iter()
                    .filter(|link| link.role == *role)
                    .find_map(|link| match &link.reference {
                        Reference::Annotation(named) => {
                            at.get(&named.root).copied().filter(|found| *found < index)
                        }
                        _ => None,
                    })
                    .map(|found| (*role, found))
            })
        })
        .collect();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); records.len()];
    let mut tops = Vec::new();
    for (index, placed) in under.iter().enumerate() {
        match placed {
            Some((_, parent)) => children[*parent].push(index),
            None => tops.push(index),
        }
    }
    let part = |index: usize| {
        let (annotation, _, open) = &records[index];
        if answers(annotation) {
            Part::Answers
        } else if annotation.fact.kind == AnnotationKind::Question {
            if *open { Part::Open } else { Part::Questions }
        } else {
            Part::Records
        }
    };
    tops.sort_by_key(|index| part(*index));
    let mut order = Vec::with_capacity(records.len());
    for top in tops {
        let mut pending = vec![(top, 0)];
        while let Some((index, depth)) = pending.pop() {
            order.push((index, part(top), depth));
            pending.extend(
                children[index]
                    .iter()
                    .rev()
                    .map(|child| (*child, depth + 1)),
            );
        }
    }
    let place: HashMap<usize, usize> = order
        .iter()
        .enumerate()
        .map(|(position, (index, _, _))| (*index, position))
        .collect();
    let mut records: Vec<_> = records.into_iter().map(Some).collect();
    order
        .into_iter()
        .map(|(index, part, depth)| {
            let (annotation, standing, open) =
                records[index].take().expect("each record is placed once");
            Entry {
                annotation,
                part,
                standing,
                open,
                under: under[index].map(|(role, parent)| (role, place[&parent])),
                depth,
                coverage: None,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests;
