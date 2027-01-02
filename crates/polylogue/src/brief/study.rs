//! The brief of a study: enough for another agent to continue it.
use super::fit::{Fitter, Item, Quote, Shown, datamarked, one_line, prefix};
use super::{BriefContext, PreparedBrief, first_line};
use crate::study::{Entry, Part, Study};
use polylogue_model::{DeliveryEvent, Reference, RevisionReference};
use polylogue_render::commands::shell_line;
use polylogue_store::StoreError;

pub(super) fn study(
    brief: &BriefContext<'_, '_>,
    asked: &RevisionReference,
    budget: u64,
) -> Result<PreparedBrief, StoreError> {
    let study = Study::load(brief.reader, asked, brief.context)?
        .ok_or_else(|| StoreError::NotFound(Reference::Study(asked.clone()).to_string()))?;
    let name = study.reference();
    let mut fit = Fitter::new(budget, first_line("study brief", brief.delivery_id));
    fit.names_first = true;
    let mut question = Item::new(
        format!("{name}, asked by {}", study.record.fact.author),
        vec![name.clone(), study.record.fact.reference().to_string()],
    )
    .quoting(Quote {
        text: study.question.clone(),
        pull: shell_line([&name.to_string(), "read"]),
        ..Quote::default()
    });
    if let Some(shape) = &study.answer_shape {
        question.quotes.push(Quote {
            label: Some("what counts as an answer".into()),
            text: shape.clone(),
            pull: shell_line([&name.to_string(), "read"]),
            ..Quote::default()
        });
    }
    fit.section(
        "The question:",
        [question],
        "question",
        &shell_line(["REF", "read"]),
    );
    let pull = shell_line([&name.to_string(), "read", "--to", "FILE.md"]);
    // An open question is one wherever it was asked, so all are together.
    let part = |entry: &Entry| if entry.open { Part::Open } else { entry.part };
    for listed in Part::ALL {
        fit.section(
            &format!("{}:", listed.heading()),
            study
                .entries
                .iter()
                .filter(|entry| part(entry) == listed)
                .map(|entry| Record::new(&study, entry))
                .collect::<Vec<_>>(),
            listed.heading(),
            &pull,
        );
    }
    let command = shell_line([] as [&str; 0]);
    let closing = format!(
        "{}{} records, {} open questions, {} no longer standing. Continue it by writing into it; \
         a note about one of its records belongs to it too. \
         The whole study in reading order: `{command} {name} read --to FILE.md`\n\
         `{command} {name} note 'TEXT' --as question` (or claim, finding, decision)\n\
         `{command} annotation:ID note 'TEXT' --as finding --challenges annotation:ID@REVISION --evidence REF` (or --supports, --corrects, --derived-from)\n\
         `{command} import-lines - < FILE.jsonl` writes many at once; in it `line:N` links to the record of an earlier line\n\
         `{command} {name} note 'TEXT' --as finding --replies-to {name}` states an answer; `--replies-to annotation:ID@REVISION` answers a question",
        study
            .design()
            .map_or_else(String::new, |design| format!("Design: {design}. ")),
        study.entries.len(),
        study.count(|entry| entry.open),
        study.count(|entry| entry.standing != "stands"),
    );
    fit.finish(DeliveryEvent::SessionBrief, &closing)
}

/// A record of the study: at its shortest one line, so that a brief names
/// as many as it can before it says more about any.
struct Record {
    line: String,
    /// Its author, if another than the study's, and its relation, once there is room for more than how it stands.
    relation: Option<String>,
    standing: Option<String>,
    title: usize,
    text: String,
    reference: String,
}

/// Bytes of a record's first line in its shortest form.
const TITLE: usize = 60;

impl Record {
    fn new(study: &Study, entry: &Entry) -> Self {
        let fact = &entry.annotation.fact;
        let text = fact.text().unwrap_or_default().to_owned();
        let first = text
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .unwrap_or_default();
        let title = prefix(first, TITLE);
        let by = (fact.author != study.record.fact.author).then(|| format!("by {}", fact.author));
        let relation = match (by, study.relation(entry)) {
            (Some(by), Some(relation)) => Some(format!("{by} · {relation}")),
            (by, relation) => by.or(relation),
        };
        let indent = "  ".repeat(entry.depth.min(4));
        let more = if title.len() < first.len() { "…" } else { "" };
        Self {
            line: format!(
                "- {indent}[{}] {title}{more}  annotation:{}",
                fact.kind.as_str(),
                fact.root
            ),
            relation,
            standing: (entry.standing != "stands").then(|| entry.standing.clone()),
            title: if title.len() < first.len() {
                0
            } else {
                first.len()
            },
            reference: fact.reference().to_string(),
            text,
        }
    }
}

impl super::fit::Entry for Record {
    fn form(&mut self, level: usize) -> Result<Option<Shown>, StoreError> {
        let mut text = format!("{}\n", one_line(&self.line));
        let rest = self.text.trim_start();
        let only_title = rest.trim_end().len() == self.title;
        let said = if level == 0 {
            &self.standing
        } else {
            &self.relation
        };
        if let Some(said) = said {
            text.push_str(&format!("    {}\n", one_line(said)));
        }
        // The text follows whole or cut, starting after what the line said.
        let body = rest[self.title..].trim_start();
        let whole = if only_title || body.is_empty() {
            level > 0 || self.relation == self.standing
        } else if level < 2 {
            false
        } else {
            let part = prefix(body, 160 << (level - 2).min(40));
            text.push_str(&datamarked(part, "    "));
            let whole = part.len() == body.len();
            if !whole {
                text.push_str(&format!(
                    "    (all {} bytes: `{}`)\n",
                    self.text.len(),
                    shell_line([&self.reference.to_string(), "read"])
                ));
            }
            whole
        };
        Ok(Some(Shown {
            text,
            refs: vec![self.reference.clone()],
            whole,
            failed: false,
        }))
    }
}
