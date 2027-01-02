//! A blind reading and its judgment derive the same labels from the
//! immutable order of a saved population. Never derive them from live rows.
use super::{LineSubject, Selection, StepDone, presentation};
use crate::{
    daemon::{Failure, handler::Call},
    protocol::steps::{JudgeStep, ReadStep},
};
use polylogue_model::{
    BlobHash, Block, BlockKind, Message, MessageId, Reference,
    annotation::{
        AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink,
        values::{BlindComparison, Verdict},
    },
    read::{
        Figure, HeaderKind, ItemKind, ReadHeader, ReadItem, SelectionKey, Source, ValueState, View,
    },
};
use std::collections::{BTreeMap, BTreeSet};

const HIDDEN: &[&str] = &[
    "reference",
    "origin",
    "model",
    "harness",
    "author",
    "cost",
    "tokens",
    "time",
    "duration",
    "cwd",
    "judgments",
    "tool_name",
];
struct Column {
    label: String,
    reference: Reference,
}
fn population(selection: &Selection, seed: Option<u64>) -> Result<Vec<Column>, Failure> {
    let references = selection.references()?;
    if references.len() < 2 || references.iter().collect::<BTreeSet<_>>().len() != references.len()
    {
        return Err(Failure::bad_request(
            "compare needs at least two distinct rows, without duplicates",
        ));
    }
    let mut order: Vec<_> = (0..references.len()).collect();
    if let Some(seed) = seed {
        order.sort_by_cached_key(|i| {
            *blake3::hash(format!("blind:{seed}:{i}").as_bytes()).as_bytes()
        });
    }
    Ok(order
        .into_iter()
        .enumerate()
        .map(|(n, i)| Column {
            label: if seed.is_none() {
                references[i].to_string()
            } else if references.len() == 2 {
                ["A", "B"][n].into()
            } else {
                (n + 1).to_string()
            },
            reference: references[i].clone(),
        })
        .collect())
}
pub(super) fn judgment(step: &JudgeStep, selection: &Selection) -> Result<NewAnnotation, Failure> {
    let key = step
        .on
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| Failure::bad_value("a comparison needs --on DIMENSION"))?;
    let columns = population(selection, step.seed)?;
    let resolve = |name: &str| -> Result<Reference, Failure> {
        let column = if step.seed.is_some() {
            columns.iter().find(|c| c.label == name)
        } else {
            columns.iter().find(|c| c.label == name).or_else(|| {
                name.trim_start_matches('@')
                    .parse::<usize>()
                    .ok()?
                    .checked_sub(1)
                    .and_then(|i| columns.get(i))
            })
        };
        column
            .map(|c| c.reference.clone())
            .ok_or_else(|| Failure::bad_value("choose a displayed row"))
    };
    let verdict = match step.verdict.as_str() {
        "tie" => Verdict::Tie,
        "abstain" => Verdict::Abstain,
        "incomparable" => Verdict::Incomparable,
        "insufficient-evidence" => Verdict::InsufficientEvidence,
        text if text.contains('>') => {
            Verdict::Ranking(text.split('>').map(resolve).collect::<Result<_, _>>()?)
        }
        one => Verdict::Prefer(resolve(one)?),
    };
    let mut value = serde_json::json!({"verdict":verdict});
    if let Some(reason) = &step.reason {
        value["reason"] = reason.clone().into();
    }
    if let (Some(seed), LineSubject::Reference(result)) = (step.seed, &selection.given) {
        let blind = BlindComparison {
            result: result.clone(),
            seed,
            labels: columns
                .iter()
                .map(|c| (c.label.clone(), c.reference.clone()))
                .collect(),
            hidden: HIDDEN.iter().map(|s| s.to_string()).collect(),
        };
        value["blind"] = serde_json::to_value(blind).map_err(Failure::internal)?;
    }
    Ok(NewAnnotation {
        kind: AnnotationKind::Comparison,
        key: Some(key.into()),
        value: Some(value),
        links: columns
            .into_iter()
            .map(|c| NewAnnotationLink {
                role: LinkRole::About,
                reference: c.reference,
            })
            .collect(),
        valid_until: None,
    })
}

// Keep only identities and prompt digests during alignment. Fetch the
// answer bodies when the pager asks for their turn.
struct Turn {
    prompt: Option<MessageId>,
    answers: BTreeMap<usize, Vec<MessageId>>,
}

fn body(message: &Message) -> String {
    message
        .blocks
        .iter()
        .filter_map(|b| match b {
            Block::Text { text } => Some(text.clone()),
            Block::ToolCall { action, .. } => Some(format!("[{}]", action.as_str())),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn load(reader: &polylogue_store::Reader<'_>, id: &MessageId) -> Result<Message, Failure> {
    Ok(reader
        .message_with_block_selection(id)?
        .ok_or_else(|| Failure::not_found("comparison message unavailable"))?
        .0)
}

fn aligned(reader: &polylogue_store::Reader<'_>, columns: &[Column]) -> Result<Vec<Turn>, Failure> {
    use std::ops::ControlFlow;
    let mut turns: Vec<Turn> = Vec::new();
    let mut indices = BTreeMap::new();
    for (column, c) in columns.iter().enumerate() {
        let mut occurrences = BTreeMap::new();
        let mut current = None;
        let mut collect = |message: Message| {
            let prompt = polylogue_model::is_prompt(message.role, message.prompt_kind);
            if !prompt && message.role != polylogue_model::Role::Assistant {
                return ControlFlow::Continue(());
            }
            if prompt || current.is_none() {
                let key = prompt.then(|| BlobHash::of(body(&message).as_bytes()));
                let n = occurrences.entry(key).or_insert(0usize);
                let index = *indices.entry((key, *n)).or_insert_with(|| {
                    turns.push(Turn {
                        prompt: prompt.then(|| message.id.clone()),
                        answers: BTreeMap::new(),
                    });
                    turns.len() - 1
                });
                *n += 1;
                current = Some(index);
            }
            if !prompt {
                turns[current.expect("message opens a turn")]
                    .answers
                    .entry(column)
                    .or_default()
                    .push(message.id);
            }
            ControlFlow::Continue(())
        };
        match &c.reference {
            Reference::Session(id) => {
                // Only prompts supply alignment keys. Keep response IDs in
                // order, but read their bodies only for the rendered turns.
                let messages = reader.select_messages(id, true)?;
                messages.require_complete()?;
                messages
                    .for_blocks(&[BlockKind::Text, BlockKind::ToolCall], true)
                    .visit(0, collect)?;
            }
            Reference::Message(id) => {
                collect(load(reader, id)?)
                    .continue_value()
                    .expect("collect visits every message");
            }
            _ => return Err(Failure::bad_request("compare selects messages or sessions")),
        }
    }
    Ok(turns)
}

pub(super) fn read(
    mut step: ReadStep,
    selection: &Selection,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    if let Some(align) = step.options.align.as_deref()
        && align != "prompt"
    {
        return Err(crate::protocol::not_built(
            &format!("compare --align {align}"),
            "reading.md#compare-and-blind",
        )
        .into());
    }
    let context = call.context()?;
    let seed = step.options.blind.then(|| {
        *step
            .options
            .seed
            .get_or_insert_with(|| context.invocation().at.unix_ms().unsigned_abs())
    });
    let columns = population(selection, seed)?;
    let reader = call.reader()?;
    let mut request = match &selection.given {
        LineSubject::Reference(reference @ Reference::Result { row: None, .. }) => {
            super::read::request_for(step, reference.to_string())?
        }
        _ => super::read::request(step, selection)?,
    };
    let address = request.target.clone();
    let turns = aligned(&reader, &columns)?;
    let mut figures = Vec::new();
    if let Some(seed) = seed {
        for (name, value) in [
            ("seed", serde_json::json!(seed)),
            ("hidden", serde_json::json!(HIDDEN)),
            (
                "judge",
                serde_json::json!(polylogue_render::commands::shell_line([
                    &address.to_string(),
                    "judge",
                    &columns[0].label,
                    "--on",
                    "correctness",
                    "--seed",
                    &seed.to_string()
                ])),
            ),
        ] {
            figures.push(Figure {
                name: name.into(),
                value: ValueState::known(value),
                unit: None,
            });
        }
    }
    let identity =
        polylogue_model::query_objects::FixedReadPopulation::identity(selection.references()?)
            .map_err(Failure::internal)?;
    let listing = presentation::Listing {
        header: ReadHeader {
            target: address.clone(),
            view: View::Compare,
            title: ValueState::known("Comparison by prompt".into()),
            kind: HeaderKind::Record {
                record_type: "comparison".into(),
            },
            figures,
            zone: None,
            snapshot: None,
            options: None,
        },
        selection: SelectionKey::Fixed {
            identity: BlobHash(identity.0),
        },
        count: turns.len(),
        notes: Vec::new(),
        address: address.clone(),
        version: None,
    };
    let page = presentation::render(&request, &reader, &context, listing, |n, _| {
        let turn = &turns[n];
        let mut cells = Vec::with_capacity(columns.len());
        for (index, column) in columns.iter().enumerate() {
            let mut parts = Vec::new();
            for id in turn.answers.get(&index).into_iter().flatten() {
                let text = body(&load(&reader, id)?);
                if !text.is_empty() {
                    parts.push(text);
                }
            }
            cells.push(polylogue_model::read::ComparedAnswer {
                label: column.label.clone(),
                answer: (!parts.is_empty()).then(|| parts.join("\n\n")),
            });
        }
        Ok(ReadItem {
            source: Source::record(address.clone()),
            kind: ItemKind::Comparison {
                prompt: turn
                    .prompt
                    .as_ref()
                    .map(|id| load(&reader, id).map(|message| body(&message)))
                    .transpose()?,
                columns: cells,
            },
        })
    });
    super::read::restarting(page, &mut request, &context)
}
