//! Plan an edit from the exact revisions carried in the working copy.
use super::*;
use polylogue_model::page::{OrderKey, order_suffix, slot_reference};
use std::collections::BTreeMap;

/// `edit` of a page with its working copy as the text: each block whose
/// text differs from the exact revision it was read at is revised with its
/// own text, in one request with one undo line. A block whose base is no
/// longer current is refused alone; generated regions are not checked in.
/// The comparison is with the bases the file names, so a retried request
/// prepares the same write.
pub(crate) fn check_in(
    text: &str,
    page: &RevisionReference,
    reader: &Reader<'_>,
    request: &str,
) -> Result<UserWrite, Failure> {
    use polylogue_model::markdown::{BlockBody, parse_working_copy};
    let copy = parse_working_copy(text).map_err(|error| Failure::bad_value(error.to_string()))?;
    let found = stored(reader, page)?
        .ok_or_else(|| Failure::not_found(format!("no page {}", printed(page))))?;
    let exact = |written: &str, what: &str| -> Result<RevisionReference, Failure> {
        match Reference::parse(written) {
            Ok(Reference::Annotation(revision) | Reference::Page(revision))
                if revision.revision.is_some() =>
            {
                Ok(revision)
            }
            _ => {
                let (root, revision) = written.split_once('@').ok_or_else(|| {
                    Failure::bad_value(format!("{what} {written:?} names no exact revision"))
                })?;
                Ok(RevisionReference::exact(
                    root.to_owned(),
                    revision.to_owned(),
                ))
            }
        }
    };
    let base_fact = |base: &RevisionReference| -> Result<_, Failure> {
        Ok(reader
            .annotation(base)?
            .ok_or_else(|| {
                Failure::not_found(format!(
                    "annotation:{}@{} is not stored",
                    base.root,
                    base.revision.as_deref().unwrap_or_default()
                ))
            })?
            .fact)
    };
    let record = exact(&copy.record, "the header's record")?;
    if record.root != found.root {
        return Err(Failure::conflict(format!(
            "the working copy is of {}, not {}",
            copy.record,
            printed(page)
        )));
    }
    let mut bases = Vec::new();
    let mut patches = Vec::new();
    let mut set = |base: RevisionReference, value: serde_json::Value, links| {
        bases.push(base);
        patches.push(AnnotationPatch {
            value: Change::Set(value),
            links,
            ..AnnotationPatch::default()
        });
    };
    let record_fact = base_fact(&record)?;
    let mut record_value = record_fact.value.clone().unwrap_or_default();
    if record_value["title"].as_str() != Some(copy.title.as_str()) {
        record_value["title"] = serde_json::Value::String(copy.title.clone());
        set(record, record_value, None);
    }
    let mut additions = Vec::new();
    let mut layout = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for block in &copy.blocks {
        let slot = block
            .slot
            .as_ref()
            .map(|name| -> Result<_, Failure> {
                let base = exact(name, "a slot")?;
                let row = reader
                    .annotation(&base)?
                    .ok_or_else(|| Failure::not_found(format!("missing slot {name}")))?;
                if !row.fact.links.iter().any(|l| {
                    l.role == LinkRole::SlotOf && l.reference == page_reference(&found.root)
                }) {
                    return Err(Failure::bad_value("the slot belongs to another page"));
                }
                if !seen.insert(base.root.clone()) {
                    return Err(Failure::bad_value("a slot occurs twice"));
                }
                let placed = PlacedSlot::new(row).map_err(|e| Failure::bad_value(e.to_string()))?;
                Ok((base, placed))
            })
            .transpose()?;
        if let BlockBody::Text {
            annotation, text, ..
        } = &block.body
        {
            let base = exact(annotation, "a text slot's annotation")?;
            let target = slot
                .as_ref()
                .and_then(|(_, slot)| slot.annotation.fact.about().next());
            if !matches!(target,Some(Reference::Annotation(r)) if r.root==base.root && (r.revision.is_none()||r.revision==base.revision))
            {
                return Err(Failure::bad_value("the text does not belong to this slot"));
            }
            let fact = base_fact(&base)?;
            let before = fact
                .text()
                .map(str::to_owned)
                .or_else(|| fact.value.as_ref().map(ToString::to_string))
                .unwrap_or_default();
            if before.trim_end() != text.trim_end() {
                set(
                    base,
                    super::super::annotate::edited_value(&fact, text)?,
                    None,
                );
            }
        }
        layout.push((slot, &block.body));
    }
    // A linear file cannot distinguish a section's final child from
    // a following root. Preserve the recorded tree when order is unchanged.
    let order = polylogue_model::page::reading_order(
        layout
            .iter()
            .filter_map(|(stored, _)| stored.as_ref().map(|(_, s)| s.clone()))
            .collect(),
    );
    let same_order = order.iter().map(PlacedSlot::root).eq(layout
        .iter()
        .filter_map(|(stored, _)| stored.as_ref().map(|(_, s)| s.root())));
    let suffix = order_suffix(request);
    let mut parent = None;
    let mut previous = BTreeMap::<Option<String>, OrderKey>::new();
    for (index, (stored, body)) in layout.iter().enumerate() {
        let heading = matches!(body, BlockBody::Heading { .. });
        if heading {
            parent = None;
        }
        if same_order && let Some((_, placed)) = stored {
            parent = match &placed.slot.parent {
                Some(Reference::Annotation(r)) => Some(r.root.clone()),
                _ => None,
            };
        }
        let left = previous.get(&parent);
        let original = stored.as_ref().map(|(_, s)| &s.slot);
        let wanted = parent.as_deref().map(slot_reference);
        let keep = original
            .filter(|s| s.parent == wanted && left.is_none_or(|before| before < &s.position));
        let position = if let Some(s) = keep {
            s.position.clone()
        } else {
            let next = layout[index + 1..]
                .iter()
                .take_while(|(_, b)| parent.is_none() || !matches!(b, BlockBody::Heading { .. }))
                .filter_map(|(slot, _)| slot.as_ref().map(|(_, s)| &s.slot))
                .find(|s| s.parent == wanted && left.is_none_or(|before| before < &s.position));
            OrderKey::between(left, next.map(|s| &s.position), suffix)
                .map_err(|e| Failure::bad_value(e.to_string()))?
        };
        previous.insert(parent.clone(), position.clone());
        if let Some((base, placed)) = stored {
            let mut revised = placed.slot.clone();
            revised.position = position;
            revised.parent = wanted;
            if let BlockBody::Heading { level, text } = body {
                if revised.heading.is_none() {
                    return Err(Failure::bad_value(
                        "only a heading slot can change its heading",
                    ));
                }
                revised.heading = Some(Heading {
                    text: text.clone(),
                    level: *level,
                });
                parent = Some(base.root.clone());
            }
            let links = if let BlockBody::Excerpt { text, .. } = body {
                narrowed_links(reader, placed, text)?
            } else {
                None
            };
            if revised != placed.slot || links.is_some() {
                set(
                    base.clone(),
                    serde_json::to_value(revised).map_err(Failure::internal)?,
                    links,
                );
            }
        } else {
            let item = new_item(body)?;
            // Any reference between statements implies a multi-statement
            // request. Single headings have no children referring to them.
            let first = write_id(request, additions.len() + 1, layout.len().max(item.count()));
            additions.extend(
                item.statements(&found.root, parent.as_deref(), &first, || position.clone()),
            );
            if heading {
                parent = Some(first);
            }
        }
    }
    if bases.is_empty() && additions.is_empty() {
        return Err(Failure::bad_request(
            "the working copy is unchanged; nothing to check in",
        ));
    }
    Ok(UserWrite::ReviseAnnotations {
        bases,
        patch: AnnotationPatch::default(),
        patches,
        additions,
    })
}

fn narrowed_links(
    reader: &Reader<'_>,
    placed: &PlacedSlot,
    text: &str,
) -> Result<Option<Vec<NewAnnotationLink>>, Failure> {
    let about = placed
        .annotation
        .fact
        .links
        .iter()
        .find(|link| link.role == LinkRole::About)
        .ok_or_else(|| Failure::bad_value("an excerpt needs a source"))?;
    let mut original = String::new();
    if reader
        .visit_reference_text(&about.reference, |piece| {
            original.push_str(piece);
            Ok(std::ops::ControlFlow::Continue(()))
        })?
        .is_none()
    {
        return Err(Failure::not_found("excerpt source unavailable"));
    }
    if about
        .seen_hash
        .is_some_and(|hash| hash != polylogue_model::BlobHash::of(original.as_bytes()))
    {
        return Err(Failure::conflict("excerpt source changed since placement"));
    }
    if original == text {
        return Ok(None);
    }
    let reference = narrow(&about.reference, &original, text)?;
    Ok(Some(
        placed
            .annotation
            .fact
            .links
            .iter()
            .filter(|l| l.role != LinkRole::Revises)
            .map(|link| NewAnnotationLink {
                role: link.role,
                reference: if link.role == LinkRole::About {
                    reference.clone()
                } else {
                    link.reference.clone()
                },
            })
            .collect(),
    ))
}

fn narrow(source: &Reference, original: &str, text: &str) -> Result<Reference, Failure> {
    use polylogue_model::SpanUnit;
    let (container, unit, offset) = match source {
        Reference::Span {
            container,
            unit,
            start,
            ..
        } => (container.clone(), *unit, *start),
        Reference::Message(_) | Reference::Block { .. } => {
            (Box::new(source.clone()), SpanUnit::CodePoints, 0)
        }
        _ => return Err(Failure::bad_value("expected a captured excerpt")),
    };
    let Some(start) = original.find(text).filter(|_| !text.is_empty()) else {
        return Err(Failure::bad_value("the edited quote is not in the excerpt"));
    };
    if original.rfind(text) != Some(start) {
        return Err(Failure::bad_value(
            "quote occurs more than once, keep more context",
        ));
    }
    let position = |s: &str| {
        offset
            + match unit {
                SpanUnit::Bytes => s.len(),
                SpanUnit::CodePoints => s.chars().count(),
                SpanUnit::Utf16 => s.encode_utf16().count(),
            } as u64
    };
    Ok(Reference::Span {
        container,
        unit,
        start: position(&original[..start]),
        end: position(&original[..start + text.len()]),
    })
}
fn new_item(body: &polylogue_model::markdown::BlockBody) -> Result<Items, Failure> {
    use polylogue_model::markdown::BlockBody;
    Ok(match body {
        BlockBody::Heading { level, text } => Items::Heading(Heading {
            text: text.clone(),
            level: *level,
        }),
        BlockBody::New { text } => Items::Note(NewAnnotation {
            kind: AnnotationKind::Note,
            key: None,
            value: Some(serde_json::Value::String(text.clone())),
            links: vec![],
            valid_until: None,
        }),
        _ => {
            return Err(Failure::bad_value(
                "generated and existing blocks need a slot",
            ));
        }
    })
}

/// File import uses the same typed steps, identity allocation and undo as
/// an editor submission or a batch of newly authored statements.
pub(crate) fn markdown_import(
    stem: &str,
    source: String,
    request: &str,
) -> Result<crate::protocol::line::Rows, Failure> {
    use crate::protocol::{
        line::{Rows, Step},
        steps::ImportLinesStep,
    };
    use polylogue_model::markdown::{self, BlockBody};
    if source.lines().next() == Some("---")
        && source
            .lines()
            .skip(1)
            .take_while(|line| *line != "---")
            .any(|line| line.starts_with("record:") || line.starts_with("page:"))
    {
        let copy =
            markdown::parse_working_copy(&source).map_err(|e| Failure::bad_value(e.to_string()))?;
        return Ok(Rows {
            selection: Some(format!("page:{}", copy.page)),
            steps: vec![Step::Edit(EditStep {
                text: Some(source),
                ..Default::default()
            })],
            ..Default::default()
        });
    }
    let name = markdown::page_name(stem);
    if !valid_page_name(&name) {
        return Err(Failure::bad_value("the file name needs a page name"));
    }
    let blocks = markdown::markdown_blocks(&markdown::wiki_links(&source));
    let items = blocks
        .iter()
        .map(|block| new_item(&block.body))
        .collect::<Result<Vec<_>, _>>()?;
    let count = 1 + items.iter().map(Items::count).sum::<usize>();
    let page = write_id(request, 1, count);
    let mut statements = vec![default_page(&name)];
    let mut parent = None;
    let mut last = None;
    for (block, item) in blocks.iter().zip(items) {
        let first = write_id(request, statements.len() + 1, count);
        let heading = matches!(block.body, BlockBody::Heading { .. });
        if heading {
            parent = None;
        }
        let position =
            polylogue_model::page::position_at_end(&[], None, last.as_ref(), order_suffix(request));
        statements.extend(item.statements(&page, parent.as_deref(), &first, || position.clone()));
        last = Some(position);
        if heading {
            parent = Some(first);
        }
    }
    let mut lines = String::new();
    for statement in statements {
        polylogue_store::annotations::check_statement(&statement)?;
        lines.push_str(&serde_json::to_string(&statement).map_err(Failure::internal)?);
        lines.push('\n');
    }
    Ok(Rows {
        steps: vec![Step::ImportLines(ImportLinesStep { lines })],
        ..Default::default()
    })
}
#[cfg(test)]
mod tests;
