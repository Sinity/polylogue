//! Retry from the committed page. Fresh slot markers keep a paragraph
//! inserted on the first attempt from being submitted as new a second time.
use super::*;
use polylogue_model::markdown::{WorkingCopy, parse_working_copy, print_working_copy};

fn root(id: &str) -> &str {
    let bare = id
        .strip_prefix("annotation:")
        .or_else(|| id.strip_prefix("page:"))
        .unwrap_or(id);
    bare.split_once('@').map_or(bare, |(r, _)| r)
}

fn slot(block: &Block) -> Option<&str> {
    block.slot.as_deref().map(root)
}

pub(super) fn reopen(
    daemon: &crate::client::Address,
    read: &RunnableRequest,
    original: &mut WorkingCopy,
    edited: &str,
    refused: Option<&[StaleBase]>,
) -> Result<String, String> {
    let proposed = parse_working_copy(edited).map_err(|e| e.to_string())?;
    let mut request = read.clone();
    request.request_id = polylogue_store::user_writes::new_request_id();
    let line = exchange(daemon, &request)?;
    let StepOutcome::Done {
        reply: StepAnswer::Read(page),
        ..
    } = outcome(&line)?
    else {
        return Err("cannot reopen page".into());
    };
    if page.document.footer.next.is_some() {
        return Err("cannot retry from an incomplete page".into());
    }
    let mut fresh = parse_working_copy(&crate::cli::print::read(page, command_surface::Via::Cli))
        .map_err(|e| e.to_string())?;
    let base = fresh.clone();
    let retry = |name: &str| {
        refused.is_none_or(|issues| issues.iter().any(|r| root(&r.reference) == root(name)))
    };
    let mut reasons = Vec::new();
    if proposed.title != original.title && retry(&proposed.record) {
        reasons.push("title".to_owned());
        fresh.title = proposed.title.clone();
    }
    for (index, block) in proposed.blocks.iter().enumerate() {
        let Some(id) = slot(block) else { continue };
        let Some(old) = original.blocks.iter().find(|b| slot(b) == Some(id)) else {
            continue;
        };
        let body_change = match (&old.body, &block.body) {
            (
                BlockBody::Text { text: before, .. },
                BlockBody::Text {
                    annotation, text, ..
                },
            ) => before != text && retry(annotation),
            _ => old.body != block.body && retry(id),
        };
        let move_slot = retry(id)
            && original
                .blocks
                .iter()
                .filter_map(slot)
                .ne(proposed.blocks.iter().filter_map(slot))
            && (refused.is_some()
                || original.blocks.iter().position(|b| slot(b) == Some(id)) != Some(index));
        if !body_change && !move_slot {
            continue;
        }
        let i = fresh
            .blocks
            .iter()
            .position(|b| slot(b) == Some(id))
            .ok_or_else(|| format!("slot {id} no longer exists"))?;
        if body_change {
            match (&mut fresh.blocks[i].body, &block.body) {
                (
                    BlockBody::Text {
                        annotation: now,
                        text,
                        ..
                    },
                    BlockBody::Text {
                        annotation: then,
                        text: proposal,
                        ..
                    },
                ) if root(now) == root(then) => *text = proposal.clone(),
                (
                    BlockBody::Heading { level, text },
                    BlockBody::Heading {
                        level: new,
                        text: proposal,
                    },
                ) => {
                    *level = *new;
                    *text = proposal.clone();
                }
                (BlockBody::Excerpt { text, .. }, BlockBody::Excerpt { text: proposal, .. }) => {
                    *text = proposal.clone()
                }
                _ => return Err(format!("slot {id} changed its target")),
            }
        }
        if move_slot {
            let moved = fresh.blocks.remove(i);
            let next = proposed.blocks[index + 1..]
                .iter()
                .filter_map(slot)
                .find_map(|other| fresh.blocks.iter().position(|b| slot(b) == Some(other)));
            fresh
                .blocks
                .insert(next.unwrap_or(fresh.blocks.len()), moved);
        }
        reasons.push(format!("slot {id}"));
    }
    *original = base;
    let mut output = print_working_copy(&fresh);
    output.insert_str(
        4,
        &format!(
            "# refused because the base changed: {}. Review before saving.\n",
            reasons.join(", ")
        ),
    );
    Ok(output)
}
