//! Captured prose can declare annotations. No captured line is an action.
use crate::{
    Author, BlobHash, Block, Message, PromptKind, Reference, Role, WrittenBy,
    annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink, values},
    markdown::{MarkerLine, marker_lines},
    page::{Append, Destination, Display, Items},
};
use serde_json::json;
use std::collections::BTreeMap;

pub struct Marker {
    pub id: String,
    pub author: Author,
    pub block: usize,
    pub offset: usize,
    pub body: Result<MarkerBody, String>,
}

pub enum MarkerBody {
    Annotation(NewAnnotation),
    Page(Append),
}

pub fn extract(message: &Message) -> Vec<Marker> {
    let author = match WrittenBy::of(message) {
        WrittenBy::Human if message.prompt_kind == Some(PromptKind::Prose) => Author::Operator,
        WrittenBy::Model if message.role == Role::Assistant => {
            Author::Agent(Some(message.session.clone()))
        }
        // A delegated task can be written by a different model. Do not
        // attribute that text to the receiving session.
        WrittenBy::Model => Author::Agent(None),
        _ => return Vec::new(),
    };
    let mut markers = Vec::new();
    let mut seen = BTreeMap::<BlobHash, usize>::new();
    for (block, part) in message.blocks.iter().enumerate() {
        let Block::Text { text } = part else { continue };
        for line in marker_lines(text) {
            if !line.head.starts_with("::") {
                continue;
            }
            let hash = BlobHash::of(line.head.as_bytes());
            let n = seen.entry(hash).or_default();
            let id =
                BlobHash::of(format!("markup\0{}\0{hash}\0{n}", message.id).as_bytes()).to_string();
            *n += 1;
            markers.push(Marker {
                id,
                author: author.clone(),
                block,
                offset: line.offset,
                body: parse(line, message),
            });
        }
    }
    markers
}

type Arguments<'a> = Vec<(&'a str, String)>;
fn arguments(mut input: &str) -> Result<(Arguments<'_>, &str), String> {
    let mut fields = Vec::new();
    if let Some(args) = input.strip_prefix('(') {
        input = args;
        loop {
            input = input.trim_start();
            if let Some(rest) = input.strip_prefix(')') {
                return Ok((fields, rest));
            }
            let mut quoted = false;
            let mut escaped = false;
            let mut equals = None;
            let mut end = None;
            for (i, c) in input.char_indices() {
                if escaped {
                    escaped = false;
                    continue;
                }
                match c {
                    '\\' if quoted => escaped = true,
                    '"' => quoted = !quoted,
                    ',' | ')' if !quoted => {
                        end = Some(i);
                        break;
                    }
                    '=' if !quoted && equals.is_none() => equals = Some(i),
                    _ => {}
                }
            }
            let end = end.ok_or("unterminated marker arguments")?;
            let (key, value) = match equals {
                Some(i) => (input[..i].trim(), input[i + 1..end].trim()),
                None if fields.is_empty() => ("key", input[..end].trim()),
                None => return Err("only the first marker argument may be unnamed".into()),
            };
            let value = if value.starts_with('"') {
                serde_json::from_str::<String>(value).map_err(|error| error.to_string())?
            } else {
                value.to_owned()
            };
            if value.is_empty() {
                return Err(format!("empty {key} argument"));
            }
            fields.push((key, value));
            input = &input[end..];
            if let Some(rest) = input.strip_prefix(',') {
                input = rest;
            }
        }
    }
    Ok((fields, input))
}

fn parse(line: MarkerLine<'_>, message: &Message) -> Result<MarkerBody, String> {
    let text = &line.head[2..];
    let end = text.find(['(', ':']).unwrap_or(text.len());
    let name = &text[..end];
    let (fields, tail) = arguments(&text[end..])?;
    let mut body = if tail.is_empty() {
        String::new()
    } else {
        tail.strip_prefix(": ")
            .ok_or("expected ': ' before marker body")?
            .to_owned()
    };
    if !line.continuation.is_empty() {
        if !body.is_empty() {
            body.push('\n');
        }
        body.push_str(&line.continuation);
    }
    let mut args = BTreeMap::new();
    let origin = Reference::Message(message.id.clone());
    let mut links = vec![NewAnnotationLink {
        role: LinkRole::Origin,
        reference: origin.clone(),
    }];
    for (key, value) in fields {
        if let Some(role) = LinkRole::from_name(key).filter(|role| {
            role.is_relation()
                || matches!(
                    role,
                    LinkRole::About | LinkRole::Evidence | LinkRole::Scope | LinkRole::DerivedFrom
                )
        }) {
            links.push(NewAnnotationLink {
                role,
                reference: Reference::parse(&value).map_err(|e| e.to_string())?,
            });
        } else if args.insert(key, value).is_some() {
            return Err(format!("duplicate {key} argument"));
        }
    }
    let page = args.remove("page");
    let section = args.remove("section");
    let items = match name {
        "heading" if links.len() == 1 => {
            let level = args
                .remove("level")
                .map(|n| n.parse::<u8>())
                .transpose()
                .map_err(|e| e.to_string())?
                .unwrap_or(2);
            if !(1..=6).contains(&level) || body.is_empty() {
                return Err("a heading needs text and a level from 1 to 6".into());
            }
            Items::Heading(values::Heading { text: body, level })
        }
        "slot" if links.len() == 1 => Items::Rows(
            vec![(Reference::parse(&body).map_err(|e| e.to_string())?, None)],
            Display::default(),
        ),
        _ => {
            use AnnotationKind::*;
            let kind = AnnotationKind::from_name(name)
                .filter(|kind| {
                    matches!(
                        kind,
                        Note | Tag
                            | Highlight
                            | Title
                            | Outcome
                            | Claim
                            | Finding
                            | Decision
                            | Lesson
                            | Question
                            | Goal
                            | Problem
                            | Handoff
                            | Correction
                            | Forecast
                            | Value
                    )
                })
                .ok_or_else(|| format!("unsupported marker {name}"))?;
            let mut key = args.remove("key");
            if kind == Highlight
                && let Some(span) = args.remove("span")
            {
                links.push(NewAnnotationLink {
                    role: LinkRole::About,
                    reference: Reference::parse(&span).map_err(|e| e.to_string())?,
                });
            }
            if !links.iter().any(|link| link.role == LinkRole::About) {
                links.push(NewAnnotationLink {
                    role: LinkRole::About,
                    reference: if matches!(kind, Title | Outcome) {
                        Reference::Session(message.session.clone())
                    } else {
                        origin
                    },
                });
            }
            let value = match kind {
                Tag | Highlight if body.is_empty() => None,
                Tag => Some(json!({"value":body})),
                Forecast => Some(serde_json::from_str(&body).map_err(|e| e.to_string())?),
                AnnotationKind::Value => {
                    let field = args.remove("field").ok_or("missing field argument")?;
                    key = Some(field);
                    for (argument, role) in
                        [("about", LinkRole::About), ("evidence", LinkRole::Evidence)]
                    {
                        if let Some(target) = args.remove(argument) {
                            links.retain(|link| link.role != role);
                            links.push(NewAnnotationLink {
                                role,
                                reference: Reference::parse(&target).map_err(|e| e.to_string())?,
                            });
                        }
                    }
                    Some(match body.strip_prefix('?') {
                        Some(reason) => json!({"abstain":reason.trim()}),
                        None => json!({"value":body}),
                    })
                }
                _ => Some(serde_json::Value::String(body)),
            };
            let note = NewAnnotation {
                kind,
                key,
                value,
                valid_until: None,
                links,
            };
            values::decode(kind, note.key.as_deref(), note.value.as_ref())
                .map_err(|e| e.to_string())?;
            Items::Note(note)
        }
    };
    if let Some(key) = args.keys().next() {
        return Err(format!("unknown marker argument {key}"));
    }
    if let Some(name) = page {
        if !values::valid_page_name(&name) {
            return Err("invalid page name".into());
        }
        return Ok(MarkerBody::Page(Append {
            origin: Some(message.id.clone()),
            destination: Destination::Ensure(name),
            section,
            items,
        }));
    }
    if section.is_none()
        && let Items::Note(note) = items
    {
        return Ok(MarkerBody::Annotation(note));
    }
    Err("a page placement needs a valid page name".into())
}

#[cfg(test)]
mod tests;
