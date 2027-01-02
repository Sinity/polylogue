//! Read-only routes beside the exact content query. The two previews share
//! its reader and clock, never its population, cursor or recorded run.
use super::*;
use crate::daemon::query::{self, QueryRequest};
use crate::protocol::line::{Discovery, Match};

/// A saved name wins before any interpretation as search text. Only a
/// single unquoted word changes ranking. Phrases and adjacent terms can
/// suggest other routes, but keep the caller's exact query and population.
pub(super) enum Intent {
    Direct,
    Saved(String),
    Fused(String),
    Literal(String),
}

impl Intent {
    pub(super) fn query(&self) -> Option<String> {
        match self {
            Self::Saved(name) => Some(format!("query:{name}")),
            Self::Fused(word) => Some(format!(
                "sessions where {word} | fuse (sessions where {word} | sort by last_active desc, id desc)"
            )),
            Self::Direct | Self::Literal(_) => None,
        }
    }

    pub(super) fn saved(self) -> Option<String> {
        match self {
            Self::Saved(name) => Some(name),
            _ => None,
        }
    }

    pub(super) fn describe(&self, mut answer: LineAnswer) -> LineAnswer {
        if matches!(self, Self::Fused(_))
            && let LineAnswer::Listing(listing) = &mut answer
            && let crate::protocol::query::Answer::Rows(page) = listing.as_mut()
        {
            page.notes
                .push("ranked by reciprocal rank fusion of relevance and recency".into());
        }
        answer
    }

    pub(super) fn preview(&self, rows: &Rows, call: &Call<'_>) -> Option<&str> {
        match self {
            Self::Fused(text) | Self::Literal(text) if previews(rows, call) => Some(text),
            _ => None,
        }
    }
}

fn previews(rows: &Rows, call: &Call<'_>) -> bool {
    matches!(
        call.caller.channel(),
        Channel::Cli | Channel::Mcp | Channel::Web
    ) && call
        .invocation
        .accepted_request()
        .is_some_and(|request| request.format == command_surface::Format::Text)
        && call.cursor.is_none()
        && rows.steps.is_empty()
        && !rows.all
        && !rows.dry_run
        && !rows.explain
        && !rows.why
        && (rows.fields.is_empty()
            || (call.caller.channel() == Channel::Web && rows.fields == crate::web::SEARCH_FIELDS))
        && rows.wait.is_none()
        && rows.picked.is_none()
        && rows.page_size.is_none()
}

pub(super) fn interpret(text: &str, rows: &Rows, call: &Call<'_>) -> Result<Intent, Failure> {
    let word = text.trim();
    if let Some(intent) = saved_word(word, |name| Ok(call.reader()?.saved_query_named(name)?))? {
        return Ok(intent);
    }
    if word.contains(char::is_whitespace) && !previews(rows, call) {
        return Ok(Intent::Direct);
    }
    Ok(words(word).unwrap_or(Intent::Direct))
}

fn words(text: &str) -> Option<Intent> {
    use polylogue_query::ast::{ConditionKind, Source, TextMode};
    if text.is_empty()
        || polylogue_query::defaults::id_shaped(text)
        || polylogue_query::catalog::REFERENCE_WORDS.contains(&text)
    {
        return None;
    }
    let parsed = polylogue_query::parse(text).ok()?;
    let Source::Unit {
        implicit: true,
        condition: Some(condition),
        ..
    } = parsed.source
    else {
        return None;
    };
    if !parsed.transforms.is_empty() || !parsed.attach.is_empty() {
        return None;
    }
    if let ConditionKind::Text {
        text: part,
        mode: TextMode::Word,
    } = &condition.kind
        && part == text
        && !text.contains(char::is_whitespace)
    {
        return Some(Intent::Fused(text.to_owned()));
    }
    if let ConditionKind::Text {
        text: part,
        mode: TextMode::Phrase,
    } = &condition.kind
    {
        return (!part.is_empty()).then(|| Intent::Literal(part.clone()));
    }
    let mut pending = vec![&condition];
    while let Some(term) = pending.pop() {
        match &term.kind {
            ConditionKind::And { conditions } => {
                // Implicit adjacent terms and explicit AND have the same AST.
                // The parser may leave grouping parentheses outside a term's
                // span. Retain them in the literal title, but never accept
                // an explicit conjunction as part of a plain search.
                if conditions.windows(2).any(|pair| {
                    text.get(pair[0].span.end..pair[1].span.start)
                        .is_none_or(|between| {
                            between
                                .chars()
                                .any(|c| !c.is_whitespace() && !matches!(c, '(' | ')'))
                        })
                }) {
                    return None;
                }
                pending.extend(conditions);
            }
            ConditionKind::Text {
                mode: TextMode::Word,
                ..
            } => {}
            _ => return None,
        }
    }
    Some(Intent::Literal(text.to_owned()))
}

/// Use the query language's title and active annotation relations, including
/// their normal visibility and revision rules. More hits remain available via
/// the explicit relation, never as an extra page of the content query.
pub(super) fn find(
    reader: &polylogue_store::Reader<'_>,
    context: &Arc<Context>,
    text: &str,
    limit: &ReadLimit,
    extra: &mut Discovery,
) -> Result<Option<Instant>, Failure> {
    let literal = polylogue_query::quoted(text);
    for (name, query, fields, hits) in [
        (
            "titles",
            format!("sessions where physical:true title = {literal}"),
            ["id", "title", "project", "last_active"],
            &mut extra.titles,
        ),
        (
            "annotations",
            format!("annotations where value:{literal}"),
            ["reference", "kind", "about", "value"],
            &mut extra.authored,
        ),
    ] {
        let fields = fields.map(str::to_owned);
        let read = || {
            query::candidate_page(
                reader,
                QueryRequest {
                    fields: &fields,
                    page_size: Some(6),
                    ..QueryRequest::new(&query, Arc::clone(context))
                },
            )
        };
        // Each preview gets at most a third of the remaining first-page
        // budget. Under a caller deadline reserve most of it for content.
        let now = Instant::now();
        let budget = limit
            .optional_until()
            .map(|end| end.saturating_duration_since(now) / 3);
        let deadline = limit.remaining().map(|left| left / 8);
        let found = match budget.into_iter().chain(deadline).min() {
            Some(left) if left.is_zero() => None,
            Some(left) => limit.until(now + left, read)?,
            None => Some(read()?),
        };
        let Some(found) = found else {
            extra.missing.push(format!("{name} timed out"));
            continue;
        };
        let crate::protocol::query::Answer::Rows(rows) = found.value else {
            return Err(Failure::internal("discovery needs a row listing"));
        };
        if rows.next.is_some() {
            extra.more.push(query);
        }
        extra.missing.extend(rows.incomplete);
        let Some(refs) = rows.references.filter(|refs| refs.len() == rows.rows.len()) else {
            if !rows.rows.is_empty() {
                extra.missing.push(format!("{name} lack stable references"));
            }
            continue;
        };
        for (row, reference) in rows.rows.iter().zip(refs) {
            let field = |key: &str| row.get(key).and_then(serde_json::Value::as_str);
            let mut label = field("title")
                .or_else(|| field("kind"))
                .unwrap_or_default()
                .to_owned();
            for detail in [field("project"), field("last_active")]
                .into_iter()
                .flatten()
            {
                label.push_str(" · ");
                label.push_str(detail);
            }
            if let Some(value) = row
                .get("value")
                .and_then(polylogue_model::annotation::values::text)
            {
                label.push_str(" · ");
                label.push_str(&passage(value, text));
            }
            hits.push(Match {
                reference,
                label,
                about: field("about").map(str::to_owned),
            });
        }
    }
    Ok(if extra.titles.is_empty() && extra.authored.is_empty() {
        None
    } else {
        limit
            .remaining()
            .map(|left| Instant::now() + left - answers::answer_reserve(left))
    })
}

/// Keep a short passage around the matching words, even in a long decision.
/// Only the visible text projected by the annotation relation reaches here.
fn passage(value: &str, text: &str) -> String {
    let at = value
        .to_ascii_lowercase()
        .find(&text.to_ascii_lowercase())
        .unwrap_or_default();
    let start = value[..at]
        .char_indices()
        .rev()
        .nth(47)
        .map_or(0, |(at, _)| at);
    let end = value[at..]
        .char_indices()
        .nth(112)
        .map_or(value.len(), |(n, _)| at + n);
    format!(
        "{}{}{}",
        if start == 0 { "" } else { "…" },
        &value[start..end],
        if end == value.len() { "" } else { "…" }
    )
}

pub(super) fn finish(
    mut extra: Discovery,
    content: Result<Answer<LineAnswer>, Failure>,
) -> Result<Answer<LineAnswer>, Failure> {
    let matches = !extra.titles.is_empty() || !extra.authored.is_empty();
    if !matches && extra.missing.is_empty() {
        return content;
    }
    let mut answer = match content {
        Err(error) if matches && error.is(Code::DeadlineExceeded) => {
            extra.missing.push("content search timed out".into());
            let missing = extra.missing.clone();
            return Ok(Answer::degraded(
                LineAnswer::Discovery(Box::new(extra)),
                missing,
            ));
        }
        other => other?,
    };
    let missing = extra.missing.clone();
    answer = answer.map(|line| match line {
        LineAnswer::Listing(listing) => {
            extra.content = Some(listing);
            LineAnswer::Discovery(Box::new(extra))
        }
        other => other,
    });
    answer.outcome = match answer.outcome {
        Outcome::Empty(value) | Outcome::Ok(value) if !missing.is_empty() => {
            Outcome::Degraded { value, missing }
        }
        Outcome::Empty(value) if matches => Outcome::Ok(value),
        Outcome::Degraded {
            value,
            missing: mut gaps,
        } => {
            gaps.extend(missing);
            Outcome::Degraded {
                value,
                missing: gaps,
            }
        }
        other => other,
    };
    Ok(answer)
}
