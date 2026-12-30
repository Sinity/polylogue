//! What a case says a reader is shown, and the first place where an archive
//! shows something else. Every value comes through the public reader.

use crate::{ClaudeHome, authored};
use polylogue_model::{Block, Message, SessionId};
use polylogue_store::measure::Selection;
use serde::Deserialize;
use std::fmt::Display;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Facts {
    /// Every session with a transcript, by ID.
    pub sessions: Stated<Vec<String>>,
    /// Every session known only from events that name it, by ID.
    #[serde(default)]
    pub waiting: Stated<Vec<String>>,
    #[serde(default)]
    pub session: Vec<SessionFacts>,
    /// The notes as `ABOUT: TEXT`, in the order they were written.
    pub notes: Option<Stated<Vec<String>>>,
    pub claims: Option<Stated<Vec<String>>>,
    pub translations: Option<Stated<Vec<String>>>,
    /// The briefs sent as `SESSION: TEXT`, in the order they were sent.
    pub briefs: Option<Stated<Vec<String>>>,
    #[serde(default)]
    pub counts: CountFacts,
    #[serde(default)]
    pub usage: UsageFacts,
}

/// One session. A fact left out is not checked.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionFacts {
    pub id: String,
    pub title: Option<Stated<String>>,
    /// The texts of its own messages, in order.
    pub texts: Option<Stated<Vec<String>>>,
    /// The texts with the history it copied from other sessions.
    pub with_parents: Option<Stated<Vec<String>>>,
    /// What its own messages hold, block by block, in order ([`held`]).
    pub holds: Option<Stated<Vec<String>>>,
    /// How its shown calls ended, in order: `TOOL: OUTCOME`, then what is
    /// known of the reason, the exit code, the duration and the directory.
    pub calls: Option<Stated<Vec<String>>>,
    /// The kinds of its events, in order. A repeated event is there twice.
    pub events: Option<Stated<Vec<String>>>,
    /// Native hook IDs, with multiplicity. Tied hooks need no order by ID.
    pub hook_ids: Option<Stated<Vec<String>>>,
    /// Message, zero-based block and slot, and digest of each available body.
    pub attachments: Option<Stated<Vec<String>>>,
    /// How many responses its own usage sums.
    pub responses: Option<Stated<i64>>,
}

/// What `measure usage` sums over every session. A figure left out is not
/// checked.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UsageFacts {
    pub responses: Option<Stated<i64>>,
    pub input_tokens: Option<Stated<i64>>,
    pub output_tokens: Option<Stated<i64>>,
    /// The API-equivalent cost in nano-USD.
    pub api_cost_nusd: Option<Stated<i64>>,
}

/// Exact numbers of rows. A count left out is not checked.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CountFacts {
    pub messages: Option<Stated<i64>>,
    pub tool_calls: Option<Stated<i64>>,
    pub events: Option<Stated<i64>>,
}

/// A value with where the case file states it.
#[derive(Debug, Deserialize)]
#[serde(transparent)]
pub struct Stated<T>(toml::Spanned<T>);

impl<T: Default> Default for Stated<T> {
    fn default() -> Self {
        Stated(toml::Spanned::new(0..0, T::default()))
    }
}

/// A fact the archive does not show.
#[derive(Debug)]
pub struct Difference {
    line: usize,
    what: String,
}

impl Display for Difference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.line, self.what)
    }
}

impl Facts {
    /// A stated fact that says nothing, which would pass on any archive.
    pub fn empty_fact(&self) -> Option<String> {
        self.session
            .iter()
            .find(|s| {
                s.title.is_none()
                    && s.texts.is_none()
                    && s.with_parents.is_none()
                    && s.holds.is_none()
                    && s.calls.is_none()
                    && s.events.is_none()
                    && s.hook_ids.is_none()
                    && s.attachments.is_none()
                    && s.responses.is_none()
            })
            .map(|s| format!("the facts of {} state nothing", s.id))
    }

    /// Turns the offsets of stated values into lines of `text`.
    pub fn locate(&mut self, text: &str) {
        self.sessions.locate(text);
        self.waiting.locate(text);
        for session in &mut self.session {
            let lists = [
                &mut session.texts,
                &mut session.with_parents,
                &mut session.holds,
                &mut session.calls,
                &mut session.events,
                &mut session.hook_ids,
                &mut session.attachments,
            ];
            for fact in lists.into_iter().flatten() {
                fact.locate(text);
            }
            if let Some(title) = &mut session.title {
                title.locate(text);
            }
            if let Some(responses) = &mut session.responses {
                responses.locate(text);
            }
        }
        for fact in [
            &mut self.notes,
            &mut self.claims,
            &mut self.translations,
            &mut self.briefs,
        ]
        .into_iter()
        .flatten()
        {
            fact.locate(text);
        }
        let (counts, usage) = (&mut self.counts, &mut self.usage);
        let counts = [
            &mut counts.messages,
            &mut counts.tool_calls,
            &mut counts.events,
            &mut usage.responses,
            &mut usage.input_tokens,
            &mut usage.output_tokens,
            &mut usage.api_cost_nusd,
        ];
        for count in counts.into_iter().flatten() {
            count.locate(text);
        }
    }

    pub fn first_difference(&self, home: &ClaudeHome) -> Option<Difference> {
        let transcripts = |has: i64| {
            let sql = format!("SELECT id FROM session WHERE has_transcript = {has} ORDER BY id");
            home.read(|reader| reader.query(&sql, &[]))
                .iter()
                .map(|row| row["id"].as_str().expect("an ID").to_owned())
                .collect::<Vec<_>>()
        };
        let sorted = |stated: &Stated<Vec<String>>| {
            let mut ids = stated.value().clone();
            ids.sort();
            ids
        };
        list(
            "the sessions",
            self.sessions.line(),
            &sorted(&self.sessions),
            &transcripts(1),
        )
        .or_else(|| {
            list(
                "the sessions known only from events",
                self.waiting.line(),
                &sorted(&self.waiting),
                &transcripts(0),
            )
        })
        .or_else(|| self.session.iter().find_map(|s| s.first_difference(home)))
        .or_else(|| {
            let read = |fact: &Option<Stated<Vec<String>>>,
                        what: &str,
                        show: fn(&ClaudeHome) -> Vec<String>| {
                let fact = fact.as_ref()?;
                list(what, fact.line(), fact.value(), &show(home))
            };
            read(&self.notes, "the notes", authored::notes)
                .or_else(|| read(&self.claims, "the claims", authored::claims))
                .or_else(|| {
                    read(
                        &self.translations,
                        "the translations",
                        authored::translations,
                    )
                })
                .or_else(|| read(&self.briefs, "the briefs sent", authored::briefs))
        })
        .or_else(|| self.counts.first_difference(home))
        .or_else(|| self.usage.first_difference(home))
    }
}

impl SessionFacts {
    fn first_difference(&self, home: &ClaudeHome) -> Option<Difference> {
        let id = SessionId::parse(&self.id).expect("checked when the case was read");
        let texts = |with_parents| {
            home.read(|reader| reader.messages(&id, with_parents))
                .iter()
                .map(Message::text)
                .collect::<Vec<_>>()
        };
        let what = |fact: &str| format!("{} of {}", fact, self.id);
        if let Some(title) = &self.title {
            let shown = home.read(|reader| reader.display_title(&id));
            if shown.as_ref() != Some(title.value()) {
                return Some(differs(
                    &what("the title"),
                    title.line(),
                    Some(title.value()),
                    shown.as_ref(),
                ));
            }
        }
        let texts_differ = |fact: &Option<Stated<Vec<String>>>, name: &str, with_parents| {
            let fact = fact.as_ref()?;
            list(&what(name), fact.line(), fact.value(), &texts(with_parents))
        };
        texts_differ(&self.texts, "the texts", false)
            .or_else(|| texts_differ(&self.with_parents, "the texts with inherited history", true))
            .or_else(|| {
                let fact = self.holds.as_ref()?;
                let messages = home.read(|reader| reader.messages(&id, false));
                let shown: Vec<_> = messages.iter().flat_map(held).collect();
                list(&what("what it holds"), fact.line(), fact.value(), &shown)
            })
            .or_else(|| {
                let fact = self.calls.as_ref()?;
                list(
                    &what("the calls"),
                    fact.line(),
                    fact.value(),
                    &calls(home, &self.id),
                )
            })
            .or_else(|| {
                if self.events.is_none() && self.hook_ids.is_none() {
                    return None;
                }
                let events = home.read(|reader| reader.events(&id));
                if let Some(fact) = &self.events {
                    let kinds = events
                        .iter()
                        .map(|event| event.kind.clone())
                        .collect::<Vec<_>>();
                    if let Some(diff) = list(&what("the events"), fact.line(), fact.value(), &kinds)
                    {
                        return Some(diff);
                    }
                }
                let fact = self.hook_ids.as_ref()?;
                let mut ids = events
                    .iter()
                    .filter_map(|event| event.data.get("event_id")?.as_str().map(str::to_owned))
                    .collect::<Vec<_>>();
                let mut expected = fact.value().clone();
                ids.sort();
                expected.sort();
                list(&what("the hook IDs"), fact.line(), &expected, &ids)
            })
            .or_else(|| {
                let fact = self.attachments.as_ref()?;
                let shown = home.read(|reader| {
                    let mut shown = Vec::new();
                    for message in reader.messages(&id, false)? {
                        for (block, body) in message.blocks.iter().enumerate() {
                            for index in 0..body.attachments().len() {
                                let result = reader.attachment(&message.id, block, index)?;
                                for file in &result.matches {
                                    let hash = reader.attachment_hash(file)?;
                                    shown.push(format!("{} {block} {index} {hash}", message.id));
                                }
                            }
                        }
                    }
                    Ok(shown)
                });
                list(&what("the attachments"), fact.line(), fact.value(), &shown)
            })
            .or_else(|| {
                let fact = self.responses.as_ref()?;
                let session = home.count(&format!(
                    "SELECT pk AS n FROM session WHERE id = '{}'",
                    self.id
                ));
                let shown = usage(home, &Selection::one(session));
                number(
                    &what("the responses counted"),
                    fact,
                    Some(shown.known_response_messages as i64),
                )
            })
    }
}

/// One line for each block of a message: who says a text, what was thought,
/// called and answered, and what is known to be missing.
fn held(message: &Message) -> Vec<String> {
    let line = |block: &Block| {
        if let Some((what, _)) = block.omission() {
            return format!("missing: {what}");
        }
        match block {
            Block::Text { text } => format!("{}: {text}", message.role.as_str()),
            Block::Thinking { .. } => format!("thought: {}", block.text().unwrap_or("not given")),
            Block::ToolCall {
                tool,
                command,
                path,
                input,
                ..
            } => {
                let of = command.as_ref().or(path.as_ref());
                format!(
                    "call {}: {}",
                    tool.as_deref().unwrap_or("?"),
                    of.map_or_else(|| input.to_string(), Clone::clone)
                )
            }
            Block::ToolResult { output, data, .. } => match (output, data) {
                (Some(output), _) => format!("result: {output}"),
                (None, Some(data)) => format!("result: {data}"),
                (None, None) => "result".to_owned(),
            },
            Block::Image { .. } => "image".to_owned(),
            Block::File { .. } => "file".to_owned(),
            Block::Encrypted { .. } => "encrypted".to_owned(),
            Block::Other { type_name, .. } => format!("other: {type_name}"),
        }
    };
    message.blocks.iter().map(line).collect()
}

fn calls(home: &ClaudeHome, session: &str) -> Vec<String> {
    let sql = format!(
        "SELECT concat_ws(' ', t.tool || ':', t.outcome, t.outcome_reason,
                'exit ' || t.exit_code, t.reported_duration_ms || ' ms',
                'in ' || t.directory) AS call
         FROM tool_call t JOIN block b ON b.pk = t.call_block_pk
         JOIN message m ON m.pk = b.message_pk
         JOIN session s ON s.pk = m.session_pk
         WHERE s.id = '{session}' AND m.duplicate_of IS NULL
         ORDER BY m.session_order, m.id, b.position"
    );
    home.read(|reader| reader.query(&sql, &[]))
        .iter()
        .map(|row| row["call"].as_str().expect("a line").to_owned())
        .collect()
}

impl UsageFacts {
    fn first_difference(&self, home: &ClaudeHome) -> Option<Difference> {
        let facts = [
            &self.responses,
            &self.input_tokens,
            &self.output_tokens,
            &self.api_cost_nusd,
        ];
        if facts.iter().all(|fact| fact.is_none()) {
            return None;
        }
        let shown = usage(home, &Selection::default());
        [
            ("responses", Some(shown.known_response_messages as i64)),
            ("input tokens", Some(shown.tokens.input.tokens as i64)),
            ("output tokens", Some(shown.tokens.output.tokens as i64)),
            ("nano-USD at API prices", shown.api_cost.known.map(|c| c.0)),
        ]
        .into_iter()
        .zip(facts)
        .find_map(|((name, shown), fact)| {
            number(&format!("the {name} of all usage"), fact.as_ref()?, shown)
        })
    }
}

fn usage(home: &ClaudeHome, selection: &Selection) -> polylogue_store::measure::UsageMeasure {
    home.read(|reader| polylogue_store::measure::usage(reader, selection))
}

impl CountFacts {
    fn first_difference(&self, home: &ClaudeHome) -> Option<Difference> {
        [
            (&self.messages, "message"),
            (&self.tool_calls, "tool_call"),
            (&self.events, "event"),
        ]
        .into_iter()
        .find_map(|(fact, table)| {
            let shown = home.count(&format!("SELECT count(*) AS n FROM {table}"));
            number(
                &format!("the number of {table} rows"),
                fact.as_ref()?,
                Some(shown),
            )
        })
    }
}

/// `shown` is `None` when the archive knows no such number.
fn number(what: &str, fact: &Stated<i64>, shown: Option<i64>) -> Option<Difference> {
    (shown != Some(*fact.value()))
        .then(|| differs(what, fact.line(), Some(fact.value()), shown.as_ref()))
}

impl<T> Stated<T> {
    fn value(&self) -> &T {
        self.0.get_ref()
    }

    /// After [`Stated::locate`], the line of the value.
    fn line(&self) -> usize {
        self.0.span().start
    }
}

impl<T: Default> Stated<T> {
    fn locate(&mut self, text: &str) {
        let start = self.0.span().start.min(text.len());
        let line = text[..start].matches('\n').count() + 1;
        let value = std::mem::take(self.0.get_mut());
        self.0 = toml::Spanned::new(line..line, value);
    }
}

/// The first position at which two lists differ. When one entry was dropped
/// or added, it is the difference, and not everything after it.
pub(super) fn list(
    what: &str,
    line: usize,
    expected: &[String],
    shown: &[String],
) -> Option<Difference> {
    let at = (0..expected.len().max(shown.len())).find(|&n| expected.get(n) != shown.get(n))?;
    let place = format!(
        "{what}, entry {} (stated {}, shown {})",
        at + 1,
        expected.len(),
        shown.len()
    );
    let (missing, extra) = (
        &expected[at.min(expected.len())..],
        &shown[at.min(shown.len())..],
    );
    let note = if missing.len() > extra.len() && missing[1..] == *extra {
        "\n  only this entry is missing"
    } else if extra.len() > missing.len() && extra[1..] == *missing {
        "\n  only this entry was added"
    } else {
        ""
    };
    let mut difference = differs(&place, line, expected.get(at), shown.get(at));
    difference.what.push_str(note);
    Some(difference)
}

fn differs<T: std::fmt::Debug>(
    what: &str,
    line: usize,
    expected: Option<&T>,
    shown: Option<&T>,
) -> Difference {
    let value = |value: Option<&T>| value.map_or("nothing".to_owned(), |v| format!("{v:?}"));
    Difference {
        line,
        what: format!(
            "{what}\n  stated: {}\n  shown:  {}",
            value(expected),
            value(shown)
        ),
    }
}
