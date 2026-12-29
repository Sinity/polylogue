//! What a case says a reader is shown, and the first place where an archive
//! shows something else. Every value comes through the public reader.

use crate::{ClaudeHome, authored};
use polylogue_model::{Message, SessionId};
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
    /// The kinds of its events, in order. A repeated event is there twice.
    pub events: Option<Stated<Vec<String>>>,
    /// Native hook IDs, with multiplicity. Tied hooks need no order by ID.
    pub hook_ids: Option<Stated<Vec<String>>>,
    /// Message, zero-based block and slot, and digest of each available body.
    pub attachments: Option<Stated<Vec<String>>>,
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
                    && s.events.is_none()
                    && s.hook_ids.is_none()
                    && s.attachments.is_none()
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
        let counts = &mut self.counts;
        let counts = [
            &mut counts.messages,
            &mut counts.tool_calls,
            &mut counts.events,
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
    }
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
            let fact = fact.as_ref()?;
            let shown = home.count(&format!("SELECT count(*) AS n FROM {table}"));
            (shown != *fact.value()).then(|| {
                differs(
                    &format!("the number of {table} rows"),
                    fact.line(),
                    Some(fact.value()),
                    Some(&shown),
                )
            })
        })
    }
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
