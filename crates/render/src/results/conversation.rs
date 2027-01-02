//! The human view of a session. Only already projected cells contribute.
//! The listing's reference, passage and ordinal remain its selection keys.
use super::{display_width, minute};
use crate::{cut, terminal::inline};
use serde_json::{Map, Value};

pub struct Conversation<'a> {
    pub title: &'a str,
    pub activity: Option<&'a str>,
    pub project: Option<&'a str>,
    pub provider: Option<&'a str>,
}

impl<'a> Conversation<'a> {
    pub fn from_row(row: &'a Map<String, Value>) -> Self {
        let field = |key: &str| {
            row.get(key)?
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        };
        Self {
            title: title(
                field("title").unwrap_or_default(),
                field("first_prompt").unwrap_or_default(),
            ),
            activity: field("last_active"),
            project: field("project")
                .or_else(|| field("repo"))
                .or_else(|| std::path::Path::new(field("cwd")?).file_name()?.to_str()),
            provider: field("origin"),
        }
    }

    pub fn context(&self) -> String {
        [
            self.project,
            self.provider.filter(|name| Some(*name) != self.project),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" · ")
    }

    /// Keep a title visible beside long repositories and long identifiers.
    /// Width applies only to the summary, never to the selection key.
    pub fn compact(&self, width: usize) -> String {
        let date = self
            .activity
            .map_or("undated", |time| minute(time).get(..10).unwrap_or(time));
        let facts = if width >= 45 {
            format!("{date}  {}", self.context())
        } else {
            date.to_owned()
        };
        compact(self.title, &facts, width)
    }
}

pub fn title<'a>(recorded: &'a str, prompt: &'a str) -> &'a str {
    [recorded, prompt]
        .into_iter()
        .map(str::trim)
        .find(|s| !s.is_empty())
        .unwrap_or("Untitled conversation")
}

pub fn compact(title: &str, facts: &str, width: usize) -> String {
    if width < 24 {
        return cut(&inline(title), width, true);
    }
    let facts = cut(&inline(facts.trim()), width / 2, true);
    let room = if facts.is_empty() {
        width
    } else {
        width.saturating_sub(display_width(&facts) + 2)
    };
    let title = cut(&inline(title), room, true);
    if facts.is_empty() {
        title
    } else {
        format!("{title}  {facts}")
    }
}
