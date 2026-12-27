//! How the web reader draws a page: a few named dimensions, each with a
//! closed set of levels. A look is presentation alone. It selects no content
//! and is never part of the page record.
use std::fmt;

/// One respect in which a page can be drawn differently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dimension {
    pub name: &'static str,
    /// What the dimension decides for the reader.
    pub decides: &'static str,
    /// Its levels and what each does. The first is the default.
    pub levels: &'static [(&'static str, &'static str)],
    /// The arrangements in which it changes anything.
    pub within: &'static [&'static str],
}

const EVERY: &[&str] = &["themes", "timeline", "split"];

pub const DIMENSIONS: [Dimension; 7] = [
    Dimension {
        name: "arrange",
        decides: "what the page is organized by",
        levels: &[
            (
                "themes",
                "its sections, with the evidence of each statement",
            ),
            ("timeline", "when the evidence was written"),
            (
                "split",
                "a list of statements beside the evidence of the selected one",
            ),
        ],
        within: EVERY,
    },
    Dimension {
        name: "evidence",
        decides: "where the cited words stand",
        levels: &[
            ("open", "under the statement"),
            ("folded", "behind a line that counts them"),
            ("beside", "in the margin"),
        ],
        within: &["themes", "timeline"],
    },
    Dimension {
        name: "lead",
        decides: "what is read first",
        levels: &[
            ("statement", "the statement, then what it rests on"),
            ("evidence", "the cited words, then what was made of them"),
        ],
        within: EVERY,
    },
    Dimension {
        name: "alternatives",
        decides: "whether a decision shows what was not chosen",
        levels: &[
            ("shown", "alternatives and what would reverse it"),
            ("folded", "behind a line that counts them"),
        ],
        within: EVERY,
    },
    Dimension {
        name: "strip",
        decides: "whether all evidence is drawn on one line of time",
        levels: &[
            ("shown", "above the page, one row per session"),
            ("hidden", "not drawn"),
        ],
        within: EVERY,
    },
    Dimension {
        name: "density",
        decides: "how much fits on a screen",
        levels: &[
            ("comfortable", "room between statements"),
            ("compact", "smaller text and gaps"),
        ],
        within: EVERY,
    },
    Dimension {
        name: "order",
        decides: "where the timeline begins",
        levels: &[
            ("oldest", "with the first evidence"),
            ("newest", "with the latest evidence"),
        ],
        within: &["timeline"],
    },
];

/// One level of every dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Look([u8; DIMENSIONS.len()]);

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LookError {
    #[error("{0:?} is not DIMENSION=LEVEL")]
    Shape(String),
    #[error("a page has no {0} to choose; it has {names}", names = names())]
    Dimension(String),
    #[error("{dimension} is {levels}, not {level}")]
    Level {
        dimension: &'static str,
        level: String,
        levels: String,
    },
    #[error("{0} is given twice")]
    Twice(&'static str),
}

fn names() -> String {
    DIMENSIONS.map(|dimension| dimension.name).join(", ")
}

impl Default for Look {
    fn default() -> Self {
        Self([0; DIMENSIONS.len()])
    }
}

impl Look {
    fn index(name: &str) -> Option<usize> {
        DIMENSIONS
            .iter()
            .position(|dimension| dimension.name == name)
    }

    /// The level of a declared dimension.
    pub fn level(&self, name: &str) -> &'static str {
        let index = Self::index(name).expect("a declared dimension");
        DIMENSIONS[index].levels[usize::from(self.0[index])].0
    }

    pub fn is(&self, name: &str, level: &str) -> bool {
        self.level(name) == level
    }

    pub fn is_dimension(name: &str) -> bool {
        Self::index(name).is_some()
    }

    /// The same look with one dimension at another level.
    pub fn with(mut self, name: &str, level: &str) -> Result<Self, LookError> {
        let index = Self::index(name).ok_or_else(|| LookError::Dimension(name.to_owned()))?;
        let dimension = &DIMENSIONS[index];
        self.0[index] = dimension
            .levels
            .iter()
            .position(|(known, _)| *known == level)
            .ok_or_else(|| LookError::Level {
                dimension: dimension.name,
                level: level.to_owned(),
                levels: dimension
                    .levels
                    .iter()
                    .map(|(name, _)| *name)
                    .collect::<Vec<_>>()
                    .join(" or "),
            })? as u8;
        Ok(self)
    }

    /// `DIMENSION=LEVEL` words over the defaults. A dimension left out keeps
    /// its default.
    pub fn parse(text: &str) -> Result<Self, LookError> {
        let mut look = Self::default();
        let mut given = [false; DIMENSIONS.len()];
        for word in text.split_whitespace() {
            let (name, level) = word
                .split_once('=')
                .ok_or_else(|| LookError::Shape(word.to_owned()))?;
            look = look.with(name, level)?;
            let index = Self::index(name).expect("just set");
            if std::mem::replace(&mut given[index], true) {
                return Err(LookError::Twice(DIMENSIONS[index].name));
            }
        }
        Ok(look)
    }

    /// The dimensions whose level differs from `base`.
    pub fn differs(&self, base: &Self) -> impl Iterator<Item = (&'static str, &'static str)> {
        let (own, base) = (*self, *base);
        DIMENSIONS
            .iter()
            .filter(move |dimension| own.level(dimension.name) != base.level(dimension.name))
            .map(move |dimension| (dimension.name, own.level(dimension.name)))
    }
}

/// Every dimension, so that a stored look means the same after a default
/// changes.
impl fmt::Display for Look {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (at, dimension) in DIMENSIONS.iter().enumerate() {
            let gap = if at == 0 { "" } else { " " };
            write!(f, "{gap}{}={}", dimension.name, self.level(dimension.name))?;
        }
        Ok(())
    }
}

impl TryFrom<String> for Look {
    type Error = LookError;
    fn try_from(text: String) -> Result<Self, LookError> {
        Self::parse(&text)
    }
}

impl From<Look> for String {
    fn from(look: Look) -> Self {
        look.to_string()
    }
}

impl schemars::JsonSchema for Look {
    fn inline_schema() -> bool {
        true
    }
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "Look".into()
    }
    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "type": "string",
            "description": "DIMENSION=LEVEL words, as `arrange=split evidence=open`",
        })
    }
}

#[cfg(test)]
mod tests;
