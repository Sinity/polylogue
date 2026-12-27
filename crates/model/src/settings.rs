//! The declared runtime setting catalog. Deployment configuration and Sinex's
//! primary attention context are set elsewhere and are not authored keys.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    Archive,
    Host,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Boolean,
    Alternates,
    QuietHours,
    InterruptBudget,
    EmbeddingProvider,
    Text,
    Endpoint,
    NonnegativeNumber,
    Plan,
    Bytes,
    Tokens,
    Look,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Declaration {
    pub key: &'static str,
    pub kind: Kind,
    pub default: Option<&'static str>,
    pub scope: Scope,
    /// Primary mode receives this value only from Sinex's public context.
    pub standalone_only: bool,
    /// Why only the operator writes, revises or withdraws this setting: it
    /// grants a power or spends. `None`: every author may.
    pub operator_only: Option<&'static str>,
}

const ACTS_IN_WEB_CHATS: &str =
    "it lets the extension act in web chats under the operator's accounts";
const SENDS_OR_SPENDS: &str = "it decides where texts are sent to be embedded and what that costs";
pub const CATALOG: &[Declaration] = &[
    Declaration {
        key: "browser.actions",
        kind: Kind::Boolean,
        default: Some("off"),
        scope: Scope::Archive,
        standalone_only: false,
        operator_only: Some(ACTS_IN_WEB_CHATS),
    },
    Declaration {
        key: "command.classes",
        kind: Kind::Text,
        default: Some("{}"),
        scope: Scope::Archive,
        standalone_only: false,
        operator_only: Some("it assigns activity labels to recorded commands"),
    },
    Declaration {
        key: "drive.client_id",
        kind: Kind::Text,
        default: None,
        scope: Scope::Archive,
        standalone_only: false,
        operator_only: None,
    },
    // Google issues a Desktop client a secret it does not treat as
    // confidential (an installed app cannot keep one); its token endpoint
    // asks for it beside PKCE.
    Declaration {
        key: "drive.client_secret",
        kind: Kind::Text,
        default: None,
        scope: Scope::Archive,
        standalone_only: false,
        operator_only: None,
    },
    Declaration {
        key: "reading.alternates",
        kind: Kind::Alternates,
        default: Some("[]"),
        scope: Scope::Archive,
        standalone_only: false,
        operator_only: None,
    },
    Declaration {
        key: "signal.quiet_hours",
        kind: Kind::QuietHours,
        default: Some("null"),
        scope: Scope::Host,
        standalone_only: true,
        operator_only: None,
    },
    Declaration {
        key: "notice.interrupts_per_hour",
        kind: Kind::InterruptBudget,
        default: Some("4"),
        scope: Scope::Host,
        standalone_only: true,
        operator_only: None,
    },
    Declaration {
        key: "embed.provider",
        kind: Kind::EmbeddingProvider,
        default: Some("off"),
        scope: Scope::Archive,
        standalone_only: false,
        operator_only: Some(SENDS_OR_SPENDS),
    },
    Declaration {
        key: "embed.calls",
        kind: Kind::Boolean,
        default: Some("off"),
        scope: Scope::Archive,
        standalone_only: false,
        operator_only: Some(SENDS_OR_SPENDS),
    },
    Declaration {
        key: "embed.endpoint",
        kind: Kind::Endpoint,
        default: None,
        scope: Scope::Archive,
        standalone_only: false,
        operator_only: Some(SENDS_OR_SPENDS),
    },
    Declaration {
        key: "embed.model",
        kind: Kind::Text,
        default: None,
        scope: Scope::Archive,
        standalone_only: false,
        operator_only: Some(SENDS_OR_SPENDS),
    },
    Declaration {
        key: "embed.price_per_mtok",
        kind: Kind::NonnegativeNumber,
        default: None,
        scope: Scope::Archive,
        standalone_only: false,
        operator_only: Some(SENDS_OR_SPENDS),
    },
    // What may be spent in one UTC calendar month on embedding beyond the
    // providers' free allowances, in USD; 0 sends free tokens only.
    Declaration {
        key: "embed.monthly_limit_usd",
        kind: Kind::NonnegativeNumber,
        default: Some("2"),
        scope: Scope::Archive,
        standalone_only: false,
        operator_only: Some(SENDS_OR_SPENDS),
    },
    // The one-time free tokens the provider account has for a model, when
    // they differ from the amount the provider publishes.
    Declaration {
        key: "embed.free_tokens.*",
        kind: Kind::Tokens,
        default: None,
        scope: Scope::Archive,
        standalone_only: false,
        operator_only: Some(SENDS_OR_SPENDS),
    },
    // What the daemon may hold of sessions likely to be read next; the
    // process allowance caps it (docs/operations.md, The daemon's cache).
    Declaration {
        key: "daemon.resident_memory",
        kind: Kind::Bytes,
        default: Some("1GiB"),
        scope: Scope::Host,
        standalone_only: false,
        operator_only: None,
    },
    // How the web reader draws a page that names no look in its address.
    Declaration {
        key: "page.look",
        kind: Kind::Look,
        default: Some("arrange=themes"),
        scope: Scope::Archive,
        standalone_only: false,
        operator_only: None,
    },
    Declaration {
        key: "plan.*",
        kind: Kind::Plan,
        default: None,
        scope: Scope::Archive,
        standalone_only: false,
        operator_only: None,
    },
];
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingMode {
    Standalone,
    Primary,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum Value {
    Boolean(bool),
    Alternates(Vec<String>),
    QuietHours(Option<[u16; 2]>),
    InterruptBudget(usize),
    EmbeddingProvider(EmbeddingProvider),
    Text(String),
    Endpoint(String),
    /// A nonnegative decimal of at most six decimals, held exactly: a price
    /// in USD per million tokens (see [`crate::Rate`]) or an amount in USD.
    NonnegativeNumber(#[serde(deserialize_with = "buffered_value")] crate::Rate),
    Plan(Plan),
    /// A size in bytes, written with a binary unit (`512MiB`, `1GiB`).
    Bytes(u64),
    /// A whole number of tokens.
    Tokens(u64),
    Look(crate::page::look::Look),
}
// Tagged authored values pass through serde's buffered content. Normalize
// arbitrary-precision JSON number representations before decoding f64 fields.
fn buffered_value<'de, D: serde::Deserializer<'de>, T: serde::de::DeserializeOwned>(
    deserializer: D,
) -> Result<T, D::Error> {
    let value = serde_json::Value::deserialize(deserializer)?;
    serde_json::from_value(value).map_err(serde::de::Error::custom)
}

impl Value {
    /// The catalog parser alone decides type and constraints for both
    /// surface text and a typed annotation payload.
    pub fn validate_for(&self, key: &str, mode: SettingMode) -> Result<(), Error> {
        let invalid = || Error::Invalid {
            key: key.into(),
            expected: "the declared setting type and canonical value",
        };
        let Ok(text) = self.text() else {
            return Err(invalid());
        };
        if parse(key, &text, mode)? != *self {
            return Err(invalid());
        }
        Ok(())
    }
    /// The catalog's command spelling, shared by validation and presentation.
    pub fn text(&self) -> serde_json::Result<String> {
        Ok(match self {
            Self::Boolean(value) => {
                if *value {
                    "on".into()
                } else {
                    "off".into()
                }
            }
            Self::Alternates(value) => serde_json::to_string(value)?,
            Self::QuietHours(value) => serde_json::to_string(
                &value.map(|[from, to]| serde_json::json!({"from":from,"to":to})),
            )?,
            Self::InterruptBudget(value) => value.to_string(),
            Self::EmbeddingProvider(value) => value.as_str().into(),
            Self::Text(value) | Self::Endpoint(value) => value.clone(),
            Self::NonnegativeNumber(value) => serde_json::Number::from(*value).to_string(),
            Self::Plan(value) => serde_json::to_string(value)?,
            Self::Bytes(value) => bytes_text(*value),
            Self::Tokens(value) => value.to_string(),
            Self::Look(value) => value.to_string(),
        })
    }
}

stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum EmbeddingProvider {
        Off => "off",
        Local => "local",
        Voyage => "voyage",
    }
}

impl Declaration {
    pub fn choices(&self) -> &'static [&'static str] {
        match self.kind {
            Kind::Boolean => &["on", "off"],
            Kind::EmbeddingProvider => EmbeddingProvider::NAMES,
            _ => &[],
        }
    }
}
/// One typed setting answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SettingValue {
    pub key: String,
    pub kind: Kind,
    pub default: Option<Value>,
    pub scope: Scope,
    pub value: Option<Value>,
    pub authored: Option<SettingAuthorship>,
    pub conflicts: Vec<crate::Reference>,
}
/// The selected setting, its declared choices and every stored revision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Details {
    #[serde(flatten)]
    pub current: SettingValue,
    /// The host the setting applies to; none for archive-scoped keys.
    pub machine: Option<String>,
    /// The declaration's finite choices; empty for an open value type.
    pub allowed_values: Vec<String>,
    /// Newest known authored time first, then ID; unknown times are last.
    pub history: Vec<HistoryEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HistoryEntry {
    pub authored: SettingAuthorship,
    pub value: Value,
    /// A current revision in its family, including conflicting heads.
    pub current: bool,
    pub withdrawn: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SettingAuthorship {
    pub reference: crate::Reference,
    pub machine: String,
    pub author: crate::Author,
    pub via: crate::authorship::Channel,
    pub at: Option<crate::Timestamp>,
}
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("runtime setting {key:?} has conflicting current revisions: {revisions:?}")]
    Conflict {
        key: String,
        revisions: Vec<crate::Reference>,
    },
    #[error("unknown runtime setting {0:?}")]
    UnknownKey(String),
    #[error("runtime setting {0:?} cannot be blank")]
    Blank(String),
    #[error("invalid value for runtime setting {key:?}: expected {expected}")]
    Invalid { key: String, expected: &'static str },
    #[error("runtime setting {0:?} is owned by Sinex in primary mode")]
    SinexOwned(String),
}
pub fn declaration(key: &str) -> Result<&'static Declaration, Error> {
    CATALOG
        .iter()
        .find(|declaration| {
            if let Some(prefix) = declaration.key.strip_suffix('*') {
                key.strip_prefix(prefix).is_some_and(|name| {
                    !name.is_empty()
                        && !name
                            .chars()
                            .any(|c| c.is_control() || c.is_whitespace() || c == '*')
                })
            } else {
                declaration.key == key
            }
        })
        .ok_or_else(|| Error::UnknownKey(key.to_string()))
}
/// Refuse changes to settings that require the operator. Unknown keys are
/// reported separately when the setting value is validated.
pub fn authorize_change(key: &str, author: &crate::Author) -> Result<(), crate::Reason> {
    if author != &crate::Author::Operator
        && let Some(reason) = declaration(key).ok().and_then(|spec| spec.operator_only)
    {
        return Err(crate::Reason::OperatorOnlySetting {
            key: key.into(),
            reason: reason.into(),
        });
    }
    Ok(())
}
/// Resolve the authored destination from the declared scope. The accepting
/// daemon supplies its captured machine; request text cannot change that fact.
pub fn target_machine(
    key: &str,
    explicit: Option<&str>,
    accepting_machine: &str,
) -> Result<Option<String>, Error> {
    let spec = declaration(key)?;
    let invalid = |expected| Error::Invalid {
        key: key.into(),
        expected,
    };
    match spec.scope {
        Scope::Archive => {
            if explicit.is_some() {
                return Err(invalid("archive scope without a machine override"));
            }
            Ok(None)
        }
        Scope::Host => {
            let machine = explicit.unwrap_or(accepting_machine);
            if machine.trim().is_empty() || machine == "*" || machine.chars().any(char::is_control)
            {
                return Err(invalid("a nonempty host machine identity"));
            }
            Ok(Some(machine.into()))
        }
    }
}
pub fn parse(key: &str, text: &str, mode: SettingMode) -> Result<Value, Error> {
    let spec = declaration(key)?;
    if mode == SettingMode::Primary && spec.standalone_only {
        return Err(Error::SinexOwned(key.to_string()));
    }
    let text = text.trim();
    if text.is_empty() {
        return Err(Error::Blank(key.to_string()));
    }
    let invalid = |expected| Error::Invalid {
        key: key.to_string(),
        expected,
    };
    // A setting may contain private authored text. Describe the required shape
    // without echoing values from a deserializer error.
    Ok(match spec.kind {
        Kind::Boolean => Value::Boolean(match text {
            "on" => true,
            "off" => false,
            _ => return Err(invalid("on or off")),
        }),
        Kind::Alternates => {
            let Ok(values) = serde_json::from_str::<Vec<String>>(text) else {
                return Err(invalid("an ordered JSON list of alternate keys"));
            };
            if values.iter().any(|value| {
                value.trim().is_empty()
                    || value.chars().any(char::is_control)
                    || value
                        .split(':')
                        .next()
                        .and_then(crate::AlternateKind::from_name)
                        .is_none()
            }) {
                return Err(invalid("an ordered JSON list of alternate keys"));
            }
            Value::Alternates(values)
        }
        Kind::QuietHours => {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Minutes {
                from: u16,
                to: u16,
            }
            let Ok(value) = serde_json::from_str::<Option<Minutes>>(text) else {
                return Err(invalid("null or {\"from\":MINUTE,\"to\":MINUTE}"));
            };
            if value
                .as_ref()
                .is_some_and(|value| value.from >= 1440 || value.to >= 1440)
            {
                return Err(invalid("civil minutes from 0 through 1439"));
            }
            Value::QuietHours(value.map(|value| [value.from, value.to]))
        }
        Kind::InterruptBudget => {
            let Ok(count) = text.parse() else {
                return Err(invalid("a nonnegative whole interrupt count"));
            };
            Value::InterruptBudget(count)
        }
        Kind::EmbeddingProvider => Value::EmbeddingProvider(
            EmbeddingProvider::from_name(text).ok_or_else(|| invalid("off, local or voyage"))?,
        ),
        Kind::Text if key == "command.classes" => {
            let Ok(rules) =
                serde_json::from_str::<std::collections::BTreeMap<String, String>>(text)
            else {
                return Err(invalid("a JSON object of command keys and class names"));
            };
            if rules
                .iter()
                .any(|(key, value)| key.trim().is_empty() || value.trim().is_empty())
            {
                return Err(invalid("nonempty command keys and class names"));
            }
            Value::Text(text.to_string())
        }
        Kind::Text => Value::Text(text.to_string()),
        Kind::Endpoint => {
            if !(text.starts_with("http://") || text.starts_with("https://"))
                || text.chars().any(char::is_whitespace)
            {
                return Err(invalid("an HTTP or HTTPS endpoint"));
            }
            Value::Endpoint(text.to_string())
        }
        Kind::NonnegativeNumber => {
            let refused = || invalid("a nonnegative decimal with at most six decimals");
            let Ok(number) = text.parse::<serde_json::Number>() else {
                return Err(refused());
            };
            let Ok(rate) = crate::Rate::try_from(number) else {
                return Err(refused());
            };
            Value::NonnegativeNumber(rate)
        }
        Kind::Bytes => Value::Bytes(
            parse_bytes(text).ok_or_else(|| invalid("a whole number of bytes, KiB, MiB or GiB"))?,
        ),
        Kind::Tokens => {
            let Ok(count) = text.parse() else {
                return Err(invalid("a nonnegative whole number of tokens"));
            };
            Value::Tokens(count)
        }
        Kind::Look => {
            let Ok(look) = crate::page::look::Look::parse(text) else {
                return Err(invalid(
                    "DIMENSION=LEVEL words that a page has, as arrange=split",
                ));
            };
            Value::Look(look)
        }
        Kind::Plan => {
            let Ok(value) = serde_json::from_str::<Plan>(text) else {
                return Err(invalid("a typed subscription plan"));
            };
            if value.validate().is_err() {
                return Err(invalid(PLAN_EXPECTED));
            }
            Value::Plan(value)
        }
    })
}
const BYTE_UNITS: [(&str, u64); 3] = [("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)];

/// A size in its largest whole binary unit.
fn bytes_text(bytes: u64) -> String {
    BYTE_UNITS
        .iter()
        .find(|(_, unit)| bytes != 0 && bytes.is_multiple_of(*unit))
        .map_or_else(
            || bytes.to_string(),
            |(name, unit)| format!("{}{name}", bytes / unit),
        )
}

fn parse_bytes(text: &str) -> Option<u64> {
    let (digits, unit) = BYTE_UNITS
        .iter()
        .find_map(|(name, unit)| text.strip_suffix(name).map(|digits| (digits, *unit)))
        .unwrap_or((text, 1));
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u64>().ok()?.checked_mul(unit)
}

pub fn current(key: &str, stored: Option<&str>, mode: SettingMode) -> Result<Option<Value>, Error> {
    let spec = declaration(key)?;
    // A primary consumer must never turn a missing Sinex value into a local default.
    if mode == SettingMode::Primary && spec.standalone_only {
        return Err(Error::SinexOwned(key.to_string()));
    }
    stored
        .or(spec.default)
        .map(|text| parse(key, text, mode))
        .transpose()
}

#[derive(Debug, Clone)]
pub struct Snapshot {
    values: std::collections::BTreeMap<String, SnapshotValue>,
}
#[derive(Debug, Clone)]
enum SnapshotValue {
    Value(Value),
    Conflict(Vec<crate::Reference>),
}
impl Snapshot {
    pub fn new(entries: impl IntoIterator<Item = SettingValue>) -> Self {
        Self {
            values: entries
                .into_iter()
                .filter_map(|entry| {
                    if !entry.conflicts.is_empty() {
                        Some((entry.key, SnapshotValue::Conflict(entry.conflicts)))
                    } else {
                        entry
                            .value
                            .map(|value| (entry.key, SnapshotValue::Value(value)))
                    }
                })
                .collect(),
        }
    }
    pub fn get(&self, key: &str) -> Result<Option<&Value>, Error> {
        match self.values.get(key) {
            Some(SnapshotValue::Value(value)) => Ok(Some(value)),
            Some(SnapshotValue::Conflict(revisions)) => Err(Error::Conflict {
                key: key.into(),
                revisions: revisions.clone(),
            }),
            None => Ok(None),
        }
    }
    #[cfg(any(test, feature = "fixture"))]
    pub fn browser_actions(&self) -> Result<bool, Error> {
        match self.get("browser.actions")? {
            Some(Value::Boolean(value)) => Ok(*value),
            _ => Err(Error::Invalid {
                key: "browser.actions".into(),
                expected: "a typed boolean snapshot entry",
            }),
        }
    }
    /// What the daemon may hold in its resident set, before the process
    /// allowance caps it.
    pub fn resident_memory(&self) -> Result<u64, Error> {
        match self.get("daemon.resident_memory")? {
            Some(Value::Bytes(value)) => Ok(*value),
            _ => Err(Error::Invalid {
                key: "daemon.resident_memory".into(),
                expected: "a typed byte size snapshot entry",
            }),
        }
    }
    pub fn reading_alternates(&self) -> Result<&[String], Error> {
        match self.get("reading.alternates")? {
            Some(Value::Alternates(value)) => Ok(value),
            _ => Err(Error::Invalid {
                key: "reading.alternates".into(),
                expected: "a typed ordered alternate list",
            }),
        }
    }
    /// How the web reader draws a page.
    pub fn page_look(&self) -> Result<crate::page::look::Look, Error> {
        match self.get("page.look")? {
            Some(Value::Look(value)) => Ok(*value),
            _ => Err(Error::Invalid {
                key: "page.look".into(),
                expected: "a typed page look",
            }),
        }
    }
    pub fn standalone_attention(&self) -> Result<(Option<[u16; 2]>, usize), Error> {
        match (
            self.get("signal.quiet_hours")?,
            self.get("notice.interrupts_per_hour")?,
        ) {
            (Some(Value::QuietHours(quiet)), Some(Value::InterruptBudget(limit))) => {
                Ok((*quiet, *limit))
            }
            _ => Err(Error::SinexOwned("attention".into())),
        }
    }
}

const PLAN_EXPECTED: &str = "an unambiguous plan with a name, an origin, a valid cycle anchor day, a known budget unit and nonnegative amounts";
pub const PLAN_UNITS: &[&str] = &[
    "api_nusd",
    "reported_nusd",
    "input_tokens",
    "cached_input_tokens",
    "cache_write_tokens",
    "output_tokens",
    "reasoning_tokens",
];
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub name: String,
    pub origin: String,
    pub cycle_anchor_day: Option<i8>,
    pub price_nusd: Option<i64>,
    pub budget: Option<Budget>,
}
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub population: Population,
    pub unit: String,
    pub amount: i64,
    pub overage_rate_nusd_per_unit: Option<i64>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Population {
    Responses,
    RecordedReports,
}
impl Plan {
    pub fn validate(&self) -> Result<(), Error> {
        if self.name.trim().is_empty()
            || self.name.eq_ignore_ascii_case("max")
            || self.origin.trim().is_empty()
            || self
                .cycle_anchor_day
                .is_some_and(|day| !(1..=31).contains(&day))
            || self.price_nusd.is_some_and(|price| price < 0)
            || self.budget.as_ref().is_some_and(|budget| {
                !PLAN_UNITS.contains(&budget.unit.as_str())
                    || budget.amount < 0
                    || budget
                        .overage_rate_nusd_per_unit
                        .is_some_and(|rate| rate < 0)
            })
        {
            return Err(Error::Invalid {
                key: "plan.*".into(),
                expected: PLAN_EXPECTED,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;

impl From<Error> for crate::Reason {
    fn from(error: Error) -> Self {
        match error {
            Error::Conflict { key, revisions } => Self::SettingConflict {
                key,
                revisions: revisions.iter().collect(),
            },
            Error::UnknownKey(key) => Self::UnknownSetting { key },
            Error::Blank(key) => Self::BlankSetting { key },
            Error::Invalid { key, expected } => Self::BadSettingValue {
                key,
                expected: expected.into(),
            },
            Error::SinexOwned(key) => Self::SettingOwnedBySinex { key },
        }
    }
}
