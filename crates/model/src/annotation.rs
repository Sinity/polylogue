//! Authored statements and their one set of typed links. Which revisions are
//! current follows the shared descendant rule of the `authored` crate over
//! these links; the store keeps that in an index written with each record.
use crate::JsonExt;
pub mod fields;
pub mod policy;
pub mod uniqueness;
pub mod values;

use crate::{Author, BlobHash, Json, Reference, Timestamp, authorship::Channel};
use authored::{Uniqueness, WhenHeld};
use serde::{Deserialize, Serialize};

stored_names! {
    /// A revision's place in its family, as `revision_standing.state` stores it.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum RevisionStanding {
        /// Not withdrawn, and no later revision that is not withdrawn revises it.
        Current => "current",
        /// A later revision that is not withdrawn revises it.
        Superseded => "superseded",
        /// A withdrawal that is not itself withdrawn names it or its root.
        Withdrawn => "withdrawn",
    }
}

impl RevisionStanding {
    /// The standing of the shared rule's verdict, which never calls a
    /// withdrawn revision current.
    pub fn of(current: bool, withdrawn: bool) -> Result<Self, &'static str> {
        match (current, withdrawn) {
            (true, false) => Ok(Self::Current),
            (false, false) => Ok(Self::Superseded),
            (false, true) => Ok(Self::Withdrawn),
            (true, true) => Err("the current-revisions rule called a withdrawn revision current"),
        }
    }
}

/// Kinds with no uniqueness key: a target may hold many.
const MANY: Option<Uniqueness> = None;
/// One current value per target: `title`, `outcome`, `hidden`.
const ONE_PER_ABOUT: Option<Uniqueness> = Some(Uniqueness::new(&["about"], WhenHeld::Revise));
/// One tag per target, name and value; writing it again changes nothing.
const TAG: Option<Uniqueness> = Some(Uniqueness::new(
    &["about", "key", "value"],
    WhenHeld::Already,
));
/// One record per name: studies, fields, saved queries, signals, methods, roles, pages.
const ONE_PER_NAME: Option<Uniqueness> = Some(Uniqueness::new(&["key"], WhenHeld::Revise));
/// One answer per row, field and author, whichever wording it was made under:
/// answering again revises the earlier answer.
const VALUE: Option<Uniqueness> = Some(Uniqueness::new(
    &["about", "key", "author"],
    WhenHeld::Revise,
));
/// One judgment per judged revision and judge: judging again revises it, so
/// which judgment is current follows revision links, never a clock.
const JUDGMENT: Option<Uniqueness> = Some(Uniqueness::new(&["about", "author"], WhenHeld::Revise));
/// One memory per path and scope.
const MEMORY: Option<Uniqueness> = Some(Uniqueness::new(&["key", "scope"], WhenHeld::Revise));
/// One displayed position per target and reader.
const SEEN: Option<Uniqueness> = Some(Uniqueness::new(&["key", "author"], WhenHeld::Revise));
/// One setting per name and target host.
const SETTING: Option<Uniqueness> = Some(Uniqueness::new(&["key", "machine"], WhenHeld::Revise));
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyShape {
    None,
    Optional,
    Required,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueShape {
    Text,
    OptionalText,
    Tag,
    Outcome,
    Claim,
    Finding,
    Question,
    Decision,
    Forecast,
    Judgment,
    Comparison,
    Field,
    FieldValue,
    Study,
    Run,
    Method,
    SavedQuery,
    Signal,
    Page,
    Slot,
    Member,
    Role,
    Message,
    Setting,
    Seen,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum About {
    Anything,
    One,
    OptionalOne,
    Span,
    Session,
    Sessions,
    SessionOrReply,
    ExactAnnotation,
    Several,
    /// The rows of one saved result or query.
    Population,
    None,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KindSpec {
    pub value: ValueShape,
    /// Which components define "the same slot", so that a second write
    /// revises instead of adding; `None` means a target may hold many.
    pub uniqueness: Option<Uniqueness>,
    pub about: About,
    pub key: KeyShape,
}
macro_rules! annotation_kinds {
    ($($kind:ident => ($name:literal,$value:ident,$uniqueness:ident,$about:ident,$key:ident)),+ $(,)?) => {
        stored_names! {
            #[derive(Debug,Clone,Copy,PartialEq,Eq,Hash)]
            pub enum AnnotationKind {$($kind=>$name),+}
        }
        impl AnnotationKind {
            pub fn spec(self)->KindSpec {match self {$(
                Self::$kind=>KindSpec {value:ValueShape::$value,uniqueness:$uniqueness,about:About::$about,key:KeyShape::$key}
            ),+}}
        }
    };
}
annotation_kinds! {
    Note => ("note",Text,MANY,Anything,None),
    Tag => ("tag",Tag,TAG,Anything,Required),
    Highlight => ("highlight",OptionalText,MANY,Span,Required),
    Title => ("title",Text,ONE_PER_ABOUT,Session,None),
    Outcome => ("outcome",Outcome,ONE_PER_ABOUT,SessionOrReply,None),
    Hidden => ("hidden",OptionalText,ONE_PER_ABOUT,Session,None),
    Claim => ("claim",Claim,MANY,Anything,Optional),
    Finding => ("finding",Finding,MANY,Anything,Optional),
    Decision => ("decision",Decision,MANY,Anything,Optional),
    Lesson => ("lesson",Text,MANY,Anything,Optional),
    Question => ("question",Question,MANY,Anything,Optional),
    Goal => ("goal",Text,MANY,Anything,Optional),
    Problem => ("problem",Text,MANY,Anything,Optional),
    Handoff => ("handoff",Text,MANY,Anything,Optional),
    Correction => ("correction",Text,MANY,Anything,Optional),
    Forecast => ("forecast",Forecast,MANY,Anything,Required),
    Judgment => ("judgment",Judgment,JUDGMENT,ExactAnnotation,Required),
    Comparison => ("comparison",Comparison,MANY,Several,Required),
    Field => ("field",Field,ONE_PER_NAME,None,Required),
    Value => ("value",FieldValue,VALUE,One,Required),
    Memory => ("memory",Text,MEMORY,None,Required),
    Study => ("study",Study,ONE_PER_NAME,None,Required),
    Run => ("run",Run,MANY,Population,None),
    Method => ("method",Method,ONE_PER_NAME,None,Required),
    SavedQuery => ("saved_query",SavedQuery,ONE_PER_NAME,None,Required),
    Signal => ("notice_rule",Signal,ONE_PER_NAME,None,Required),
    Page => ("page",Page,ONE_PER_NAME,None,Required),
    Slot => ("slot",Slot,MANY,OptionalOne,None),
    Member => ("member",Member,MANY,Session,Required),
    Role => ("role",Role,ONE_PER_NAME,None,Required),
    Message => ("message",Message,MANY,Sessions,None),
    Withdrawal => ("withdrawal",OptionalText,MANY,None,None),
    Setting => ("setting",Setting,SETTING,None,Required),
    Seen => ("seen",Seen,SEEN,None,Required),
}
impl KindSpec {
    /// A single-valued mark (`title`, `outcome`, `hidden`): one value per
    /// target. Bulk writes over more than one row never write one.
    pub fn single_valued_mark(&self) -> bool {
        self.uniqueness
            .is_some_and(|uniqueness| uniqueness.components == ["about"])
    }
}
stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
    pub enum LinkRole {
        About => "about",
        Evidence => "evidence",
        Scope => "scope",
        Origin => "origin",
        Revises => "revises",
        Withdraws => "withdraws",
        RepliesTo => "replies_to",
        Challenges => "challenges",
        Supports => "supports",
        Qualifies => "qualifies",
        Corrects => "corrects",
        DerivedFrom => "derived_from",
        Blocks => "blocks",
        SlotOf => "slot_of",
        MemberOf => "member_of",
        RoleOf => "role_of",
        Mentions => "mentions",
        Cites => "cites",
        Embeds => "embeds",
    }
}
impl LinkRole {
    /// Identity-only graph operations do not bind a text reading. Other roles
    /// record a hash when the addressed source supplies recorded text.
    pub fn uses_text_hash(self) -> bool {
        self != Self::Withdraws
    }
    /// A typed relation: the relating annotation is also `about` its target.
    pub fn is_relation(self) -> bool {
        matches!(
            self,
            Self::RepliesTo
                | Self::Challenges
                | Self::Supports
                | Self::Qualifies
                | Self::Corrects
                | Self::Blocks
        )
    }
    pub fn requires_exact_annotation(self) -> bool {
        self == Self::Revises || (self.is_relation() && self != Self::RepliesTo)
    }
}

stored_names! {
    /// How a link's target stands when it is read; computed, never stored.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum TargetState {
        /// The target is stored and its text is the text the link saw.
        Current => "current",
        /// The target's text differs from the text the link saw.
        Changed => "changed",
        /// Well formed and not stored yet; it attaches when the target arrives.
        Waiting => "waiting",
        Missing => "missing",
        /// The target is a withdrawn annotation or page.
        Withdrawn => "withdrawn",
        /// Outside the archive, so never checked.
        Outside => "outside",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnnotationLink {
    pub role: LinkRole,
    pub reference: Reference,
    pub seen_hash: Option<BlobHash>,
    /// For a link to a span: the exact text it covered when written, so a
    /// reader can find the text again after a re-parse moves its offsets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quote: Option<Quote>,
    /// For a citation of captured text: the parser version that produced
    /// the cited text when written, so a reader can tell a re-parse from an
    /// edit of the source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reading_version: Option<String>,
}

/// A text quote selector (W3C Web Annotation `TextQuoteSelector`): the exact
/// text and up to [`Quote::CONTEXT`] characters on either side of it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Quote {
    pub exact: String,
    pub prefix: String,
    pub suffix: String,
}

impl Quote {
    /// Characters of context kept before and after the quoted text.
    pub const CONTEXT: usize = 32;

    /// The quote of the bytes `start..end` of `text`, which must fall on
    /// character boundaries.
    pub fn of(text: &str, start: usize, end: usize) -> Option<Self> {
        let exact = text.get(start..end)?;
        let before = &text[..start];
        let after = &text[end..];
        let prefix_start = before
            .char_indices()
            .rev()
            .nth(Self::CONTEXT - 1)
            .map_or(0, |(index, _)| index);
        let suffix_end = after
            .char_indices()
            .nth(Self::CONTEXT)
            .map_or(after.len(), |(index, _)| index);
        Some(Self {
            exact: exact.into(),
            prefix: before[prefix_start..].into(),
            suffix: after[..suffix_end].into(),
        })
    }

    /// Where the quoted text is in `text` now, as a byte range: the one place
    /// the exact text occurs with its context, else the one place it occurs
    /// at all. Two or more places, or none, find nothing; a quote is never
    /// guessed.
    pub fn find(&self, text: &str) -> Option<(usize, usize)> {
        if self.exact.is_empty() {
            return None;
        }
        // Overlapping occurrences count as separate places, so the search
        // resumes one character after each start.
        let mut places = Vec::new();
        let mut from = 0;
        while let Some(offset) = text[from..].find(self.exact.as_str()) {
            let start = from + offset;
            places.push(start);
            from = start + self.exact.chars().next().map_or(1, char::len_utf8);
        }
        let with_context: Vec<usize> = places
            .iter()
            .copied()
            .filter(|start| {
                text[..*start].ends_with(self.prefix.as_str())
                    && text[start + self.exact.len()..].starts_with(self.suffix.as_str())
            })
            .collect();
        let chosen = if with_context.len() == 1 {
            with_context
        } else {
            places
        };
        match chosen.as_slice() {
            [start] => Some((*start, start + self.exact.len())),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform=values::schema::constrain)]
pub struct AnnotationFact {
    pub id: String,
    pub root: String,
    pub kind: AnnotationKind,
    pub key: Option<String>,
    pub value: Option<Json>,
    pub author: Author,
    pub via: Channel,
    pub machine: String,
    /// Original authored time; absent when the source did not record one.
    pub created_at: Option<Timestamp>,
    pub valid_until: Option<Timestamp>,
    pub links: Vec<AnnotationLink>,
}
/// One annotation as a bundle carries it: its stored reference and its fact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnnotationRecord {
    #[serde(rename = "ref")]
    pub reference: String,
    pub annotation: AnnotationFact,
}

#[derive(Debug, thiserror::Error)]
pub enum AssertionError {
    #[error("annotation ID and root must be nonempty")]
    Identity,
    #[error(transparent)]
    Structure(#[from] policy::InvalidAnnotation),
    #[error(transparent)]
    Value(#[from] values::ShapeError),
    #[error(transparent)]
    Setting(#[from] crate::settings::Error),
    #[error("withdraws is an identity-only link and cannot carry a text hash")]
    IdentityTextHash,
    #[error("only a link to a span carries a quote")]
    QuoteWithoutSpan,
    #[error("an annotation time is outside the range a millisecond count can hold")]
    Time,
}

impl AnnotationFact {
    pub fn reference(&self) -> crate::Reference {
        crate::Reference::Annotation(crate::RevisionReference::exact(
            self.root.clone(),
            self.id.clone(),
        ))
    }
    /// Link order does not change the identity of an immutable annotation.
    /// Times are kept to the millisecond, as they are stored.
    pub fn canonicalized(&self) -> Result<Self, AssertionError> {
        self.validate()?;
        let mut fact = self.clone();
        fact.links
            .sort_by_cached_key(|link| (link.role.as_str(), link.reference.to_string()));
        let millisecond =
            |time: Timestamp| Timestamp::from_unix_ms(time.unix_ms()).ok_or(AssertionError::Time);
        fact.created_at = fact.created_at.map(millisecond).transpose()?;
        fact.valid_until = fact.valid_until.map(millisecond).transpose()?;
        Ok(fact)
    }
    /// Copies one captured accepting request without resampling any clock or
    /// deriving its source from the value. Whether it may be written is checked
    /// separately.
    pub fn from_request(
        id: String,
        root: String,
        statement: NewAnnotation,
        links: Vec<AnnotationLink>,
        request: &crate::user::UserRequest,
    ) -> Self {
        Self {
            id,
            root,
            kind: statement.kind,
            key: statement.key,
            value: statement.value,
            author: request.authorship.author.clone(),
            via: request.authorship.via,
            machine: request.machine.clone(),
            created_at: Some(request.at),
            valid_until: statement.valid_until,
            links,
        }
    }
    /// Checks immutable shape only. The accepting store separately validates
    /// current bases, configured allowances and the sources its links resolve to.
    pub fn validate(&self) -> Result<values::Value, AssertionError> {
        if self.id.is_empty() || self.root.is_empty() {
            return Err(AssertionError::Identity);
        }
        policy::validate_links(
            self.kind,
            self.key.as_deref(),
            self.links.iter().map(|link| (link.role, &link.reference)),
        )?;
        if self
            .links
            .iter()
            .any(|link| !link.role.uses_text_hash() && link.seen_hash.is_some())
        {
            return Err(AssertionError::IdentityTextHash);
        }
        if self
            .links
            .iter()
            .any(|link| link.quote.is_some() && !matches!(link.reference, Reference::Span { .. }))
        {
            return Err(AssertionError::QuoteWithoutSpan);
        }
        let value = values::decode(self.kind, self.key.as_deref(), self.value.as_ref())?;
        if let values::Value::Comparison(comparison) = &value {
            comparison.validate_items(self.about())?;
        }
        if let values::Value::Setting(setting) = &value {
            let key = self.key.as_deref().expect("setting key checked by policy");
            setting
                .value
                .validate_for(key, crate::settings::SettingMode::Standalone)?;
            // A stored host target is already resolved; the writing
            // machine never stands in for it.
            crate::settings::target_machine(key, setting.machine.as_deref(), "")?;
        }
        Ok(value)
    }
    /// The validated value of an annotation of a kind the caller selected.
    pub fn value_as<T>(&self) -> Result<Box<T>, AssertionError>
    where
        Box<T>: TryFrom<values::Value, Error = values::ShapeError>,
    {
        Ok(self.validate()?.try_into()?)
    }
    pub fn about(&self) -> impl Iterator<Item = &Reference> {
        self.links
            .iter()
            .filter(|link| link.role == LinkRole::About)
            .map(|link| &link.reference)
    }
    pub fn text(&self) -> Option<&str> {
        statement_text(self.kind, self.value.as_ref())
    }
}

fn statement_text(kind: AnnotationKind, value: Option<&Json>) -> Option<&str> {
    let value = value?;
    match kind.spec().value {
        ValueShape::Study => value.str("question"),
        ValueShape::Field => value.str("instruction"),
        ValueShape::FieldValue => value.str("rationale").or_else(|| value.str("abstain")),
        ValueShape::Role => value.str("instructions"),
        ValueShape::Judgment => value.as_str().or_else(|| value.str("reason")),
        _ => values::text(value),
    }
}

/// A stored annotation with this archive's commit number, which is never part
/// of the fact's identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Annotation {
    pub fact: AnnotationFact,
    pub commit_number: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform=values::schema::constrain)]
pub struct NewAnnotation {
    pub kind: AnnotationKind,
    pub key: Option<String>,
    pub value: Option<Json>,
    pub valid_until: Option<Timestamp>,
    pub links: Vec<NewAnnotationLink>,
}

impl NewAnnotation {
    pub fn text(&self) -> Option<&str> {
        statement_text(self.kind, self.value.as_ref())
    }
}

/// A writer resolves text hashes against its accepting read snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NewAnnotationLink {
    pub role: LinkRole,
    pub reference: Reference,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "change", content = "value", rename_all = "snake_case")]
pub enum Change<T> {
    #[default]
    Keep,
    Set(T),
    Clear,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct AnnotationPatch {
    pub key: Change<String>,
    pub value: Change<Json>,
    pub valid_until: Change<Timestamp>,
    pub links: Option<Vec<NewAnnotationLink>>,
}

#[cfg(test)]
mod tests;
