//! A page as its annotations: the page record, the slots placed on it, the
//! order they read in and where a new slot goes. Resolving names and reading
//! the records belong to the store; nothing here reads an archive.
use crate::annotation::values::{self, Heading, Page, Slot};
use crate::annotation::{Annotation, AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink};
use crate::{Reference, RevisionReference};
pub use authored::{OrderKey, write_id};
pub mod look;
use std::collections::{BTreeMap, BTreeSet};

/// A Page append crosses the writer queue only. The accepted line keeps
/// the command and its child records the concrete assertions.
pub struct Append {
    pub origin: Option<crate::MessageId>,
    pub destination: Destination,
    pub section: Option<String>,
    pub items: Items,
}

pub enum Destination {
    Existing(String),
    Ensure(String),
}

pub enum Items {
    Heading(Heading),
    Note(NewAnnotation),
    Rows(Vec<(Reference, Option<values::SlotForm>)>, Display),
    Live(String, Option<values::SlotForm>, Display),
}

#[derive(Default)]
pub struct Display {
    pub fixed: bool,
    pub x: Option<i64>,
    pub y: Option<i64>,
    pub w: Option<i64>,
    pub h: Option<i64>,
}

pub fn default_page(name: &str) -> NewAnnotation {
    page_statement(
        name,
        &Page {
            title: name.into(),
            layout: values::Layout::Linear,
            template: None,
            params: None,
            brief: values::Brief::Contents,
        },
    )
}

impl Display {
    pub fn slot(
        &self,
        page: &str,
        parent: Option<&str>,
        position: OrderKey,
        form: Option<values::SlotForm>,
        body: SlotBody<'_>,
    ) -> NewAnnotation {
        slot_statement(
            page,
            Slot {
                parent: parent.map(slot_reference),
                position,
                mode: if self.fixed {
                    values::SlotMode::Fixed
                } else {
                    values::SlotMode::Current
                },
                form,
                heading: None,
                query: None,
                caption: None,
                x: self.x.map(Into::into),
                y: self.y.map(Into::into),
                w: self.w.map(Into::into),
                h: self.h.map(Into::into),
            },
            body,
        )
    }
}

impl Items {
    pub fn count(&self) -> usize {
        match self {
            Self::Heading(_) | Self::Live(..) => 1,
            Self::Note(_) => 2,
            Self::Rows(rows, _) => rows.len(),
        }
    }

    /// Materialize the bodies with the writer's positions, or an archived
    /// child's exact positions when checking historical intent.
    pub fn statements(
        self,
        page: &str,
        parent: Option<&str>,
        first_id: &str,
        mut position: impl FnMut() -> OrderKey,
    ) -> Vec<NewAnnotation> {
        match self {
            Self::Heading(heading) => vec![Display::default().slot(
                page,
                parent,
                position(),
                None,
                SlotBody::Heading(&heading),
            )],
            Self::Live(question, form, display) => {
                vec![display.slot(page, parent, position(), form, SlotBody::Live(&question))]
            }
            Self::Rows(rows, display) => rows
                .into_iter()
                .map(|(target, form)| {
                    display.slot(
                        page,
                        parent,
                        position(),
                        form,
                        SlotBody::for_reference(&target),
                    )
                })
                .collect(),
            Self::Note(mut note) => {
                for role in [LinkRole::About, LinkRole::Scope] {
                    note.links.push(NewAnnotationLink {
                        role,
                        reference: page_reference(page),
                    });
                }
                vec![
                    note,
                    Display::default().slot(
                        page,
                        parent,
                        position(),
                        None,
                        SlotBody::for_reference(&slot_reference(first_id)),
                    ),
                ]
            }
        }
    }
}

/// A stored slot with its checked value.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedSlot {
    pub annotation: Annotation,
    pub slot: Slot,
}

/// The content of one placement. The wire slot fields and its About link
/// describe one body together.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SlotBody<'a> {
    Heading(&'a Heading),
    Live(&'a str),
    Referent(&'a Reference),
    Kept(&'a Reference),
    Empty,
}

impl<'a> SlotBody<'a> {
    pub fn for_reference(reference: &'a Reference) -> Self {
        match reference {
            Reference::Result { row: None, .. } => Self::Kept(reference),
            _ => Self::Referent(reference),
        }
    }

    pub fn target(self) -> Option<&'a Reference> {
        match self {
            Self::Referent(reference) | Self::Kept(reference) => Some(reference),
            Self::Heading(_) | Self::Live(_) | Self::Empty => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SlotBodyError {
    #[error("a slot is a heading or a query, not both")]
    HeadingAndQuery,
    #[error("a stored target and a heading or live query both describe this slot")]
    TargetAndContent,
    #[error("more than one target describes this slot")]
    MultipleTargets,
}

impl Slot {
    /// Interpret the stored fields and all About links without preferring
    /// one conflicting claim or resolving a target in the archive.
    pub fn body<'a>(
        &'a self,
        targets: impl IntoIterator<Item = &'a Reference>,
    ) -> Result<SlotBody<'a>, SlotBodyError> {
        let mut targets = targets.into_iter();
        let target = targets.next();
        if targets.next().is_some() {
            return Err(SlotBodyError::MultipleTargets);
        }
        Ok(match (&self.heading, self.query.as_deref(), target) {
            (Some(_), Some(_), _) => return Err(SlotBodyError::HeadingAndQuery),
            (None, Some(_), Some(_)) | (Some(_), None, Some(_)) => {
                return Err(SlotBodyError::TargetAndContent);
            }
            (Some(heading), None, None) => SlotBody::Heading(heading),
            (None, Some(query), None) => SlotBody::Live(query),
            (None, None, Some(reference)) => SlotBody::for_reference(reference),
            (None, None, None) => SlotBody::Empty,
        })
    }
}

impl PlacedSlot {
    pub fn new(annotation: Annotation) -> Result<Self, values::ShapeError> {
        let fact = &annotation.fact;
        match values::decode(fact.kind, fact.key.as_deref(), fact.value.as_ref())? {
            values::Value::Slot(slot) => Ok(Self {
                slot: *slot,
                annotation,
            }),
            _ => Err(values::ShapeError {
                kind: fact.kind.as_str().into(),
                message: "a page places slots only".into(),
            }),
        }
    }

    pub fn root(&self) -> &str {
        &self.annotation.fact.root
    }

    /// The slot as other records name it: its family, whatever its revision.
    pub fn reference(&self) -> Reference {
        slot_reference(self.root())
    }

    pub fn body(&self) -> Result<SlotBody<'_>, SlotBodyError> {
        self.slot.body(self.annotation.fact.about())
    }

    fn parent(&self) -> Option<&str> {
        match &self.slot.parent {
            Some(Reference::Annotation(parent)) => Some(&parent.root),
            _ => None,
        }
    }
}

/// A page by its root, the form every stored reference to it holds.
pub fn page_reference(root: &str) -> Reference {
    Reference::Page(RevisionReference {
        root: root.into(),
        revision: None,
    })
}

/// A slot by its root.
pub fn slot_reference(root: &str) -> Reference {
    Reference::Annotation(RevisionReference {
        root: root.into(),
        revision: None,
    })
}

/// The slots in the linear layout's order: the top of the page by position,
/// each heading followed by what sits under it. Equal positions read by slot
/// root. A slot whose heading is no longer on the page reads at the top of
/// the page, so withdrawing a heading hides none of what sat under it.
pub fn reading_order(mut slots: Vec<PlacedSlot>) -> Vec<PlacedSlot> {
    slots.sort_by(|a, b| (&a.slot.position, a.root()).cmp(&(&b.slot.position, b.root())));
    let roots: BTreeSet<&str> = slots.iter().map(PlacedSlot::root).collect();
    let mut under: BTreeMap<Option<&str>, Vec<usize>> = BTreeMap::new();
    for (index, slot) in slots.iter().enumerate() {
        let parent = slot
            .parent()
            .filter(|parent| roots.contains(parent) && *parent != slot.root());
        under.entry(parent).or_default().push(index);
    }
    let mut order = Vec::with_capacity(slots.len());
    let mut placed = vec![false; slots.len()];
    let mut walk = |start: &[usize], order: &mut Vec<usize>| {
        let mut pending: Vec<usize> = start.iter().rev().copied().collect();
        while let Some(index) = pending.pop() {
            if std::mem::replace(&mut placed[index], true) {
                continue;
            }
            order.push(index);
            if let Some(children) = under.get(&Some(slots[index].root())) {
                pending.extend(children.iter().rev());
            }
        }
    };
    walk(under.get(&None).map_or(&[], Vec::as_slice), &mut order);
    // Slots that name each other as parents hang under no top-level slot;
    // each reads where its position puts it rather than not at all.
    for index in 0..slots.len() {
        walk(&[index], &mut order);
    }
    let mut slots: Vec<Option<PlacedSlot>> = slots.into_iter().map(Some).collect();
    order
        .into_iter()
        .filter_map(|index| slots[index].take())
        .collect()
}

/// The heading slots titled `title`, compared without case.
pub fn headings_titled<'a>(slots: &'a [PlacedSlot], title: &str) -> Vec<&'a PlacedSlot> {
    let title = title.to_lowercase();
    slots
        .iter()
        .filter(|slot| {
            matches!(slot.body(), Ok(SlotBody::Heading(heading)) if heading.text.to_lowercase() == title)
        })
        .collect()
}

/// A position after every slot under `parent` (the top of the page for
/// none) and after `placed`, the positions this request has given out there.
/// `suffix` differs between requests, so two writers adding to one section
/// get distinct keys.
pub fn position_at_end(
    slots: &[PlacedSlot],
    parent: Option<&str>,
    placed: Option<&OrderKey>,
    suffix: u32,
) -> OrderKey {
    let last = slots
        .iter()
        .filter(|slot| slot.parent() == parent)
        .map(|slot| &slot.slot.position)
        .chain(placed)
        .max();
    OrderKey::between(last, None, suffix).expect("a key exists after every key")
}

/// The suffix of the order keys one request gives out.
pub fn order_suffix(request: &str) -> u32 {
    let hash = blake3::hash(request.as_bytes());
    u32::from_le_bytes(hash.as_bytes()[..4].try_into().expect("four bytes"))
}

/// The page record `name`.
pub fn page_statement(name: &str, page: &Page) -> NewAnnotation {
    NewAnnotation {
        kind: AnnotationKind::Page,
        key: Some(name.into()),
        value: Some(serde_json::to_value(page).expect("a page value serializes")),
        valid_until: None,
        links: Vec::new(),
    }
}

/// An annotation with one chosen body, using the slot's placement and display.
pub fn slot_statement(page: &str, mut slot: Slot, body: SlotBody<'_>) -> NewAnnotation {
    let mut links = vec![NewAnnotationLink {
        role: LinkRole::SlotOf,
        reference: page_reference(page),
    }];
    links.extend(body.target().map(|reference| NewAnnotationLink {
        role: LinkRole::About,
        reference: reference.clone(),
    }));
    slot.heading = match body {
        SlotBody::Heading(heading) => Some(heading.clone()),
        _ => None,
    };
    slot.query = match body {
        SlotBody::Live(query) => Some(query.into()),
        _ => None,
    };
    NewAnnotation {
        kind: AnnotationKind::Slot,
        key: None,
        value: Some(serde_json::to_value(slot).expect("a slot value serializes")),
        valid_until: None,
        links,
    }
}

#[cfg(test)]
mod tests;
