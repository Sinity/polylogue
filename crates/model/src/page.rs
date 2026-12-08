//! A page as its annotations: the page record, the slots placed on it, the
//! order they read in and where a new slot goes. Resolving names and reading
//! the records belong to the store; nothing here reads an archive.
use crate::annotation::values::{self, Page, Slot};
use crate::annotation::{Annotation, AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink};
use crate::{Reference, RevisionReference};
pub use authored::{OrderKey, write_id};
use std::collections::{BTreeMap, BTreeSet};

/// A stored slot with its checked value.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedSlot {
    pub annotation: Annotation,
    pub slot: Slot,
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

    /// What the slot shows; a heading and a live query show nothing else.
    pub fn about(&self) -> Option<&Reference> {
        self.annotation.fact.about().next()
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
            slot.slot
                .heading
                .as_ref()
                .is_some_and(|heading| heading.text.to_lowercase() == title)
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

/// A slot of the page `page` showing `about`.
pub fn slot_statement(page: &str, slot: &Slot, about: Option<Reference>) -> NewAnnotation {
    let mut links = vec![NewAnnotationLink {
        role: LinkRole::SlotOf,
        reference: page_reference(page),
    }];
    links.extend(about.map(|reference| NewAnnotationLink {
        role: LinkRole::About,
        reference,
    }));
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
