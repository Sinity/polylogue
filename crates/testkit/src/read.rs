//! Check delivered fragments in reading order without repeating the request.
use polylogue_model::{
    BlobHash,
    read::{ItemKind, ItemPlace, ReadItem, Source},
};

#[derive(Debug, Default)]
pub struct Items {
    items: Vec<ReadItem>,
    open: Option<Partial>,
}

#[derive(Debug)]
struct Partial {
    start: ItemPlace,
    next: u64,
    total: u64,
    source: Option<Source>,
    heading: Option<Box<ItemKind>>,
    body: String,
}

impl Items {
    pub fn push(&mut self, item: &ReadItem) {
        let (text, position, until, total, source, heading) = match &item.kind {
            ItemKind::Fragment {
                text,
                position,
                until,
                total,
            } => (text, position, *until, *total, None, None),
            ItemKind::TextPiece {
                text,
                position,
                until,
                total,
                heading,
                ..
            } => (
                text,
                position,
                *until,
                *total,
                Some(&item.source),
                heading.clone(),
            ),
            _ => {
                assert!(self.is_complete(), "whole item interrupted a fragment");
                self.items.push(item.clone());
                return;
            }
        };
        let partial = self.open.get_or_insert_with(|| Partial {
            start: *position,
            next: 0,
            total,
            source: source.cloned(),
            heading,
            body: String::new(),
        });
        // The row number is local to a delivered page. The in-row record,
        // item ordinal and original digest travel with every piece.
        assert_eq!(position.selection.record, partial.start.selection.record);
        assert_eq!(position.item, partial.start.item);
        assert_eq!(position.item_hash, partial.start.item_hash);
        assert_eq!(partial.source.as_ref(), source);
        assert_eq!(partial.total, total);
        assert_eq!(
            partial.next, position.character,
            "gap or replay at {position:?}"
        );
        assert!(
            partial.next < until && until <= total,
            "{position:?}..{until}/{total}"
        );
        assert_eq!(text.chars().count() as u64, until - partial.next);
        partial.body.push_str(text);
        partial.next = until;
        if until == total {
            let Partial {
                start,
                body,
                source,
                heading,
                ..
            } = self.open.take().unwrap();
            self.items.push(if let Some(source) = source {
                let kind = match heading {
                    None => ItemKind::Text { text: body },
                    // An item cut along its text, with what its first piece
                    // showed above the text.
                    heading => ItemKind::TextPiece {
                        text: body,
                        position: start,
                        until: total,
                        total,
                        opens_inside: None,
                        heading,
                    },
                };
                ReadItem { source, kind }
            } else {
                assert_eq!(BlobHash::of(body.as_bytes()), position.item_hash);
                let decoded: ReadItem = serde_json::from_str(&body).unwrap();
                assert!(
                    !matches!(
                        decoded.kind,
                        ItemKind::Fragment { .. } | ItemKind::TextPiece { .. }
                    ),
                    "nested fragment"
                );
                decoded
            });
        }
    }

    pub fn extend(&mut self, items: &[ReadItem]) {
        for item in items {
            self.push(item);
        }
    }

    pub fn is_complete(&self) -> bool {
        self.open.is_none()
    }

    pub fn items(&self) -> &[ReadItem] {
        &self.items
    }

    pub fn finish(self) -> Vec<ReadItem> {
        if let Some(partial) = self.open {
            panic!(
                "incomplete item at {:?}, through {} of {}",
                partial.start, partial.next, partial.total
            );
        }
        self.items
    }
}
