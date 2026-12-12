//! Byte ranges of the sources that supplied a spliced execution tree.
use super::{Query, QueryError, Span, walk};
use std::ops::Range;

#[derive(Clone, Debug)]
pub(crate) struct Diagnostics {
    pub text: String,
    saved: Vec<SavedSource>,
}

#[derive(Clone, Debug)]
struct SavedSource {
    range: Range<usize>,
    name: String,
    parent: usize,
}

impl Diagnostics {
    pub fn new(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            saved: vec![],
        }
    }

    pub fn include(&mut self, query: &mut Query, name: &str, text: &str, parent: usize) -> usize {
        self.text.push('\n');
        let start = self.text.len();
        self.text.push_str(text);
        self.saved.push(SavedSource {
            range: start..self.text.len() + 1,
            name: name.to_owned(),
            parent,
        });
        map_spans(query, |span| {
            span.start = start + text.floor_char_boundary(span.start.min(text.len()));
            span.end = start + text.ceil_char_boundary(span.end.min(text.len()));
        });
        start
    }

    /// Present the original source of an error and place it at the
    /// enclosing source in the caller.
    pub fn locate(&self, mut error: QueryError) -> QueryError {
        let Some(mut position) = (match &error {
            QueryError::Invalid { position, .. }
            | QueryError::BadValue { position, .. }
            | QueryError::UnknownField { position, .. } => Some(*position),
            QueryError::Language { error, .. } => Some(error.position),
            _ => None,
        }) else {
            return error;
        };
        for source in self.saved.iter().rev() {
            if !source.range.contains(&position) {
                continue;
            }
            let relative = position - source.range.start;
            let text = &self.text[source.range.start..source.range.end - 1];
            match &mut error {
                QueryError::Invalid { position, .. } | QueryError::BadValue { position, .. } => {
                    *position = relative
                }
                QueryError::Language { error, .. } => {
                    error.position = source.parent;
                    error.length = 0;
                    error.suggestion = None;
                }
                _ => {}
            }
            error = error.inside_saved(&source.name, text, source.parent);
            position = source.parent;
        }
        error
    }
}

/// A stored tree has semantic syntax and no original source coordinates.
pub(crate) fn clear_spans(query: &mut Query) {
    map_spans(query, |span| *span = Span::default());
}

fn map_spans(query: &mut Query, map: impl Fn(&mut Span)) {
    walk(
        query,
        &mut |query| {
            for stage in &mut query.transforms {
                map(&mut stage.span);
            }
            for attachment in &mut query.attach {
                map(&mut attachment.span);
            }
            Ok(())
        },
        &mut |condition, _| {
            map(&mut condition.span);
            Ok(())
        },
    )
    .expect("mapping source ranges is infallible");
}
