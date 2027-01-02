//! Only the display order can change. Query ordinals, cursors, counts,
//! accepted runs and the terminal's remembered references stay untouched.
use crate::protocol::{
    line::{Discovery, Match},
    query::{Answer, Rows},
};
use command_surface::TextStyle;
use polylogue_render::{html, results, terminal};
use std::fmt::Write as _;

pub(crate) enum DiscoveryView<'a> {
    Cli {
        width: Option<usize>,
        style: TextStyle,
    },
    References,
    Web(&'a [String]),
}

pub(crate) fn discovery(found: &Discovery, view: DiscoveryView<'_>) -> String {
    let web = matches!(view, DiscoveryView::Web(_));
    let (begin, end) = if web { ("<p>", "</p>") } else { ("", "") };
    let show = |s: &str| {
        if web {
            html::escape(s)
        } else {
            terminal::escape(s)
        }
    };
    let link = |reference: &str| {
        if web && let Some(url) = html::reference_url(reference) {
            format!("<a href=\"{}\">{}</a>", html::escape(&url), show(reference))
        } else {
            show(reference)
        }
    };
    let mut out = String::new();
    let hit = |out: &mut String, reason: &str, item: &Match| {
        write!(
            out,
            "{begin}{reason} · {} · {}",
            show(&item.label),
            link(&item.reference.to_string())
        )
        .unwrap();
        if let Some(about) = &item.about {
            write!(out, " · about {}", link(about)).unwrap();
        }
        writeln!(out, "{end}").unwrap();
    };
    let content = match found.content.as_deref() {
        Some(Answer::Rows(rows)) => Some(rows.as_ref()),
        _ => None,
    };
    let mut promoted = Vec::new();
    for title in &found.titles {
        if let Some(index) = content
            .and_then(|rows| rows.references.as_ref())
            .and_then(|refs| refs.iter().position(|r| r == &title.reference))
        {
            promoted.push(index);
        } else {
            hit(&mut out, "Exact title", title);
        }
    }
    if let Some(rows) = content {
        let (data, order) = display_order(rows, &promoted);
        writeln!(
            out,
            "{begin}Content query · {}{end}",
            show(&results::summary(&data))
        )
        .unwrap();
        if !rows.rows.is_empty() || !rows.incomplete.is_empty() {
            let mut table = Vec::new();
            match view {
                DiscoveryView::Web(notes) => results::linked_html(&data, &mut table, true, notes),
                DiscoveryView::References => results::referenced(&data, &mut table),
                DiscoveryView::Cli { width, style } => results::ordered_listing(
                    &data,
                    style == TextStyle::Ansi,
                    width,
                    &order,
                    &mut table,
                ),
            }
            .expect("a listing writes to a vector");
            out.push_str(&String::from_utf8_lossy(&table));
        }
    }
    for note in &found.authored {
        hit(&mut out, "Authored", note);
    }
    for gap in &found.missing {
        writeln!(out, "{begin}Unknown · {}{end}", show(gap)).unwrap();
    }
    for query in &found.more {
        writeln!(out, "{begin}More matches · {}{end}", show(query)).unwrap();
    }
    writeln!(out, "{begin}Use a reference to open or act on one hit. Query actions apply only to content matches.{end}").unwrap();
    out
}

/// The same hit renderer needs the same row, reference and hit block together.
/// Promote only rows whose identity matches a title on this page.
fn display_order(rows: &Rows, promoted: &[usize]) -> (serde_json::Value, Vec<usize>) {
    if promoted.is_empty() {
        return (
            serde_json::to_value(rows).expect("listing serializes"),
            Vec::new(),
        );
    }
    let mut order: Vec<_> = (0..rows.rows.len()).collect();
    order.sort_by_key(|i| !promoted.contains(i));
    let mut display = rows.clone();
    for (to, &from) in order.iter().enumerate() {
        display.rows[to].clone_from(&rows.rows[from]);
        if promoted.contains(&from)
            && let Some(title) = rows.rows[from].get("title").and_then(|v| v.as_str())
        {
            display.rows[to].insert(
                "title".into(),
                format!("Exact title and content · {title}").into(),
            );
        }
        if let (Some(target), Some(source)) = (&mut display.references, &rows.references) {
            target[to].clone_from(&source[from]);
        }
        if let (Some(target), Some(source)) =
            (&mut display.short_references, &rows.short_references)
        {
            target[to].clone_from(&source[from]);
        }
    }
    display.hits = order
        .iter()
        .enumerate()
        .filter_map(|(to, from)| {
            rows.hits
                .get(&from.to_string())
                .map(|r| (to.to_string(), r.clone()))
        })
        .collect();
    (
        serde_json::to_value(display).expect("listing serializes"),
        order,
    )
}
