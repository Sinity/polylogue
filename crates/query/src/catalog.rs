//! The language vocabulary is projected from the product's execution registry.
use crate::{ast::Unit, fields, units};
use polylogue_model::{LockExt, ReferenceKind};
use query_language::catalog::{Catalog, Field, FieldKind, Pattern, ReferenceForm, UnknownRule};
use std::sync::{Arc, Mutex};

pub const MEASURE: &str = "measure";
pub const SAMPLE: &str = "sample";

/// Words that name a session by position; a saved name cannot be one.
pub const REFERENCE_WORDS: [&str; 3] = ["self", "here", "latest"];

fn field(value: &fields::Field, name: String, origins: &[String]) -> Field {
    use fields::Kind;
    let target = fields::reference_target(value.unit, value.name);
    let kind = if value.value_kind == Some(crate::ColKind::Ids) {
        FieldKind::List(Box::new(FieldKind::Reference))
    } else if target.is_some() && value.column_kind() == crate::ColKind::Text {
        FieldKind::Reference
    } else if value.unit == Unit::Sessions && value.name == "cwd" {
        FieldKind::Subtree
    } else if matches!(
        (value.unit, value.name),
        (Unit::Sessions, "path") | (Unit::ToolCalls, "path" | "command")
    ) {
        // Their own rules look for the text anywhere in the value.
        FieldKind::Substring
    } else {
        match value.kind {
            Kind::Match | Kind::Special => FieldKind::Exact,
            Kind::Prefix => FieldKind::Reference,
            Kind::Substring => FieldKind::Substring,
            Kind::Subtree => FieldKind::Subtree,
            Kind::Number => FieldKind::Number,
            Kind::Money => FieldKind::Money,
            Kind::Duration => FieldKind::Duration,
            Kind::Time => FieldKind::Time,
            Kind::Bool => FieldKind::Bool,
        }
    };
    let reference = matches!(kind, FieldKind::Reference)
        || matches!(&kind, FieldKind::List(element) if **element == FieldKind::Reference);
    let related = name
        .split_once('.')
        .is_some_and(|(prefix, _)| matches!(prefix, "call" | "child"));
    let pattern = if value.scalar
        && value.column_kind() == crate::ColKind::Text
        && !value.origin_values
        && !related
    {
        Pattern::Scalar
    } else {
        Pattern::LiteralOnly
    };
    Field {
        name,
        kind,
        pattern,
        values: if value.origin_values {
            origins.to_vec()
        } else {
            value
                .values
                .into_iter()
                .flatten()
                .map(|v| (*v).to_owned())
                .collect()
        },
        unknown: value
            .stored_unknown
            .map_or(UnknownRule::Unknown, |v| UnknownRule::Word(v.into())),
        help: value.help.into(),
        read_as: value.help.into(),
        unit: if reference {
            target.map(|unit| unit.name().into())
        } else {
            Some(value.unit.name().into())
        },
    }
}

/// The language catalog for these origins. It depends on nothing else, so
/// each origin list's catalog is built once and shared.
pub fn catalog(origins: &[String]) -> Arc<Catalog> {
    static BUILT: Mutex<Vec<(Vec<String>, Arc<Catalog>)>> = Mutex::new(Vec::new());
    let mut built = BUILT.locked();
    if let Some((_, catalog)) = built.iter().find(|(known, _)| known.as_slice() == origins) {
        return catalog.clone();
    }
    let catalog = Arc::new(build(origins));
    built.push((origins.to_vec(), catalog.clone()));
    catalog
}

/// `catalog` with the fields a query names from the archive.
pub(crate) fn with_asked(catalog: &mut Catalog, asked: &crate::asked::AskedFields) {
    let declare = |fields: &mut Vec<Field>, prefix: Option<&str>, unit: Unit| {
        for defined in crate::asked::of_unit(asked, unit) {
            let name = match prefix {
                Some(prefix) => format!("{prefix}.{}", defined.name),
                None => defined.name.to_owned(),
            };
            if !fields.iter().any(|field| field.name == name) {
                fields.push(field(defined, name, &[]));
            }
        }
    };
    for unit in Unit::all() {
        let spec = units::spec(unit);
        let Some(declared) = catalog.units.iter_mut().find(|u| u.name == spec.name) else {
            continue;
        };
        declare(&mut declared.fields, None, unit);
        if fields::has_session(unit) {
            declare(&mut declared.fields, None, Unit::Sessions);
        }
        for relation in spec.relations {
            declare(&mut declared.fields, Some(relation.prefix), relation.target);
        }
    }
}

fn build(origins: &[String]) -> Catalog {
    let mut catalog = Catalog::new("sessions");
    catalog.namespace = Some("pl".into());
    catalog.functions.push(query_language::catalog::Function {
        name: "program".into(),
        arguments: 1,
        result: FieldKind::Exact,
        help: "The program invoked by a command".into(),
    });
    use query_language::catalog::{Extension, ExtensionPosition, ExtensionSlot};
    catalog.extensions.push(Extension {
        name: MEASURE.into(),
        position: ExtensionPosition::Transform,
        arguments: vec![
            ExtensionSlot::Value,
            ExtensionSlot::Optional(vec![
                ExtensionSlot::Keyword("by".into()),
                ExtensionSlot::List(Box::new(ExtensionSlot::Expression)),
            ]),
        ],
        help: "Measure the selected sessions".into(),
    });
    let named =
        |word: &str, slot| ExtensionSlot::Optional(vec![ExtensionSlot::Keyword(word.into()), slot]);
    catalog.extensions.push(Extension {
        name: SAMPLE.into(),
        position: ExtensionPosition::Transform,
        arguments: vec![
            ExtensionSlot::Value,
            named("seed", ExtensionSlot::Value),
            named("within", ExtensionSlot::Expression),
        ],
        help: "Keep N rows drawn at random, the same ones for the same seed (1 when none is given); `within F` keeps N for each value of F".into(),
    });
    catalog.units = Unit::all()
        .map(|unit| {
            let spec = units::spec(unit);
            let mut declarations: Vec<Field> = fields::FIELDS
                .iter()
                .filter(|f| f.unit == unit)
                .map(|f| field(f, f.name.into(), origins))
                .collect();
            // These two ask about the session's calls, whose own fields hold
            // the text.
            if unit == Unit::Sessions {
                for field in &mut declarations {
                    if matches!(field.name.as_str(), "tool" | "path") {
                        field.pattern = Pattern::Exists(Unit::ToolCalls.name().into());
                    }
                }
            }
            if fields::has_session(unit) {
                if !declarations.iter().any(|field| field.name == "session") {
                    declarations.push(Field {
                        name: "session".into(),
                        kind: FieldKind::Reference,
                        unit: fields::reference_target(unit, "session")
                            .map(|unit| unit.name().into()),
                        help: "The session containing this row".into(),
                        ..Field::default()
                    });
                }
                for f in fields::FIELDS.iter().filter(|f| f.unit == Unit::Sessions) {
                    if !declarations.iter().any(|d| d.name == f.name) {
                        declarations.push(field(f, f.name.into(), origins));
                    }
                }
            }
            for relation in spec.relations {
                for f in fields::FIELDS.iter().filter(|f| f.unit == relation.target) {
                    declarations.push(field(f, format!("{}.{}", relation.prefix, f.name), origins));
                }
            }
            query_language::catalog::Unit {
                name: spec.name.into(),
                sequence_unit: Some("tool_calls".into()),
                order_scope: (unit == Unit::ToolCalls).then(|| "session_tool_calls".into()),
                fields: declarations,
                identity: spec
                    .identity
                    .iter()
                    .map(|name| (*name).to_owned())
                    .collect(),
                default_order: spec.main_time.into_iter().map(str::to_owned).collect(),
                main_time: spec.main_time.map(str::to_owned),
                ..query_language::catalog::Unit::default()
            }
        })
        .collect();
    use ReferenceKind as Kind;
    catalog.references = [
        (Kind::Session, Some(":")),
        (Kind::Message, Some(":")),
        (Kind::Block, None),
        (Kind::Tool, Some("#")),
        (Kind::Document, Some(":")),
        (Kind::Event, None),
        (Kind::Span, Some("#")),
        (Kind::Annotation, None),
        (Kind::Alternate, None),
        (Kind::Delivery, None),
        (Kind::Run, None),
        (Kind::Page, None),
        (Kind::File, Some("@")),
    ]
    .into_iter()
    .map(|(kind, marker)| ReferenceForm::Prefix {
        prefix: format!("{}:", kind.as_str()),
        marker: marker.map(str::to_owned),
    })
    .chain(
        ["@", "http://", "https://"]
            .into_iter()
            .map(ReferenceForm::prefix),
    )
    .collect();
    catalog.references.extend(
        origins
            .iter()
            .map(|origin| ReferenceForm::prefix(format!("{origin}:"))),
    );
    catalog
        .references
        .extend(REFERENCE_WORDS.into_iter().map(ReferenceForm::word));
    catalog
        .references
        .push(ReferenceForm::Identifier { min_length: 8 });
    catalog
}

pub use query_language::catalog::{AGGREGATES, FUNCTIONS, TRANSFORMS};
pub use query_language::complete::{Completion, CompletionKind};
pub fn complete(text: &str, position: usize, catalog: &Catalog) -> Vec<Completion> {
    query_language::complete::complete(text, position, catalog)
}

/// The unit a typed address names. This is pure product vocabulary;
/// membership and source availability remain Store responsibilities.
pub fn reference_unit(reference: &polylogue_model::Reference) -> Option<Unit> {
    use polylogue_model::Reference;
    Some(match reference {
        Reference::Session(_) => Unit::Sessions,
        Reference::Message(_) | Reference::MessageRange { .. } => Unit::Messages,
        Reference::Block { .. } => Unit::Blocks,
        Reference::ToolCall(..) => Unit::ToolCalls,
        Reference::Document(_) => Unit::Documents,
        Reference::Event(_) => Unit::Events,
        Reference::Annotation(_) => Unit::Annotations,
        Reference::Delivery(_) => Unit::Deliveries,
        Reference::Span { container, .. } => return reference_unit(container),
        _ => return None,
    })
}
