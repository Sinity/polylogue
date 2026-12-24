//! The kind declaration constrains the value schema of accepted and stored annotations alike.
//! Value schemas are inlined before embedding, so their references cannot
//! accidentally point at another schema document's definitions.
use super::*;
use crate::annotation::{AnnotationKind, KeyShape, ValueShape};
use schemars::{JsonSchema, Schema};

fn shape<T: JsonSchema>() -> Json {
    let mut generator = schemars::generate::SchemaSettings::default()
        .with(|settings| settings.inline_subschemas = true)
        .into_generator();
    let mut schema = generator.root_schema_for::<T>();
    schema.remove("$schema");
    schema.remove("title");
    schema.to_value()
}
fn nullable(schema: Json) -> Json {
    serde_json::json!({"anyOf":[{"type":"null"},schema]})
}
fn either(left: Json, right: Json) -> Json {
    serde_json::json!({"anyOf":[left,right]})
}

pub(super) fn value_shape(kind: AnnotationKind) -> Json {
    match kind.spec().value {
        ValueShape::Text => shape::<String>(),
        ValueShape::OptionalText => shape::<Option<String>>(),
        ValueShape::Tag => nullable(shape::<Tag>()),
        ValueShape::Outcome => shape::<Outcome>(),
        value @ (ValueShape::Claim | ValueShape::Finding | ValueShape::Question) => {
            let mut detail = shape::<Claim>();
            if value == ValueShape::Finding {
                detail["properties"]["outcomes"] = serde_json::json!({"type":"null"})
            }
            if value == ValueShape::Question {
                detail["properties"]["check"] = serde_json::json!({"type":"null"})
            }
            either(shape::<String>(), detail)
        }
        ValueShape::Decision => {
            serde_json::json!({"anyOf":[shape::<String>(),shape::<Decision>(),shape::<Assignment>()]})
        }
        ValueShape::Forecast => shape::<Forecast>(),
        ValueShape::Judgment => nullable(either(shape::<String>(), shape::<Judgment>())),
        ValueShape::Comparison => shape::<Comparison>(),
        ValueShape::Rubric => shape::<Rubric>(),
        ValueShape::RubricRun => shape::<RubricRun>(),
        ValueShape::RubricValue => shape::<RubricValue>(),
        ValueShape::Study => shape::<Study>(),
        ValueShape::Method => shape::<Method>(),
        ValueShape::SavedQuery => shape::<SavedQuery>(),
        ValueShape::Signal => shape::<shared_signals::Rule>(),
        ValueShape::Page => shape::<Page>(),
        ValueShape::Slot => shape::<Slot>(),
        ValueShape::Member => nullable(shape::<Member>()),
        ValueShape::Role => shape::<Role>(),
        ValueShape::Message => shape::<SentMessage>(),
        ValueShape::Setting => shape::<Setting>(),
        ValueShape::Seen => shape::<Seen>(),
    }
}
pub(crate) fn constrain(schema: &mut Schema) {
    let conditions:Vec<_>=AnnotationKind::ALL.iter().map(|kind|{
        let mut required=Vec::new();
        let mut key=match kind.spec().key {
            KeyShape::None=>serde_json::json!({"type":"null"}),
            KeyShape::Optional=>nullable(serde_json::json!({"type":"string","minLength":1})),
            KeyShape::Required=>{required.push("key");serde_json::json!({"type":"string","minLength":1})}
        };
        if kind.spec().value==ValueShape::Judgment {key=serde_json::json!({"type":"string","enum":["accepted","rejected","deferred"]})}
        if !matches!(kind.spec().value,ValueShape::OptionalText|ValueShape::Tag|ValueShape::Judgment|ValueShape::Member) {required.push("value");}
        serde_json::json!({"if":{"properties":{"kind":{"const":kind.as_str()}},"required":["kind"]},"then":{"properties":{"key":key,"value":value_shape(*kind)},"required":required}})
    }).collect();
    schema.insert("allOf".into(), Json::Array(conditions));
}
