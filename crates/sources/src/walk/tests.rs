use super::*;
use polylogue_model::Json;

/// Every value told, by its written-out path.
#[derive(Default)]
struct Told(Vec<(String, JsonType, bool, bool)>);

impl Shape for Told {
    type At = ();

    fn below(&mut self, (): (), step: Step<'_>) -> Option<()> {
        (step != Step::Key("skipped")).then_some(())
    }

    fn value(&mut self, (): (), met: Met<'_>, path: &Path<'_>) {
        let path = path.steps().into_iter().map(|step| match step {
            Step::Key(key) => format!(".{key}"),
            Step::Element => "[]".into(),
        });
        self.0
            .push((path.collect(), met.json_type, met.integer, met.leaf));
    }
}

/// A decoded value and its bytes are walked alike, a place nothing is made
/// of is passed over, and each value is told after what it holds.
#[test]
fn decoded_values_and_their_bytes_are_walked_alike() {
    let bytes = r#"{"a":[1,-2.5,1e400,184467440737095516160,-0],"skipped":{"x":[1]},"b":{"c":null,"d":{},"e":[]},"f":"text"}"#;
    let mut read = Told::default();
    let mut decoder = serde_json::Deserializer::from_reader(bytes.as_bytes());
    Walk::new(&mut read, ()).deserialize(&mut decoder).unwrap();
    let mut decoded = Told::default();
    let value: Json = serde_json::from_str(bytes).unwrap();
    Walk::new(&mut decoded, ()).deserialize(&value).unwrap();
    assert_eq!(read.0, decoded.0);
    use JsonType::*;
    let told = |path: &str, json_type, integer, leaf| (path.to_owned(), json_type, integer, leaf);
    assert_eq!(
        read.0,
        [
            told(".a[]", Number, true, true),
            told(".a[]", Number, false, true),
            told(".a[]", Number, false, true),
            told(".a[]", Number, true, true),
            told(".a[]", Number, true, true),
            told(".a", Array, false, false),
            told(".b.c", Null, false, true),
            told(".b.d", Object, false, true),
            told(".b.e", Array, false, true),
            told(".b", Object, false, false),
            told(".f", String, false, true),
            told("", Object, false, false),
        ]
    );
}
