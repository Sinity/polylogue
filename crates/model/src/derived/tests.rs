use super::*;

/// The reference page written from the declarations.
fn markdown(products: &[Construct]) -> String {
    let mut out = String::from(
        "# Derived data\n\nGenerated from the product declarations. Session products read parsed rows; read-time products may read settings, notes and the query clock.\n",
    );
    for p in products {
        out.push_str(&format!("\n## {} ({})\n\n{}\n\nKind: {:?}. Unit: {}. Denominator: {}.\n\nUnknown: {}.\n\nReads: {}.\n",p.name,p.catalog,p.represents,p.validity,p.unit,p.denominator.unwrap_or("none"),p.unknown,p.reads.join(", ")));
        for param in p.parameters {
            out.push_str(&format!(
                "\nParameter: {} = {} {}.\n",
                param.name, param.value, param.unit
            ));
        }
        out.push_str(&format!("\nTests: {}.\n", p.tests.join(", ")));
        for figure in p.figures {
            out.push_str(&format!("\nEvidence: {figure}.\n"));
        }
    }
    out
}

#[test]
fn the_docs_derived_page_equals_the_declarations() {
    let products = [
        SESSION_LINEAGE,
        SESSION_COUNTS,
        SESSION_SPAN,
        SESSION_TIME,
        OUTLOOK,
        FACETS,
        COMPARE,
    ];
    assert_eq!(
        markdown(&products),
        include_str!("../../../../docs/derived.md")
    );
}
