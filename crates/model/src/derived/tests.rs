use super::*;

#[test]
fn an_extracted_product_states_how_often_it_is_right() {
    for product in PRODUCTS {
        if product.validity == Validity::Extracted {
            assert!(
                product
                    .figures
                    .iter()
                    .any(|figure| figure.contains("recision")),
                "{} has no precision figure",
                product.name
            );
        }
    }
}
