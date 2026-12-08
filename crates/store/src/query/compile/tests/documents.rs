use super::*;
#[test]
fn documents_refuse_an_unproved_session_scope() {
    let error = compile("sessions | documents where purpose:context", &opts(&[])).unwrap_err();
    assert_eq!(error.kind(), polylogue_model::Code::InvalidQuery);
    assert!(
        error
            .to_string()
            .contains("no implicit session association")
    );
}
