//! A brief restored from another archive is history: its read position
//! counts another archive's commits, so it is never the start of a local
//! delta.

use super::*;

#[test]
fn a_restored_brief_does_not_hide_a_later_local_note() {
    let source = daemon_with_a_project();
    // The source archive's authored counter runs well past the target's.
    for n in 0..12 {
        lesson(&source, &format!("an older source lesson {n}"));
    }
    let startup = brief(&source, "restored-startup", StartSource::Startup);
    delivered(&source, &startup);
    after_queued_writes(&source);
    let delivery = startup["delivery"].as_str().unwrap().to_owned();
    let exported = source
        .daemon
        .writer()
        .archive()
        .committed_for(&delivery)
        .unwrap()
        .expect("the brief's receipt is committed");

    let target = daemon_with_a_project();
    target
        .daemon
        .writer()
        .archive()
        .restore_authored(exported)
        .unwrap();
    lesson(&target, "the otter release needs a local correction");
    let resume = brief(&target, "restored-resume", StartSource::Resume);
    let text = resume["prepared"]["text"].as_str().unwrap();
    assert!(
        text.contains("the otter release needs a local correction"),
        "{text}"
    );
    let reader = target.daemon.reads.reader().unwrap();
    let (row, _) = reader.delivery(&delivery).unwrap().unwrap();
    assert_eq!(row.events, ["delivered"], "the restored receipt is kept");
}
