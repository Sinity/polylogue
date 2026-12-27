use super::*;
use crate::assets::AttachmentState;
use polylogue_model::Attachment;

/// The order in which a message and the body it names arrive makes no
/// difference: the statement keeps the name, and a read finds the body.
#[test]
fn a_body_that_arrives_after_the_message_naming_it_is_found() {
    let w = test_archive();
    let body = b"hello";
    let hash = BlobHash::of(body);
    let mut message = text_message("m", "s", Role::User, "see the file", None);
    message.blocks.push(Block::File(Attachment {
        blob: Some(hash),
        ..Attachment::default()
    }));
    w.store_reading(
        batch("i", Route::Live, 0, vec![row(0, message.clone())], &["s"]),
        None,
    )
    .unwrap();
    w.writer.flush().unwrap();
    let missing = || {
        let pool = ReadPool::open(&w.archive).unwrap();
        crate::verify::verify(
            &pool,
            &Arc::new(w.archive.blobs().unwrap()),
            None,
            &mut |_| Ok(()),
        )
        .unwrap()
        .problems
        .into_iter()
        .filter(|problem| problem.kind == crate::verify::ProblemKind::BodyMissing)
        .map(|problem| (problem.subject, problem.detail))
        .collect::<Vec<_>>()
    };
    let resolve = || {
        let pool = ReadPool::open(&w.archive).unwrap();
        let reader = pool.reader().unwrap();
        reader.attachment(&message.id, 1, 0).unwrap()
    };

    let absent = resolve();
    assert_eq!(absent.state, AttachmentState::Unavailable);
    assert_eq!(absent.source.blob, Some(hash));
    assert_eq!(absent.inline_blob(), None);
    assert_eq!(
        absent.refusals,
        [format!("the body it names is not stored: {hash}")]
    );
    let named = missing();
    assert_eq!(named.len(), 1);
    assert_eq!(named[0].0, format!("message:{}", message.id));
    assert!(
        named[0].1.starts_with(&format!("body {hash} named by i/")),
        "{named:?}"
    );

    let sender = w.writer.sender();
    sender
        .store_blob(w.archive.prepare_bytes(&body[..]).unwrap())
        .unwrap();
    let present = resolve();
    assert_eq!(present.state, AttachmentState::Available);
    assert_eq!(present.inline_blob(), Some(hash));
    assert_eq!(missing(), []);
}
