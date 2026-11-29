use super::*;
use crate::fault::{self, Action};

#[test]
fn a_zip_group_commits_all_member_links_or_retries_after_an_uncommitted_tail() {
    for point in ["segment.after_sync", "capture.after_commit"] {
        fault::clear();
        let dir = tempfile::tempdir().unwrap();
        let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
        let writer = Writer::start(&archive).unwrap();
        let store = Arc::new(archive.blobs().unwrap());
        fault::arm(point, "", Action::Fail, 0, 1);
        let outcomes = writer
            .store_group(linked(&archive, "interrupted", false))
            .unwrap();
        assert!(outcomes.iter().all(Result::is_err), "{point}: {outcomes:?}");
        fault::clear();
        let committed = point == "capture.after_commit";
        let db = crate::archive::open_read(&archive.paths.inputs_db()).unwrap();
        for table in ["input", "revision", "extent", "blob", "observation"] {
            let count: i64 = db
                .query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))
                .unwrap();
            assert_eq!(count, i64::from(committed), "{point} {table}");
        }
        assert_eq!(
            db.query_row("SELECT count(*) FROM container_member", [], |r| r
                .get::<_, i64>(0))
                .unwrap(),
            i64::from(committed)
        );
        drop(writer);
        let writer = Writer::start(&archive).unwrap();
        let results = writer
            .store_group(linked(&archive, "exact-retry", false))
            .unwrap();
        assert!(results.iter().all(Result::is_ok), "{results:?}");
        assert!(
            results
                .iter()
                .all(|result| result.as_ref().unwrap().stored.already_stored == committed)
        );
        assert_eq!(
            db.query_row("SELECT count(*) FROM blob", [], |r| r.get::<_, i64>(0))
                .unwrap(),
            1
        );
        let extent = store
            .extent(&hashed_blobs::Hash(BlobHash::of(MEMBER).0))
            .unwrap();
        let length = std::fs::metadata(archive.paths.archive_dir().join(&extent.segment))
            .unwrap()
            .len();
        let results = writer
            .store_group(linked(&archive, "duplicate", false))
            .unwrap();
        assert!(results.iter().all(Result::is_ok));
        assert_eq!(
            std::fs::metadata(archive.paths.archive_dir().join(&extent.segment))
                .unwrap()
                .len(),
            length
        );
    }
    fault::clear();
}
