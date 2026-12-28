use super::*;
use crate::read::limit::ReadLimit;

/// A thread's statements are kept whether or not its reads have a limit, on
/// a pooled connection another request used before, under one text whatever
/// their literals; a thread that does not keep them shows none.
#[test]
fn a_thread_that_keeps_its_statements_shows_them_with_and_without_a_limit() {
    let archive = crate::fixture::writer::WriterArchive::new();
    let reads = archive.reads().unwrap();
    let limit = || ReadLimit::new(Duration::from_secs(60), Default::default());
    let read = |number: u32| {
        let reader = reads.reader().unwrap();
        let sql = format!("SELECT value + {number} FROM json_each('[1,2,3]')");
        let conn = reader.conn().unwrap();
        let mut statement = conn.prepare(&sql).unwrap();
        let rows = statement.query_map([], |row| row.get::<_, i64>(0)).unwrap();
        assert_eq!(rows.count(), 3);
    };
    let of = |thread: &str| kept_statements().into_iter().find(|k| k.thread == thread);
    std::thread::scope(|scope| {
        let ordinary = std::thread::Builder::new().name("kept-not".into());
        let ended = ordinary.spawn_scoped(scope, || {
            limit().scope(|| read(1));
            assert_eq!(of("kept-not"), None);
        });
        ended.unwrap().join().unwrap();
        let keeping = std::thread::Builder::new().name("kept-here".into());
        let ended = keeping.spawn_scoped(scope, || {
            keep_statements();
            read(2);
            limit().scope(|| read(3));
            of("kept-here").unwrap()
        });
        let kept = ended.unwrap().join().unwrap();
        let shape = "SELECT value + ? FROM json_each ( ? )";
        let ours: Vec<_> = kept
            .statements
            .iter()
            .filter(|statement| statement.sql.replace(' ', "") == shape.replace(' ', ""))
            .collect();
        assert_eq!(ours.len(), 1, "{kept:?}");
        assert_eq!(ours[0].runs, 2);
        assert!(ours[0].steps > 0);
        assert!(kept.steps >= ours[0].steps && kept.runs >= 2);
    });
}

/// The texts are bounded and the total is not: what is no longer kept apart
/// is still counted.
#[test]
fn a_text_beyond_the_kept_ones_is_counted_in_the_total() {
    let mut kept = Kept::default();
    let work = StatementCounters {
        vm_steps: 10,
        full_scan_steps: 1,
        sorts: 0,
        automatic_index_rows: 0,
    };
    let texts = TEXTS + 5;
    for n in 0..texts {
        kept.add(
            &format!("SELECT a{n} FROM t").into(),
            work,
            Duration::from_micros(3),
        );
    }
    let shown = kept.shown("worker".into());
    assert_eq!((shown.runs, shown.steps), (texts as u64, 10 * texts as u64));
    assert_eq!(shown.elapsed_us, 3 * texts as u64);
    assert_eq!(shown.statements.len(), SHOWN);
    assert_eq!(shown.statements_left_out, (TEXTS - SHOWN) as u64);
}
