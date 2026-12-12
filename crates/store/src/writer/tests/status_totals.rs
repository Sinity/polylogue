//! Measure only the session table writes and the readers they supply.
//! Run in a separate process for meaningful process-wide allocator deltas.
#![cfg(all(target_os = "linux", target_env = "gnu"))]

use super::test_archive;
use crate::{ReadPool, Reader};
use std::time::{Duration, Instant};

#[allow(unsafe_code)]
fn heap_bytes() -> i64 {
    // SAFETY: glibc returns allocator counters by value. Include large mmap allocations.
    let info = unsafe { libc::mallinfo2() };
    (info.uordblks + info.hblkhd) as i64
}

#[allow(unsafe_code)]
fn cpu() -> Duration {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: the output points to a writable timespec for the entire call.
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) },
        0
    );
    Duration::new(time.tv_sec as u64, time.tv_nsec as u32)
}

#[derive(Default)]
struct Samples {
    wall: Vec<Duration>,
    cpu: Duration,
}

impl Samples {
    fn measure(&mut self, work: impl FnOnce()) {
        let start_cpu = cpu();
        let start = Instant::now();
        work();
        let elapsed = start.elapsed();
        self.cpu += cpu() - start_cpu;
        self.wall.push(elapsed);
    }

    fn report(mut self, phase: &str) {
        self.wall.sort_unstable();
        let n = self.wall.len();
        eprintln!(
            "{phase} n={n} p50_us={} p95_us={} total_cpu_us={}",
            self.wall[n / 2].as_micros(),
            self.wall[n * 95 / 100].as_micros(),
            self.cpu.as_micros()
        );
    }
}

const NOW: i64 = 86_400_000;

fn refresh(reader: &Reader<'_>, now: i64, sessions: u64, updates: u64) {
    let status = reader.status(&[]).unwrap();
    assert_eq!(status.sessions_physical, sessions);
    assert_eq!(status.messages, 2 * sessions + updates);
    assert_eq!(status.tool_calls, sessions);
    let origins = reader.origin_sessions().unwrap();
    assert_eq!(origins.iter().map(|o| o.sessions).sum::<u64>(), sessions);
    let live = reader.running_candidates(now).unwrap();
    assert_eq!(live.roots().len(), 3);
    std::hint::black_box(live.at(now));
}

#[test]
#[ignore = "compares native session writes and status reads on 40,000 sessions"]
fn status_projection_cost() {
    let mut w = test_archive();
    w.writer.stop();
    // The installed index is a symlink. SQLite creates the WAL beside its target.
    let path = w.archive.index_db().canonicalize().unwrap();
    let mut db = crate::archive::open_write(&path, 64).unwrap();
    db.pragma_update(None, "wal_autocheckpoint", 0).unwrap();
    db.query_row("PRAGMA main.wal_checkpoint(TRUNCATE)", [], |r| {
        r.get::<_, i64>(0)
    })
    .map(|busy| assert_eq!(busy, 0))
    .unwrap();
    let mut wal = path.into_os_string();
    wal.push("-wal");
    let bytes = || std::fs::metadata(&wal).unwrap().len();
    let mut seed = Samples::default();
    seed.measure(|| {
        let tx = db.transaction().unwrap();
        let commit = crate::archive::bump_counter(&tx).unwrap();
        tx.execute(
            "WITH RECURSIVE seq(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM seq WHERE n<40000)
             INSERT INTO session(pk,id,origin,native_id,kind,commit_number,message_count,tool_call_count,
                                 last_active_at,last_active_precision,live_facts)
             SELECT n,'test-'||(n%9)||':'||n,'test-'||(n%9),n,'main',?1,2,1,n,'ms',
                    CASE WHEN n IN (3,9,32764) THEN json_object('root',json_object('boot','test','pid',n,'start',1)) END
             FROM seq", [commit]).unwrap();
        tx.commit().unwrap();
    });
    seed.report("insert");
    let mut before = bytes();
    eprintln!("insert_wal_bytes={before}");
    let pool = ReadPool::with_budget(&w.archive, 2, 128 << 20).unwrap();
    let pinned = pool.reader().unwrap();
    pinned.take_page_reads().unwrap();
    let heap = heap_bytes();
    let mut cold = Samples::default();
    cold.measure(|| refresh(&pinned, NOW, 40_000, 0));
    eprintln!(
        "cold_heap_delta_bytes={} cold_page_reads={}",
        heap_bytes() - heap,
        pinned.take_page_reads().unwrap()
    );
    cold.report("cold");
    let mut warm = Samples::default();
    for _ in 0..100 {
        warm.measure(|| refresh(&pinned, NOW, 40_000, 0));
    }
    warm.report("warm");

    let mut updates = 0;
    let mut sessions = 40_000;
    for (rows, rounds) in [(1, 100), (601, 20)] {
        let mut writes = Samples::default();
        let mut reads = Samples::default();
        for round in 0..rounds {
            writes.measure(|| {
                let tx = db.transaction().unwrap();
                let commit = crate::archive::bump_counter(&tx).unwrap();
                tx.execute(
                    "UPDATE session SET message_count=message_count+1, last_active_at=?1, summary_commit_number=?2
                     WHERE pk BETWEEN 1000 AND 999+?3", (NOW+round,commit,rows)).unwrap();
                if round % 10 == 0 {
                    crate::session_row::remove(&tx, sessions as i64, &format!("test-{}:{sessions}",sessions%9),commit).unwrap();
                    sessions -= 1;
                }
                tx.commit().unwrap();
            });
            updates += rows;
            let reader = pool.reader().unwrap();
            reads.measure(|| refresh(&reader, NOW + round, sessions, updates));
        }
        eprintln!("rows_per_commit={rows} wal_bytes={}", bytes() - before);
        before = bytes();
        writes.report("write");
        reads.report("changed");
    }
    let mut old = Samples::default();
    for _ in 0..5 {
        old.measure(|| refresh(&pinned, NOW, 40_000, 0));
    }
    old.report("old_snapshot");
    let current = pool.reader().unwrap();
    refresh(&current, NOW * 2, sessions, updates);
    let instance = current.read_position().unwrap().index_instance;
    w.archive.advance_index_instance_for_test().unwrap();
    assert!(current.check().is_err());
    drop((pinned, current));
    let next = pool.reader().unwrap();
    assert_ne!(instance, next.read_position().unwrap().index_instance);
    let mut rotated = Samples::default();
    rotated.measure(|| refresh(&next, NOW * 2, sessions, updates));
    rotated.report("new_instance");
}
