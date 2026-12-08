//! Measures semantic search over a synthetic archive of a given size: an
//! index of that many messages written through the real writer, each with
//! one prose text and one stored vector. It reports what walking the prose
//! costs, what loading the compact search form from `vectors.db` costs,
//! what its file beside the index costs to write and read, what the process
//! then holds, how long scoring every text takes, and how long the first
//! page of an unfiltered `similar:` query takes from compiling it to its
//! last row.
//!
//! Usage: `cargo run --release -p polylogue-store --features fixture
//! --example vector_search DIR TEXTS [DIMS]`. `DIR` receives a new archive
//! of `TEXTS` messages with random unit vectors of `DIMS` values (1024
//! unless given); a `DIR` that already holds them is measured as it is.
use polylogue_model::{Block, Role, Session, SessionKind};
use polylogue_store::fixture::writer::{WriterArchive, message, sid};
use polylogue_store::vectors::{ProseCursor, SearchFile, Space, Vector, Vectors};
use polylogue_store::{Archive, ReadPool};
use std::sync::Arc;
use std::time::Instant;

const KEY: &str = "local/measure/{dims}/document/unit";
const CACHE_KIB: i64 = 65_536;
/// Messages in each synthetic session.
const SESSION_MESSAGES: usize = 100;

/// A sequence of floats near a normal distribution, from one seed.
struct Values(u64);

impl Values {
    fn next(&mut self) -> f32 {
        let mut sum = 0.0;
        for _ in 0..4 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            sum += (self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        }
        sum
    }

    fn unit(&mut self, dims: usize) -> Vec<f32> {
        let values: Vec<f32> = (0..dims).map(|_| self.next()).collect();
        let length = values.iter().map(|v| v * v).sum::<f32>().sqrt();
        values.iter().map(|v| v / length).collect()
    }
}

/// The resident memory of this process in MiB.
fn resident() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find_map(|line| line.strip_prefix("VmRSS:"))?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
        .map_or(0, |kib| kib / 1024)
}

/// Writes `texts` messages, a hundred to a session a minute apart, each
/// with one prose text no other message has.
fn write_sessions(dir: &std::path::Path, texts: usize) {
    let started = Instant::now();
    let mut archive = WriterArchive::at(dir);
    let last = 1_800_000_000_000_i64;
    let sessions = texts.div_ceil(SESSION_MESSAGES);
    for from in (0..sessions).step_by(200) {
        archive.write_many(
            (from..sessions.min(from + 200))
                .map(|n| {
                    let native = format!("measure-{n}");
                    let mut session = Session::new(sid(&native), SessionKind::Main);
                    session.cwd = vec![format!("/home/op/work/d{}", n % 97)];
                    let at = last - 3_600_000 * (sessions - 1 - n) as i64;
                    let messages = (0..SESSION_MESSAGES.min(texts - n * SESSION_MESSAGES))
                        .map(|m| {
                            let role = if m % 2 == 0 { Role::User } else { Role::Assistant };
                            let text = format!(
                                "Synthetic message {m} of session {n}: the measured work on part {} continues with step {}.",
                                (n * 31 + m) % 1_009,
                                (n + m * 17) % 4_001
                            );
                            message(&m.to_string(), &native, role, at + 60_000 * m as i64, vec![Block::Text { text }])
                        })
                        .collect();
                    (session, messages)
                })
                .collect(),
        );
    }
    drop(archive);
    println!(
        "wrote {texts} messages in {sessions} sessions in {:.0} s",
        started.elapsed().as_secs_f64()
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut arguments = std::env::args().skip(1);
    let usage = "usage: vector_search DIR TEXTS [DIMS]";
    let dir = std::path::PathBuf::from(arguments.next().ok_or(usage)?);
    let count: usize = arguments.next().ok_or(usage)?.parse()?;
    let dims: usize = arguments.next().map_or(Ok(1024), |dims| dims.parse())?;
    let key = KEY.replace("{dims}", &dims.to_string());
    let clock = polylogue_model::WallClock::new(jiff::Timestamp::now);
    if !dir.join("archive/archive.json").exists() {
        write_sessions(&dir, count);
    }
    let (archive, _lock) = Archive::open_or_create(&dir)?;
    let pool = ReadPool::open(&archive)?;
    let reader = pool.reader()?;
    let space = Space::from(key.as_str());
    let mut values = Values(0x9E37_79B9_7F4A_7C15);

    // The walk the embedding fill makes: every prose text, newest first.
    let started = Instant::now();
    let mut hashes: Vec<Vec<u8>> = Vec::with_capacity(count);
    let mut cursor = Some(ProseCursor::default());
    while let Some(after) = cursor {
        let (texts, next) = reader.prose_after(&after, 512, None)?;
        hashes.extend(texts.into_iter().map(|text| text.hash));
        cursor = next;
    }
    println!(
        "walked {} prose texts newest first in {:.1} s",
        hashes.len(),
        started.elapsed().as_secs_f64()
    );

    let mut store = Vectors::writer(&archive, CACHE_KIB)?;
    let held = store.revision(&space)? as usize;
    let started = Instant::now();
    for batch in hashes[held.min(hashes.len())..].chunks(1_000) {
        let batch: Vec<Vector> = batch
            .iter()
            .map(|hash| Vector {
                text_hash: hash.clone(),
                chunk: 0,
                values: values.unit(dims),
            })
            .collect();
        store.put(&key, &batch, &clock)?;
    }
    if held < hashes.len() {
        println!(
            "stored {} vectors of {dims} values in {:.0} s",
            hashes.len() - held,
            started.elapsed().as_secs_f64()
        );
    }
    println!("resident before loading: {} MiB", resident());

    let started = Instant::now();
    let loaded = store.load(&space)?;
    println!(
        "read {} vectors from vectors.db into the search form in {:.1} s; resident {} MiB",
        loaded.vectors(),
        started.elapsed().as_secs_f64(),
        resident()
    );
    let mut file = SearchFile::of(&archive, &store.archive_id()?, &space);
    let started = Instant::now();
    file.save(&loaded)?;
    println!(
        "wrote the search file in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    drop(loaded);
    let before = resident();
    let started = Instant::now();
    let loaded = Arc::new(
        file.read(&space)?
            .ok_or("the search file did not read back")?,
    );
    println!(
        "read the search file ({} vectors) in {:.2} s; the set holds {} MiB",
        loaded.vectors(),
        started.elapsed().as_secs_f64(),
        resident().saturating_sub(before)
    );

    for round in 0..3 {
        let query = values.unit(dims);
        let started = Instant::now();
        let similarity = loaded.similarity(&query)?;
        let mut best = f32::MIN;
        for hash in &hashes {
            best = best.max(similarity.of(hash).unwrap_or(f32::MIN));
        }
        let scored = started.elapsed();
        let started = Instant::now();
        similarity.rescore(&store)?;
        println!(
            "scan {round}: scored {} texts in {:.0} ms (best {best:.3}), re-scored the best from stored values in {:.0} ms",
            similarity.vectors_scored(),
            scored.as_secs_f64() * 1e3,
            started.elapsed().as_secs_f64() * 1e3,
        );
    }

    // The first page of a query, as a reader runs it: compiled, every
    // selected row's text scored through SQL, the best re-scored, the rows
    // ordered, and the page's rows read.
    let options = polylogue_store::query::Options {
        embeddings: true,
        ..polylogue_store::fixture::options::query_options(
            "2027-01-16T12:00:00Z",
            "UTC",
            4,
            &["claude-code"],
        )
    };
    for text in [
        "messages where similar:probe",
        "sessions where similar:probe",
        "messages where since:2027-01-01 similar:probe",
        "messages where session:claude-code:measure-7 similar:probe",
        "messages where measured",
    ] {
        for round in 0..2 {
            let query = values.unit(dims);
            let started = Instant::now();
            let program = polylogue_store::query::compile(text, &options)?;
            let similarity = Arc::new(loaded.similarity(&query)?);
            let near = |_: &str| Ok(Arc::clone(&similarity));
            let mut rows = 0;
            reader.visit_query_values(&program, Some(&near), |_| {
                rows += 1;
                Ok::<_, polylogue_store::selection::SelectionError>(if rows == 50 {
                    std::ops::ControlFlow::Break(())
                } else {
                    std::ops::ControlFlow::Continue(())
                })
            })?;
            println!(
                "query {round} `{text}`: {rows} rows in {:.0} ms, {} texts scored; resident {} MiB",
                started.elapsed().as_secs_f64() * 1e3,
                similarity.vectors_scored(),
                resident()
            );
        }
    }

    let batch: Vec<Vector> = (0..1_000usize)
        .map(|number| Vector {
            text_hash: blake3::hash(&number.to_le_bytes()).as_bytes().to_vec(),
            chunk: 0,
            values: values.unit(dims),
        })
        .collect();
    store.put(&key, &batch, &clock)?;
    let started = Instant::now();
    let extended = store.bring(&loaded)?;
    let brought = started.elapsed();
    let started = Instant::now();
    file.save(&extended)?;
    println!(
        "extended by {} stored vectors in {:.0} ms and appended them to the file in {:.0} ms; resident {} MiB",
        extended.rows_read,
        brought.as_secs_f64() * 1e3,
        started.elapsed().as_secs_f64() * 1e3,
        resident()
    );
    Ok(())
}
