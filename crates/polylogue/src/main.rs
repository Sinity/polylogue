//! The `polylogue` binary; the application is the library beside it.

/// mimalloc instead of glibc's allocator: it fragments less across parse
/// threads. It also serves `malloc` (`override`), so SQLite's page caches
/// come from it: memory a cache gives back is returned to the system, where
/// glibc kept it, and a build's resident memory follows the caches it sizes.
/// Built without transparent huge pages (`no_thp`): marking its arena for
/// them slows every short-lived process (hook, `--version`).
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() -> std::process::ExitCode {
    let Some(path) = std::env::var_os("POLYLOGUE_BENCH_LEDGER") else {
        return polylogue::main();
    };
    let path = std::path::PathBuf::from(path);
    polylogue_store::activity::enable_writer_ledger();
    let (stop, until) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let tmp = path.with_extension("tmp");
            loop {
                let done = !matches!(
                    until.recv_timeout(std::time::Duration::from_secs(2)),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                );
                let ledger = polylogue_store::activity::writer_ledger();
                let result = std::fs::File::create(&tmp).and_then(|file| {
                    let mut file = std::io::BufWriter::new(file);
                    serde_json::to_writer(&mut file, &ledger)?;
                    std::io::Write::flush(&mut file)?;
                    std::fs::rename(&tmp, &path)
                });
                if let Err(error) = result {
                    eprintln!("writer ledger: {error}");
                    break;
                }
                if done {
                    break;
                }
            }
        });
        let result = polylogue::main();
        drop(stop.send(()));
        result
    })
}
