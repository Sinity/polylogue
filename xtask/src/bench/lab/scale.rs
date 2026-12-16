//! Import identical work over two settled indexes with unrelated sessions.
//! Restart before the measured import so the writer ledger excludes setup.
use super::*;
use std::time::Duration;

fn import(
    client: &daemon::Client,
    root: &Path,
    session: &str,
    count: u64,
    expected: u64,
) -> Result<Value, String> {
    let project = root.join("exports/.claude/projects/-example");
    fs::create_dir_all(&project).map_err(|e| e.to_string())?;
    let path = project.join(format!("{session}.jsonl"));
    let mut file = std::io::BufWriter::new(fs::File::create(&path).map_err(|e| e.to_string())?);
    for n in 0..count {
        let row = json!({"type":"user","uuid":format!("{session}-{n}"),"sessionId":session,
            "timestamp":"2026-01-01T00:00:00Z","message":{"role":"user","content":format!("example {n}")}});
        writeln!(file, "{row}").map_err(|e| e.to_string())?;
    }
    file.flush().map_err(|e| e.to_string())?;
    let reply = client.request(&[
        "import",
        path.to_str().ok_or("invalid import path")?,
        "--deadline",
        "12000",
    ]);
    if reply.code != Some(0) {
        return Err(format!("scale import failed: {}", reply.error));
    }
    let status = client.wait_status(Duration::from_secs(8), None)?;
    if status["caught_up"] != true || status["store"]["messages"] != expected {
        return Err(format!(
            "expected {expected} messages after {session}, saw {}",
            status["store"]["messages"]
        ));
    }
    Ok(status)
}

fn batch(pair: &Pair, binary: &Path, n: u64) -> Result<Run, String> {
    let dir = pair.out.join(super::super::run_id("scale"));
    fs::create_dir(&dir).map_err(|e| e.to_string())?;
    let mut environment = daemon::environment(&dir, &dir.join("home"), &dir.join("state"))?;
    let _runtime = daemon::short_runtime(&mut environment)?;
    let mut client = daemon::Client {
        binary: binary.into(),
        archive: dir.join("archive"),
        environment,
    };
    let launch = |client: &daemon::Client| {
        daemon::Served::start(
            client,
            &["--no-sources"],
            &dir.join("daemon.log"),
            Duration::from_secs(5),
        )
    };
    let setup = launch(&client)?;
    import(&client, &dir, "background", n, n)?;
    setup.stop()?;
    let path = dir.join("writer.json");
    client.environment.push((
        "POLYLOGUE_BENCH_LEDGER".into(),
        path.clone().into_os_string(),
    ));
    let server = launch(&client)?;
    client.environment.pop();
    let started = Instant::now();
    let status = import(&client, &dir, "batch", 500, n + 500)?;
    let seconds = started.elapsed().as_secs_f64();
    let peak = profile_process(&status, &dir, seconds)?;
    server.stop()?;
    if let Some(cost) = writer_cost(&status)
        && Some(binary) == pair.binary.as_deref()
    {
        return Err(cost);
    }
    let ledger = path.exists().then(|| read(&path)).transpose()?;
    Ok(Run {
        dir,
        peak,
        seconds,
        rate: 500. / seconds,
        messages: 500,
        ledger,
    })
}
pub(super) fn run(pair: &Pair) -> Result<(), String> {
    let measure = |n| {
        let before = batch(pair, &pair.deployed, n)?;
        let after = batch(pair, pair.binary.as_deref().ok_or("missing --binary")?, n)?;
        compare(&before, &after)?;
        eprintln!(
            "scale {n}: deployed {:.3}s candidate {:.3}s",
            before.seconds, after.seconds
        );
        Ok::<_, String>((before, after))
    };
    let (small_base, small) = measure(1000)?;
    let (large_base, large) = measure(10000)?;
    let ratio = |a: &Run, b: &Run| {
        Some(b.ledger.as_ref()?["vm_steps"].as_f64()? / a.ledger.as_ref()?["vm_steps"].as_f64()?)
    };
    let change = ratio(&small, &large).ok_or("missing scale work")?;
    eprintln!("scale VM work exponent {:.3}", change.log10());
    if let Some(base) = ratio(&small_base, &large_base)
        && change > 2. * base
    {
        return Err(format!(
            "scale work ratio {change:.2} exceeds twice deployed {base:.2}"
        ));
    }
    Ok(())
}
