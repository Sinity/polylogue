//! Matched real archive and client measurements, kept in devkit history.

use super::*;

pub(super) fn execute(
    root: &Path,
    manifest: &Path,
    builds: &[String],
    browser: &Path,
    repetitions: u32,
) -> ExitCode {
    let mut args = vec!["--manifest".to_owned(), manifest.display().to_string()];
    for build in builds {
        args.extend(["--build".into(), build.clone()]);
    }
    args.extend(["--repetitions".into(), repetitions.to_string()]);
    let mut run = devkit::Run::start("polylogue", "bench reads", &args);
    let result = run.step("workload", |run| {
        let _lock = lock(root)?;
        let id = run.id().ok_or("benchmark history is unavailable")?;
        let out = run.root.join(root).join("reads").join(format!("real-{id}"));
        fs::create_dir_all(&out).map_err(|e| e.to_string())?;
        let manifest = fs::canonicalize(manifest).map_err(|e| e.to_string())?;
        let load = bench::LoadMonitor::start()?;
        let report = out.join("result.json");
        let status = Command::new("node")
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/src/bench/workload.mjs"
            ))
            .arg(manifest)
            .arg(&out)
            .arg(browser)
            .arg(repetitions.to_string())
            .args(builds)
            .status()
            .map_err(|e| e.to_string())?;
        let load = load.finish()?;
        let result: Value = serde_json::from_slice(&fs::read(report).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let store = Store::open().map_err(|e| e.to_string())?;
        let record = bench::record(
            &store,
            &run.root,
            "polylogue",
            "reads",
            "real-client-workload",
            &out,
            &json!({"result":result, "load":load.to_json()}),
        )
        .map_err(|e| e.to_string())?;
        println!("{}", json!({"run":record,"history_run":id,"report":out}));
        if !status.success() {
            return Err(format!(
                "real workload verification failed ({status}); see {}",
                out.display()
            )
            .into());
        }
        Ok(())
    });
    run.fail_with(&result);
    run.finish()
}
