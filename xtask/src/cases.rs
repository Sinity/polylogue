//! `xtask scenarios --case`: case files run by their own program, which
//! reads them as they are and so needs a build only after a code change.

use devkit::Run;
use std::path::Path;
use std::process::Command;
use std::time::SystemTime;

const BUILD: &[&str] = &[
    "build",
    "--locked",
    "-p",
    "polylogue-testkit",
    "--bin",
    "polylogue-case",
];

pub fn run(run: &mut Run, names: &[String]) -> devkit::Result {
    let program = run.target_dir()?.join("debug/polylogue-case");
    if !is_current(&program) {
        let began = SystemTime::now();
        run.cargo("case runner", BUILD)?;
        // The program takes a file changed after this time as newer than
        // itself, so an edit during the build is not taken for built.
        std::fs::File::create(program.with_extension("built"))
            .and_then(|file| file.set_modified(began))
            .map_err(|error| format!("{}: {error}", program.display()))?;
    }
    let mut cases = Command::new(&program);
    if names != ["all"] {
        cases.args(names);
    }
    run.command("cases", &mut cases)
}

fn is_current(program: &Path) -> bool {
    Command::new(program)
        .arg("--check-current")
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}
