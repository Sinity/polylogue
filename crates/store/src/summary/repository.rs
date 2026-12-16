//! The repository a session belongs to, from the repo-lookup records: the
//! lookup whose directory is the longest at or above its working directory,
//! compared by whole path components. Its
//! `repo_root` is the first of that lookup's sorted root commits, so a
//! single-root repository is named by its root and a merged one by a stable
//! member of its set; its `repo` comes from the lookup too, unless a record
//! of its own named the repository (`record_repo`).

use super::{Kind, Output, Summary};
use crate::Result;
use rusqlite::{Connection, OptionalExtension, params};

pub(super) const SUMMARY: Summary = Summary {
    name: "repository",
    version: super::Version::Rules(2),
    kind: Kind::AfterOrdered(compute),
};

/// The repository of the session's working directory and records, as the
/// session summary computed them in this run ([`super::session::compute`]).
pub(super) fn compute(conn: &Connection, session_pk: i64, out: &mut Output) -> Result<()> {
    let Some(facts) = &out.session else {
        return Ok(());
    };
    let (cwd, own) = super::session::place(conn, session_pk, facts)?;
    let lookup = match &cwd {
        Some(cwd) => containing(conn, cwd)?,
        None => None,
    };
    let (remote, root) = lookup.unwrap_or((None, None));
    out.repository = Some((own.or(remote), root));
    Ok(())
}

/// The repository of the nearest stored directory at or above `cwd`: the
/// statements of those directories are found through `repository_path`
/// before they are ranked ([`crate::repo_lookup::shown`]).
fn containing(conn: &Connection, cwd: &str) -> Result<Option<(Option<String>, Option<String>)>> {
    Ok(conn
        .prepare_cached(&format!(
            "SELECT remote, json_extract(root_commits, '$[0]')
             FROM ({}) ORDER BY length(path) DESC LIMIT 1",
            crate::repo_lookup::shown("pl_directories_above(?1)")
        ))?
        .query_row([cwd], |r| <(_, _)>::try_from(r))
        .optional()?)
}

pub(super) fn apply(
    tx: &Connection,
    session_pk: i64,
    repo: &Option<String>,
    root: &Option<String>,
) -> Result<()> {
    tx.prepare_cached(
        "UPDATE session SET repo = ?2, repo_root = ?3
         WHERE pk = ?1 AND (repo IS NOT ?2 OR repo_root IS NOT ?3)",
    )?
    .execute(params![session_pk, repo, root])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::fixture::writer::WriterArchive;
    use rusqlite::Connection;

    /// Every stored directory compared with `cwd` in turn: the reference
    /// result (one statement per directory here).
    fn scanned(conn: &Connection, cwd: &str) -> Option<(Option<String>, Option<String>)> {
        let rows: Vec<(String, Option<String>, Option<String>)> = conn
            .prepare("SELECT path, remote, json_extract(root_commits, '$[0]') FROM repository")
            .unwrap()
            .query_map([], |r| <(_, _, _)>::try_from(r))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        rows.into_iter()
            .filter(|(path, ..)| crate::session_sql::path_under(cwd, path))
            .max_by_key(|(path, ..)| path.len())
            .map(|(_, remote, root)| (remote, root))
    }

    fn index_with(paths: &[&str]) -> (WriterArchive, Connection) {
        let mut w = WriterArchive::new();
        w.writer.stop();
        let index = crate::archive::open_write(&w.archive.index_db(), crate::archive::cache::SETUP)
            .unwrap();
        index
            .execute("INSERT INTO input_key(pk, id) VALUES (1, 'synthetic')", [])
            .unwrap();
        for path in paths {
            index
                .execute(
                    "INSERT INTO repository(input_pk, chain, path, remote, root_commits)
                     VALUES (1, 0, ?1, 'remote:' || ?2, json_array('root:' || ?2))",
                    [crate::session_sql::directory_key(path), path],
                )
                .unwrap();
        }
        (w, index)
    }

    #[test]
    fn the_longest_containing_lookup_wins_as_the_whole_scan_chose() {
        let (_w, index) = index_with(&[
            "/r",
            "/r/x/",
            "/r/x/inner",
            "/r/xy",
            "/q//",
            "/",
            "/s/t",
            "rel",
        ]);
        let named = |p: &str| Some((Some(format!("remote:{p}")), Some(format!("root:{p}"))));
        let cases = [
            ("/r/x/inner/deep", named("/r/x/inner")),
            ("/r/x/inner", named("/r/x/inner")),
            ("/r/x/innerz", named("/r/x/")),
            ("/r/x", named("/r/x/")),
            ("/r/xy/z", named("/r/xy")),
            ("/r/other", named("/r")),
            ("/q", named("/q//")),
            ("/q/a", named("/q//")),
            ("/elsewhere", named("/")),
            ("/", named("/")),
            ("/s/t/", named("/s/t")),
            ("rel/a", named("rel")),
            ("other-relative", None),
            ("", None),
        ];
        for (cwd, expected) in cases {
            assert_eq!(super::containing(&index, cwd).unwrap(), expected, "{cwd}");
            assert_eq!(scanned(&index, cwd), expected, "{cwd}");
        }
    }

    #[test]
    fn a_directory_no_lookup_contains_has_no_repository() {
        let (_w, index) = index_with(&["/r/x", "/r/x/inner"]);
        assert_eq!(super::containing(&index, "/r/xz").unwrap(), None);
        assert_eq!(super::containing(&index, "/elsewhere").unwrap(), None);
    }

    #[test]
    #[ignore = "timing: run with --ignored --nocapture"]
    fn lookup_timing_over_thousands_of_repositories() {
        let paths: Vec<String> = (0..5000)
            .map(|i| format!("/home/u/src/group{}/repo{i}", i % 50))
            .collect();
        let refs: Vec<&str> = paths.iter().map(String::as_str).collect();
        let (_w, index) = index_with(&refs);
        let cwds: Vec<String> = (0..500)
            .map(|i| format!("/home/u/src/group{}/repo{}/crates/x", i % 50, i * 7))
            .collect();
        for cwd in &cwds {
            assert_eq!(
                super::containing(&index, cwd).unwrap(),
                scanned(&index, cwd)
            );
        }
        let start = std::time::Instant::now();
        for cwd in &cwds {
            std::hint::black_box(scanned(&index, cwd));
        }
        let old = start.elapsed();
        let start = std::time::Instant::now();
        for cwd in &cwds {
            std::hint::black_box(super::containing(&index, cwd).unwrap());
        }
        let new = start.elapsed();
        eprintln!("5000 repositories, 500 lookups: scan {old:?}, candidates {new:?}");
    }
}
