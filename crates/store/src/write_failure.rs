//! What a failed write ran out of. SQLite answers a full disk or an I/O
//! error with a result code alone. Its Unix layer clears the saved error
//! number before it returns `SQLITE_FULL` (for `ENOSPC` and for a write
//! that made no progress alike), so only an I/O error can carry the
//! operating system's reason, and neither names the file. A failed step of
//! a writer therefore logs, at the failure, what each database file of the
//! connection and the filesystems it writes to had left, and says which of
//! these it cannot know. SQLite's own error log, installed by the binary,
//! adds the lines in which SQLite names a file.
use crate::StoreError;
use rusqlite::{Connection, ffi};
use std::ffi::c_int;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// What SQLite's Unix layer reads from the process environment when it
/// starts: the directories it tries for temporary files before its fixed
/// ones (`/var/tmp`, `/usr/tmp`, `/tmp`, the working directory).
#[derive(Debug, Clone, Default)]
pub struct SqliteEnvironment {
    /// `SQLITE_TMPDIR`.
    pub sqlite_tmpdir: Option<PathBuf>,
    /// `TMPDIR`.
    pub tmpdir: Option<PathBuf>,
}

static ENVIRONMENT: OnceLock<SqliteEnvironment> = OnceLock::new();

/// Records the environment SQLite starts with and installs SQLite's error
/// log, whose lines reach the journal. Call once from the binary's main
/// before any connection opens: SQLite takes its log only before it starts.
pub fn install(environment: SqliteEnvironment) {
    ENVIRONMENT.set(environment).ok();
    // SAFETY: main calls this before it starts threads or opens a
    // connection, so no other SQLite call runs meanwhile. The callback
    // calls no SQLite function and writes a log record, which is thread
    // safe.
    #[allow(unsafe_code)]
    let installed = unsafe { rusqlite::trace::config_log(Some(sqlite_log)) };
    if let Err(error) = installed {
        crate::log!(warning, "SQLite's error log is not installed: {error}");
    }
}

/// SQLite's lines about storage; the rest (a failed prepare, an automatic
/// index, a constraint) are already answered by the statement that met them.
fn sqlite_log(code: c_int, message: &str) {
    if matches!(
        code & 0xff,
        ffi::SQLITE_FULL | ffi::SQLITE_IOERR | ffi::SQLITE_CORRUPT | ffi::SQLITE_NOTADB
    ) {
        // The statement SQLite quotes keeps its line breaks; a journal line has none.
        let message = message.split_whitespace().collect::<Vec<_>>().join(" ");
        crate::log!(warning, "sqlite: {}: {message}", code_name(code));
    }
}

/// A write that failed in one named step.
#[derive(Debug)]
pub(crate) struct StepFailed {
    pub(crate) step: &'static str,
    pub(crate) error: StoreError,
}

impl std::fmt::Display for StepFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.step, self.error)
    }
}

/// The steps of one piece of work on one connection, so a failure says
/// which step failed and, on a storage failure, what the connection's files
/// had left at that moment.
pub(crate) struct Steps<'c> {
    conn: &'c Connection,
    /// The connection, e.g. "index writer".
    connection: &'static str,
    /// The work the steps belong to, e.g. "index start".
    work: &'static str,
}

impl<'c> Steps<'c> {
    pub(crate) fn new(conn: &'c Connection, connection: &'static str, work: &'static str) -> Self {
        Self {
            conn,
            connection,
            work,
        }
    }

    pub(crate) fn step<T>(
        &self,
        step: &'static str,
        result: crate::Result<T>,
    ) -> Result<T, StepFailed> {
        result.map_err(|error| {
            observe(
                self.conn,
                self.connection,
                &format!("{}: {step}", self.work),
                &error,
            );
            StepFailed { step, error }
        })
    }
}

/// Logs what `conn`'s files and filesystems had left when `step` failed
/// with `error`, if it is a full disk or an I/O error; other failures say
/// all there is in their own message.
pub(crate) fn observe(conn: &Connection, connection: &str, step: &str, error: &StoreError) {
    if let Some(code) = storage_code(error) {
        crate::log!(
            error,
            "{connection}: {step}: {}",
            diagnosis(conn, code, system_errno(conn))
        );
    }
}

/// The extended result code of a full disk or an I/O error.
fn storage_code(error: &StoreError) -> Option<c_int> {
    match error {
        StoreError::Sqlite(rusqlite::Error::SqliteFailure(failure, _))
            if matches!(
                failure.extended_code.get() & 0xff,
                ffi::SQLITE_FULL | ffi::SQLITE_IOERR
            ) =>
        {
            Some(failure.extended_code.get())
        }
        _ => None,
    }
}

/// The operating system's error number SQLite saved for `conn`'s last I/O
/// error.
fn system_errno(conn: &Connection) -> c_int {
    // SAFETY: the handle stays open for the borrow of `conn`; reading its
    // saved error number changes nothing.
    #[allow(unsafe_code)]
    unsafe {
        ffi::sqlite3_system_errno(conn.handle())
    }
}

/// One line: the code, the operating system's reason where SQLite keeps
/// one, each database file's pages, limit and log, and the free space of
/// the filesystems holding the main file and SQLite's temporary files.
fn diagnosis(conn: &Connection, code: c_int, errno: c_int) -> String {
    let mut line = code_name(code);
    if code & 0xff == ffi::SQLITE_FULL {
        // The Unix layer stores 0 before it returns SQLITE_FULL, and the
        // connection keeps an error number only for I/O errors and opens.
        line.push_str(
            "; SQLite does not report the operating system's cause or the file of a full disk",
        );
    } else if errno != 0 {
        write!(
            line,
            "; operating system error: {}",
            std::io::Error::from_raw_os_error(errno)
        )
        .expect("writing to a string");
    } else {
        line.push_str("; SQLite reported no operating system error number");
    }
    let mut main = None;
    match databases(conn) {
        Ok(databases) => {
            for (schema, file) in databases {
                write!(line, "; {schema} {}: ", file_name(&file)).expect("writing to a string");
                line.push_str(&file_state(conn, &schema, &file));
                if schema == "main" {
                    main = Some(file);
                }
            }
        }
        Err(error) => {
            write!(line, "; its database files are unknown: {error}").expect("writing to a string");
        }
    }
    if let Some(directory) = main.as_deref().and_then(Path::parent) {
        write!(
            line,
            "; filesystem of {}: {}",
            directory.display(),
            free_space(directory)
        )
        .expect("writing to a string");
    }
    match temp_directory() {
        Some(Some(directory)) => {
            write!(
                line,
                "; temporary directory {}: {}",
                directory.display(),
                free_space(&directory)
            )
            .expect("writing to a string");
        }
        Some(None) => line.push_str("; SQLite has no usable temporary directory"),
        None => line.push_str("; SQLite's temporary directory is unknown to this process"),
    }
    line
}

/// The connection's database files, by schema name; in-memory and empty
/// temporary databases have none.
fn databases(conn: &Connection) -> crate::Result<Vec<(String, PathBuf)>> {
    let mut list = conn.prepare("PRAGMA database_list")?;
    let rows = list.query_map([], |row| {
        Ok((row.get::<_, String>(1)?, row.get::<_, String>(2)?))
    })?;
    let mut databases = Vec::new();
    for row in rows {
        let (schema, file) = row?;
        if !file.is_empty() {
            databases.push((schema, PathBuf::from(file)));
        }
    }
    Ok(databases)
}

fn file_name(file: &Path) -> String {
    file.file_name().map_or_else(
        || file.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    )
}

fn file_state(conn: &Connection, schema: &str, file: &Path) -> String {
    let pragma = |name: &str| {
        conn.query_row(&format!("PRAGMA \"{schema}\".{name}"), [], |row| {
            row.get::<_, i64>(0)
        })
    };
    let mut state = match (pragma("page_count"), pragma("max_page_count")) {
        (Ok(pages), Ok(limit)) if pages >= limit => {
            format!("{pages} pages, at its limit of {limit}")
        }
        (Ok(pages), Ok(limit)) => format!("{pages} pages of at most {limit}"),
        (Err(error), _) | (_, Err(error)) => format!("pages unknown ({error})"),
    };
    let mut log = file.as_os_str().to_owned();
    log.push("-wal");
    match std::fs::metadata(&log) {
        Ok(metadata) => {
            write!(state, ", log {} bytes", metadata.len()).expect("writing to a string");
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => state.push_str(", no log"),
        Err(error) => {
            write!(state, ", log size unknown ({error})").expect("writing to a string");
        }
    }
    state
}

fn free_space(directory: &Path) -> String {
    match rustix::fs::statvfs(directory) {
        Ok(stats) => {
            let bytes = stats.f_bavail.saturating_mul(stats.f_frsize);
            if stats.f_files == 0 {
                format!("{bytes} bytes free, inodes not counted")
            } else {
                format!("{bytes} bytes and {} inodes free", stats.f_favail)
            }
        }
        Err(error) => format!("free space unknown ({})", std::io::Error::from(error)),
    }
}

/// The directory SQLite's Unix layer creates temporary files in now, by its
/// own rule: the first existing directory it can write and search among
/// `SQLITE_TMPDIR`, `TMPDIR` and its fixed list. `None` when the binary did
/// not record the environment; `Some(None)` when no directory qualifies.
/// Polylogue never sets `sqlite3_temp_directory`, which would come first.
fn temp_directory() -> Option<Option<PathBuf>> {
    let environment = ENVIRONMENT.get()?;
    let fixed = ["/var/tmp", "/usr/tmp", "/tmp", "."].map(PathBuf::from);
    let candidates = [&environment.sqlite_tmpdir, &environment.tmpdir]
        .into_iter()
        .flatten()
        .cloned()
        .chain(fixed);
    Some(candidates.into_iter().find(|directory| {
        directory.is_dir()
            && rustix::fs::access(
                directory,
                rustix::fs::Access::WRITE_OK | rustix::fs::Access::EXEC_OK,
            )
            .is_ok()
    }))
}

/// The name of an extended result code of a full disk or an I/O error.
pub(crate) fn code_name(code: c_int) -> String {
    let name = match code {
        ffi::SQLITE_FULL => "SQLITE_FULL",
        ffi::SQLITE_IOERR => "SQLITE_IOERR",
        ffi::SQLITE_IOERR_READ => "SQLITE_IOERR_READ",
        ffi::SQLITE_IOERR_SHORT_READ => "SQLITE_IOERR_SHORT_READ",
        ffi::SQLITE_IOERR_WRITE => "SQLITE_IOERR_WRITE",
        ffi::SQLITE_IOERR_FSYNC => "SQLITE_IOERR_FSYNC",
        ffi::SQLITE_IOERR_DIR_FSYNC => "SQLITE_IOERR_DIR_FSYNC",
        ffi::SQLITE_IOERR_TRUNCATE => "SQLITE_IOERR_TRUNCATE",
        ffi::SQLITE_IOERR_FSTAT => "SQLITE_IOERR_FSTAT",
        ffi::SQLITE_IOERR_UNLOCK => "SQLITE_IOERR_UNLOCK",
        ffi::SQLITE_IOERR_RDLOCK => "SQLITE_IOERR_RDLOCK",
        ffi::SQLITE_IOERR_DELETE => "SQLITE_IOERR_DELETE",
        ffi::SQLITE_IOERR_NOMEM => "SQLITE_IOERR_NOMEM",
        ffi::SQLITE_IOERR_ACCESS => "SQLITE_IOERR_ACCESS",
        ffi::SQLITE_IOERR_LOCK => "SQLITE_IOERR_LOCK",
        ffi::SQLITE_IOERR_CLOSE => "SQLITE_IOERR_CLOSE",
        ffi::SQLITE_IOERR_SHMOPEN => "SQLITE_IOERR_SHMOPEN",
        ffi::SQLITE_IOERR_SHMSIZE => "SQLITE_IOERR_SHMSIZE",
        ffi::SQLITE_IOERR_SHMMAP => "SQLITE_IOERR_SHMMAP",
        ffi::SQLITE_IOERR_SEEK => "SQLITE_IOERR_SEEK",
        ffi::SQLITE_IOERR_MMAP => "SQLITE_IOERR_MMAP",
        ffi::SQLITE_IOERR_GETTEMPPATH => "SQLITE_IOERR_GETTEMPPATH",
        ffi::SQLITE_IOERR_DATA => "SQLITE_IOERR_DATA",
        ffi::SQLITE_IOERR_CORRUPTFS => "SQLITE_IOERR_CORRUPTFS",
        ffi::SQLITE_IOERR_IN_PAGE => "SQLITE_IOERR_IN_PAGE",
        ffi::SQLITE_CORRUPT => "SQLITE_CORRUPT",
        ffi::SQLITE_NOTADB => "SQLITE_NOTADB",
        _ => return format!("SQLite result {code}"),
    };
    format!("{name} ({code})")
}
