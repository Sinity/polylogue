//! `bench sql`: what each statement of the index writer cost in a run, kept
//! over time and compared between two runs.
//!
//! A run with `--writer-profile` puts the table into its results file. A
//! statement is its SQL without literals, comments and list lengths,
//! together with what the writer was doing when it ran. `keep` takes the
//! table out into a history directory, one file per run, without the
//! results file's paths and labels.
use clap::ValueEnum as _;
use rusqlite::{Connection, OpenFlags};
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const SCHEMA: &str = "polylogue-sql-cost/1";
/// How long the rows of the index may be counted.
const COUNTING: Duration = Duration::from_secs(20);

#[derive(Debug, clap::Subcommand)]
pub enum SqlCommand {
    /// Take the statements' costs out of results files into a history, one
    /// file per run. A run already there is refused.
    Keep {
        #[arg(long)]
        history: PathBuf,
        #[arg(required = true)]
        results: Vec<PathBuf>,
    },
    /// What the costliest statements of the latest run cost in each kept run
    /// of the same work.
    List {
        history: PathBuf,
        /// Only the statement with this ID.
        #[arg(long)]
        statement: Option<String>,
        #[command(flatten)]
        order: Order,
    },
    /// The statements that cost more and less in the second of two kept
    /// runs, the largest difference in total cost first.
    Diff {
        before: PathBuf,
        after: PathBuf,
        #[command(flatten)]
        order: Order,
    },
}

#[derive(Debug, Clone, clap::Args)]
pub struct Order {
    /// The cost that ranks the statements.
    #[arg(long, value_enum, default_value_t = Cost::VmSteps)]
    pub by: Cost,
    /// Statements shown.
    #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u32).range(1..))]
    pub top: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
#[value(rename_all = "snake_case")]
pub enum Cost {
    Executions,
    RowsReturned,
    RowsChanged,
    VmSteps,
    FullScanSteps,
    Sorts,
    AutomaticIndexRows,
    PagesRead,
    /// Time depends on the host and its load. Work does not.
    ElapsedUs,
}

impl Cost {
    fn name(self) -> &'static str {
        COSTS[self as usize]
    }
}

/// The costs a profile gives for each statement, in the order of [`Cost`].
const COSTS: [&str; 9] = [
    "executions",
    "rows_returned",
    "rows_changed",
    "vm_steps",
    "full_scan_steps",
    "sorts",
    "automatic_index_rows",
    "pages_read",
    "elapsed_us",
];

/// SQL with every literal and parameter as `?`, a list of them as one, no
/// comments and even spacing. Quoted names stay as they are.
pub fn normalized(sql: &str) -> String {
    let mut tokens: Vec<String> = Vec::new();
    let mut rest = sql;
    let word = |c: char| c.is_alphanumeric() || c == '_' || c == '$';
    // The length of a quoted run, where a doubled quote stands for itself.
    let quoted = |text: &str, end: char| {
        let mut chars = text.char_indices().skip(1).peekable();
        while let Some((at, c)) = chars.next() {
            if c == end {
                if end != ']' && chars.peek().is_some_and(|(_, next)| *next == end) {
                    chars.next();
                } else {
                    return at + c.len_utf8();
                }
            }
        }
        text.len()
    };
    let span = |text: &str, of: &dyn Fn(char) -> bool| text.find(|c| !of(c)).unwrap_or(text.len());
    while let Some(first) = rest.chars().next() {
        let next = rest[first.len_utf8()..].chars().next();
        let (token, length) = match first {
            c if c.is_whitespace() => (None, c.len_utf8()),
            '-' if next == Some('-') => (None, rest.find('\n').unwrap_or(rest.len())),
            '/' if next == Some('*') => {
                (None, rest[2..].find("*/").map_or(rest.len(), |at| at + 4))
            }
            '\'' => (Some("?".to_owned()), quoted(rest, '\'')),
            'x' | 'X' if next == Some('\'') => (Some("?".to_owned()), 1 + quoted(&rest[1..], '\'')),
            '"' | '`' | '[' => {
                let length = quoted(rest, if first == '[' { ']' } else { first });
                (Some(rest[..length].to_owned()), length)
            }
            '?' | ':' | '@' | '$' => (
                Some("?".to_owned()),
                1 + span(&rest[1..], &|c| word(c) || c == ':'),
            ),
            c if c.is_ascii_digit() || (c == '.' && next.is_some_and(|c| c.is_ascii_digit())) => {
                let mut length = span(rest, &|c| word(c) || c == '.');
                // A signed exponent; `0x1e` has none.
                if rest[..length].ends_with(['e', 'E'])
                    && !rest.starts_with("0x")
                    && !rest.starts_with("0X")
                    && rest[length..].starts_with(['+', '-'])
                {
                    length += 1 + span(&rest[length + 1..], &|c| c.is_ascii_digit());
                }
                (Some("?".to_owned()), length)
            }
            c if word(c) => {
                let length = span(rest, &word);
                (Some(rest[..length].to_owned()), length)
            }
            c => (Some(c.to_string()), c.len_utf8()),
        };
        rest = &rest[length..];
        let Some(token) = token else { continue };
        tokens.push(token);
        // `?,?` is `?`, and `(?),(?)` is `(?)`.
        for list in [["?"].as_slice(), &["(", "?", ")"]] {
            let n = list.len();
            if tokens.len() > 2 * n {
                let tail = &tokens[tokens.len() - 2 * n - 1..];
                if tail[..n] == *list && tail[n] == "," && tail[n + 1..] == *list {
                    tokens.truncate(tokens.len() - n - 1);
                }
            }
        }
    }
    let wordy = |c: Option<char>| c.is_some_and(|c| word(c) || matches!(c, '?' | '"' | '`' | '['));
    let mut text = String::new();
    for token in tokens {
        if wordy(token.chars().next())
            && (wordy(text.chars().last()) || text.ends_with([',', ')', ']', '*']))
        {
            text.push(' ');
        }
        text.push_str(&token);
    }
    text
}

fn digest(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex()[..16].to_owned()
}

/// The schema of the index at `path` and how many rows its tables hold.
fn index(path: &Path) -> Result<(Value, Value), String> {
    let error = |e: rusqlite::Error| format!("reading the measured index: {e}");
    let conn =
        Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY).map_err(error)?;
    let mut statement = conn
        .prepare("SELECT type, name, coalesce(sql, '') FROM sqlite_schema ORDER BY name")
        .map_err(error)?;
    let objects: Vec<(String, String, String)> = statement
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
        .and_then(Iterator::collect)
        .map_err(error)?;
    let digests: BTreeMap<&str, String> = objects
        .iter()
        .map(|(_, name, sql)| (name.as_str(), digest(sql.as_bytes())))
        .collect();
    let until = Instant::now() + COUNTING;
    conn.progress_handler(10_000, Some(move || Instant::now() > until))
        .map_err(error)?;
    let rows: BTreeMap<&str, Option<u64>> = objects
        .iter()
        .filter(|(kind, _, sql)| kind == "table" && !sql.starts_with("CREATE VIRTUAL"))
        .map(|(_, name, _)| {
            let count = format!("SELECT count(*) FROM \"{}\"", name.replace('"', "\"\""));
            // A table that is not counted in time has no number.
            (
                name.as_str(),
                conn.query_row(&count, [], |row| row.get(0)).ok(),
            )
        })
        .collect();
    let whole = serde_json::to_vec(&digests).map_err(|e| e.to_string())?;
    Ok((
        json!({"digest": digest(&whole), "objects": digests}),
        json!(rows),
    ))
}

/// The statements of a writer profile, those that differ only in literals
/// together. Fails when they do not make up the connection's own total.
fn statements(profile: &Value) -> Result<Vec<Value>, String> {
    #[derive(Default)]
    struct Entry {
        sites: BTreeSet<String>,
        plans: BTreeSet<Vec<String>>,
        unplanned: bool,
        costs: [u64; COSTS.len()],
    }
    let mut entries: BTreeMap<(String, String), Entry> = BTreeMap::new();
    for row in profile["statements"].as_array().into_iter().flatten() {
        let text = |key: &str| row[key].as_str().map(str::to_owned);
        let sql = normalized(&text("sql").ok_or("a statement of the profile has no SQL")?);
        let operation = text("operation").ok_or(
            "the measured build does not say what its writer was doing; it predates this profile",
        )?;
        let entry = entries.entry((sql, operation)).or_default();
        entry.sites.extend(text("call_site"));
        match row["plan"].as_array() {
            Some(plan) => {
                entry.plans.insert(
                    plan.iter()
                        .filter_map(|step| step.as_str().map(str::to_owned))
                        .collect(),
                );
            }
            None => entry.unplanned = true,
        }
        for (cost, name) in entry.costs.iter_mut().zip(COSTS) {
            *cost += row[name]
                .as_u64()
                .ok_or_else(|| format!("a statement of the profile has no {name}"))?;
        }
    }
    let steps: u64 = entries
        .values()
        .map(|entry| entry.costs[Cost::VmSteps as usize])
        .sum();
    if profile["vm_steps"].as_u64() != Some(steps) {
        return Err(format!(
            "the statements took {steps} steps, the writer's connection {}",
            profile["vm_steps"]
        ));
    }
    Ok(entries
        .into_iter()
        .map(|((sql, operation), entry)| {
            let costs: Map<String, Value> = COSTS
                .iter()
                .zip(entry.costs)
                .map(|(name, cost)| ((*name).to_owned(), json!(cost)))
                .collect();
            json!({
                "id": digest(sql.as_bytes()), "sql": sql, "operation": operation,
                "call_sites": entry.sites, "plans": entry.plans,
                "plan_missing": entry.unplanned, "costs": costs,
            })
        })
        .collect())
}

/// What a run's results file keeps of a writer profile and the index it
/// left.
pub fn costs(profile: &Value, index_db: &Path) -> Result<Value, String> {
    let (schema, rows) = index(index_db)?;
    Ok(json!({"statements": statements(profile)?, "schema": schema, "rows": rows}))
}

fn json_file(path: &Path) -> Result<Value, String> {
    let text = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// The part of a results file a history keeps. What the run measured and
/// how is there only as digests: its sample and conditions name directories.
fn kept(results: &Value) -> Result<Value, String> {
    if results["schema"] != super::results::SCHEMA {
        return Err(format!("not a {} file", super::results::SCHEMA));
    }
    if !matches!(results["outcome"].as_str(), Some("completed" | "window")) {
        return Err(format!("the run ended with {}", results["outcome"]));
    }
    let costs = &results["detail"]["sql"];
    if !costs["statements"].is_array() {
        return Err("it has no statement costs; run the workload with --writer-profile".into());
    }
    let of = |value: &Value| {
        serde_json::to_vec(value)
            .map(|bytes| digest(&bytes))
            .map_err(|e| e.to_string())
    };
    Ok(json!({
        "schema": SCHEMA,
        "run": results["run"], "finished_unix": results["finished_unix"],
        "workload": results["workload"], "outcome": results["outcome"],
        "sample": of(&results["sample"])?, "conditions": of(&results["conditions"])?,
        "binary": {"blake3": results["binary"]["blake3"], "version": results["binary"]["version"]},
        "index_schema": costs["schema"], "rows": costs["rows"],
        "statements": costs["statements"],
    }))
}

fn keep(history: &Path, results: &[PathBuf]) -> Result<Value, String> {
    // All of them can be kept before any is.
    let runs = results
        .iter()
        .map(|path| {
            let run = json_file(path)
                .and_then(|value| kept(&value))
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let name = run["run"].as_str().unwrap_or_default().to_owned();
            if name.is_empty() || name.contains(['/', '\\']) {
                return Err(format!("{}: {name:?} is no run", path.display()));
            }
            Ok((history.join(format!("{name}.json")), run))
        })
        .collect::<Result<Vec<_>, String>>()?;
    fs::create_dir_all(history).map_err(|e| format!("{}: {e}", history.display()))?;
    for (path, run) in &runs {
        let text = serde_json::to_vec_pretty(run).map_err(|e| e.to_string())?;
        fs::File::create_new(path)
            .and_then(|mut file| std::io::Write::write_all(&mut file, &text))
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(json!({"kept": runs.iter().map(|(path, _)| path).collect::<Vec<_>>()}))
}

fn read(path: &Path) -> Result<Value, String> {
    let run = json_file(path)?;
    if run["schema"] == SCHEMA {
        Ok(run)
    } else {
        Err(format!(
            "{} is not a {SCHEMA} file; make one with `bench sql keep`",
            path.display()
        ))
    }
}

/// Whether two runs did the same work, so that their costs compare.
fn same_work(a: &Value, b: &Value) -> Result<(), &'static str> {
    ["workload", "sample", "conditions", "outcome"]
        .into_iter()
        .find(|key| a[*key] != b[*key])
        .map_or(Ok(()), Err)
}

type Statements<'a> = BTreeMap<(&'a str, &'a str), &'a Value>;

fn by_statement(run: &Value) -> Statements<'_> {
    run["statements"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|row| Some(((row["sql"].as_str()?, row["operation"].as_str()?), row)))
        .collect()
}

fn cost(row: Option<&&Value>, by: Cost) -> i64 {
    row.and_then(|row| row["costs"][by.name()].as_i64())
        .unwrap_or(0)
}

fn total(run: &Value, by: Cost) -> i64 {
    by_statement(run)
        .values()
        .map(|row| cost(Some(row), by))
        .sum()
}

/// The entries of two objects that differ, as `{name: {before, after}}`.
fn differing(a: &Value, b: &Value) -> Map<String, Value> {
    let names: BTreeSet<&String> = [a, b]
        .into_iter()
        .filter_map(Value::as_object)
        .flat_map(Map::keys)
        .collect();
    names
        .into_iter()
        .filter(|name| a[*name] != b[*name])
        .map(|name| (name.clone(), json!({"before": a[name], "after": b[name]})))
        .collect()
}

pub fn diff(before: &Value, after: &Value, order: &Order) -> Result<Value, String> {
    same_work(before, after).map_err(|what| format!("the two runs differ in their {what}"))?;
    let (a, b) = (by_statement(before), by_statement(after));
    let keys: BTreeSet<_> = a.keys().chain(b.keys()).copied().collect();
    let mut changes: Vec<_> = keys
        .into_iter()
        .map(|key| {
            let (x, y) = (a.get(&key), b.get(&key));
            (cost(y, order.by) - cost(x, order.by), key, x, y)
        })
        .filter(|(difference, ..)| *difference != 0)
        .collect();
    changes.sort_by_key(|(difference, key, ..)| (std::cmp::Reverse(difference.abs()), *key));
    let show = |more: bool| {
        let rows: Vec<_> = changes
            .iter()
            .filter(|(difference, ..)| (*difference > 0) == more)
            .collect();
        let shown: Vec<Value> = rows
            .iter()
            .take(order.top as usize)
            .map(|(difference, (sql, operation), x, y)| {
                let part = |row: &Option<&&Value>, key: &str| row.map(|row| row[key].clone());
                let same_plan = part(x, "plans") == part(y, "plans");
                let plans = if same_plan {
                    json!({"same": part(y, "plans")})
                } else {
                    json!({"before": part(x, "plans"), "after": part(y, "plans")})
                };
                json!({
                    "id": part(&y.or(*x), "id"), "sql": sql, "operation": operation,
                    "call_sites": part(&y.or(*x), "call_sites"), "difference": difference,
                    "before": part(x, "costs"), "after": part(y, "costs"), "plans": plans,
                })
            })
            .collect();
        json!({"statements": shown, "not_shown": rows.len() - shown.len()})
    };
    let objects = |run: &Value| run["index_schema"]["objects"].clone();
    let totals: Map<String, Value> = Cost::value_variants()
        .iter()
        .map(|by| {
            let both = json!({"before": total(before, *by), "after": total(after, *by)});
            (by.name().to_owned(), both)
        })
        .collect();
    let side = |run: &Value| json!({"run": run["run"], "binary": run["binary"]});
    Ok(json!({
        "workload": after["workload"], "before": side(before), "after": side(after),
        "ranked_by": order.by.name(), "totals": totals,
        "schema": differing(&objects(before), &objects(after)),
        "rows": differing(&before["rows"], &after["rows"]),
        "more": show(true), "less": show(false),
    }))
}

/// The costliest statements of the latest run in `runs`, with their cost in
/// each run of the same work, oldest first.
fn list(mut runs: Vec<Value>, statement: Option<&str>, order: &Order) -> Result<Value, String> {
    runs.sort_by_key(|run| {
        let name = run["run"].as_str().unwrap_or_default().to_owned();
        (run["finished_unix"].as_u64(), name)
    });
    let latest = runs.pop().ok_or("the history holds no run")?;
    let all = runs.len();
    runs.retain(|run| same_work(run, &latest).is_ok());
    let other = all - runs.len();
    runs.push(latest);
    let tables: Vec<_> = runs.iter().map(by_statement).collect();
    let newest = &tables[tables.len() - 1];
    let mut keys: BTreeSet<_> = newest.keys().copied().collect();
    if let Some(id) = statement {
        // A statement the latest run no longer has is still history.
        keys = tables
            .iter()
            .flat_map(|table| table.iter().filter(|(_, row)| row["id"] == id))
            .map(|(key, _)| *key)
            .collect();
        if keys.is_empty() {
            return Err(format!("no kept run of this work has a statement {id}"));
        }
    }
    let mut keys: Vec<_> = keys.into_iter().collect();
    keys.sort_by_key(|key| (std::cmp::Reverse(cost(newest.get(key), order.by)), *key));
    let not_shown = keys.len().saturating_sub(order.top as usize);
    let shown: Vec<Value> = keys
        .into_iter()
        .take(order.top as usize)
        .map(|key| {
            let costs: Vec<Option<i64>> = tables
                .iter()
                .map(|table| table.get(&key).map(|_| cost(table.get(&key), order.by)))
                .collect();
            json!({"id": digest(key.0.as_bytes()), "sql": key.0, "operation": key.1, "costs": costs})
        })
        .collect();
    Ok(json!({
        "workload": runs[runs.len() - 1]["workload"], "cost": order.by.name(),
        "runs": runs.iter().map(|run| json!({
            "run": run["run"], "finished_unix": run["finished_unix"],
            "version": run["binary"]["version"], "index_schema": run["index_schema"]["digest"],
            "total": total(run, order.by),
        })).collect::<Vec<_>>(),
        "runs_of_other_work": other, "statements": shown, "not_shown": not_shown,
    }))
}

pub fn run(command: &SqlCommand) -> Result<Value, String> {
    match command {
        SqlCommand::Keep { history, results } => keep(history, results),
        SqlCommand::Diff {
            before,
            after,
            order,
        } => diff(&read(before)?, &read(after)?, order),
        SqlCommand::List {
            history,
            statement,
            order,
        } => {
            let entries =
                fs::read_dir(history).map_err(|e| format!("{}: {e}", history.display()))?;
            let runs = entries
                .map(|entry| entry.map(|e| e.path()).map_err(|e| e.to_string()))
                .filter(|path| {
                    path.as_ref()
                        .map_or(true, |path| path.extension().is_some_and(|x| x == "json"))
                })
                .map(|path| read(&path?))
                .collect::<Result<_, _>>()?;
            list(runs, statement.as_deref(), order)
        }
    }
}

#[cfg(test)]
mod tests;
