//! `corpus create`, `corpus list` and `corpus datasets`. They open no archive
//! and need no daemon.

use super::datasets::{self, Access, DATASETS, Dataset, Text};
use crate::commands::LocalCall;
use crate::config::{Client, Error};
use command_surface::JsonSchema;
use polylogue_model::Code;
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Create {
    /// A name, or a directory path containing /
    #[schemars(extend("argument_form" = "positional"))]
    pub corpus: String,
    /// The public dataset it is for, by its name in `corpus datasets`: kept with the corpus
    pub dataset: Option<String>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Datasets {
    /// One of them, with the commands that fetch, check and import it
    #[schemars(extend("argument_form" = "positional"))]
    pub dataset: Option<String>,
}

#[derive(Serialize)]
struct Created {
    corpus: String,
    path: PathBuf,
    /// False when it was there already.
    created: bool,
    next: Vec<String>,
}

#[derive(Serialize)]
struct Listed {
    corpus: String,
    path: PathBuf,
    bytes: u64,
    /// Whether a daemon has its archive open.
    open: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    dataset: Option<super::Provenance>,
    /// Why it cannot be selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    problem: Option<String>,
}

#[derive(Serialize)]
struct Described {
    #[serde(flatten)]
    dataset: &'static Dataset,
    commands: Vec<String>,
}

pub fn create(arguments: Create, call: &LocalCall<'_>) -> Result<ExitCode, ExitCode> {
    let client = (call.client)()?;
    let dataset = arguments
        .dataset
        .as_deref()
        .map(find)
        .transpose()
        .map_err(|error| fail(call, &error))?;
    let cwd = std::env::current_dir()
        .ok()
        .ok_or_else(|| fail(call, &Error::WorkingDirectory))?;
    let corpus = arguments.corpus;
    let (path, created) = super::create(
        OsStr::new(&corpus),
        dataset.map(Dataset::provenance),
        &client.paths,
        &cwd,
    )
    .map_err(|error| fail(call, &error))?;
    let quoted = shell_word(&corpus);
    let next = match dataset {
        Some(dataset) => vec![format!("polylogue corpus datasets {}", dataset.name)],
        None => vec![
            format!("polylogue --corpus {quoted} import PATH"),
            format!("polylogue --corpus {quoted} 'sessions | limit 10'"),
        ],
    };
    let answer = Created {
        corpus,
        path,
        created,
        next,
    };
    print(call, &answer, || {
        format!(
            "{} {} at {}\nnext: {}\n",
            if answer.created {
                "created"
            } else {
                "already there:"
            },
            answer.corpus,
            answer.path.display(),
            answer.next.join("\n      ")
        )
    });
    Ok(ExitCode::SUCCESS)
}

pub fn list(_: crate::protocol::NoArguments, call: &LocalCall<'_>) -> Result<ExitCode, ExitCode> {
    let client = (call.client)()?;
    let corpora = listed(&client).map_err(|error| fail(call, &error))?;
    print(call, &corpora, || {
        if corpora.is_empty() {
            return "no corpora yet; `polylogue corpus create NAME` makes one, and `polylogue corpus datasets` lists public datasets\n".into();
        }
        corpora
            .iter()
            .map(|corpus| {
                let dataset = corpus.dataset.as_ref().map_or(String::new(), |dataset| {
                    format!("  {} ({})", dataset.repository, dataset.license)
                });
                let problem = corpus
                    .problem
                    .as_ref()
                    .map_or(String::new(), |problem| format!("  not usable: {problem}"));
                format!(
                    "{}  {} bytes{}{dataset}{problem}\n  {}\n",
                    corpus.corpus,
                    corpus.bytes,
                    if corpus.open { "  open" } else { "" },
                    corpus.path.display()
                )
            })
            .collect()
    });
    Ok(ExitCode::SUCCESS)
}

fn listed(client: &Client) -> Result<Vec<Listed>, Error> {
    let registry = super::registry(&client.paths);
    super::names(&client.paths)?
        .into_iter()
        .map(|corpus| {
            let path = registry.join(&corpus);
            let (dataset, problem) = match super::read(&path) {
                Ok(marker) => (marker.dataset, None),
                Err(problem) => (None, Some(problem)),
            };
            let sound = problem.is_none();
            Ok(Listed {
                bytes: if sound {
                    bytes_under(&path).map_err(super::file_error(&path))?
                } else {
                    0
                },
                open: sound
                    && polylogue_store::paths::HomePaths::of(&path.join("archive")).lock_held(),
                corpus,
                path,
                dataset,
                problem,
            })
        })
        .collect()
}

/// The size of the files below `directory`, without following links. A file
/// the archive's daemon removes meanwhile counts for nothing.
fn bytes_under(directory: &Path) -> std::io::Result<u64> {
    let mut total = 0;
    let mut pending = vec![directory.to_owned()];
    let gone = |error: &std::io::Error| error.kind() == std::io::ErrorKind::NotFound;
    while let Some(directory) = pending.pop() {
        let entries = match std::fs::read_dir(&directory) {
            Err(error) if gone(&error) => continue,
            entries => entries?,
        };
        for entry in entries {
            let entry = entry?;
            match entry.metadata() {
                Ok(meta) if meta.is_dir() => pending.push(entry.path()),
                Ok(meta) => total += meta.len(),
                Err(error) if gone(&error) => {}
                Err(error) => return Err(error),
            }
        }
    }
    Ok(total)
}

pub fn datasets(arguments: Datasets, call: &LocalCall<'_>) -> Result<ExitCode, ExitCode> {
    let Some(name) = arguments.dataset else {
        print(call, &DATASETS, || {
            let mut text: String = DATASETS
                .iter()
                .map(|dataset| {
                    format!(
                        "{}  {}, {}{}{}\n  {}\n",
                        dataset.name,
                        dataset.repository,
                        dataset.license,
                        if dataset.access == Access::Gated {
                            ", gated"
                        } else {
                            ""
                        },
                        if dataset.text == Text::Omitted {
                            ", text omitted"
                        } else {
                            ""
                        },
                        dataset.about
                    )
                })
                .collect();
            text.push_str("next: polylogue corpus datasets NAME\n");
            text
        });
        return Ok(ExitCode::SUCCESS);
    };
    let dataset = find(&name).map_err(|error| fail(call, &error))?;
    let described = Described {
        dataset,
        commands: dataset.commands(),
    };
    print(call, &described, || {
        let files: String = dataset
            .files
            .iter()
            .map(|file| {
                format!(
                    "  {}  {} bytes  sha256 {}\n",
                    file.path, file.bytes, file.sha256
                )
            })
            .collect();
        format!(
            "{}: {}\ndataset: {} at revision {}, {} bytes\nlicense: {}. {}\nattribution: {}\naccess: {}\ntext: {}\nlimits: {}\n{}{}commands:\n  {}\n",
            dataset.name,
            dataset.about,
            dataset.url,
            dataset.revision,
            dataset.dataset_bytes,
            dataset.license,
            dataset.terms,
            dataset.attribution,
            match dataset.access {
                Access::Open => "open",
                Access::Gated => "gated: accept the terms on the dataset's page first",
            },
            match dataset.text {
                Text::Included => "included",
                Text::Omitted => "omitted by the publisher; lengths are kept",
            },
            dataset.limits,
            if files.is_empty() { "" } else { "files:\n" },
            files,
            described.commands.join("\n  ")
        )
    });
    Ok(ExitCode::SUCCESS)
}

fn find(name: &str) -> Result<&'static Dataset, Error> {
    datasets::named(name).ok_or_else(|| Error::Corpus {
        code: Code::NotFound,
        message: format!(
            "no dataset `{name}`; there are {} (`polylogue corpus datasets`)",
            DATASETS
                .iter()
                .map(|dataset| dataset.name)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    })
}

fn fail(call: &LocalCall<'_>, error: &Error) -> ExitCode {
    crate::cli::fail_with(call.output, call.parsed.json, &error.failure(), &[])
}

fn print(call: &LocalCall<'_>, answer: &impl Serialize, text: impl FnOnce() -> String) {
    if call.parsed.json {
        println!("{}", polylogue_render::terminal::json(answer, true));
    } else {
        print!("{}", polylogue_render::terminal::escape(&text()));
    }
}

/// `text` as one word of a shell command.
fn shell_word(text: &str) -> String {
    let plain = |byte: u8| byte.is_ascii_alphanumeric() || b"-_./".contains(&byte);
    if text.bytes().all(plain) {
        text.to_owned()
    } else {
        format!("'{}'", text.replace('\'', "'\\''"))
    }
}
