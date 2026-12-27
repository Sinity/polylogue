//! Public trace datasets this build can read, each pinned to one revision
//! with its terms. Polylogue downloads nothing: a dataset gives the commands
//! that fetch and check the files, for the caller to run.

use super::Provenance;
use serde::Serialize;

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct Dataset {
    pub name: &'static str,
    /// What the traces are and what of them was left out.
    pub about: &'static str,
    pub repository: &'static str,
    pub url: &'static str,
    pub revision: &'static str,
    pub license: &'static str,
    /// What the license asks for, and what it does not cover.
    pub terms: &'static str,
    pub attribution: &'static str,
    pub access: Access,
    pub text: Text,
    /// The bytes of the whole dataset at the revision.
    pub dataset_bytes: u64,
    /// The files to begin with; for a gated dataset there are none here.
    pub files: &'static [DatasetFile],
    /// A command that makes the file to import from the fetched ones, and
    /// that file; without it the fetched files are imported.
    pub sample: Option<(&'static str, &'static str)>,
    pub origin: Option<&'static str>,
    pub limits: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Access {
    Open,
    /// The dataset's page asks each user to accept its terms first.
    Gated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Text {
    Included,
    /// Only lengths, times and names were published.
    Omitted,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct DatasetFile {
    pub path: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

pub(crate) const DATASETS: &[Dataset] = &[
    Dataset {
        name: "trace-commons",
        about: "Coding-agent sessions people donated, in the harnesses' own formats; the files here are four Claude Code sessions",
        repository: "trace-commons/agent-traces",
        url: "https://huggingface.co/datasets/trace-commons/agent-traces",
        revision: "112ebd4d03ce852b00e935d523107c3d0c9a65bf",
        license: "CC-BY-4.0",
        terms: "The license covers the compilation; code and text quoted in a session keep their own. Anonymized on a best-effort basis, so personal data may remain: do not republish sessions, and report any on the dataset's Community tab",
        attribution: "Trace Commons, agent-traces",
        access: Access::Open,
        text: Text::Included,
        dataset_bytes: 127_441_063,
        files: &[
            DatasetFile {
                path: "sessions/claude_code/4c09dfa9-ff25-4b4c-a2d0-d2fd702c64ee.jsonl",
                bytes: 39_347,
                sha256: "137dd4872992c3a1b4d6460962a6d5b2578141511af97bc291039dd6e3b5ea6f",
            },
            DatasetFile {
                path: "sessions/claude_code/674e0f5c-c481-4830-b2ef-3e1e069a2b7f.jsonl",
                bytes: 74_956,
                sha256: "a75a42565e266910d87aa637001b2ac0a523c22db09811865a849ab2da7f9197",
            },
            DatasetFile {
                path: "sessions/claude_code/comparia-voting-fields-anon.jsonl",
                bytes: 104_971,
                sha256: "abb8c2299775633c0d53dbe8218c276594f324bb71d3bfba65944a865107daf4",
            },
            DatasetFile {
                path: "sessions/claude_code/da6566ff-0116-4424-bb59-660623f9eb31.jsonl",
                bytes: 122_727,
                sha256: "78a3becc8ffcd5a655f7c48cd4ba62d104cea1693e075f2b2685a0661dbb9955",
            },
        ],
        sample: None,
        origin: Some("claude-code"),
        limits: "Its folders do not follow Claude Code's own layout, so the import names the origin. The Cursor and OpenCode sessions have no reader and are refused; the Parquet copies repeat the sessions",
    },
    Dataset {
        name: "tracelab",
        about: "Every model call of 8,058 Claude Code and Codex sessions: token counts, timing and tool calls",
        repository: "UW-SyFI/TraceLab",
        url: "https://huggingface.co/datasets/UW-SyFI/TraceLab",
        revision: "7256bbf77e76d5cb83f4ddbd5ad31d8faee9dc7a",
        license: "CC-BY-4.0",
        terms: "Name the dataset, link https://tracelab.cs.washington.edu/ and cite arXiv:2606.30560. Do not try to identify the people behind the pseudonyms",
        attribution: "TraceLab (SyFI Lab, University of Washington)",
        access: Access::Open,
        text: Text::Omitted,
        dataset_bytes: 100_939_722,
        files: &[DatasetFile {
            path: "data/v0.0.2/syfi_coding_trace.jsonl.gz",
            bytes: 100_939_722,
            sha256: "11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65",
        }],
        sample: Some((
            "gzip -dc tracelab/data/v0.0.2/syfi_coding_trace.jsonl.gz | head -n 40000 > tracelab/sample.jsonl",
            "tracelab/sample.jsonl",
        )),
        origin: None,
        limits: "665,453 rounds and 743,819 tool calls: the commands import the first 40,000 rounds, about 65 MB; leave out `head` for all of them. The publisher left out all text, so search finds tool names and command outlines, never prompts or answers; sessions have no lineage",
    },
    Dataset {
        name: "swe-chat",
        about: "Coding-agent sessions from public repositories, in the harnesses' own formats",
        repository: "SALT-NLP/SWE-chat",
        url: "https://huggingface.co/datasets/SALT-NLP/SWE-chat",
        revision: "202b071f18e03c79df5a7287565ce2ebc5ee7756",
        license: "ODC-BY-1.0",
        terms: "Accept the terms on the dataset's page with your own account before fetching anything",
        attribution: "SWE-chat (SALT-NLP)",
        access: Access::Gated,
        text: Text::Included,
        dataset_bytes: 46_989_343_640,
        files: &[],
        sample: None,
        origin: None,
        limits: "Fetch single files of `transcripts/`, not the 47 GB dataset, and import each with the `--origin` of its harness: claude-code, codex or gemini-cli. `transcripts_compact/` is a lossy copy. Its files were not tested here, because the terms are each user's to accept",
    },
];

pub(crate) fn named(name: &str) -> Option<&'static Dataset> {
    DATASETS.iter().find(|dataset| dataset.name == name)
}

impl Dataset {
    pub(crate) fn provenance(&self) -> Provenance {
        Provenance {
            name: self.name.into(),
            repository: self.repository.into(),
            revision: self.revision.into(),
            license: self.license.into(),
            attribution: self.attribution.into(),
        }
    }

    /// The commands from nothing to a first reading, in order. Fetching and
    /// checking are the caller's to run; the files land in a directory named
    /// after the dataset.
    pub(crate) fn commands(&self) -> Vec<String> {
        let name = self.name;
        let mut commands = vec![format!("polylogue corpus create {name} --dataset {name}")];
        for file in self.files {
            commands.push(format!(
                "curl -fL --create-dirs -o {name}/{path} {url}/resolve/{revision}/{path}",
                path = file.path,
                url = self.url,
                revision = self.revision,
            ));
        }
        if !self.files.is_empty() {
            let sums: Vec<String> = self
                .files
                .iter()
                .map(|file| format!("'{}  {name}/{}'", file.sha256, file.path))
                .collect();
            commands.push(format!("printf '%s\\n' {} | sha256sum -c", sums.join(" ")));
        }
        let origin = match (self.origin, self.access) {
            (Some(origin), _) => format!(" --origin {origin}"),
            (None, Access::Gated) => " --origin claude-code".into(),
            (None, Access::Open) => String::new(),
        };
        let imported = self.sample.map_or(name, |(make, file)| {
            commands.push(make.into());
            file
        });
        commands.push(format!(
            "polylogue --corpus {name} import {imported}{origin}"
        ));
        commands.push(format!("polylogue --corpus {name} 'sessions | limit 10'"));
        commands
    }
}
