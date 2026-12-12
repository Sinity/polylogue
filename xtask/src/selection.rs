//! What a test command selects: the base its changes are measured from, the
//! packages, exclusions and filtersets that choose which tests run, the Cargo
//! target flags that bound compilation, and a partition of the result.
//!
//! A run builds only the selected packages' test targets and what they
//! depend on. The units are the ones the workspace's test build compiles:
//! the workspace-hack crate gives every third-party crate the workspace's
//! features whatever is selected, and each workspace package gets its test
//! features (`FEATURES`) through the selected packages, their direct
//! dependencies, and the features those forward.

use crate::FEATURES;
use devkit::select;
use std::collections::{BTreeMap, BTreeSet};

/// The build scope and filter derived from the same affected tests.
pub(crate) struct AffectedTests {
    pub(crate) packages: Option<BTreeSet<String>>,
    pub(crate) filterset: Option<String>,
}

impl AffectedTests {
    pub(crate) fn capture(
        workspace: &select::Workspace,
        changes: &select::Changes,
    ) -> Result<Self, String> {
        let selection = workspace.affected(changes)?;
        Ok(Self {
            packages: workspace.packages_to_build(&selection),
            filterset: selection.filterset(),
        })
    }
}

/// The changes a run selects tests from; neither flag runs every test.
#[derive(clap::Args, Debug, Default, Clone)]
pub(crate) struct Base {
    /// Select the tests the changes since the merge base with origin/master
    /// can affect.
    #[arg(long, conflicts_with = "base")]
    changed: bool,
    /// Select the tests the changes since the merge base with REF can affect.
    #[arg(long, value_name = "REF")]
    base: Option<String>,
}

impl Base {
    pub(crate) fn reference(&self) -> Option<&str> {
        match (&self.base, self.changed) {
            (Some(base), _) => Some(base),
            (None, true) => Some("origin/master"),
            (None, false) => None,
        }
    }

    pub(crate) fn arguments(&self) -> Vec<String> {
        match (&self.base, self.changed) {
            (Some(base), _) => vec!["--base".into(), base.clone()],
            (None, true) => vec!["--changed".into()],
            (None, false) => Vec::new(),
        }
    }
}

/// Cargo's target flags. Without any, the targets marked `test = true` build.
#[derive(clap::Args, Debug, Default, Clone)]
pub(crate) struct Targets {
    /// Library unit tests.
    #[arg(long)]
    lib: bool,
    /// Every binary's unit tests.
    #[arg(long)]
    bins: bool,
    /// The named binary's unit tests.
    #[arg(long, value_name = "NAME")]
    bin: Vec<String>,
    /// Every target marked `test = true` (the default).
    #[arg(long)]
    tests: bool,
    /// The named integration test target.
    #[arg(long, value_name = "NAME")]
    test: Vec<String>,
    #[arg(long)]
    examples: bool,
    #[arg(long, value_name = "NAME")]
    example: Vec<String>,
    #[arg(long)]
    benches: bool,
    #[arg(long, value_name = "NAME")]
    bench: Vec<String>,
    #[arg(long)]
    all_targets: bool,
}

impl Targets {
    fn arguments(&self) -> Vec<String> {
        let mut arguments = Vec::new();
        for (set, flag) in [
            (self.lib, "--lib"),
            (self.bins, "--bins"),
            (self.tests, "--tests"),
            (self.examples, "--examples"),
            (self.benches, "--benches"),
            (self.all_targets, "--all-targets"),
        ] {
            if set {
                arguments.push(flag.to_owned());
            }
        }
        for (names, flag) in [
            (&self.bin, "--bin"),
            (&self.test, "--test"),
            (&self.example, "--example"),
            (&self.bench, "--bench"),
        ] {
            for name in names {
                arguments.extend([flag.to_owned(), name.clone()]);
            }
        }
        if arguments.is_empty() {
            arguments.push("--tests".into());
        }
        arguments
    }
}

/// Which tests run. Packages, exclusions and filtersets intersect; the
/// arguments xtask does not interpret follow and pass to nextest unchanged,
/// so xtask's own options come first.
#[derive(clap::Args, Debug, Default, Clone)]
pub(crate) struct Selection {
    /// Run this package's tests (a name, or a glob such as `polylogue-*`).
    #[arg(short = 'p', long = "package", value_name = "SPEC")]
    packages: Vec<String>,
    /// Leave out this package's tests.
    #[arg(long, value_name = "SPEC")]
    exclude: Vec<String>,
    /// Run the tests this nextest filterset matches; several are alternatives.
    #[arg(
        short = 'E',
        long = "filterset",
        visible_alias = "filter-expr",
        value_name = "EXPR"
    )]
    filtersets: Vec<String>,
    /// Run one part of the selected tests: nextest's `hash:K/N`, `slice:K/N`
    /// or `count:K/N`. A part that holds no tests passes.
    #[arg(long, value_name = "PART")]
    partition: Option<String>,
    /// Write nextest's JUnit report here, also when tests fail.
    #[arg(long, value_name = "PATH")]
    junit: Option<std::path::PathBuf>,
    /// Limit parallel compilation without changing the package selection.
    #[arg(long, value_name = "N", allow_negative_numbers = true)]
    build_jobs: Option<String>,
    /// Limit the tests nextest runs at once.
    #[arg(
        short = 'j',
        long,
        visible_alias = "jobs",
        value_name = "N",
        allow_negative_numbers = true
    )]
    test_threads: Option<String>,
    #[command(flatten)]
    targets: Targets,
    /// Cargo's spelling of the default: every package's tests.
    #[arg(long, visible_alias = "all", hide = true)]
    workspace: bool,
    /// Refused: every selection builds with the workspace's features.
    #[arg(short = 'F', long, hide = true)]
    features: Vec<String>,
    #[arg(long, hide = true)]
    all_features: bool,
    #[arg(long, hide = true)]
    no_default_features: bool,
    /// Test-name filters and further `cargo nextest run` options.
    #[arg(
        trailing_var_arg = true,
        allow_hyphen_values = true,
        value_name = "NEXTEST"
    )]
    rest: Vec<String>,
}

impl Selection {
    /// A selection made in code: packages, a filterset and run options.
    pub(crate) fn of(packages: &[&str], filterset: &str, rest: &[&str]) -> Self {
        Self {
            packages: packages.iter().map(|name| (*name).to_owned()).collect(),
            filtersets: vec![filterset.to_owned()],
            rest: rest.iter().map(|arg| (*arg).to_owned()).collect(),
            ..Self::default()
        }
    }

    /// One named integration test target of one package.
    pub(crate) fn with_test_target(mut self, name: &str) -> Self {
        self.targets.test.push(name.to_owned());
        self
    }

    /// Arguments that pass to nextest after the ones xtask interprets.
    pub(crate) fn pass_through(&mut self, arguments: Vec<String>) {
        self.rest.extend(arguments);
    }

    pub(crate) fn junit(&self) -> Option<std::path::PathBuf> {
        self.junit.clone()
    }

    pub(crate) fn is_partitioned(&self) -> bool {
        self.partition.is_some()
    }

    /// The packages whose tests run, or `None` for every package. `changed`
    /// holds the packages the changes since a base select, when one is given.
    fn packages(
        &self,
        workspace: &Workspace,
        changed: Option<&BTreeSet<String>>,
    ) -> Result<Option<BTreeSet<String>>, String> {
        let mut selected = if self.packages.is_empty() {
            workspace.members.keys().cloned().collect()
        } else {
            let mut selected = BTreeSet::new();
            for spec in &self.packages {
                selected.extend(workspace.matching(spec)?);
            }
            selected
        };
        for spec in &self.exclude {
            for name in workspace.matching(spec)? {
                selected.remove(&name);
            }
        }
        if let Some(changed) = changed {
            selected.retain(|name| changed.contains(name));
        }
        Ok((selected.len() < workspace.members.len()).then_some(selected))
    }

    /// The arguments of `cargo nextest run`, or `None` when the selection
    /// holds no package. The affected packages and filter come from one cut.
    pub(crate) fn nextest_arguments(
        &self,
        workspace: &Workspace,
        affected: Option<&AffectedTests>,
    ) -> Result<Option<Vec<String>>, String> {
        if !self.features.is_empty() || self.all_features || self.no_default_features {
            return Err(format!(
                "feature flags are refused: all test selections use {FEATURES}"
            ));
        }
        let mut arguments = vec!["--locked".to_owned()];
        match self.packages(workspace, affected.and_then(|cut| cut.packages.as_ref()))? {
            None => arguments.extend(["--workspace", "--features", FEATURES].map(String::from)),
            Some(packages) if packages.is_empty() => return Ok(None),
            Some(packages) => {
                let features = workspace.test_features(&packages);
                for package in packages {
                    arguments.extend(["-p".to_owned(), package]);
                }
                if !features.is_empty() {
                    arguments.extend(["--features".to_owned(), features.join(",")]);
                }
            }
        }
        let mut filters = self.filtersets.clone();
        let mut rest = Vec::new();
        let mut remaining = self.rest.iter();
        while let Some(arg) = remaining.next() {
            if arg == "--" {
                rest.push(arg.clone());
                rest.extend(remaining.cloned());
                break;
            }
            match arg.as_str() {
                "--base" | "--changed" => {
                    return Err("put --base or --changed before nextest arguments".into());
                }
                _ if arg.starts_with("--base=") => {
                    return Err("put --base before nextest arguments".into());
                }
                "-E" | "--filterset" | "--filter-expr" => {
                    filters.push(remaining.next().ok_or("missing nextest filterset")?.clone())
                }
                _ => {
                    if let Some(filter) = arg
                        .strip_prefix("--filterset=")
                        .or_else(|| arg.strip_prefix("--filter-expr="))
                    {
                        filters.push(filter.to_owned());
                    } else {
                        rest.push(arg.clone());
                    }
                }
            }
        }
        let filter = (!filters.is_empty()).then(|| {
            filters
                .iter()
                .map(|set| format!("({set})"))
                .collect::<Vec<_>>()
                .join(" | ")
        });
        let affected_filter = affected.and_then(|cut| cut.filterset.as_deref());
        let filter = match (filter, affected_filter) {
            (Some(user), Some(affected)) => Some(format!("({user}) & ({affected})")),
            (None, Some(affected)) => Some(affected.to_owned()),
            (user, None) => user,
        };
        if let Some(filter) = filter {
            arguments.extend(["-E".to_owned(), filter]);
        }
        arguments.extend(self.targets.arguments());
        if let Some(partition) = &self.partition {
            arguments.extend(["--partition".to_owned(), partition.clone()]);
        }
        for (flag, value) in [
            ("--build-jobs", &self.build_jobs),
            ("--test-threads", &self.test_threads),
        ] {
            if let Some(value) = value {
                arguments.extend([flag.to_owned(), value.clone()]);
            }
        }
        arguments.extend(rest);
        Ok(Some(arguments))
    }
}

/// The workspace's packages and the workspace packages each one depends on
/// directly, through any kind of dependency.
pub(crate) struct Workspace {
    members: BTreeMap<String, BTreeSet<String>>,
}

impl Workspace {
    pub(crate) fn from_workspace(workspace: &select::Workspace) -> Self {
        Self {
            members: workspace
                .members()
                .map(|(name, dependencies)| (name.to_owned(), dependencies.clone()))
                .collect(),
        }
    }

    #[cfg(test)]
    pub(crate) fn of(members: &[(&str, &[&str])]) -> Self {
        Self {
            members: members
                .iter()
                .map(|(name, dependencies)| {
                    (
                        (*name).to_owned(),
                        dependencies.iter().map(|name| (*name).to_owned()).collect(),
                    )
                })
                .collect(),
        }
    }

    /// The members a package specification names: a name, or a glob of `*`
    /// and `?`.
    fn matching(&self, spec: &str) -> Result<Vec<String>, String> {
        let spec = spec.strip_prefix('=').unwrap_or(spec);
        let matching: Vec<String> = self
            .members
            .keys()
            .filter(|name| glob_matches(spec.as_bytes(), name.as_bytes()))
            .cloned()
            .collect();
        if matching.is_empty() {
            return Err(format!("no workspace package matches `{spec}`"));
        }
        Ok(matching)
    }

    /// The entries of `FEATURES` that Cargo accepts for a build of these
    /// packages: their own, and those of their direct dependencies.
    fn test_features(&self, packages: &BTreeSet<String>) -> Vec<&'static str> {
        let reachable: BTreeSet<&str> = packages
            .iter()
            .flat_map(|name| {
                std::iter::once(name.as_str()).chain(self.members[name].iter().map(String::as_str))
            })
            .collect();
        FEATURES
            .split(',')
            .filter(|feature| {
                feature
                    .split_once('/')
                    .is_some_and(|(package, _)| reachable.contains(package))
            })
            .collect()
    }
}

fn glob_matches(pattern: &[u8], name: &[u8]) -> bool {
    match (pattern.split_first(), name.split_first()) {
        (None, None) => true,
        (Some((b'*', rest)), _) => {
            glob_matches(rest, name) || (!name.is_empty() && glob_matches(pattern, &name[1..]))
        }
        (Some((b'?', rest)), Some((_, name))) => glob_matches(rest, name),
        (Some((expected, rest)), Some((actual, name))) => {
            expected == actual && glob_matches(rest, name)
        }
        _ => false,
    }
}
