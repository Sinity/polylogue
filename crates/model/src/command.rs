//! Shell command lines as structure: split into stages outside quotes, each
//! stage's program and words with assignments and wrapper programs skipped.
//! Nothing here reads meaning from a command's text; it only finds its shape.

/// Version of command normalization used while parsing.
pub const VERSION: u32 = 1;

/// Programs whose exit code 1 means that no match was found.
pub const NO_MATCH_PROGRAMS: &[&str] =
    &["grep", "egrep", "fgrep", "rg", "ag", "which", "test", "["];

/// One pipeline or list element: the program run and its arguments, with
/// leading `NAME=value` assignments and wrapper programs removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineCommand {
    /// The program's base name (`/usr/bin/git` → `git`).
    pub program: String,
    /// The arguments after the program, unquoted.
    pub args: Vec<String>,
}

/// A command line split into stages, or a script: a loop, conditional,
/// subshell or heredoc, which has no single program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Line {
    Stages(Vec<PipelineCommand>),
    Script,
}

/// Wrapper programs and the options of theirs that take a value.
const WRAPPERS: &[(&str, &[&str])] = &[
    (
        "env",
        &["-u", "--unset", "-C", "--chdir", "-S", "--split-string"],
    ),
    (
        "sudo",
        &[
            "-u", "--user", "-g", "--group", "-C", "-D", "-h", "-p", "-r", "-t",
        ],
    ),
    ("timeout", &["-k", "--kill-after", "-s", "--signal"]),
    ("nice", &["-n", "--adjustment"]),
    (
        "ionice",
        &["-c", "--class", "-n", "--classdata", "-p", "--pid"],
    ),
    ("nohup", &[]),
    ("time", &["-f", "--format", "-o", "--output"]),
    ("exec", &["-a"]),
];

/// Programs whose first non-option argument is a subcommand, with their
/// global options that take a value, skipped before the subcommand
/// (`git -C dir status` → `git status`).
const GLOBAL_VALUE_OPTS: &[(&str, &[&str])] = &[
    (
        "git",
        &["-C", "-c", "--git-dir", "--work-tree", "--namespace"],
    ),
    ("cargo", &["-C", "--config", "-Z", "--color"]),
    (
        "nix",
        &["--option", "--extra-experimental-features", "--log-format"],
    ),
    ("bd", &["--actor", "--db", "--dir", "-C"]),
    ("gh", &["-R", "--repo"]),
    ("docker", &["-H", "--host", "--context", "-c", "--config"]),
    (
        "kubectl",
        &["-n", "--namespace", "--context", "--kubeconfig"],
    ),
    ("systemctl", &["-H", "--host", "-M", "--machine"]),
    ("npm", &["-C", "--prefix"]),
    ("pnpm", &["-C", "--dir", "--filter"]),
    ("yarn", &["--cwd"]),
    ("go", &["-C"]),
    ("uv", &["--directory", "--project"]),
    ("just", &["-f", "--justfile", "-d", "--working-directory"]),
];

const SCRIPT_WORDS: &[&str] = &[
    "for", "while", "until", "if", "case", "select", "function", "{", "[[",
];

/// Splits `line` into stages at `&&`, `||`, `;`, `|`, `&` and newlines,
/// outside quotes and command substitutions.
pub fn parse(line: &str) -> Line {
    let mut stages = Vec::new();
    let mut words: Vec<String> = Vec::new();
    let mut word = String::new();
    let mut in_word = false;
    let mut chars = line.chars();
    let flush_word = |words: &mut Vec<String>, word: &mut String, in_word: &mut bool| {
        if *in_word {
            words.push(std::mem::take(word));
            *in_word = false;
        }
    };
    while let Some(c) = chars.next() {
        match c {
            '\'' => {
                in_word = true;
                let body = chars.as_str();
                let (quoted, tail) = body.split_once('\'').unwrap_or((body, ""));
                word.push_str(quoted);
                chars = tail.chars();
            }
            '"' => {
                in_word = true;
                loop {
                    let body = chars.as_str();
                    let end = body.find(['"', '\\']).unwrap_or(body.len());
                    word.push_str(&body[..end]);
                    chars = body[end..].chars();
                    if chars.next() != Some('\\') {
                        break;
                    }
                    if let Some(n) = chars.next() {
                        if !matches!(n, '"' | '\\' | '$' | '`') {
                            word.push('\\');
                        }
                        word.push(n);
                    }
                }
            }
            '\\' => {
                in_word = true;
                match chars.next() {
                    Some('\n') | None => {}
                    Some(n) => word.push(n),
                }
            }
            '$' if chars.as_str().starts_with('(') => {
                // A command substitution stays inside its word.
                in_word = true;
                let body = chars.as_str();
                let mut depth = 0;
                let mut end = body.len();
                for (i, byte) in body.bytes().enumerate() {
                    match byte {
                        b'(' => depth += 1,
                        b')' => {
                            depth -= 1;
                            if depth == 0 {
                                end = i + 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                word.push('$');
                word.push_str(&body[..end]);
                chars = body[end..].chars();
            }
            '`' => {
                in_word = true;
                let body = chars.as_str();
                let end = body.find('`').map_or(body.len(), |i| i + 1);
                word.push('`');
                word.push_str(&body[..end]);
                chars = body[end..].chars();
            }
            '<' if chars.as_str().starts_with('<') => {
                // A heredoc (`<<`), not a here-string (`<<<`).
                chars.next();
                if !chars.as_str().starts_with('<') {
                    return Line::Script;
                }
                chars.next();
                flush_word(&mut words, &mut word, &mut in_word);
            }
            '(' if !in_word && words.is_empty() => return Line::Script,
            '&' if in_word && (word.ends_with('>') || word.ends_with('<')) => {
                // `2>&1`, `<&3`: a redirection, not a separator.
                word.push('&');
            }
            '&' | '|' | ';' | '\n' => {
                flush_word(&mut words, &mut word, &mut in_word);
                if c == '&' && chars.as_str().starts_with('>') {
                    // `&>file` redirection, not a separator.
                    words.push("&>".into());
                    chars.next();
                    continue;
                }
                if (c == '&' || c == '|') && chars.as_str().starts_with(c) {
                    chars.next();
                }
                if !words.is_empty() {
                    stages.push(std::mem::take(&mut words));
                }
            }
            c if c.is_whitespace() => flush_word(&mut words, &mut word, &mut in_word),
            _ => {
                in_word = true;
                word.push(c);
            }
        }
    }
    flush_word(&mut words, &mut word, &mut in_word);
    if !words.is_empty() {
        stages.push(words);
    }
    commands(stages)
}

fn commands(stages: impl IntoIterator<Item = Vec<String>>) -> Line {
    let mut defined = Vec::new();
    let mut out = Vec::new();
    for words in stages {
        if let Some(name) = words.first().and_then(|word| function_name(word)) {
            defined.push(name.to_owned());
        }
        match stage(words) {
            Some(Ok(s)) if !s.program.starts_with('$') => out.push(s),
            Some(Err(Script)) => return Line::Script,
            _ => {}
        }
    }
    if !defined.is_empty() {
        out.retain(|s| !defined.contains(&s.program));
    }
    Line::Stages(out)
}

struct Script;

/// One stage's program and arguments; `None` for a stage of assignments
/// or redirections only.
fn stage(words: Vec<String>) -> Option<Result<PipelineCommand, Script>> {
    let mut rest = without_redirections(words).into_iter().peekable();
    // Leading assignments.
    while rest.next_if(|w| is_assignment(w)).is_some() {}
    loop {
        let first = rest.next()?;
        if first == "}" {
            continue;
        }
        if function_name(&first).is_some() {
            if rest.peek().is_some_and(|word| word == "{") {
                rest.next();
            }
            continue;
        }
        if SCRIPT_WORDS.contains(&first.as_str()) {
            return Some(Err(Script));
        }
        let base = base_name(&first);
        if let Some((_, value_opts)) = WRAPPERS.iter().find(|(w, _)| *w == base) {
            // Skip the wrapper's options, and `timeout`'s duration and
            // `env`'s assignments.
            while let Some(w) = rest.peek() {
                if w.starts_with('-') {
                    let takes_value = !w.contains('=') && value_opts.contains(&w.as_str());
                    rest.next();
                    if takes_value {
                        rest.next();
                    }
                } else if is_assignment(w) {
                    rest.next();
                } else {
                    break;
                }
            }
            if base == "timeout"
                && rest
                    .peek()
                    .is_some_and(|w| w.chars().next().is_some_and(|c| c.is_ascii_digit()))
            {
                rest.next();
            }
            continue;
        }
        return Some(Ok(PipelineCommand {
            program: if base.len() == first.len() {
                first
            } else {
                base.to_owned()
            },
            args: rest.collect(),
        }));
    }
}

fn function_name(word: &str) -> Option<&str> {
    let name = word
        .strip_suffix("(){")
        .or_else(|| word.strip_suffix("()"))?;
    is_identifier(name).then_some(name)
}

/// A shell identifier: a letter or underscore, then letters, digits or underscores.
fn is_identifier(name: &str) -> bool {
    name.chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// A word that redirects (`2>/dev/null`, `>out`, `2>&1`, `<in`), with
/// whether its target is the next word (`>` alone).
fn redirection(w: &str) -> Option<bool> {
    if !matches!(w.as_bytes().first(), Some(b'0'..=b'9' | b'&' | b'<' | b'>')) {
        return None;
    }
    let body = w.trim_start_matches(|c: char| c.is_ascii_digit());
    let body = body.strip_prefix('&').unwrap_or(body);
    let op = ["<<<", ">>", "<>", ">&", "<&", ">", "<"]
        .into_iter()
        .find(|op| body.starts_with(op))?;
    Some(body.len() == op.len())
}

fn without_redirections(mut words: Vec<String>) -> Vec<String> {
    let mut skip_next = false;
    words.retain(|word| {
        if std::mem::take(&mut skip_next) {
            return false;
        }
        if let Some(alone) = redirection(word) {
            skip_next = alone;
            return false;
        }
        true
    });
    words
}

fn is_assignment(w: &str) -> bool {
    let Some((name, _)) = w.split_once('=') else {
        return false;
    };
    is_identifier(name)
}

fn base_name(program: &str) -> &str {
    program.rsplit('/').next().unwrap_or(program)
}

impl PipelineCommand {
    /// The position of the subcommand among the arguments, after the global
    /// options of a multi-command program.
    fn subcommand_at(&self) -> Option<usize> {
        let (_, value_opts) = GLOBAL_VALUE_OPTS.iter().find(|(p, _)| *p == self.program)?;
        let mut args = self.args.iter().enumerate();
        while let Some((at, a)) = args.next() {
            if self.program == "cargo" && a.starts_with('+') {
                continue;
            }
            if a.starts_with('-') {
                if !a.contains('=') && value_opts.contains(&a.as_str()) {
                    args.next();
                }
                continue;
            }
            return Some(at);
        }
        None
    }

    /// The subcommand of a multi-command program, after its global
    /// options.
    pub fn subcommand(&self) -> Option<&str> {
        self.subcommand_at().map(|at| self.args[at].as_str())
    }

    /// The arguments after the subcommand (or after the program, for a
    /// single-command program).
    pub fn operands(&self) -> &[String] {
        match self.subcommand_at() {
            Some(at) => &self.args[at + 1..],
            None => &self.args,
        }
    }

    /// The stage's grouping key: program, subcommand, and the flag that
    /// makes a reading program write.
    pub fn normalized(&self) -> String {
        let mut key = self.program.clone();
        if let Some(sub) = self.subcommand() {
            key.push(' ');
            key.push_str(sub);
        }
        let writes = match self.program.as_str() {
            "sed" => self
                .args
                .iter()
                .find(|a| {
                    a.starts_with("--in-place")
                        || a.strip_prefix('-').is_some_and(|flags| {
                            flags.starts_with('i')
                                || (!flags.is_empty()
                                    && flags.chars().all(|c| c.is_ascii_alphabetic())
                                    && flags.contains('i'))
                        })
                })
                .map(|_| "-i"),
            "find" => self
                .args
                .iter()
                .find(|a| *a == "-delete" || a.starts_with("-exec"))
                .map(|a| if a == "-delete" { "-delete" } else { "-exec" }),
            _ => None,
        };
        if let Some(flag) = writes {
            key.push(' ');
            key.push_str(flag);
        }
        key
    }
}

impl PipelineCommand {
    /// The command a runner stage runs, when it is one: `nix develop
    /// --command …`, `nix shell … -c …`, `flock FILE …`, `bash -c '…'`.
    /// The normalized command keeps the runner; what a
    /// command does is read from the command it runs.
    fn runs(&self) -> Option<Line> {
        let after = |flags: &[&str]| {
            let at = self.args.iter().position(|a| flags.contains(&a.as_str()))?;
            Some(&self.args[at + 1..])
        };
        let words = match (self.program.as_str(), self.subcommand()) {
            ("nix", Some("develop" | "shell")) => after(&["--command", "-c"])?.to_vec(),
            ("flock", _) => {
                // `flock [options] FILE COMMAND…`: the first operand is the
                // lock file.
                let mut it = self.args.iter().skip_while(|a| a.starts_with('-'));
                it.next()?;
                it.cloned().collect()
            }
            ("bash" | "sh" | "zsh", _) => return Some(parse(after(&["-c"])?.first()?)),
            ("direnv", Some("exec")) => self.operands().get(1..)?.to_vec(),
            _ => return None,
        };
        if words.is_empty() {
            return None;
        }
        // These are already separate words. Only a shell's -c argument
        // above is another line of shell syntax.
        Some(commands([words]))
    }
}

/// One argument as a POSIX shell reads it.
pub fn shell_quote(word: &str) -> String {
    if !word.is_empty()
        && word
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./:=@%+,".contains(c))
    {
        word.to_owned()
    } else {
        format!("'{}'", word.replace('\'', r"'\''"))
    }
}

/// A stored command examined by several parts of one read. Parse on first
/// use. Neither the command nor its arguments belong in a saved checkpoint.
pub struct Invocation {
    source: String,
    parsed: std::cell::OnceCell<Parsed>,
}

struct Parsed {
    compound: Option<String>,
    effective: Vec<PipelineCommand>,
    script: bool,
}

impl From<String> for Invocation {
    fn from(source: String) -> Self {
        Self {
            source,
            parsed: Default::default(),
        }
    }
}

impl Invocation {
    fn parsed(&self) -> &Parsed {
        self.parsed.get_or_init(|| {
            let line = parse(&self.source);
            let compound = match &line {
                Line::Stages(stages) if stages.len() > 1 => {
                    let mut key = String::new();
                    for (i, stage) in stages.iter().enumerate() {
                        if i > 0 {
                            key.push_str(" && ");
                        }
                        key.push_str(&stage.program);
                        if let Some(sub) = stage.subcommand() {
                            key.push(' ');
                            key.push_str(sub);
                        }
                    }
                    Some(key)
                }
                _ => None,
            };
            Parsed {
                compound,
                script: matches!(line, Line::Script),
                effective: expand(&self.source, line),
            }
        })
    }

    /// The literal command, including shell quoting.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Program and subcommand of each outer stage of a compound line.
    pub fn compound_key(&self) -> Option<&str> {
        self.parsed().compound.as_deref()
    }

    /// Commands run by the invocation, after expanding runners.
    pub fn effective(&self) -> &[PipelineCommand] {
        &self.parsed().effective
    }

    pub(crate) fn script(&self) -> bool {
        self.parsed().script
    }
}

/// Every stage of a line, with the commands runner stages run in their
/// place, in order.
pub fn effective_commands(line: &str) -> Vec<PipelineCommand> {
    expand(line, parse(line))
}

fn expand(line: &str, parsed: Line) -> Vec<PipelineCommand> {
    let parsed = match parsed {
        // A heredoc's own command line still has a shape; its body is data.
        Line::Script if line.contains("<<") => {
            let head = line.lines().next().unwrap_or("");
            let head = head.split("<<").next().unwrap_or("");
            parse(head)
        }
        other => other,
    };
    effective_stages(parsed)
}

pub(crate) fn effective_stages(parsed: Line) -> Vec<PipelineCommand> {
    fn walk(line: Line, out: &mut Vec<PipelineCommand>, depth: u8) {
        let Line::Stages(stages) = line else {
            return;
        };
        for s in stages {
            if depth < 4
                && let Some(inner) = s.runs()
            {
                walk(inner, out, depth + 1);
            } else {
                out.push(s);
            }
        }
    }
    let mut out = Vec::new();
    walk(parsed, &mut out, 0);
    out
}

/// The call's normalized command: its last stage's, with `cd` and `pushd`
/// counted only when nothing follows them.
pub fn normalize(line: &str) -> Option<String> {
    match parse(line) {
        Line::Script => Some("shell script".into()),
        Line::Stages(stages) => {
            let last = stages
                .iter()
                .rev()
                .find(|s| !matches!(s.program.as_str(), "cd" | "pushd"))
                .or(stages.last())?;
            Some(last.normalized())
        }
    }
}

#[cfg(test)]
mod tests;
