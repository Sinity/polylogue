//! `bench case`: one behaviour that makes readers slow, at a chosen size.
//!
//! Each case varies one thing and keeps the rest fixed, so runs at a few
//! sizes show how work grows with it (`bench exponent`). A case is written
//! as an ordinary sample. `growing` also writes `trace.jsonl`, which `bench
//! appends --trace` replays.
use super::{
    appends, results,
    sample::{self, Part},
    synth::{Input, Out, Rng, into_new_dir, text, timestamp},
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::PathBuf};

const START_MS: i64 = 1_735_689_600_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Shape {
    /// A Codex rollout of `--bytes` that then grows by `--repeat` appends
    /// of `--append` each.
    Growing,
    /// A Claude Code session of `--bytes` and `--repeat` resumes of it, each
    /// starting with a copy.
    Prefix,
    /// One tool output of `--bytes` in an otherwise small session.
    Tail,
    /// One image of `--bytes` attached to `--repeat` messages.
    Media,
}

#[derive(Debug, Clone, clap::Args)]
pub struct CaseArgs {
    #[arg(value_enum)]
    pub shape: Shape,
    /// The size varied: 64K, 4M (decimal units).
    #[arg(long, value_parser = sample::parse_size)]
    pub bytes: u64,
    /// Appends, resumes or messages, by the case.
    #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u64).range(1..=10_000))]
    pub repeat: u64,
    /// Bytes of each append of `growing`.
    #[arg(long, default_value = "4K", value_parser = sample::parse_size)]
    pub append: u64,
    /// `growing` repeats one record's text instead of new text.
    #[arg(long)]
    pub repeated: bool,
    /// `growing` writes a zstd rollout, one frame per append.
    #[arg(long)]
    pub compressed: bool,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// The case is written to OUT/NAME, which must not exist.
    #[arg(long)]
    pub out: PathBuf,
    /// The directory name (default: SHAPE-BYTES).
    #[arg(long)]
    pub name: Option<String>,
    /// Refuse to write more logical bytes than this.
    #[arg(long, default_value = "256M", value_parser = sample::parse_size)]
    pub max_bytes: u64,
}

pub fn run(args: &CaseArgs) -> Result<Value, String> {
    if args.shape != Shape::Growing && (args.repeated || args.compressed) {
        return Err("--repeated and --compressed belong to `bench case growing`".into());
    }
    let shape = format!("{:?}", args.shape).to_lowercase();
    let name = args
        .name
        .clone()
        .unwrap_or_else(|| format!("{shape}-{}", args.bytes));
    // Refused before anything is generated: the sizes are known.
    let copies = match args.shape {
        Shape::Growing => args.repeat.saturating_mul(args.append),
        Shape::Prefix | Shape::Media => args.repeat.saturating_mul(args.bytes),
        Shape::Tail => 0,
    };
    if args.bytes.saturating_add(copies) > args.max_bytes {
        return Err(format!(
            "this case holds about {} bytes, more than --max-bytes {}; choose a smaller --bytes or --repeat",
            args.bytes.saturating_add(copies),
            args.max_bytes
        ));
    }
    let dir = args.out.join(&name);
    into_new_dir(&dir, args.max_bytes, |out| {
        let mut rng = Rng::new(args.seed, &format!("case/{shape}"));
        match args.shape {
            Shape::Growing => {
                let trace = growing(args, &mut rng, out)?;
                let path = dir.join("trace.jsonl");
                fs::write(&path, trace).map_err(|e| format!("{}: {e}", path.display()))?;
            }
            Shape::Prefix => prefix(args, &mut rng, out)?,
            Shape::Tail => tail(args, &mut rng, out)?,
            Shape::Media => media(args, &mut rng, out)?,
        }
        Ok(json!({
            "name": name, "seed": args.seed,
            "case": {"command": "bench case", "version": env!("CARGO_PKG_VERSION"),
                     "shape": shape, "bytes": args.bytes, "repeat": args.repeat,
                     "append": (args.shape == Shape::Growing).then_some(args.append),
                     "repeated": args.repeated, "compressed": args.compressed},
        }))
    })
}

fn line(value: &Value) -> Vec<u8> {
    let mut line = value.to_string().into_bytes();
    line.push(b'\n');
    line
}

fn growing(args: &CaseArgs, rng: &mut Rng, out: &mut Out) -> Result<Vec<u8>, String> {
    let id = rng.uuid('7');
    let ending = if args.compressed {
        ".jsonl.zst"
    } else {
        ".jsonl"
    };
    let path = format!(".codex/sessions/2025/01/01/rollout-2025-01-01T00-00-00-{id}{ending}");
    let mut at = START_MS;
    let mut same = None;
    // Records of about `bytes` in all, each of at most 2 kB.
    let mut records = |rng: &mut Rng, bytes: u64| {
        let mut part = Vec::new();
        while (part.len() as u64) < bytes {
            at += 1_000;
            let left = bytes - part.len() as u64;
            let size = left.saturating_sub(250).clamp(16, 1_750) as usize;
            let mut words = text::prose(rng, size);
            if args.repeated {
                let whole = same.get_or_insert_with(|| text::prose(rng, 1_750));
                words = whole[..size].to_owned();
            }
            part.extend(line(&json!({
                "timestamp": timestamp(at), "type": "response_item",
                "payload": {"type": "message", "id": format!("msg_{}", rng.hex(24)),
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": words}]}})));
        }
        part
    };
    let encode = |part: Vec<u8>| -> Result<Vec<u8>, String> {
        if args.compressed {
            zstd::encode_all(part.as_slice(), 3).map_err(|e| e.to_string())
        } else {
            Ok(part)
        }
    };
    let mut first = line(&json!({
        "timestamp": timestamp(START_MS), "type": "session_meta",
        "payload": {"id": id, "timestamp": timestamp(START_MS), "cwd": "/home/op/work/codex",
                    "originator": "codex-tui", "cli_version": "0.162.1", "source": "cli",
                    "model_provider": "openai"}}));
    first.extend(records(rng, args.bytes));
    let mut logical = first.len() as u64;
    out.take(logical)?;
    let mut file = encode(first)?;
    let mut trace = line(&json!({"trace": appends::TRACE_SCHEMA, "files": 1}));
    for n in 0..args.repeat {
        let part = records(rng, args.append);
        logical += part.len() as u64;
        out.take(part.len() as u64)?;
        let from = file.len();
        file.extend(encode(part)?);
        trace.extend(line(&json!({
            "t": (n + 1) as f64 * 0.5, "path": path, "from": from, "to": file.len(),
            "replaced": false})));
    }
    let rel = format!("home/{path}");
    let to = out.path(&rel)?;
    fs::write(&to, file).map_err(|e| format!("{}: {e}", to.display()))?;
    let walked = if args.compressed {
        "codex-compressed"
    } else {
        "codex"
    };
    out.record(&rel, logical, args.compressed, input("codex", walked))?;
    Ok(trace)
}

fn input<'a>(origin: &'a str, walked: &'a str) -> Input<'a> {
    Input {
        origin,
        walked,
        at_ms: START_MS,
        part: Part::Body,
    }
}

/// A Claude Code record of `session`, answering the record before it.
struct Transcript {
    session: String,
    parent: Option<String>,
    at: i64,
    bytes: Vec<u8>,
}

impl Transcript {
    fn new(rng: &mut Rng) -> Self {
        Self {
            session: rng.uuid('4'),
            parent: None,
            at: START_MS,
            bytes: Vec::new(),
        }
    }

    fn push(&mut self, rng: &mut Rng, role: &str, content: Value) {
        self.at += 1_000;
        let uuid = rng.uuid('4');
        let mut message = json!({"role": role, "content": content});
        if role == "assistant" {
            message["id"] = json!(format!("msg_{}", rng.hex(24)));
            message["type"] = json!("message");
            message["model"] = json!("claude-opus-5-6");
        }
        self.bytes.extend(line(&json!({
            "parentUuid": self.parent, "isSidechain": false, "userType": "external",
            "cwd": "/home/op/work/case", "sessionId": self.session, "version": "2.1.0",
            "type": role, "message": message, "uuid": uuid, "timestamp": timestamp(self.at)})));
        self.parent = Some(uuid);
    }

    fn write(&self, out: &mut Out) -> Result<(), String> {
        let rel = format!(
            "home/.claude/projects/-home-op-work-case/{}.jsonl",
            self.session
        );
        out.put(
            &rel,
            &self.bytes,
            false,
            input("claude-code", "claude-code"),
        )
    }
}

fn prefix(args: &CaseArgs, rng: &mut Rng, out: &mut Out) -> Result<(), String> {
    let mut root = Transcript::new(rng);
    while (root.bytes.len() as u64) < args.bytes {
        let role = if root.at % 2_000 == 0 {
            "user"
        } else {
            "assistant"
        };
        let words = text::prose(rng, 1_500);
        root.push(rng, role, json!([{"type": "text", "text": words}]));
    }
    root.write(out)?;
    for _ in 0..args.repeat {
        // A resume copies the records as they are, their session included.
        let mut resumed = Transcript {
            bytes: root.bytes.clone(),
            parent: root.parent.clone(),
            at: root.at,
            session: rng.uuid('4'),
        };
        let words = text::prose(rng, 200);
        resumed.push(rng, "user", json!(words));
        resumed.write(out)?;
    }
    Ok(())
}

fn tail(args: &CaseArgs, rng: &mut Rng, out: &mut Out) -> Result<(), String> {
    let mut session = Transcript::new(rng);
    for size in [2_000, args.bytes, 2_000] {
        let words = text::prose(rng, 200);
        session.push(rng, "user", json!(words));
        let call = format!("toolu_{}", rng.hex(24));
        let command = text::command(rng, 0);
        session.push(
            rng,
            "assistant",
            json!([{"type": "tool_use", "id": call, "name": "Bash",
                    "input": {"command": command}}]),
        );
        let output = text::prose(rng, size as usize);
        session.push(
            rng,
            "user",
            json!([{"type": "tool_result", "tool_use_id": call, "content": output}]),
        );
    }
    session.write(out)
}

fn media(args: &CaseArgs, rng: &mut Rng, out: &mut Out) -> Result<(), String> {
    // Three bytes for every four characters, opening as a PNG does.
    let mut data = String::from("iVBORw0KGgoA");
    while (data.len() as u64) < args.bytes / 4 * 4 {
        data.push_str(&rng.hex(16));
    }
    data.truncate((args.bytes / 4 * 4).max(12) as usize);
    let mut session = Transcript::new(rng);
    for _ in 0..args.repeat {
        let words = text::prose(rng, 80);
        session.push(
            rng,
            "user",
            json!([{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
                   {"type": "text", "text": words}]),
        );
        let words = text::prose(rng, 200);
        session.push(rng, "assistant", json!([{"type": "text", "text": words}]));
    }
    session.write(out)
}

#[derive(Debug, Clone, clap::Args)]
pub struct ExponentArgs {
    /// Results files of one workload and build at two or more sample sizes.
    #[arg(required = true, num_args = 2..)]
    pub results: Vec<PathBuf>,
    /// The largest exponent accepted: 1 is work in proportion to size.
    #[arg(long, default_value_t = 1.3)]
    pub limit: f64,
    /// Judge these figures instead of the usual costs. Repeat the option.
    #[arg(long = "figure")]
    pub figures: Vec<String>,
}

/// Costs judged when none are named: total work of a run.
const COSTS: &[&str] = &[
    "instructions",
    "cpu_seconds",
    "read_bytes",
    "written_bytes",
    "memory_peak_bytes",
];

/// How each cost grows with the sample's bytes, as the exponent between the
/// smallest and the largest run, and the figures above the limit.
pub fn exponents(args: &ExponentArgs) -> Result<(Value, Vec<String>), String> {
    let mut runs = args
        .results
        .iter()
        .map(|path| results::read(path))
        .collect::<Result<Vec<_>, _>>()?;
    let bytes = |run: &results::BenchResults| run.sample["bytes"].as_f64().unwrap_or(0.0);
    runs.sort_by(|a, b| bytes(a).total_cmp(&bytes(b)));
    let (first, last) = (&runs[0], &runs[runs.len() - 1]);
    // Two sizes have two traces, and an index's extents are a result.
    let conditions = |run: &results::BenchResults| {
        let mut conditions = run.conditions.clone();
        if let Some(conditions) = conditions.as_object_mut() {
            conditions.remove("trace_blake3");
            conditions.remove("index_extents_at_end");
        }
        conditions
    };
    for run in &runs {
        let at = run.path.display();
        if run.outcome != "completed" {
            return Err(format!(
                "{at} ended with {}; only completed runs compare",
                run.outcome
            ));
        }
        if run.workload != first.workload || conditions(run) != conditions(first) {
            return Err(format!(
                "{at} ran another workload or under other conditions"
            ));
        }
        if bytes(run) <= 0.0 {
            return Err(format!("{at} does not state its sample's bytes"));
        }
    }
    let growth = bytes(last) / bytes(first);
    if growth < 2.0 {
        return Err("the largest sample must hold at least twice the smallest's bytes".into());
    }
    let named: Vec<&str> = if args.figures.is_empty() {
        COSTS.to_vec()
    } else {
        args.figures.iter().map(String::as_str).collect()
    };
    let mut figures = BTreeMap::new();
    let mut above = Vec::new();
    for name in named {
        let values: Vec<Option<f64>> = runs.iter().map(|r| r.figures.get(name)).collect();
        let exponent = values[0]
            .zip(values[values.len() - 1])
            .filter(|(a, b)| *a > 0.0 && *b > 0.0)
            .map(|(a, b)| (b / a).ln() / growth.ln());
        let verdict = match exponent {
            Some(e) if e > args.limit => {
                above.push(name.to_owned());
                "above"
            }
            Some(_) => "within",
            None if !args.figures.is_empty() => {
                return Err(format!("{name} is not a positive figure of every run"));
            }
            None => "not_measured",
        };
        figures.insert(
            name,
            json!({"exponent": exponent, "verdict": verdict, "values": values}),
        );
    }
    if figures.values().all(|f| f["verdict"] == "not_measured") {
        return Err("none of the usual costs was measured; name one with --figure".into());
    }
    Ok((
        json!({"workload": first.workload, "limit": args.limit,
               "sample_bytes": runs.iter().map(bytes).collect::<Vec<_>>(), "figures": figures}),
        above,
    ))
}

#[cfg(test)]
mod tests;
