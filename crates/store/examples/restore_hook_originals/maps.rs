use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use polylogue_model::BlobHash;
use polylogue_store::archive::writer::HookOriginal;
use polylogue_store::input_rows::{ObservationEffect, ObservationRow, Revision, RevisionKind};
use serde::{Deserialize, de::DeserializeOwned};
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub fn counts(dir: &Path) -> Result<(usize, usize)> {
    #[derive(Deserialize)]
    struct Membership {
        original_maps: std::collections::BTreeMap<String, (usize, u64)>,
    }
    let membership: Membership = serde_json::from_reader(File::open(dir.join("membership.json"))?)?;
    let count = |name| -> Result<usize> {
        membership
            .original_maps
            .get(name)
            .map(|&(rows, _)| rows)
            .ok_or_else(|| format!("missing {name} membership").into())
    };
    let inputs = count("input")?;
    for relation in ["chain", "revision", "extent"] {
        if count(relation)? != inputs {
            return Err(format!("{relation} membership differs from input membership").into());
        }
    }
    if count("container_member")? != 0 {
        return Err("container members are outside this restoration".into());
    }
    Ok((inputs, count("observation")?))
}

#[derive(Deserialize)]
struct Bytes {
    base64: String,
}
impl Bytes {
    fn decode(self) -> Result<Vec<u8>> {
        Ok(STANDARD.decode(self.base64)?)
    }
}

#[derive(Deserialize)]
struct Header {
    source: String,
    relation: String,
    columns: Vec<String>,
}

fn rows<T: DeserializeOwned>(
    dir: &Path,
    relation: &str,
    columns: &str,
) -> Result<impl Iterator<Item = Result<T>> + use<T>> {
    let file = File::open(dir.join(format!("hook-spool-original-{relation}.jsonl.zst")))?;
    let mut lines = BufReader::new(zstd::Decoder::new(file)?).lines();
    let header: Header = serde_json::from_str(&lines.next().ok_or("missing map header")??)?;
    if header.source != "inputs-pre-hook-compaction-20261202.db"
        || header.relation != relation
        || !header
            .columns
            .iter()
            .map(String::as_str)
            .eq(columns.split(' '))
    {
        return Err(format!("unexpected {relation} map header").into());
    }
    Ok(lines.map(|line| Ok(serde_json::from_str(&line?)?)))
}

type Input = (String, String);
type Chain = (String, i64, Option<i64>, i64, u64);
type Extent = (String, i64, i64, i64, Bytes, i64, u64);
type RevisionRow = (
    String,
    i64,
    String,
    i64,
    i64,
    Option<i64>,
    Option<i64>,
    Option<i64>,
    u64,
);

#[derive(Deserialize)]
struct Observation(
    String,
    String,
    String,
    String,
    Option<i64>,
    Option<i64>,
    Option<i64>,
    Option<i64>,
    Option<i64>,
    Option<i64>,
    Option<i64>,
    Option<i64>,
    Option<String>,
    String,
    i64,
    u64,
    Bytes,
);

impl Observation {
    fn decode(self) -> Result<ObservationRow> {
        let Self(
            id,
            _,
            machine,
            kind,
            revision,
            chain,
            length,
            device,
            inode,
            size,
            mtime_ns,
            ctime_ns,
            details_json,
            polylogue_version,
            seen_at,
            commit,
            path,
        ) = self;
        if !id.starts_with(&format!("{commit:016x}-")) {
            return Err("observation ID disagrees with historical commit".into());
        }
        Ok(ObservationRow {
            id,
            machine,
            host: None,
            path_bytes: path.decode()?,
            seen: ObservationEffect::from_columns(&kind, revision, chain, length)?,
            device,
            inode,
            size,
            mtime_ns,
            ctime_ns,
            polylogue_version,
            seen_at,
            details_json,
            container: None,
        })
    }
}

pub fn originals(dir: &Path) -> Result<impl Iterator<Item = Result<HookOriginal>> + use<>> {
    let mut containers = rows::<serde_json::Value>(
        dir,
        "container_member",
        "container position path_bytes kind length stored_length checksum modified_at input nested commit_number",
    )?;
    if containers.next().transpose()?.is_some() {
        return Err("historical hook originals cannot be container members".into());
    }
    let mut inputs = rows::<Input>(dir, "input", "id origin")?;
    let mut chains = rows::<Chain>(
        dir,
        "chain",
        "input number agrees_with_chain agrees_through commit_number",
    )?;
    let mut revisions = rows::<RevisionRow>(
        dir,
        "revision",
        "input number kind chain length seen_at file_mtime_ns file_ctime_ns commit_number",
    )?;
    let mut extents = rows::<Extent>(
        dir,
        "extent",
        "input chain chain_offset length blob blob_offset commit_number",
    )?;
    let mut observations = rows::<Observation>(
        dir,
        "observation",
        "id input machine kind revision chain length file_device file_inode file_length file_mtime_ns file_ctime_ns details_json polylogue_version seen_at commit_number path_bytes",
    )?;
    let mut next_observation = observations.next().transpose()?;
    let mut last = String::new();
    Ok(std::iter::from_fn(move || match inputs.next() {
        Some(input) => Some((|| {
            let (input, origin) = input?;
            let (chain_input, chain_number, agrees_with, agrees_through, chain_commit) =
                chains.next().ok_or("missing chain")??;
            let (
                revision_input,
                number,
                kind,
                chain,
                length,
                seen_at,
                mtime_ns,
                ctime_ns,
                original_commit,
            ) = revisions.next().ok_or("missing revision")??;
            let (
                extent_input,
                extent_chain,
                chain_offset,
                extent_length,
                hash,
                blob_offset,
                extent_commit,
            ) = extents.next().ok_or("missing extent")??;
            let hash = BlobHash(
                hash.decode()?
                    .try_into()
                    .map_err(|_parse_error| "invalid extent hash width")?,
            );
            if input <= last
                || input != chain_input
                || input != revision_input
                || input != extent_input
                || input != hash.to_string()
                || origin != "hook-spool"
                || chain_number != 1
                || agrees_with.is_some()
                || agrees_through != 0
                || extent_chain != 1
                || chain_offset != 0
                || blob_offset != 0
                || extent_length != length
                || chain_commit != original_commit
                || extent_commit != original_commit
            {
                return Err(format!("inconsistent original map for {input}").into());
            }
            let mut sightings = Vec::new();
            while next_observation.as_ref().is_some_and(|row| row.1 == input) {
                sightings.push(
                    next_observation
                        .take()
                        .expect("observation was examined")
                        .decode()?,
                );
                next_observation = observations.next().transpose()?;
            }
            let produced = RevisionKind::from_name(&kind).ok_or("unknown revision kind")?;
            let original = HookOriginal {
                hash,
                original_commit,
                revision: Revision {
                    number,
                    produced,
                    chain,
                    length,
                    seen_at,
                    mtime_ns,
                    ctime_ns,
                },
                observations: sightings,
            };
            original.validate()?;
            last = input;
            Ok(original)
        })()),
        None => {
            if next_observation.take().is_some()
                || chains.next().is_some()
                || revisions.next().is_some()
                || extents.next().is_some()
            {
                Some(Err("trailing rows without an input".into()))
            } else {
                None
            }
        }
    }))
}
