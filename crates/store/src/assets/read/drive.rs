//! Attachments confirmed beside one exact watched AI Studio prompt revision.
use super::*;
use polylogue_sources::ai_studio::drive_attachments::{self as assets, AssetBody};
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

pub(super) fn matches(
    reader: &Reader<'_>,
    conn: &Connection,
    input: &str,
    chain: i64,
    id: &str,
    output: &mut BTreeMap<String, AssetMatch>,
) -> Result<()> {
    let mut observations = conn.prepare_cached(
        "SELECT DISTINCT o.machine,o.path_bytes,
             (SELECT max(v.length) FROM inputs.revision v WHERE v.input=o.input AND v.chain=?2)
         FROM inputs.observation o
         LEFT JOIN inputs.revision r ON r.input=o.input AND r.number=o.revision
         WHERE o.input=?1 AND coalesce(o.chain,r.chain)=?2 AND o.kind NOT IN ('imported','deleted')",
    )?;
    let observations = observations
        .query_map(params![input, chain], |row| {
            <(String, Vec<u8>, Option<i64>)>::try_from(row)
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut prompt = None;
    let mut bodies = conn.prepare_cached(
        "SELECT DISTINCT o.input,o.path_bytes FROM inputs.observation o
         JOIN inputs.input i ON i.id=o.input AND i.origin=?4
         WHERE o.machine=?1 AND o.path_bytes>=?2 AND o.path_bytes<?3
           AND o.kind NOT IN ('imported','deleted')",
    )?;
    for (machine, path, length) in observations {
        let path = Path::new(OsStr::from_bytes(&path));
        let Some(length) = length.filter(|_| assets::prompt_id(path).is_some()) else {
            continue;
        };
        let (hash, size) = if let Some(prompt) = prompt {
            prompt
        } else {
            let Some(source) = asset_on_chain(conn, conn, input, chain, length, None)? else {
                continue;
            };
            let full = source
                .blob
                .map_or_else(|| hash_member(reader, input, chain, &source), Ok)?;
            let proof = (full, source.length);
            prompt = Some(proof);
            proof
        };
        let Some(prefix) = assets::asset_prefix(path, hash, size, id) else {
            continue;
        };
        let mut start = prefix.as_os_str().as_bytes().to_vec();
        let mut end = start.clone();
        start.push(b'/');
        end.push(b'0');
        let candidates = bodies.query_map(params![machine, start, end, assets::ORIGIN], |row| {
            <(String, Vec<u8>)>::try_from(row)
        })?;
        for candidate in candidates {
            let (input, observed) = candidate?;
            let observed = Path::new(OsStr::from_bytes(&observed));
            let Some(body) = AssetBody::from_path(observed) else {
                continue;
            };
            let Some(source) = asset_source(conn, conn, &input, None)? else {
                continue;
            };
            if source.length != body.size {
                continue;
            }
            let full = source
                .blob
                .map_or_else(|| hash_member(reader, &input, source.chain, &source), Ok)?;
            if full != body.hash {
                continue;
            }
            let member = observed
                .strip_prefix(path.parent().expect("drive spool path"))
                .unwrap_or(observed)
                .to_string_lossy()
                .into_owned();
            let key = format!("drive:{full}");
            output
                .entry(key)
                .and_modify(|known| {
                    known.members.push(member.clone());
                    known.media_types.push(body.mime.clone());
                })
                .or_insert(AssetMatch {
                    input,
                    chain: source.chain,
                    blob: source.blob,
                    source_version: source.version,
                    size: body.size,
                    members: vec![member],
                    names: Vec::new(),
                    media_types: vec![body.mime],
                    declared_sizes: vec![body.size],
                });
        }
    }
    Ok(())
}
