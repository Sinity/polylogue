//! Attachments confirmed beside one exact watched prompt revision.
use super::*;
use polylogue_sources::origin::PromptAttachments;
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

pub(super) fn matches(
    reader: &AssetRead<'_>,
    conn: &Connection,
    rule: &PromptAttachments,
    input: &str,
    chain: i64,
    id: &str,
    output: &mut BTreeMap<String, AssetMatch>,
) -> Result<()> {
    let mut observations = conn.prepare_cached(
        "SELECT o.machine,o.path_bytes,p.parsed_length,o.id
         FROM inputs.observation o
         JOIN input_key i ON i.id=o.input
         JOIN parse_state p ON p.input_pk=i.pk AND p.chain=?2
         LEFT JOIN inputs.revision r ON r.input=o.input AND r.number=o.revision
         WHERE o.input=?1 AND coalesce(o.chain,r.chain)=p.chain
           AND o.kind NOT IN ('imported','deleted')
         ORDER BY o.machine,o.path_bytes,o.id",
    )?;
    let observations = observations.query_map(params![input, chain], |row| {
        <(String, Vec<u8>, i64, String)>::try_from(row)
    })?;
    let mut prompt = None;
    let mut bodies = conn.prepare_cached(
        "SELECT o.input,o.path_bytes,o.id FROM inputs.observation o
         JOIN inputs.input i ON i.id=o.input AND i.origin=?4
         WHERE o.machine=?1 AND o.path_bytes>=?2 AND o.path_bytes<?3
           AND o.kind NOT IN ('imported','deleted') ORDER BY o.input,o.id",
    )?;
    for observation in observations {
        reader.check()?;
        let (machine, path, length, observation) = observation?;
        if !crate::assets::received::observed_length(conn, &observation, length)? {
            continue;
        }
        let path = Path::new(OsStr::from_bytes(&path));
        if (rule.prompt_id)(path).is_none() {
            continue;
        }
        let (hash, size) = if let Some(prompt) = prompt {
            prompt
        } else {
            let Some(source) = asset_on_chain(conn, input, chain, length)? else {
                continue;
            };
            let full = source
                .blob
                .map_or_else(|| hash_member(reader, input, chain, &source), Ok)?;
            let proof = (full, source.length);
            prompt = Some(proof);
            proof
        };
        let Some(prefix) = (rule.body_prefix)(path, hash, size, id) else {
            continue;
        };
        let mut start = prefix.as_os_str().as_bytes().to_vec();
        let mut end = start.clone();
        start.push(b'/');
        end.push(b'0');
        let candidates = bodies
            .query_map(params![machine, start, end, rule.body_origin], |row| {
                <(String, Vec<u8>, String)>::try_from(row)
            })?;
        for candidate in candidates {
            reader.check()?;
            let (input, observed, observation) = candidate?;
            let observed = Path::new(OsStr::from_bytes(&observed));
            let Some(body) = (rule.body)(observed) else {
                continue;
            };
            let Some(source) = received_source(conn, &input, &observation)? else {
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
                    observation,
                    body_offset: None,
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
