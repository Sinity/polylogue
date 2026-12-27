//! Claude records message membership as a prefix of a named request plus a tail.
//! Hashes cover canonical JSON, never the HTTP encoding.
use super::*;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};

#[derive(Debug)]
pub enum History {
    Unavailable(&'static str),
    Reconstructed {
        messages: Vec<RequestMessage>,
        digest: DigestMatch,
        instructions: Vec<Instruction>,
    },
}

#[derive(Debug)]
pub struct RequestMessage {
    pub reference: String,
    pub message: Value,
}

#[derive(Debug)]
pub enum DigestMatch {
    Matches,
    Differs,
    Absent,
}

fn digest(value: &Value) -> String {
    let mut canonical = value.clone();
    canonical.sort_all_objects();
    let bytes = serde_json::to_vec(&canonical).expect("JSON values serialize");
    format!("{:x}", Sha256::digest(bytes))
}

fn apply_cache(body: &mut Value, controls: &Value) -> Option<()> {
    if controls.is_null() {
        return Some(());
    }
    for entry in controls.as_array()? {
        let mut node = &mut *body;
        for part in entry.get("path")?.as_array()? {
            node = match part {
                Value::String(key) => node.get_mut(key)?,
                _ => node.get_mut(usize::try_from(part.as_u64()?).ok()?)?,
            };
        }
        node.as_object_mut()?
            .insert("cache_control".into(), entry.get("value")?.clone());
    }
    Some(())
}

fn reconstruct(request: &Value, shape: &Value, messages: Vec<RequestMessage>) -> History {
    let (Some(params), Some(fields)) = (request["params"].as_object(), shape.as_object()) else {
        return History::Unavailable("missing request parameters or shape");
    };
    let mut fields_out = params.clone();
    fields_out.extend(fields.clone());
    fields_out.insert(
        "messages".into(),
        Value::Array(messages.iter().map(|m| m.message.clone()).collect()),
    );
    let mut body = Value::Object(fields_out);
    if apply_cache(&mut body, &request["cacheControl"]).is_none() {
        return History::Unavailable("unresolved cache control path");
    }
    let result = match request["requestDigest"].as_str() {
        None => DigestMatch::Absent,
        Some(hash) if digest(&body) == hash => DigestMatch::Matches,
        Some(_) => DigestMatch::Differs,
    };
    History::Reconstructed {
        messages,
        digest: result,
        instructions: Vec::new(),
    }
}

struct RequestSource {
    session_pk: i64,
    input_pk: i64,
    input: String,
    chain: i64,
    start: u64,
}

impl Reader<'_> {
    pub(super) fn request_history(
        &self,
        event_id: &str,
        request: &Value,
        shape: &ShapeEvidence,
    ) -> Result<History> {
        use History::Unavailable;
        let ShapeEvidence::Recorded(shape) = shape else {
            return Ok(Unavailable("request shape unavailable"));
        };
        let shape = &shape.event.data["shape"];
        if request["shapeHash"].as_str() != Some(digest(shape).as_str()) {
            return Ok(Unavailable("recorded shape hash differs from its content"));
        }
        let conn = self.conn()?;
        let source=conn.query_row(
            "SELECT e.session_pk,p.input_pk,i.id,p.chain,p.source_start
             FROM event e JOIN event_parse p ON p.pk=e.statement_pk JOIN input_key i ON i.pk=p.input_pk
             WHERE e.pk IN (SELECT value FROM json_each(?1)) AND p.source_start IS NOT NULL",
            [crate::row_keys::read_rows(conn, crate::row_keys::Keyed::Event, event_id)?], |r| Ok(RequestSource {session_pk:r.get(0)?,input_pk:r.get(1)?,input:r.get(2)?,chain:r.get(3)?,start:r.get(4)?})
        ).optional()?;
        let Some(source) = source else {
            return Ok(Unavailable("request source coordinates unavailable"));
        };
        let mut reader = crate::content::Reader::default();
        let mut statement = conn.prepare_cached(&format!(
            "SELECT e.id,e.kind,{SESSION_EVENT_COLUMNS} FROM event e INDEXED BY event_session
             JOIN event_parse p ON p.pk=e.statement_pk JOIN session s ON s.pk=e.session_pk
             WHERE e.session_pk=?1 AND p.input_pk=?2 AND p.chain=?3
             AND ((e.kind='api_request' AND p.source_start<=?4) OR e.kind='api_request_blob') ORDER BY p.source_start,e.id"
        ))?;
        let mut rows = statement.query(params![
            source.session_pk,
            source.input_pk,
            source.chain,
            source.start
        ])?;
        let mut bases = BTreeMap::<String, Option<(Value, Value, Value)>>::new();
        let mut blobs = BTreeMap::new();
        while let Some(row) = rows.next()? {
            self.check()?;
            let event = session_event(conn, &mut reader, row, 2)?;
            let data = event.data;
            if row.get::<_, String>(1)? == "api_request" {
                if let Some(id) = data["id"].as_str() {
                    let delta = (
                        data["base"].clone(),
                        data["keep"].clone(),
                        data["tail"].clone(),
                    );
                    bases
                        .entry(id.to_owned())
                        .and_modify(|existing| {
                            if existing.as_ref() != Some(&delta) {
                                *existing = None;
                            }
                        })
                        .or_insert(Some(delta));
                }
            } else if let Some(hash) = data["hash"].as_str() {
                blobs
                    .entry(hash.to_owned())
                    .or_insert(row.get::<_, String>(0)?);
            }
        }
        let mut current = request["id"].as_str();
        let mut seen = HashSet::new();
        let mut stack = Vec::new();
        while let Some(id) = current {
            if !seen.insert(id) {
                return Ok(Unavailable("cyclic request ancestry"));
            }
            let Some(Some((base, keep, tail))) = bases.get(id) else {
                return Ok(Unavailable("missing or conflicting request base"));
            };
            let (Some(keep), Some(tail)) = (
                keep.as_u64().and_then(|n| usize::try_from(n).ok()),
                tail.as_array(),
            ) else {
                return Ok(Unavailable("invalid request prefix or tail"));
            };
            stack.push((keep, tail));
            if keep == 0 {
                break;
            }
            current = base.as_str();
        }
        if stack.is_empty() {
            return Ok(Unavailable("request has no recorded identity"));
        }
        let mut members = Vec::new();
        for (keep, tail) in stack.into_iter().rev() {
            if keep > members.len() {
                return Ok(Unavailable("request prefix longer than its base"));
            }
            members.truncate(keep);
            for item in tail {
                let Some(hash) = item.as_str() else {
                    return Ok(Unavailable("invalid message hash"));
                };
                members.push(hash);
            }
        }
        let mut resolved = BTreeMap::new();
        for hash in &members {
            if resolved.contains_key(*hash) {
                continue;
            }
            if let Some(id) = blobs.get(*hash) {
                self.check()?;
                let mut record = self.request_record(id)?;
                let message = record.event.data["message"].take();
                if digest(&message) != *hash {
                    return Ok(Unavailable(
                        "recorded message hash differs from its content",
                    ));
                }
                resolved.insert(
                    hash.to_string(),
                    RequestMessage {
                        reference: record.reference,
                        message,
                    },
                );
            }
        }
        if members.iter().any(|h| !resolved.contains_key(*h)) {
            let wanted = members
                .iter()
                .copied()
                .filter(|h| !resolved.contains_key(*h))
                .collect();
            self.assistant_messages(&source, &wanted, &mut resolved)?;
        }
        let mut messages = Vec::new();
        for hash in members {
            let Some(message) = resolved.get(hash) else {
                return Ok(Unavailable("request message unavailable"));
            };
            messages.push(RequestMessage {
                reference: message.reference.clone(),
                message: message.message.clone(),
            });
        }
        let mut history = reconstruct(request, shape, messages);
        if let History::Reconstructed {
            messages,
            digest: DigestMatch::Matches,
            instructions,
        } = &mut history
        {
            *instructions = self.instructions(&source, messages)?;
        }
        Ok(history)
    }
}

impl Reader<'_> {
    fn assistant_messages(
        &self,
        source: &RequestSource,
        wanted: &HashSet<&str>,
        resolved: &mut BTreeMap<String, RequestMessage>,
    ) -> Result<()> {
        let conn = self.conn()?;
        let mut statement=conn.prepare_cached(
            "WITH originals AS (
                SELECT m.id,p.message_id,p.source_start AS start,p.source_start+p.source_length AS end
                FROM message m JOIN message_parse p ON p.pk=m.statement_pk
                WHERE m.session_pk=?1 AND p.input_pk=?2 AND p.chain=?3 AND m.written_by='model' AND p.source_start<?4
             )
             SELECT id,start,end FROM originals
             UNION ALL
             SELECT o.id,a.source_start,a.source_start+a.source_length
             FROM originals o JOIN message_alias a ON a.target=o.message_id
             WHERE a.input_pk=?2 AND a.chain=?3 AND a.source_start<?4 AND a.source_start>=o.start
               AND a.source_start+a.source_length<=o.end ORDER BY 2"
        )?;
        let mut rows = statement.query(params![
            source.session_pk,
            source.input_pk,
            source.chain,
            source.start
        ])?;
        let store = Arc::new(self.blob_reader()?);
        let catalog = self.archive().paths.inputs_db();
        let mut groups = BTreeMap::<String, (String, BTreeMap<u64, Vec<Value>>)>::new();
        let mut conflicting = HashSet::new();
        while let Some(row) = rows.next()? {
            self.check()?;
            let start = row.get::<_, u64>(1)?;
            let end = row.get::<_, u64>(2)?;
            let chain = crate::blobs::StoredChain::load_on(
                conn,
                &catalog,
                &source.input,
                source.chain,
                start..end,
            )?;
            let bytes = BufReader::new(chain.reader_from(Arc::clone(&store), start)?);
            let Some(value) = serde_json::Deserializer::from_reader(bytes)
                .into_iter::<Value>()
                .next()
            else {
                continue;
            };
            let part = value.map_err(|e| {
                StoreError::stored_data(format!("reading original assistant block: {e}"))
            })?;
            let (Some(id), Some(index), Some(blocks)) = (
                part["message"]["id"].as_str(),
                part["apiBlockIndex"].as_u64(),
                part["message"]["content"].as_array(),
            ) else {
                continue;
            };
            let reference = format!("message:{}", row.get::<_, String>(0)?);
            let (_, parts) = groups
                .entry(id.into())
                .or_insert_with(|| (reference, BTreeMap::new()));
            if parts.get(&index).is_some_and(|held| held != blocks) {
                conflicting.insert(id.to_owned());
            } else {
                parts.insert(index, blocks.clone());
            }
        }
        for (id, (reference, parts)) in groups {
            if conflicting.contains(&id) {
                continue;
            }
            let blocks: Vec<_> = parts.into_values().flatten().collect();
            let message = serde_json::json!({"role":"assistant","content":blocks});
            let hash = digest(&message);
            if !wanted.contains(hash.as_str()) {
                continue;
            }
            resolved
                .entry(hash)
                .or_insert(RequestMessage { reference, message });
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Instruction {
    pub reference: String,
    pub path: String,
    pub scope: String,
    pub revision: InstructionRevision,
}

#[derive(Debug)]
pub enum InstructionRevision {
    Unknown,
    Ambiguous,
    Exact {
        input: String,
        number: i64,
        chain: i64,
    },
}

impl Reader<'_> {
    /// Compare with revision observations on the request's machine.
    /// Never open a path supplied by the recorded message.
    fn instructions(
        &self,
        source: &RequestSource,
        messages: &[RequestMessage],
    ) -> Result<Vec<Instruction>> {
        let mut files = Vec::new();
        for message in messages {
            for file in
                polylogue_sources::claude_code::instructions::included_files(&message.message)
            {
                self.check()?;
                let revision =
                    self.instruction_revision(source, file.path, file.body.as_bytes())?;
                files.push(Instruction {
                    reference: message.reference.clone(),
                    path: file.path.into(),
                    scope: file.scope.into(),
                    revision,
                });
            }
        }
        Ok(files)
    }

    fn instruction_revision(
        &self,
        source: &RequestSource,
        path: &str,
        body: &[u8],
    ) -> Result<InstructionRevision> {
        use InstructionRevision::{Ambiguous, Exact, Unknown};
        let conn = self.conn()?;
        let mut sql=conn.prepare_cached(
            "WITH request_capture AS (
                SELECT o.machine FROM inputs.observation o
                JOIN inputs.revision r ON r.input=o.input AND r.number=o.revision
                WHERE o.input=?1 AND r.chain=?2 AND r.length>?3 AND o.kind<>'deleted'
                ORDER BY o.id LIMIT 1
             )
             SELECT DISTINCT r.input,r.number,r.chain,r.length
             FROM request_capture c JOIN inputs.observation o ON o.machine=c.machine AND o.path_bytes=?4
             JOIN inputs.revision r ON r.input=o.input AND r.number=o.revision
             WHERE r.length=?5 AND o.kind<>'deleted'"
        )?;
        let mut rows = sql.query(params![
            source.input,
            source.chain,
            source.start,
            path.as_bytes(),
            body.len()
        ])?;
        let store = self.blob_reader()?;
        let mut found = Unknown;
        while let Some(row) = rows.next()? {
            self.check()?;
            let input: String = row.get(0)?;
            let chain = row.get(2)?;
            let bytes = self.stored_range(&input, chain, 0, row.get(3)?, &store)?;
            if bytes == body {
                if !matches!(found, Unknown) {
                    return Ok(Ambiguous);
                }
                found = Exact {
                    input,
                    number: row.get(1)?,
                    chain,
                };
            }
        }
        Ok(found)
    }
}
