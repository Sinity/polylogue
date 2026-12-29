//! Only a provider paste record (or a transcript placeholder paired with a
//! submission) warrants a paste. Equal prose by itself never does.
use super::*;
use crate::row::Columns as _;
use polylogue_model::{
    BlobHash, SpanUnit,
    read::{PasteBoundary, TraceRange},
};
use serde_json::Value;
use std::{
    io::{BufRead, BufReader},
    ops::ControlFlow,
};

impl Reader<'_> {
    fn prompt_text(&self, message: &MessageId) -> Result<Option<String>> {
        let mut text = String::new();
        match self.visit_reference_text(&Reference::Message(message.clone()), |part| {
            text.push_str(part);
            Ok(ControlFlow::Continue(()))
        }) {
            Ok(Some(_)) => Ok(Some(text)),
            Ok(None) | Err(StoreError::ReferenceUnavailable { .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }

    pub(super) fn pastes(&self, message: &MessageId, card: &mut TraceCard) -> Result<()> {
        if message.origin().as_str() != "claude-code" {
            return Ok(());
        }
        let conn = self.conn()?;
        let Some((session, cwd, id)) = conn
            .query_row(
                "SELECT s.id,s.cwd,json_extract(m.attrs_json,'$.attrs.prompt_id')
             FROM message m JOIN session s ON s.pk=m.session_pk
             WHERE m.id=?1 AND m.role='user' AND m.prompt_kind='prose'",
                [message.to_string()],
                |row| {
                    Ok((
                        row.id::<SessionId>(0)?,
                        row.get::<_, Option<String>>(1)?,
                        row.get::<_, Option<String>>(2)?,
                    ))
                },
            )
            .optional()?
        else {
            return Ok(());
        };
        let Some(text) = self.prompt_text(message)?.filter(|s| !s.is_empty()) else {
            return Ok(());
        };
        let hook = match id.filter(|id| !id.is_empty()) {
            Some(id) if text.contains("[Pasted text #") => self.submitted_prompt(&session, &id)?,
            _ => None,
        };
        let submitted = hook
            .as_ref()
            .and_then(|h| h.event.data.get("prompt")?.as_str());
        let mut seen = BTreeSet::new();
        let mut unique = BTreeMap::new();
        // The history parser intentionally emits no event for old rows
        // without session IDs. Read the stored chains a line at a time.
        let mut histories = conn.prepare_cached(&format!(
            "SELECT i.id,c.number,{} FROM input_key i JOIN inputs.chain c ON c.input=i.id
             WHERE i.origin='claude-code-history' ORDER BY i.id,c.number",
            crate::source::chain_length_sql("c.input", "c.number")
        ))?;
        let mut rows = histories.query([])?;
        while let Some(row) = rows.next()? {
            let input: String = row.get(0)?;
            let chain = row.get(1)?;
            let stored = self.stored_chain(&input, chain, row.get(2)?)?;
            let mut reader = BufReader::new(stored.reader(Arc::new(self.blob_reader()?)));
            let mut offset = 0;
            let mut line = Vec::new();
            loop {
                self.check()?;
                line.clear();
                let start = offset;
                let n = reader.read_until(b'\n', &mut line)?;
                if n == 0 {
                    break;
                }
                offset += n as u64;
                let Ok(history) = serde_json::from_slice::<Value>(&line) else {
                    continue;
                };
                let Some(entries) = history["pastedContents"]
                    .as_object()
                    .filter(|p| !p.is_empty())
                else {
                    continue;
                };
                let Some(display) = history["display"].as_str() else {
                    continue;
                };
                let sessionless = match history.get("sessionId") {
                    None | Some(Value::Null) => true,
                    Some(Value::String(id)) if id.is_empty() => true,
                    Some(Value::String(id)) if id == session.native().as_str() => false,
                    _ => continue,
                };
                if sessionless
                    && (cwd.as_deref().is_none_or(str::is_empty)
                        || history["project"].as_str() != cwd.as_deref())
                {
                    continue;
                }
                for (id, entry) in entries {
                    if entry["type"] != "text" {
                        continue;
                    }
                    let marker = placeholder(display, id);
                    if display != text
                        && !marker.is_some_and(|(before, after)| {
                            text.starts_with(before) && text.ends_with(after)
                        })
                    {
                        continue;
                    }
                    let key = entry["contentHash"].as_str().filter(|s| !s.is_empty());
                    let inline = entry["content"].as_str().filter(|s| !s.is_empty());
                    let cache = match key {
                        Some(key) if inline.is_none() => self.paste_cache(&input, chain, key)?,
                        _ => None,
                    };
                    let body = inline.or_else(|| cache.as_ref().map(|(_, text)| text.as_str()));
                    let expanded = marker
                        .and_then(|(before, after)| body.map(|b| format!("{before}{b}{after}")));
                    if display != text && expanded.as_deref() != Some(text.as_str()) {
                        continue;
                    }
                    if body.is_none() && key.is_none() {
                        continue;
                    }
                    // A repeated submission in the same session is ambiguous too.
                    let project = if sessionless { cwd.as_deref() } else { None };
                    let confirmed = match unique.entry(project) {
                        std::collections::btree_map::Entry::Occupied(value) => *value.get(),
                        std::collections::btree_map::Entry::Vacant(slot) => {
                            let confirmed =
                                self.unique_prompt(message, &session, project, &text)?;
                            if !confirmed {
                                card.chain.push(TraceStep::Unavailable {
                                    reason: "Several prompts could match this paste history row"
                                        .into(),
                                });
                            }
                            *slot.insert(confirmed)
                        }
                    };
                    if !confirmed {
                        continue;
                    }
                    let (boundary, range) = boundary(&text, body, marker);
                    let hash = body.map(|s| BlobHash::of(s.as_bytes()));
                    card.chain.push(TraceStep::Paste {
                        boundary,
                        span: range.map(|range| span(message, range)),
                        history: Some(TraceRange {
                            input: input.clone(),
                            chain,
                            start,
                            end: offset - u64::from(line.ends_with(b"\n")),
                        }),
                        hook: hook
                            .as_ref()
                            .filter(|_| submitted == expanded.as_deref() && submitted.is_some())
                            .map(|h| h.reference.clone()),
                        cache: cache.as_ref().map(|(range, _)| range.clone()),
                        cache_key: key.map(str::to_owned),
                        body_hash: hash,
                    });
                    if let (Some(body), Some(hash)) = (body, hash)
                        && seen.insert(hash)
                    {
                        self.same_text(body, message, card)?;
                    }
                }
            }
        }
        if let Some((hook, submitted)) = hook.as_ref().zip(submitted)
            && !card
                .chain
                .iter()
                .any(|step| matches!(step, TraceStep::Paste { hook: Some(_), .. }))
            && let Some((before, after)) = single_placeholder(&text)
            && let Some(body) = submitted
                .strip_prefix(before)
                .and_then(|s| s.strip_suffix(after))
            && !body.is_empty()
            && submitted != text
        {
            let hash = BlobHash::of(body.as_bytes());
            card.chain.push(TraceStep::Paste {
                boundary: PasteBoundary::Projected,
                span: Some(span(message, before.len()..text.len() - after.len())),
                history: None,
                hook: Some(hook.reference.clone()),
                cache: None,
                cache_key: None,
                body_hash: Some(hash),
            });
            if seen.insert(hash) {
                self.same_text(body, message, card)?;
            }
        }
        Ok(())
    }

    fn unique_prompt(
        &self,
        message: &MessageId,
        session: &SessionId,
        cwd: Option<&str>,
        text: &str,
    ) -> Result<bool> {
        let mut statement = self.conn()?.prepare_cached(
            "SELECT m.id FROM session s JOIN message m ON m.session_pk=s.pk
             WHERE s.origin='claude-code' AND (s.id=?1 OR s.cwd=?2) AND m.id<>?3
             AND m.role='user' AND m.prompt_kind='prose'",
        )?;
        let mut rows = statement.query(params![session.to_string(), cwd, message.to_string()])?;
        while let Some(row) = rows.next()? {
            self.check()?;
            if self
                .prompt_text(&row.id(0)?)?
                .as_deref()
                .is_none_or(|other| other == text)
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    // A provider cache key names a sibling file. A key alone is not a
    // Polylogue content hash. Never consult the current filesystem.
    fn paste_cache(
        &self,
        input: &str,
        chain: i64,
        key: &str,
    ) -> Result<Option<(TraceRange, String)>> {
        if !key
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
        {
            return Ok(None);
        }
        let mut query = self.conn()?.prepare_cached(
            "SELECT DISTINCT c.input,coalesce(c.chain,cr.chain),c.length FROM inputs.observation h
             LEFT JOIN inputs.revision hr ON hr.input=h.input AND hr.number=h.revision
             JOIN inputs.observation c ON c.machine=h.machine AND c.path_bytes=cast(substr(h.path_bytes,1,length(h.path_bytes)-length('history.jsonl'))||?3 AS BLOB)
             LEFT JOIN inputs.revision cr ON cr.input=c.input AND cr.number=c.revision
             WHERE h.input=?1 AND coalesce(h.chain,hr.chain)=?2
             AND substr(h.path_bytes,-length('/history.jsonl'))=cast('/history.jsonl' AS BLOB)
             AND coalesce(c.chain,cr.chain) IS NOT NULL AND c.length>0 ORDER BY 1,2,3")?;
        let mut rows = query.query(params![input, chain, format!("paste-cache/{key}.txt")])?;
        let Some(row) = rows.next()? else {
            return Ok(None);
        };
        let range = TraceRange {
            input: row.get(0)?,
            chain: row.get(1)?,
            start: 0,
            end: row.get(2)?,
        };
        if rows.next()?.is_some() {
            return Ok(None);
        }
        let bytes = self.stored_range(
            &range.input,
            range.chain,
            0,
            range.end,
            &self.blob_reader()?,
        )?;
        Ok(String::from_utf8(bytes).ok().map(|text| (range, text)))
    }
}

fn span(message: &MessageId, range: std::ops::Range<usize>) -> Reference {
    Reference::Span {
        container: Box::new(Reference::Message(message.clone())),
        unit: SpanUnit::Bytes,
        start: range.start as u64,
        end: range.end as u64,
    }
}

fn boundary(
    text: &str,
    body: Option<&str>,
    marker: Option<(&str, &str)>,
) -> (PasteBoundary, Option<std::ops::Range<usize>>) {
    let Some(body) = body else {
        return (PasteBoundary::HashOnly, None);
    };
    if let Some((before, after)) = marker {
        return (
            PasteBoundary::Projected,
            Some(before.len()..text.len() - after.len()),
        );
    }
    if let Some(start) = text.find(body)
        && text.rfind(body) == Some(start)
    {
        return (PasteBoundary::Exact, Some(start..start + body.len()));
    }
    (PasteBoundary::WholeMessageFallback, Some(0..text.len()))
}

fn single_placeholder(text: &str) -> Option<(&str, &str)> {
    let (_, tail) = text.split_once("[Pasted text #")?;
    if tail.contains("[Pasted text #") {
        return None;
    }
    let id = tail.split_once([' ', ']'])?.0;
    placeholder(text, id)
}

fn placeholder<'a>(text: &'a str, id: &str) -> Option<(&'a str, &'a str)> {
    if id.is_empty() || !id.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let marker = format!("[Pasted text #{id}");
    let (before, tail) = text.split_once(&marker)?;
    let (suffix, after) = tail.split_once(']')?;
    if !suffix.is_empty() {
        let tail = suffix.strip_prefix(" +")?;
        let count = tail
            .strip_suffix(" lines")
            .or_else(|| tail.strip_suffix(" line"))?;
        if count.is_empty() || !count.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
    }
    (!after.contains(&marker)).then_some((before, after))
}
