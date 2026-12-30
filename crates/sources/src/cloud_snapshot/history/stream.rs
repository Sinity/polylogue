//! An exec stream carries its thread ID and run-local item IDs. It gives
//! neither native turn times nor independent usage beyond the launch receipt.
use super::*;
use crate::export::ItemOrder;

#[derive(Default)]
pub(in crate::cloud_snapshot) struct Stream {
    place: u64,
}

impl Stream {
    /// Stage only items. A completion replaces its start at the start's
    /// ordinal. A stream cut short keeps its last known unfinished calls.
    pub(in crate::cloud_snapshot) fn scan(
        reader: &mut dyn Input,
        items: &mut dyn ItemSink,
        session: &SessionId,
    ) -> Result<Result<ScanStats, &'static str>, ScanError> {
        let mut stats = ScanStats::default();
        let mut offset = 0_u64;
        let mut line = Vec::new();
        let mut first = HashMap::new();
        let mut started = false;
        loop {
            line.clear();
            let size = reader
                .read_until(b'\n', &mut line)
                .map_err(|e| ScanError::Input(serde_json::Error::io(e)))?;
            if size == 0 {
                break;
            }
            let start = offset;
            offset += size as u64;
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let Ok(event) = serde_json::from_slice::<Json>(&line) else {
                return Ok(Err("malformed line in a Codex stream"));
            };
            let kind = event.str("type");
            if !started {
                if kind != Some("thread.started") || event.text("thread_id").is_none() {
                    return Ok(Err("it names no format"));
                }
                if event.text("thread_id") != Some(session.native().as_str()) {
                    return Ok(Err("the stream names another thread"));
                }
                started = true;
                continue;
            }
            match kind {
                Some("thread.started") => return Ok(Err("more than one thread in the stream")),
                Some("item.started" | "item.updated" | "item.completed") => {}
                _ => continue,
            }
            let Some(id) = event["item"].text("id") else {
                return Ok(Err("stream item without an ID"));
            };
            let ordinal = *first.entry(id.to_owned()).or_insert(start);
            let order = ItemOrder {
                sort: ordinal.to_be_bytes().to_vec(),
                replace: Some(id),
                newest_at: None,
            };
            items
                .push(start..offset, order, &line)
                .map_err(ScanError::Callback)?;
            stats.elements += 1;
            stats.peak_element_bytes = stats.peak_element_bytes.max(size);
        }
        Ok(Ok(stats))
    }

    pub(in crate::cloud_snapshot) fn item(
        &mut self,
        session: &SessionId,
        name: &str,
        bytes: &[u8],
        sink: &mut Sink<'_>,
    ) -> Result<(), String> {
        let mut event: Json = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        let completed = event.str("type") == Some("item.completed");
        let item = &mut event["item"];
        let local = item.text("id").ok_or("stream item without an ID")?;
        // Never join item_0 of two different files simply by ordinal.
        let id = format!("exec/{name}/{local}");
        if !completed {
            item["status"] = "in_progress".into();
        }
        let entry = Entry {
            session,
            place: self.place,
            turn: None,
            started: None,
            completed: None,
            item,
        };
        self.place += 1;
        match item.str("type") {
            Some("agent_message") => {
                entry.assistant(&id, sink)?;
            }
            Some("reasoning") => {
                let mut message = entry.message(&id, Role::Assistant)?;
                message.blocks.push(Block::Thinking {
                    text: None,
                    summary: item.str("text").map(str::to_owned),
                    signature: None,
                    redacted: false,
                });
                entry.push(message, sink);
            }
            Some("command_execution") => {
                entry.command(&id, sink)?;
            }
            Some("file_change") => {
                entry.file_change(&id, sink)?;
            }
            Some("mcp_tool_call" | "web_search") => {
                let mcp = item.str("type") == Some("mcp_tool_call");
                let call = Block::ToolCall {
                    call_id: Some(id.clone()),
                    tool: item
                        .text("tool")
                        .or_else(|| item.text("type"))
                        .map(str::to_owned),
                    action: if mcp {
                        ToolAction::Mcp
                    } else {
                        ToolAction::Web
                    },
                    input: if mcp {
                        serde_json::json!({"server":item.get("server"),"arguments":item.get("arguments")})
                    } else {
                        item["query"].clone()
                    },
                    written_text: None,
                    command: None,
                    path: None,
                    run_by_script: false,
                };
                let output = ["result", "error"]
                    .iter()
                    .find_map(|k| item.get(*k).filter(|v| !v.is_null()))
                    .map(Json::to_string);
                entry.tool(&id, call, output, None, sink)?;
            }
            other => {
                let mut message = entry.message(&id, Role::System)?;
                message.prompt_kind = Some(PromptKind::Harness);
                message.blocks.push(Block::Other {
                    type_name: other.unwrap_or("untyped").into(),
                    data: item.clone(),
                });
                entry.push(message, sink);
            }
        }
        sink.records.record("exec item", &RecordOutcome::Used);
        Ok(())
    }
}
