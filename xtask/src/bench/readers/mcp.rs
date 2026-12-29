//! One initialized stdio client for the cold call and its warm repeats.
//! The daemon, home and environment are the same ones the CLI uses.
use super::*;
use std::io::{self, BufRead, BufReader, Write};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::process::Stdio;

pub(super) struct Mcp {
    peer: BufReader<UnixStream>,
    next: u64,
    _child: polylogue_sandbox::Daemon,
}

impl Mcp {
    pub(super) fn start(client: &daemon::Client) -> io::Result<Self> {
        // Put a timeout on the transport itself, beyond every probe's
        // ordinary deadline, so a wedged proxy cannot strand the run.
        let (peer, child) = UnixStream::pair()?;
        let timeout = Some(Duration::from_secs(15));
        peer.set_read_timeout(timeout)?;
        peer.set_write_timeout(timeout)?;
        let process = polylogue_sandbox::Daemon::spawn(
            client
                .command()
                .arg("mcp")
                .stdin(Stdio::from(OwnedFd::from(child.try_clone()?)))
                .stdout(Stdio::from(OwnedFd::from(child)))
                .stderr(Stdio::null()),
        )?;
        let mut mcp = Self {
            peer: BufReader::new(peer),
            next: 0,
            _child: process,
        };
        mcp.request(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25", "capabilities": {},
                "clientInfo": {"name": "polylogue-bench", "version": "1"}
            }),
        )?;
        writeln!(
            mcp.peer.get_mut(),
            "{}",
            json!({"jsonrpc":"2.0","method":"notifications/initialized"})
        )?;
        Ok(mcp)
    }

    fn request(&mut self, method: &str, params: Value) -> io::Result<Value> {
        self.next += 1;
        writeln!(
            self.peer.get_mut(),
            "{}",
            json!({"jsonrpc":"2.0","id":self.next,"method":method,"params":params})
        )?;
        loop {
            let mut line = String::new();
            if self.peer.read_line(&mut line)? == 0 {
                return Err(io::Error::other(format!("MCP closed before {method}")));
            }
            let mut reply: Value = serde_json::from_str(&line)?;
            if reply["id"] == self.next {
                if reply.get("result").is_none() {
                    return Err(io::Error::other(format!("MCP protocol error on {method}")));
                }
                return Ok(reply["result"].take());
            }
        }
    }

    pub(super) fn read(&mut self, request: &Value, id: &str) -> io::Result<Value> {
        let mut arguments = request.clone();
        arguments["request_id"] = json!(id);
        let mut result = self.request(
            "tools/call",
            json!({"name":"polylogue_read", "arguments":arguments}),
        )?;
        let answer = &result["structuredContent"];
        if !answer.is_object() {
            return Err(io::Error::other("MCP returned no structured answer"));
        }
        if result["isError"] == true && answer.get("error").is_none() {
            return Err(io::Error::other(
                "MCP marked a successful answer as an error",
            ));
        }
        Ok(result["structuredContent"].take())
    }
}
