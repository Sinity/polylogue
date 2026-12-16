//! A disposable hosted session for tests: a real `internal host` serving a
//! scripted ACP agent in its own directory, registered where a daemon
//! reattaches, and outliving any daemon connection or restart.
use super::*;
use std::os::unix::fs::PermissionsExt;

/// A fixture ACP agent: answers `initialize` and `session/new`, and for
/// each prompt counts it in `prompts`, asks a permission, and finishes the
/// prompt once the permission is answered.
pub(crate) const ACP_AGENT: &str = r#"#!/bin/sh
count="$1"
n=0
prompt=
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\("[^"]*"\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":1}}\n' "$id" ;;
    *'"method":"session/new"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"sessionId":"s1"}}\n' "$id" ;;
    *'"method":"session/prompt"'*)
      n=$((n+1)); echo "$n" > "$count"; prompt=$id
      printf '{"jsonrpc":"2.0","id":90%s,"method":"session/request_permission","params":{"sessionId":"s1","toolCall":{"toolCallId":"t%s"},"options":[{"optionId":"yes","name":"Allow","kind":"allow_once"},{"optionId":"no","name":"Reject","kind":"reject_once"}]}}\n' "$n" "$n" ;;
    *'"optionId":"yes"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"stopReason":"end_turn"}}\n' "$prompt" ;;
    *'"optionId":"no"'*) printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32603,"message":"prompt failed"}}\n' "$prompt" ;;
    *'"method":"session/cancel"'*) echo cancel >> "$count.cancel" ;;
    *'"outcome":"cancelled"'*) echo cancelled >> "$count.cancel"; printf '{"jsonrpc":"2.0","id":%s,"result":{"stopReason":"cancelled"}}\n' "$prompt" ;;
  esac
done
"#;

/// The record's key in the daemon's hosts directory.
const KEY: &str = "fixture";

pub(crate) struct SurvivingHost {
    dir: tempfile::TempDir,
    pub session: SessionId,
    server: Option<std::thread::JoinHandle<std::io::Result<()>>>,
}

impl SurvivingHost {
    /// Serves [`ACP_AGENT`] as `gemini-cli` and records it in `hosts`, as a
    /// daemon that started it would, so the next reattachment finds it. Its
    /// status lines go to `spool`, where a daemon reads live state from.
    pub(crate) fn start(hosts: &Path, spool: Option<&Path>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let program = dir.path().join("agent");
        std::fs::write(
            &program,
            ACP_AGENT.replacen("#!/bin/sh", "#!/bin/sh\necho $$ > agent.pid", 1),
        )
        .unwrap();
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
        let config = HostConfig {
            harness: "gemini-cli".into(),
            protocol: StdioProtocol::Acp,
            argv: vec![
                program.to_string_lossy().into_owned(),
                dir.path().join("prompts").to_string_lossy().into_owned(),
            ],
            cwd: dir.path().to_owned(),
            socket: socket_path(hosts, KEY),
            spool: spool.map(Path::to_owned),
            session_id: None,
        };
        let server = {
            let config = config.clone();
            std::thread::spawn(move || serve(&config))
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !(config.socket.exists() && dir.path().join("agent.pid").exists()) {
            assert!(Instant::now() < deadline, "the fixture host never listened");
            std::thread::sleep(Duration::from_millis(10));
        }
        let (tx, _rx) = std::sync::mpsc::channel();
        let (first, hello) = HostedStdio::connected(
            crate::socket::connect(&config.socket).unwrap(),
            Join {
                protocol: StdioProtocol::Acp,
                resume: None,
            },
            Reports::new(tx),
            Instant::now() + HOST_WAIT,
        )
        .unwrap();
        drop(first);
        write_record(
            hosts,
            KEY,
            &Record {
                session: hello.session.clone(),
                protocol: StdioProtocol::Acp.host(),
                incarnation: Some(hello.incarnation.clone()),
                started_by: polylogue_model::Author::Operator,
                start_request: None,
            },
        )
        .unwrap();
        Self {
            session: SessionId::parse(&hello.session).unwrap(),
            dir,
            server: Some(server),
        }
    }

    /// How many prompts the agent has been given.
    pub(crate) fn prompts(&self) -> u64 {
        std::fs::read_to_string(self.dir.path().join("prompts"))
            .ok()
            .and_then(|n| n.trim().parse().ok())
            .unwrap_or(0)
    }
}

impl Drop for SurvivingHost {
    fn drop(&mut self) {
        if let Ok(pid) = std::fs::read_to_string(self.dir.path().join("agent.pid"))
            && let Ok(pid) = pid.trim().parse()
        {
            stop_agent(pid);
        }
        if let Some(server) = self.server.take() {
            let joined = server.join();
            if !std::thread::panicking() {
                joined
                    .unwrap()
                    .expect("host fixture did not shut down cleanly");
            }
        }
    }
}
