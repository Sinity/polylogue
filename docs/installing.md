# Installing and configuring

Setting Polylogue up and keeping it: getting the package, installing into harnesses, Chrome, shells and Google Drive, configuration and `set`, embedding with `embed`, the `demo` archive, several archives and machines, deployment, upgrades and moving to a new layout, and backup and restore. Running the daemon, `status`, notices and the change feed are [operations.md](operations.md); the command forms are [interfaces.md](interfaces.md#commands) and exit codes [interfaces.md#exit-codes](interfaces.md#exit-codes).

## Getting the package

Install the package by one of three paths. Each puts a `polylogue` command on `PATH` and leads to the same first run ([Getting started](#getting-started)). Polylogue also runs `git` from `PATH` when it records which repository a session worked in.

The two published GitHub releases (v0.2.0 and v0.3.0, Python wheels) are of the earlier Python Polylogue, not this one.

### With Cargo

This needs Git, a C compiler and [rustup](https://rustup.rs), which fetches the compiler version the checkout names. Run the install from the root of the checkout, because the build settings are there:

```sh
git clone https://github.com/Sinity/polylogue
cd polylogue
cargo install --locked --path crates/polylogue
```

It installs `~/.cargo/bin/polylogue`. rustup puts that directory on `PATH` for new shells.

### With Nix

The flake builds for x86_64 Linux. This needs the Nix features `nix-command` and `flakes`, for example with `experimental-features = nix-command flakes` in `~/.config/nix/nix.conf`:

```sh
nix profile install github:Sinity/polylogue
```

It installs `~/.nix-profile/bin/polylogue`.

### With Home Manager

The module also runs the daemon and can wire harnesses, so [running the daemon without Nix](#running-the-daemon-without-nix) is not needed. It needs at least one named archive. A complete `~/.config/home-manager/flake.nix` for the account `alice`:

```nix
{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  inputs.home-manager.url = "github:nix-community/home-manager";
  inputs.home-manager.inputs.nixpkgs.follows = "nixpkgs";
  inputs.polylogue.url = "github:Sinity/polylogue";
  outputs =
    {
      nixpkgs,
      home-manager,
      polylogue,
      ...
    }:
    {
      homeConfigurations.alice = home-manager.lib.homeManagerConfiguration {
        pkgs = nixpkgs.legacyPackages.x86_64-linux;
        modules = [
          polylogue.homeModules.polylogue
          {
            home.username = "alice";
            home.homeDirectory = "/home/alice";
            home.stateVersion = "26.05";
            services.polylogue = {
              enable = true;
              archives.main.path = "/home/alice/.local/share/polylogue";
              harnesses = [ "claude-code" ];
            };
          }
        ];
      };
    };
}
```

```sh
nix run github:nix-community/home-manager -- switch --flake ~/.config/home-manager#alice
```

The daemon then runs as the user service `polylogue-main.service`. The options are in [Deployment](#deployment).

## Getting started

Build the demo archive and walk through it, see what wiring Claude Code would write, and wire it:

```sh
polylogue demo ~/morrow
polylogue install claude-code --dry-run
polylogue install claude-code
```

The demo prints ten command lines against its own archive in `~/morrow` ([Demo](#demo)). The preview prints each file the install writes, with its content, and writes nothing. The install then writes exactly those files ([Installing](#installing)).

### Running the daemon without Nix

The daemon captures and serves the archive. Without the Home Manager module, run it as a systemd user unit. Save this as `~/.config/systemd/user/polylogue.service`. Its readiness, restart and stop values are the ones the module sets. `ExecStart` names the Cargo install; for `nix profile install` it is `%h/.nix-profile/bin/polylogue daemon`:

```ini
[Unit]
Description=Polylogue daemon
StartLimitIntervalSec=0

[Service]
Type=notify
NotifyAccess=main
WatchdogSec=30
ExecStart=%h/.cargo/bin/polylogue daemon
Restart=always
RestartSec=1s
RestartSteps=6
RestartMaxDelaySec=2min
RestartPreventExitStatus=74 78
TimeoutStopSec=15min
KillMode=process

[Install]
WantedBy=default.target
```

Then load and start it:

```sh
systemctl --user daemon-reload
systemctl --user enable --now polylogue.service
```

`polylogue status` answers once the daemon is ready. Exit 78 (an archive format this release refuses) and 74 (a failed disk sync) are not restarted ([Upgrades](#upgrades)). `KillMode=process` lets hosted sessions keep running across a restart.

## Installing

`polylogue install TARGET [--remove] [--dry-run] [--instructions] [--extension-id ID] [--program NAME]` wires Polylogue into something once:

| Target | Writes |
|---|---|
| `claude-code`, `codex`, `gemini-cli`, `hermes` | the harness's hook entries, its MCP server entry ([agents.md#mcp-server](agents.md#mcp-server)) and the generated skill, which is the text of `help --all` ([terminal.md#help](terminal.md#help)) |
| `chrome` | the browser extension's native-messaging host manifest for the packaged extension, with `--extension-id ID` available for another build ([extension.md](extension.md)) |
| `zsh`, `bash`, `fish` | the shell's completion script ([completion.md](completion.md)), and in zsh and fish the Alt-p key, which opens the picker in any shell line and inserts the chosen references at the cursor ([terminal.md#the-picker](terminal.md#the-picker)) |
| `drive` | the Google Drive sign-in for AI Studio capture ([capture.md#ai-studio-through-drive](capture.md#ai-studio-through-drive)) |

Every target follows the same rules:

- **It says what it changes.** `--dry-run` shows every change first, and the report names each file and entry changed. Every change is computed before the first is written, so a refused file leaves the others as they were. A file's bytes from before the first install are kept beside it (`settings.json.polylogue-backup`). `install` marks its entries as Polylogue's, and keeps other tools' entries byte for byte.
- **`--dry-run` prints what it would write** and writes nothing: the Chrome host manifest, the completion script itself, or the Drive consent address with the scopes it asks for. Packagers and deployment modules generate their files this way (`polylogue install zsh --dry-run` is the script the package installs), so a managed configuration holds exactly what `install` would have written. For a harness target (`claude-code`, `codex`, `gemini-cli`, `hermes`), `--dry-run` prints each file it would write (the hook settings, the MCP server entry and the skill) after a line naming its path and role. With `--json` every target prints the parts it would write as `{"dry_run": true, "files": [{"path", "role", "content"}]}`. When a file is refused, the preview reports its error in place of its content (the `error` field in JSON), shows the remaining files and exits unsuccessfully. For example, an independently managed Codex MCP server leaves the hook settings visible. Installation still checks every file before writing. With `--remove` it names the files the removal would change. Previews need no machine identity, so a package build can run them.
- **Managed files are left to their manager.** A target file that is a symlink (a file a deployment manages) is refused. `--dry-run` prints Polylogue's part for that deployment's source.
- **`--remove` takes back exactly Polylogue's entries**, with any event or `hooks` object only they filled; when the file is still exactly what the install wrote, it gets the backup's bytes back and the backup is removed. Removing a harness's hooks is how a person turns its briefs off.
- **Running it again** changes nothing when the entries are current, and replaces Polylogue's own entries when they are not.

**Chrome.** `install chrome --dry-run` prints the same manifest that an installation writes. The host program is the first executable `polylogue` on `PATH`. Use `--program` to select another command or an executable path. The manifest keeps the chosen executable path. The native executable discovers the default archive through the browser process’s XDG environment. Installation keeps the original manifest bytes and permissions in its adjacent backup. Removal restores that backup when the current manifest still matches an installation. A manifest edited afterward is left in place with its backup, and the command reports the changed file.

**Instructions.** `polylogue install claude-code --instructions` also appends the same short guidance the MCP server supplies, enclosed by `<!-- polylogue -->` and `<!-- /polylogue -->`, to the harness's global instructions. Claude Code uses `$CLAUDE_CONFIG_DIR/CLAUDE.md` (default `~/.claude/CLAUDE.md`), Codex uses `$CODEX_HOME/AGENTS.md` (default `~/.codex/AGENTS.md`), and Gemini CLI uses `~/.gemini/GEMINI.md`. A `--settings` override changes only the hook settings path. Hermes refuses this flag with its `config.yaml` hint.

Installation preserves the original bytes and permissions in the same adjacent backup used by the other installers, updates only the marked block, and leaves text outside it byte for byte. Repeating installation makes no further edit. `--instructions --dry-run` prints the block, and with `--json` the files it and the hooks go into. `--instructions --remove` removes both the block and Polylogue's hooks, restoring original bytes when the rest is unchanged; with `--dry-run` it names the files it would change. Incomplete or repeated block markers are refused before hooks change. Without `--instructions` no instructions file is touched.

**Hooks.** Polylogue owns one hook declaration: per harness, each event with its mode (recording or context), timeout, whether its output is injected, and the harness's measured inline cap. `install HARNESS` writes it (`install HARNESS --dry-run` prints it), and the measure `hooks` reports it against what arrived (`polylogue 'sessions | measure hooks'`): per harness and event, declared, seen in the last 7 days, last seen, and the share of sessions with a `SessionStart` line ([measures.md](measures.md#catalog)). An event counts as missing only when an opportunity for it existed. Recording entries run asynchronously where the harness supports it (Claude Code's `async` field; the Codex and Gemini CLI entries are written without one); context entries (session start, prompt submission, advisories, permission requests) are synchronous because the harness injects or acts on their output. What a recording entry stores is [capture.md#hooks](capture.md#hooks).

**Shells.** `install zsh`, `install bash` and `install fish` write the completion script into the user's completion directory: `$XDG_DATA_HOME/zsh/site-functions/_NAME`, `$XDG_DATA_HOME/bash-completion/completions/NAME` or `$XDG_CONFIG_HOME/fish/completions/NAME.fish`. The XDG defaults apply. `--program NAME` installs for a wrapper such as `plg` or one bound to another archive. The generated script calls that same program.

Zsh installation adds a marked source block to `$ZDOTDIR/.zshrc`, using the home directory when `ZDOTDIR` is unset. Fish installation adds a source block in `$XDG_CONFIG_HOME/fish/conf.d/NAME-polylogue.fish`. These ordinary startup files activate both completion and Alt-p when the shell starts. Existing text and later edits outside the marked block are preserved; removal restores the original bytes when the rest of the file is unchanged. A managed startup file is left to its manager: include the dry-run script in its declared source.

Alt-p runs `NAME recent pick` and inserts each chosen reference as one quoted shell word at the cursor. The picker draws on the terminal while the binding captures only its reference output. Cancelling inserts nothing.

**Drive.** `install drive` runs Google's one-time consent for read access to the operator's AI Studio prompts, through a loopback redirect, and stores the refresh token in a file readable only by the user at `$XDG_STATE_HOME/polylogue/drive/token.json`. The loopback flow uses PKCE and requests offline access. It uses the Desktop OAuth client the operator registered with Google: its ID from the setting `drive.client_id`, and its secret from `drive.client_secret`, which the code exchange and every token refresh send beside PKCE (Google treats a Desktop client's secret as not confidential, and its token endpoint asks for it). Until the ID is set it refuses with the lines that set both (`polylogue set drive.client_id ID`). The secret is kept in the token file with the refresh token. The Drive collector starts once the token exists; `install drive --remove` revokes the token and deletes the file. Failed authorization leaves no token; failed revocation keeps the existing file. Repeating installation keeps the authorized token unchanged.

### macOS standalone

Build the native executable with `cargo build --locked -p polylogue --bin polylogue` from the checkout. Run `target/debug/polylogue --archive DIR --listen off daemon` in the foreground. Use the same archive and runtime settings on the client. A sourced daemon ingests supported files it watches. `--no-sources` opens the archive without watching provider directories.

The local socket verifies the peer's account. It serves status, lexical search and reads without attributing them to a harness or operator. Explicit imports, authored writes and controls that need process attribution are refused on this platform. TCP web access and Linux descendant observation require Linux. The NixOS deployment modules are for Linux.

## Configuration

Configuration exists only where the operator's choice is genuinely open. Deployment configuration is loaded once by `main`, from the config file, then flags, then environment where meaningful, into one typed value ([architecture.md#configuration-and-clocks](architecture.md#configuration-and-clocks)). It is set through the Nix module options, the files under `$XDG_CONFIG_HOME/polylogue/`, or environment variables. Settings any author may change at run time are annotations written with `set`.

| What | Where | Why it is a choice |
|---|---|---|
| mode (`standalone` or `primary`) | deployment: `sinex.toml` | whether Polylogue runs on Sinex; primary mode is not built in this version, and Polylogue refuses to start with it |
| archive location | `$XDG_DATA_HOME/polylogue` by default, or `--archive DIR` | where the data is kept |
| state directory | `$XDG_STATE_HOME/polylogue` for the default deployment; see [several archives](#several-archives-on-one-machine) | where the spools of hooks and browser capture, and collector state, are kept |
| listen address, authentication and TLS of the web UI and HTTP API | deployment: `polylogue.toml`, `POLYLOGUE_LISTEN`, `POLYLOGUE_AUTH_TOKEN_FILE`, `POLYLOGUE_TLS_CERT`, `POLYLOGUE_TLS_KEY`; default loopback on a fixed default port with a peer-uid check over plain HTTP and no token; `off` for no web reader; a non-loopback address needs a token file, which is used only there, and a TLS certificate and key and refuses to start without them; a configured certificate and key give TLS on any bind | where the web UI is reached from |
| the logical day (zone and start) | standalone: deployment; in primary mode, read from Sinex, with no value of Polylogue's own | the operator's day; its meaning is common's [query-language](https://github.com/Sinity/polylogue-sinex-common/blob/master/crates/query-language/README.md) `DaySetting` |
| the away command, value targets and action commands | deployment: `notices.toml` | which programs may be run or written to |
| enabled alternates (`reading.alternates`) | `set` | which translations or summaries readers show ([alternates](annotations.md#alternates)) |
| how the web UI draws a page (`page.look`) | `set` | which arrangement a page opens in ([page view](web-views.md#page-pagename)) |
| quiet hours and the interrupt budget `notice.interrupts_per_hour` | standalone: `set`; in primary mode Sinex's, applied by Sinex's deliverer | the operator's attention |
| subscription plans (`plan.<provider>`) | `set` | facts only the operator knows |
| embedding: `embed.provider` (default `off`), `embed.calls` (default `off`), `embed.model`, `embed.endpoint`, the monthly limit `embed.monthly_limit_usd` (default `2`), a model's free tokens `embed.free_tokens.MODEL` (assumed when unset: the published amount for `voyage-4-large` and `voyage-4-lite`, none for other models), `embed.price_per_mtok` | `set`, by the operator only | where text is sent and what that may cost ([search.md#model-calls](search.md#model-calls), [search.md#spending](search.md#spending)) |
| the Drive client ID and secret (`drive.client_id`, `drive.client_secret`) | `set` | a credential only the operator can register |
| the resident set's memory (`daemon.resident_memory`, host-scoped, default `1GiB`) | `set` | how much memory the machine gives to keeping likely reads ready; capped at 512 MiB ([the daemon's cache](operations.md#the-daemons-cache)) |

`polylogue.toml` holds `archive`, `state_home`, `[http]` (`listen`, `auth_token_file`, `tls_cert`, `tls_key`) and, standalone, `[day]` (`zone`, `start`). It and `notices.toml` default to `$XDG_CONFIG_HOME/polylogue/`; `sinex.toml` belongs to the selected archive directory. `--config FILE` selects an explicit `polylogue.toml`, and the `sinex.toml` and `notices.toml` beside it are read with it. A `--config FILE` that cannot be read, or does not exist, is refused by its path before any archive is opened or created; only the conventional `$XDG_CONFIG_HOME/polylogue/polylogue.toml` may be absent. Deployment modules generate one such configuration per declared archive. Their path options (`path`, `state_home`, `auth_token_file`, `tls_cert`, `tls_key`, and a command's `program` or a value target's `path`) take absolute paths only: the generated files live in the Nix store, where a relative path would resolve to nothing the deployment owns. `--archive`, `--state-home`, `--listen`, `--auth-token-file`, `--tls-cert` and `--tls-key` override the file, and `POLYLOGUE_LISTEN`, `POLYLOGUE_AUTH_TOKEN_FILE`, `POLYLOGUE_TLS_CERT` and `POLYLOGUE_TLS_KEY` override the flags. `tls_cert` (the PEM certificate chain) and `tls_key` (its PEM private key) come together or not at all; one without the other is refused by name, and a pair that does not load refuses start-up. These are options of the calling process, accepted before the first word on every line, as `--archive DIR` or `--archive=DIR`. A client reads only `polylogue.toml`, for the archive and the logical day's zone it shows times in; the listen address, the token and TLS files, the machine identity, `sinex.toml` and `notices.toml` are read by the daemon and by the commands that run its engine in the calling process (`demo`, `install`, the hook and the browser host). Except for outlets, relative paths in a file resolve against that file; relative flags against the working directory. Standalone, `[day]` may name either value or neither: the zone defaults to the host's named zone (`TZ`, then `/etc/localtime`) and the start to `04:00:00`, so Polylogue and Sinex on one host share one logical day. An invalid zone, or a host zone without an IANA name, refuses start-up. In primary mode a local `[day]` is refused, because the day is Sinex's.

`notices.toml` holds `[outlets]` (`deadline_ms`, and an optional `away_command = { program = "...", arguments = ["..."] }` that receives each notice the route function sends away, as JSON on standard input, and an optional `open_command` of the same shape that opens a reference opened from a notification, given as its last argument with the activation token in `XDG_ACTIVATION_TOKEN`), `[outlets.values.NAME]` (`kind = "file"`, `path`) and `[outlets.actions.NAME]` (`program`, `arguments`). Outlet paths and programs must be absolute. Programs and arguments are separate values. Agent launchers and loopback targets are refused.

### Settings

`polylogue set [KEY [VALUE]]` lists, shows and changes the run-time settings:

- `polylogue set` lists every setting with its value, scope, default, who set it and when.
- `polylogue set reading.alternates` shows one setting: its value, its type and allowed values, its scope, its default, and its history (every setting revision with its exact reference, value, author, channel, recording host, known time and current/withdrawn state). History lists the newest known authored time first, with descending revision ID breaking ties; undated revisions stay undated and appear last. This display order never chooses the effective value, which follows the revision links. Host history includes only the selected target host, including changes written from another machine.
- `polylogue set reading.alternates '["translation:pl"]'` writes it and prints the undo line, as every write does ([annotations.md#the-write-path](annotations.md#the-write-path)).
- `polylogue set notice.interrupts_per_hour 2 --machine laptop` writes a host-scoped setting for the named machine rather than the one running the line.

A setting is an annotation of kind `setting` ([annotations.md#kinds](annotations.md#kinds)) with author, `via` and time, from a declared catalog with a type, default and scope per key; unknown keys and blank values are refused, with the keys or values that exist. A host-scoped key applies to the machine that wrote it, or to the machine `--machine NAME` names (the setting's stored `machine`, [annotations.md](annotations.md#kinds)); an archive-scoped key applies everywhere and refuses `--machine`. In primary mode the keys Sinex holds (quiet hours, the interrupt budget) show Sinex as where they are set and have no local value or local default; kept local setting history remains readable without becoming their effective value. Any author may change a setting except those that grant a power or spend, which only the operator changes: `browser.actions` and the `embed.*` keys. Another author's write, revision or withdrawal of one is refused (`operator_required`) with the line the operator runs ([annotations.md#what-the-author-changes](annotations.md#what-the-author-changes)); `status` lists the other settings changed by anyone but the operator that he has not judged ([operations.md#status](operations.md#status)). Withdrawing a setting's annotation returns the key to its previous value or default. Settings are listed by `set`, not by a unit of their own.

**Not configurable,** because a dominant option exists: provider locations (fixed per origin, honouring a tool's own documented home variable such as `CLAUDE_CONFIG_DIR` or `CODEX_HOME`; [capture.md#locations](capture.md#locations)); whether the session-start brief is injected (removing the hooks is the off switch); brief sizes and budgets; worker counts (from the usable cores, logged when the engine starts) and the other memory sizes (fixed, [memory](operations.md#memory)); pacing; deadlines (defaults any caller lifts).

**Environment.** No environment variable selects the archive, other than the XDG base directories, `HOME` and the tools' own home variables. The binary reads only those, `PAGER`, `NO_COLOR`, `TERM`, `COMPLETE`, the harness variables read for caller identity, `POLYLOGUE_LISTEN`, `POLYLOGUE_AUTH_TOKEN_FILE`, `POLYLOGUE_TLS_CERT`, `POLYLOGUE_TLS_KEY` and `POLYLOGUE_MCP_SOCKET`, `PATH` and `POLYLOGUE_MCP_COMMAND` for the program an MCP server relaunches as, `POLYLOGUE_MCP_HANDOFF` and `POLYLOGUE_MCP_RELAUNCHED`, which a relaunching MCP server sets for its successor ([agents.md](agents.md#mcp-server)), `DBUS_SESSION_BUS_ADDRESS` for desktop notifications, `NOTIFY_SOCKET` and `WATCHDOG_USEC`/`WATCHDOG_PID` for the systemd notify and watchdog protocol, and `VOYAGE_API_KEY`, the optional credential for paid embeddings. All are read once at start-up. Terminal styling is [terminal.md#output](terminal.md#output)'s.

**Broken configuration never falls back.** A `sinex.toml` that cannot be read, does not parse or names an unknown mode refuses start-up (exit 78) with the file's path and the error, before the archive is opened or created; the archive is left exactly as it was. No `sinex.toml` is standalone. A storage failure while running keeps its own diagnostic ([storage failure](operations.md#storage-failure)) and is not an archive mode.

## Embedding

`polylogue embed [--query 'QUERY'] [--yes]` embeds a selection for semantic ranking now, in the foreground ([search.md#semantic-ranking](search.md#semantic-ranking)). With model calls on the daemon does the same for all prose in the background; the command is for a selection that should not wait its turn, and for the preview.

Use a bound in the query to select a finite set, for example `polylogue embed --query 'sessions where physical:true | sort by id | limit 5'`. These bounds apply to session rows, rather than a separate number of texts or chunks. The command has no separate text-count limit.

- **Without `--yes`** it spends nothing: it reports what would be embedded (texts and chunks without a vector in the configured model's space, over the whole archive or the rows `--query` selects), the tokens, what they would cost beyond the free tokens, and the free allowances and the month's spending against its limit.
- **With `--yes`** it embeds them through the configured provider, within the free allowances and the monthly limit, and reports what was bought; a retry requests only what is still missing. When the limits allow no further request it stops and says which limit. With model calls off it is refused with the setting that turns them on (`polylogue set embed.calls on`). With a paid provider only the operator confirms it: another author's `--yes` is refused (`operator_required`) with the preview attached (the refusal's `preview` field) and the line the operator runs; with the local provider anyone may.
- Once model calls are on, the daemon embeds prose without a vector in the background at idle priority, newest first, within the same limits ([search.md#spending](search.md#spending)).
- With the provider off, semantic-only queries refuse and name `polylogue set embed.provider local`. A configured space without vectors names `polylogue embed`.
- The provider, what the fill is doing, each model's free tokens and the month's spending are in `status`; stored vectors are counted by `status --vectors` ([operations.md#status](operations.md#status)).

## Demo

`polylogue demo DIR` builds the Morrow sample archive ([testing.md#morrow](testing.md#morrow)) in a new directory `DIR` and walks through it. It creates `DIR`, refusing a directory that exists, lays out Morrow's tool files under `DIR/home`, reads them (only `DIR/home`: the tools' root variables in the caller's environment are not consulted) and imports Morrow's exports into the archive `DIR/archive` with the real engine, runs a daemon on that archive for the walk, and stops it. The walk is ten steps (a search, reading a session, tool failures, parent and child sessions, unknown costs, a usage measure, a note, reading the note and a takeover brief), each shown with its command line and output. The transcript is printed and also written to `DIR/transcript.md`; with `--json` the steps and their timings are printed instead. The demo archive is an ordinary archive; deleting `DIR` removes it.

## Several archives and machines

### Several archives on one machine

For traces that are not yours, use a [corpus](corpora.md): it separates the
whole deployment, not only the archive.

Each archive has its own daemon, archive lock and runtime socket. The
state directory holds the hook and browser spools, collector credentials and
progress. The default XDG deployment keeps `$XDG_STATE_HOME/polylogue`
unless its configuration sets `state_home`. An empty or unset
`XDG_STATE_HOME` uses `$HOME/.local/state`.

A configuration's `state_home` belongs to its configured archive. An
`--archive` that changes the selection, or a separate `--config` without a
state home for its archive, uses
`$XDG_STATE_HOME/polylogue-archives/by-path/<archive path hash>/polylogue`.
The key uses the archive's resolved path, so aliases for the same directory
share the same key. `--state-home DIR` explicitly selects `DIR/polylogue`.
Use an explicit state home when continuing an existing non-default spool.
The managed commands supply their configured state homes, including
`STATEHOME/polylogue-archives/COMMAND` for additional archives.

Bare harness hooks and the installed browser host use the default
deployment. When pointing the hook or browser command at another archive,
use the same selection as its daemon. Hosted stdio processes receive the
daemon's resolved hook spool as a path and retain it across daemon
restarts. When the daemon runs with `--no-sources`, it starts no live event
writers and passes no spool to new hosts.

A capturing daemon locks its state directory while it runs. If another
archive's daemon explicitly selects that directory while it is held,
startup exits 1 naming the holder before opening the second archive.
The kernel releases the lock when the process ends. An explicit state
home selects its pending contents even when its last reader has stopped.

Capture from tool files still follows `HOME` and the tool's location
settings. For a scratch home and deployment, use the
[development launcher](development.md#a-daemon-to-probe).

**Managed MCP across daemon restarts.** The installed daemon and MCP launcher can share `POLYLOGUE_MCP_SOCKET`, an absolute path in the user's private runtime directory. When the daemon binds its archive socket, it publishes that path as a link to the listening socket. The MCP process connects through the link for each request, so the same stdio session follows the next managed daemon after a restart or a move to a new archive. During the stop it reports `not_running`. An explicit `--archive` or `--config` uses that deployment's own archive socket. Existing MCP processes launched before this setting require a reconnect through the updated launcher.

**Several machines.** Every observation records the machine ID and host name, so paths from two machines never collide, and sessions show their host where an archive holds more than one. Archives on different machines combine either through primary mode, each host sending to one Sinex as its own producer ([primary-mode.md](primary-mode.md)), or standalone, by writing a bundle with `polylogue 'repo:sinex' read --to DIR --format json` on one machine ([reading.md#formats-and-destinations](reading.md#formats-and-destinations)) and reading it with `polylogue import DIR` on the other. An archive directory is never synced live between machines.

Runtime files use `$XDG_RUNTIME_DIR/polylogue/<archive key>/`. When `XDG_RUNTIME_DIR` is unset, macOS uses the login session's absolute `TMPDIR` when supplied. Otherwise the runtime root is `$XDG_STATE_HOME/runtime`, with `XDG_STATE_HOME` defaulting to `$HOME/.local/state`. On macOS, set `XDG_RUNTIME_DIR` to a short private directory if the staged socket path exceeds Darwin's 103-byte pathname limit. The daemon and every client use the same resolved paths and archive key. The daemon's socket, the reader's origin, port and (off loopback) token, mailbox flags, hosted-session records, terminal row files and the daemon's published phase, which keeps this boot's storage failure ([operations.md](operations.md#the-daemons-states)), share that directory.

## Deployment

- **The flake** exports `packages.polylogue`, `nixosModules.polylogue` and `homeModules.polylogue`. The modules' options are typed from the same declaration as the configuration above, through one shared settings library; a deployment only sets options. Any deployment works the same way; none is a dependency of Polylogue's behaviour.
- **Primary mode** is not built in this version: a `sinex.toml` asking for it, or an archive whose `archive.json` records it, is refused at start with a `not_built` failure that names the mode, and the archive is left untouched. The binary reports its version and commit (`--version`, `status`).
- **The Home Manager module** installs the native executable and the default archive's XDG configuration. Secondary archive commands select their own config and state. Give simultaneous archives distinct HTTP listeners or set `settings.http.listen = "off"` where the web reader is unused. When `programs.zsh.enable` is set, Home Manager installs the generated Zsh completion and picker script. `services.polylogue.harnesses` lists the harnesses that activation wires to the default archive with `polylogue install HARNESS`: `claude-code`, `codex` and `gemini-cli`. Taking a harness off the list removes nothing; `polylogue install HARNESS --remove` does. A host that manages the harness's files itself includes `services.polylogue.harnessFragments.HARNESS`, which holds what `--dry-run` prints for an empty home. Hermes is wired this way only.
- The default user service publishes the managed MCP link at `%t/polylogue-mcp.sock` in the user manager's runtime directory. MCP launchers that need a stable route can set `POLYLOGUE_MCP_SOCKET` to this absolute path. Ordinary clients use the archive socket through their own environment.
- Set `services.polylogue.voyageApiKeyFile` to the absolute runtime path of an optional raw Voyage key. Only the default daemon is launched with the key read from that file, if readable. Keep the file under the host's secret manager and pass its runtime path as a string. Restart the daemon after rotating the file.
- Set `services.polylogue.browser.enable = true` to install the native executable's browser manifest and link the unpacked extension at `$XDG_DATA_HOME/polylogue/extension`. `services.polylogue.browser.userDataDirectories` defaults to `$XDG_CONFIG_HOME/google-chrome`. Load the linked directory once with **Load unpacked** in `chrome://extensions`. Use the same login XDG environment for Chrome and the daemon.
- Activating a package change normally restarts the daemon. Restart after a TOML-only change to apply it. See [deployment modules](development.md#deployment-modules) for hosts that control restart timing.
- **Placement of stores on the host** (separate volumes, snapshot schedules, copy-on-write settings) is deployment configuration. The empty index is prepared alongside the installed index so publication can use an atomic rename. Whatever the placement, the archive stays covered by a backup.

## Upgrades

An upgrade is a version change in `status` and, when a release changed a parser or a table group, a while in which that work is done again, newest first, while the daemon serves.

| Change in the release | What happens | Reads meanwhile |
|---|---|---|
| no storage change | restart, continue from committed state | down for the restart |
| a parser's version | that origin's chains become pending and are parsed again, newest first, with live files still first | each chain's earlier parse serves until its new parse replaces it; replies and `status` say how many files are being read again |
| a dependent index group's tables or rules | the group and the groups that depend on it are emptied and computed again, newest first ([index groups](architecture.md#the-indexs-table-groups)) | the other groups serve; replies name what is missing and `status` shows the recompute with its time left |
| the index's `base` or `parse` group | rebuilding the index: everything in a second index beside the serving one, which meanwhile takes in the newest sessions and those that are opened ([below](#rebuilding-the-index)) | the newest sessions and new input are readable within minutes, an older session once it is opened by its reference, and the rest when the second index takes over; replies say so until then |
| a new version of an archive file | each file runs the steps it lacks in one transaction at open | down for the restart |
| an archive file newer than the binary, or in a layout the binary does not read | refused, exit 78, not restarted; the files are left as they were | down |
| the disk failed a sync of an archive file (any time, not an upgrade) | exit 74, not restarted, refuses until the machine reboots ([Storage failure](operations.md#storage-failure)) | down |

**Rollback covers the writers and their data.** Before changing archive formats, verify an independent backup and rehearse opening a writable copy. Preserve a matched cut of the stopped archive and its serving build. A later file can fail after another file has committed its upgrade. Starting the old build against that partly upgraded archive is unsafe. Once the successor accepts writes, preserve and account for them before considering a return to the earlier cut.

Hooks and the browser host can leave pending records while the daemon is replaced. Drain or preserve them with the producer identity and position they belong to. Check the applicable reader against those records. When changing their format, switch producers and consumers together and verify delivery through the new reader.

### Rebuilding the index

Run `polylogue rebuild-index` with the daemon running to rebuild a usable index. It needs room for both file sets while the replacement is built. The installed index keeps serving while capture and authored writes continue. The command reports the input and authored positions included when the replacement is installed. A read that already opened the old index finishes on those files. Its cursor expires when used on the replacement. The old files are released after their readers finish. A stop before selection leaves the installed index serving at the next start, which goes on with the unfinished replacement. Cancelling the command discards it.

If there is no usable index at startup, the daemon installs an empty one and fills it with the same catch-up loop. This happens with a missing index, one from another archive, one that contains commits the archive lacks, or one whose `base` or `parse` group differs from the running version. The daemon walks the stored inputs newest first, whatever tool wrote them ([catch-up](architecture.md#one-path)). Sessions and search results become readable as they commit.

The daemon weighs the backlog as soon as it is listed. If at least half of the stored bytes have no parse in the serving index, and they are 1 GiB or more, it builds the full index beside the serving one, as `rebuild-index` does, and switches to it by itself. The second index is filled without composing and indexing row by row, which is what makes it faster. Until the switch the serving index takes in new input, the sessions that readers open, and the newest inputs of the backlog up to one twentieth of its bytes, which is the work done twice. This needs free space of about half the stored bytes. With less, the daemon says so in its log and goes on filling the serving index, which takes longer.

A read that names a session the index does not hold yet looks for stored files named after it. They are parsed before everything else, and the read waits for them within its deadline, for ten seconds at most. If they are not parsed by then it answers `not_yet_available`, and the files stay due. If no stored file is named after the session, the same answer comes at once. An export or a tool's database can hold a session its name does not show.

A stop at any point keeps the work already done: the next start goes on with both indexes, and with the last step of the second one after the last range of messages it finished. Rebuilds preserve original input bytes, authored records and paid vectors.

### Preparing an index for a newer release

Run the new binary with `daemon --no-sources --until-idle` against a writable copy of an atomic archive snapshot while the current daemon serves. Preparation accepts no clients, resumes no authored imports or deliveries and makes no background model calls. Leave `--prepared-index` for selection on the serving archive. Use a copied index for a schema conversion or an empty index directory for a rebuild. The copy must keep the archive's identity and recorded inputs and authored state. Both the input and authored histories must already have commit identities in the serving archive before taking the snapshot. A copy that accepts independent input or authored writes cannot supply a prepared index.

Stop the current daemon and place the closed index and its side files in one `generation-…` directory inside the serving archive's `index/` directory. A daemon with handoff support accepts `SIGUSR2` to finish accepted requests before stopping. Run the new daemon with `--prepared-index NAME`, where `NAME` is the directory name. The daemon checks the archive positions, table groups and search files, gives the index a fresh cursor identity, and uses the ordinary catch-up loop to take in archive commits that arrived after the snapshot. It syncs before selecting the index. Capture spools continue across the handoff.

A failure before selection leaves the previous index selected. It does not undo archive format changes. Once selection succeeds, later starts of the new release use that selection. A reader that already pinned the previous files keeps them until it finishes. New requests resume when the new daemon starts listening.

**Unused index files.** Every `generation-…` directory in `index/` other than the selected one, and the files of an index that is no longer selected, are deleted by the serving loop, not while the daemon opens (an unfinished replacement, marked by a file named `unfinished`, is kept and gone on with): from its first turn after it starts serving, and again after a rebuild or a prepared selection, each turn until no reader holds them. A generation placed in `index/` is therefore deleted by the next daemon that starts without `--prepared-index` naming it; one set aside for a rollback is moved out of `index/` before that start.

### Moving to a new layout

Compare the versions first. `share/polylogue/formats.json` in the Nix package names the version of each archive file that a release opens ([how the stored layout changes](archive.md#how-the-stored-layout-changes)). An archive file at an earlier version of the same layout gains the steps it lacks when it is opened. The numbering of the stored layout started again at version 1 on 28 December 2026, so an archive written by a build from before then is in another layout and is refused. Rebuilding a derived index does not change an archive's layout.

For an archive in another layout, preserve the source and its reader. A move by fresh capture requires an inventory of the old archive, including historical material no longer present at source.

1. Stop the old daemon. Keep its archive and the build that reads it available for validation and rollback.
2. Inventory source files and all stored revisions, authored records, attachments and paid outputs. Use the old reader to export whole originals in each tool's layout ([capture](capture.md#earlier-stores)) and export authored records with their identities and evidence. Keep the original archive available for anything without a lossless transfer.
3. Start the new build on a new home. It captures every source root from the start, newest first.
4. Import the written-out files and the bundles with `polylogue import`.
5. Compare actual readback, original bytes and revisions, source coverage, authored records and paid vectors with the inventory. Resolve any gaps and verify independent recovery before retiring the old archive.

Previous query runs remain readable in the old archive. The new archive records every query run it executes.

### Trying a new archive first

`polylogue hold-writes`, run before the new archive's daemon starts, has it hold authored writes, so that going back to the old archive loses nothing written since. The daemon then captures every source, builds the index, answers every client, records queries and imports packs with the authored records they carry. It refuses each new note, judgment, setting, request, message and session start with `authored_writes_held` before the request has any effect. It does nothing of its own that writes authored records, reaches a session or buys embeddings: notices, pending messages, context for session hooks and markers in captured text wait. `status` says that writes are held.

The hold is kept over restarts. `polylogue accept-writes`, which only the operator may run, ends it while the daemon runs: waiting markers are applied, pending messages are taken up and notices begin. An archive that has accepted authored writes cannot be held again.

## Backup and restore

- **Backup is the deployment's filesystem backup of `archive/`.** Polylogue has no command for it and keeps its files consistent at every commit. A [pack](archive.md#packs) carries the same evidence in one file, to move it into another archive or keep it apart from this layout. A correct backup takes the whole `archive/` directory together: `archive.json`, the four databases and `segments/`. `index/` and `scratch/` are left out, since the index is rebuilt from the archive.
  - An atomic snapshot of the archive directory is consistent.
  - A file copy needs a stopped daemon, with each database's `-wal` file included when present: an archive file's WAL can hold committed rows after a clean stop. A copy taken while the daemon writes is not supported: a commit between copying the databases and copying the segments leaves the copied segment past the length `inputs.db` names, and the open refuses that copy.
- **Polylogue provides** the paths and sizes in `status`, and `status --verify` to check a restored copy ([operations.md#checking-every-stored-byte](operations.md#checking-every-stored-byte)).
- **One archive file put back alone** opens at its own version and gains the steps it lacks, as the whole archive does.
- **Restore** is putting `archive/` back and starting the daemon. Each file opens as at any start; an uncommitted segment tail is cut; an index behind the archive catches up, and one ahead of it is set aside and rebuilt; a home that holds segments but no `archive.json` is refused as damaged, not started over. There is no restore command.
- **A restore drill** uses a writable scratch copy of the backup, a private runtime directory and no live source, network or client access. Save the snapshot's input and revision totals, authored counts by kind and paid output inventory for comparison. With `--archive` naming that copy on each command, start `polylogue daemon --no-sources`. Wait until `polylogue status --details` reports the store, then run `polylogue status --verify --deadline none`. Check that verification reports no problems, every blob and byte was checked, and the inventories match the snapshot. Stop the scratch daemon cleanly before retiring the copy.
- **Index reconstruction** can proceed during the drill. Archive verification does not require a caught-up index. To measure reconstruction, keep the daemon running until parsing, search and summaries finish and check actual reads. Report verification I/O separately when timing catch-up.
- **Primary mode** (not built): back up the local archive files, held bytes and paid vectors together as described in [primary mode](primary-mode.md#local-state). Sinex backs up what it has received. Its confirmed stream can restore shipped rows, while unshipped writes and paid vectors need the local backup.
