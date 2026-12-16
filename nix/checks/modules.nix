{
  pkgs,
  nixpkgs,
  homeManager,
  homeModules,
  nixosModules,
  polylogue-extension,
}:
let
  inherit (pkgs) lib;
  # Stands in for the package: it echoes how it was called, previews one
  # harness file and its skill under the caller's home, and prints a manual.
  app = pkgs.writeShellScriptBin "polylogue" ''
    case "$*" in
      "--json install "*" --dry-run")
        printf '{"dry_run":true,"files":[{"path":"%s/.%s/settings.json","role":"hooks","content":"fixture hooks for %s\\n"},{"path":"%s/.%s/skills/polylogue/SKILL.md","role":"skill","content":"---\\nname: polylogue\\n---\\n\\nfixture manual\\n"}]}\n' \
          "$HOME" "$3" "$3" "$HOME" "$3"
        exit ;;
      "help --all") printf 'fixture manual\n'; exit ;;
      install*) printf '%s\n' "$*"; exit ;;
    esac
    printf '%s\n' "$HOME" "$XDG_CONFIG_HOME" "$XDG_RUNTIME_DIR" "$POLYLOGUE_MCP_SOCKET" "$@"
    if [[ ''${VOYAGE_API_KEY:-} == synthetic-key ]]; then printf 'fixture key received\n'; fi
  '';
  otherApp = pkgs.writeShellScriptBin "polylogue" "exit 1";
  archives = {
    first.path = "/home/alice/first archive";
    second.path = "/home/alice/second";
  };
  home =
    extra:
    homeManager.lib.homeManagerConfiguration {
      inherit pkgs;
      modules = [
        homeModules.polylogue
        {
          home = {
            username = "alice";
            homeDirectory = "/home/alice";
            stateVersion = "26.05";
          };
          services.polylogue = {
            enable = true;
            package = app;
            defaultArchive = "first";
            inherit archives;
          };
        }
        extra
      ];
    };
  system =
    extra:
    nixpkgs.lib.nixosSystem {
      system = pkgs.stdenv.hostPlatform.system;
      modules = [
        nixosModules.polylogue
        {
          system.stateVersion = "26.05";
          users.users.alice = {
            isNormalUser = true;
            uid = 1000;
          };
          services.polylogue = {
            enable = true;
            package = app;
            user = "alice";
            defaultArchive = "first";
            inherit archives;
          };
        }
        extra
      ];
    };
  homeBase = (home { }).config;
  homeSetting =
    (home {
      services.polylogue.archives.first.settings.http.listen = "127.0.0.1:8899";
      home.file."unrelated".text = "independent activation change";
    }).config;
  homeArchive =
    (home { services.polylogue.archives.first.path = lib.mkForce "/home/alice/moved"; }).config;
  homeBinary = (home { services.polylogue.package = lib.mkForce otherApp; }).config;
  homeSpecial = (home { xdg.configHome = "/home/alice/50% $USER"; }).config;
  homeHarnesses =
    (home {
      services.polylogue.harnesses = [
        "claude-code"
        "codex"
      ];
    }).config;
  activation = homeHarnesses.home.activation.polylogueHarnesses.data;
  harnessFragments = homeBase.services.polylogue.harnessFragments;
  systemWrapper = lib.findFirst (
    package: package.name == "polylogue-second"
  ) null systemBase.environment.systemPackages;
  manual =
    voyageApiKeyFile:
    (home {
      services.polylogue = {
        autoStart = false;
        archives.first.readSources = false;
        inherit voyageApiKeyFile;
      };
      systemd.user.services.polylogue-first = {
        Unit.X-SwitchMethod = "keep-old";
        Service = {
          MemoryLow = "6G";
          ExecCondition = "/bin/test -d /mnt/archive";
          Environment = [ "SQLITE_TMPDIR=/mnt/scratch" ];
        };
      };
    }).config;
  homeManual = manual "/nonexistent/fixture-voyage";
  homeCredential = manual (toString (pkgs.writeText "fixture-voyage" "synthetic-key\n"));
  homeMode = home { services.polylogue.archives.first.sinex.mode = "primary"; };
  browserDirectories = [
    "/home/alice/.config/browser one"
    "/home/alice/.config/browser two"
  ];
  homeBrowser =
    (home {
      services.polylogue.browser = {
        enable = true;
        userDataDirectories = browserDirectories;
      };
    }).config;
  browserManifests = map (
    directory:
    homeBrowser.home.file."${directory}/NativeMessagingHosts/com.polylogue.browser_capture.json".source
  ) browserDirectories;
  browserFiles = homeBrowser.xdg.dataFile."polylogue/extension";
  systemBase = (system { }).config;
  systemSetting =
    (system {
      services.polylogue.archives.first.settings.http.listen = "127.0.0.1:8899";
      environment.etc."unrelated".text = "independent activation change";
    }).config;
  systemArchive =
    (system { services.polylogue.archives.first.path = lib.mkForce "/home/alice/moved"; }).config;
  homeUnit = evaluated: evaluated.systemd.user.services.polylogue-first;
  secondaryUnit = evaluated: evaluated.systemd.user.services.polylogue-second;
  systemUnit = evaluated: evaluated.systemd.units."polylogue-first.service".text;
  services = homeBase.systemd.user.services;
  profile = pkgs.buildEnv {
    name = "polylogue-test-profile";
    paths = homeBase.home.packages;
  };
  unitSummary = {
    home = homeUnit homeBase;
    system = systemUnit systemBase;
    archiveServices = builtins.attrNames services;
  };
in
assert lib.assertMsg (
  builtins.attrNames services == [
    "polylogue-first"
    "polylogue-second"
  ]
) "Every configured archive must have its own user service.";
assert lib.assertMsg (
  (homeUnit homeBase).Service.Type == "notify"
  && (homeUnit homeBase).Service.WatchdogSec == 30
  && (homeUnit homeBase).Service.KillMode == "process"
  && lib.hasInfix "polylogue-failure-notice" (homeUnit homeBase).Service.ExecStopPost
) "The service must keep readiness, liveness and its failure notice.";
# unit_restarts_always_with_backoff: a clean exit nobody asked for restarts,
# quickly at first and backing off to two minutes, without a start limit.
assert lib.assertMsg
  (
    let
      unit = homeUnit homeBase;
    in
    unit.Service.Restart == "always"
    && unit.Service.RestartSec == "1s"
    && unit.Service.RestartSteps == 6
    && unit.Service.RestartMaxDelaySec == "2min"
    && unit.Service.TimeoutStopSec == "15min"
    && unit.Unit.StartLimitIntervalSec == 0
    && lib.all (line: lib.hasInfix line (systemUnit systemBase)) [
      "Restart=always"
      "RestartSec=1s"
      "RestartSteps=6"
      "RestartMaxDelaySec=2min"
      "StartLimitIntervalSec=0"
      "TimeoutStopSec=15min"
    ]
  )
  "unit_restarts_always_with_backoff: Restart=always, RestartSec=1s, RestartSteps=6, RestartMaxDelaySec=2min, no start limit.";
# schema_refusal_is_not_restarted: 78 (a refused archive format) and 74 (a
# failed sync) end the service until someone acts.
assert lib.assertMsg (
  (homeUnit homeBase).Service.RestartPreventExitStatus == "74 78"
  && lib.hasInfix "RestartPreventExitStatus=74 78" (systemUnit systemBase)
) "schema_refusal_is_not_restarted: exit 74 and 78 must be in the no-restart list.";
# harness_activation_runs_install_per_harness: the installer, once per
# listed harness, and nothing without a list.
assert lib.assertMsg
  (
    activation
    == "run ${lib.escapeShellArg "${app}/bin/polylogue"} install claude-code\nrun ${lib.escapeShellArg "${app}/bin/polylogue"} install codex\n"
    && !(homeBase.home.activation ? polylogueHarnesses)
  )
  "harness_activation_runs_install_per_harness: activation must run `install HARNESS` for each listed harness.";
assert lib.assertMsg (
  !(builtins.hasAttr "MemoryMax" (homeUnit homeBase).Service)
) "The module must not impose a memory cap.";
assert lib.assertMsg (
  homeUnit homeBase == homeUnit homeSetting
) "Home Manager config-only activation must leave unit identity unchanged.";
assert lib.assertMsg (
  homeUnit homeBase == homeUnit homeArchive
) "Changing the archive path must take effect on an explicit restart, not activation.";
assert lib.assertMsg (
  homeUnit homeBase != homeUnit homeBinary
) "A new application package must change the user unit.";
assert lib.assertMsg (
  systemUnit systemBase == systemUnit systemSetting
) "NixOS config-only activation must leave unit identity unchanged.";
assert lib.assertMsg (
  systemUnit systemBase == systemUnit systemArchive
) "NixOS archive path changes must not trigger activation restarts.";
assert lib.assertMsg (
  (homeUnit homeBase).Service.ExecStart == [ ''"${app}/bin/polylogue" "daemon"'' ]
) "The selected daemon must launch the package directly and discover the XDG configuration.";
assert lib.assertMsg (
  (secondaryUnit homeSpecial).Service.ExecStart == [
    ''"${app}/bin/polylogue" "--config" "/home/alice/50%% $$USER/polylogue/archives/polylogue-second/polylogue.toml" "daemon"''
  ]
) "Systemd must preserve literal spaces, dollars and percent signs in the named config path.";
assert lib.assertMsg (
  (homeUnit homeManual).Install.WantedBy == [ ]
  && lib.hasSuffix ''"${app}/bin/polylogue" "daemon" "--no-sources"'' (
    lib.head (homeUnit homeManual).Service.ExecStart
  )
  && (homeUnit homeManual).Unit.X-SwitchMethod == "keep-old"
  && (homeUnit homeManual).Service.ExecCondition == "/bin/test -d /mnt/archive"
  && (homeUnit homeManual).Service.MemoryLow == "6G"
  &&
    lib.sort builtins.lessThan (homeUnit homeManual).Service.Environment == [
      "POLYLOGUE_MCP_SOCKET=%t/polylogue-mcp.sock"
      "SQLITE_TMPDIR=/mnt/scratch"
    ]
  && (secondaryUnit homeManual).Service.Environment == [ ]
) "Host policy and manual source-free startup must compose with the selected service.";
assert lib.assertMsg (
  !(builtins.tryEval (builtins.seq homeMode.config.assertions true)).success
) "Home Manager must refuse a mode declaration outside the default archive.";
assert lib.assertMsg (
  browserFiles.recursive
  && toString browserFiles.source == "${polylogue-extension}/share/polylogue/extension"
) "The Home Manager link must point at the packaged unpacked extension.";
assert lib.assertMsg (
  !(homeBase.xdg.configFile ? "polylogue/notices.toml")
  && !(homeBase.xdg.configFile ? "polylogue/sinex.toml")
) "The default deployment must leave existing notice outlets and archive-local mode alone.";
pkgs.runCommand "polylogue-deployment-modules"
  {
    nativeBuildInputs = [
      pkgs.jq
      pkgs.python3
    ];
    unitSummaryJson = builtins.unsafeDiscardStringContext (builtins.toJSON unitSummary);
    primary = homeBase.xdg.configFile."polylogue/polylogue.toml".source;
    secondary = homeBase.xdg.configFile."polylogue/archives/polylogue-second/polylogue.toml".source;
    manualExec = lib.head (homeUnit homeManual).Service.ExecStart;
    credentialExec = lib.head (homeUnit homeCredential).Service.ExecStart;
    secondCommand = homeBase.services.polylogue.commands.second;
    inherit systemWrapper;
    skill = homeBase.services.polylogue.skill;
    fragments = lib.concatStringsSep " " (
      lib.mapAttrsToList (harness: fragment: "${harness}=${fragment}") harnessFragments
    );
  }
  ''
    # completion_files_exist_for_each_command_and_alias: each typed name has
    # the script `install SHELL --dry-run --program NAME` prints.
    for name in polylogue plg plog polylogue-first polylogue-second; do
      for file in "zsh/site-functions/_$name:zsh" "bash-completion/completions/$name:bash" \
        "fish/vendor_conf.d/$name.fish:fish"; do
        printf 'install %s --dry-run --program %s\n' "''${file##*:}" "$name" \
          | diff - "${profile}/share/''${file%%:*}"
      done
    done
    # harness_fragment_matches_install_dry_run: each fragment is the dry run's
    # files, with paths relative to the home they were previewed for.
    for entry in $fragments; do
      harness=''${entry%%=*}
      jq -e --arg harness "$harness" '. == [
        {path: (".\($harness)/settings.json"), role: "hooks", content: "fixture hooks for \($harness)\n"},
        {path: (".\($harness)/skills/polylogue/SKILL.md"), role: "skill", content: "---\nname: polylogue\n---\n\nfixture manual\n"}
      ]' "''${entry#*=}"
    done
    # skill_is_help_all: after its header, the skill is the manual.
    diff <(awk 'body { print } /^---$/ && ++fences == 2 { body = 1; getline }' "$skill") \
      <(${app}/bin/polylogue help --all)
    # wrapper_is_one_compiled_exec: the archive commands are executables,
    # not scripts, and pass their configuration straight to the binary.
    for wrapper in "$secondCommand/bin/polylogue-second" "$systemWrapper/bin/polylogue-second"; do
      test "$(head -c 4 "$wrapper" | od -An -c | tr -d ' ')" = '177ELF'
    done
    "$secondCommand/bin/polylogue-second" status | tail -n 3 \
      | diff - <(printf '%s\n' --config "/home/alice/.config/polylogue/archives/polylogue-second/polylogue.toml" status)
    env -i "$systemWrapper/bin/polylogue-second" status | head -n 7 | diff - <(printf '%s\n' \
      /home/alice /home/alice/.config /run/polylogue-second "" --archive /home/alice/second --config)
    for manifest in ${lib.escapeShellArgs (map toString browserManifests)}; do
      jq -e --arg path "${app}/bin/polylogue" \
        --arg id pcfmanpibdomhkfjiginenedmjjfgned \
        '.path == $path and .allowed_origins == ["chrome-extension://" + $id + "/"]' "$manifest"
    done
    python3 - "$primary" "$secondary" <<'PY'
    import sys
    import tomllib
    with open(sys.argv[1], "rb") as primary, open(sys.argv[2], "rb") as secondary:
        assert tomllib.load(primary) == {"archive": "/home/alice/first archive"}
        assert tomllib.load(secondary) == {
            "archive": "/home/alice/second",
            "state_home": "/home/alice/.local/state/polylogue-archives/polylogue-second",
        }
    PY
    export HOME=/caller XDG_CONFIG_HOME=/caller/config XDG_RUNTIME_DIR=/caller/runtime
    export POLYLOGUE_MCP_SOCKET=/caller/runtime/mcp.sock
    unset VOYAGE_API_KEY
    printf '%s\n' "$HOME" "$XDG_CONFIG_HOME" "$XDG_RUNTIME_DIR" "$POLYLOGUE_MCP_SOCKET" \
      --archive 'scratch archive' --config custom.toml mcp > expected
    for name in polylogue plg plog polylogue-first; do
      "${profile}/bin/$name" --archive 'scratch archive' --config custom.toml mcp | diff - expected
    done
    printf '%s\n' "$HOME" "$XDG_CONFIG_HOME" "$XDG_RUNTIME_DIR" "$POLYLOGUE_MCP_SOCKET" \
      daemon --no-sources > expected
    eval "$manualExec" | diff - expected
    printf 'fixture key received\n' >> expected
    eval "$credentialExec" | diff - expected
    printf '%s\n' "$unitSummaryJson" > "$out"
  ''
