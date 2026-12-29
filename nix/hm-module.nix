# The default archive uses the native client and the ordinary XDG config.
{ packageFor }:
{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfg = config.services.polylogue;
  systemdUtils = import (pkgs.path + "/nixos/lib/utils.nix") { inherit config lib pkgs; };
  deployment = import ./lib/deployment.nix { inherit lib pkgs packageFor; };
  settings = import ./lib/settings.nix { inherit lib pkgs; };
  selected = deployment.defaultArchive cfg;
  hasDefault = selected != null && builtins.hasAttr selected cfg.archives;
  program = lib.getExe cfg.package;
  configDir =
    name: archive: if name == selected then "polylogue" else "polylogue/archives/${archive.command}";
  configArgs =
    name: archive:
    lib.optionals (name != selected) [
      "--config"
      "${config.xdg.configHome}/${configDir name archive}/polylogue.toml"
    ];
  commands = lib.mapAttrs (
    name: archive:
    deployment.command {
      name = archive.command;
      inherit program;
      arguments = configArgs name archive;
    }
  ) cfg.archives;
  aliasNames = lib.optionals hasDefault (lib.remove "polylogue" deployment.aliasNames);
  # Every name a person types: each archive's command and the default's aliases.
  commandNames =
    map (archive: archive.command) (builtins.attrValues cfg.archives)
    ++ lib.optionals hasDefault deployment.aliasNames;
  # The calling process's startup needs a named zone; the build has none.
  generated =
    name: command:
    pkgs.runCommand name { nativeBuildInputs = [ pkgs.jq ]; } ''
      export HOME="$TMPDIR/home" TZ=UTC XDG_RUNTIME_DIR="$TMPDIR/runtime"
      mkdir -p "$HOME" "$XDG_RUNTIME_DIR"
      ${command}
    '';
  completions = generated "polylogue-completions" ''
    mkdir -p "$out/share/zsh/site-functions" "$out/share/bash-completion/completions" \
      "$out/share/fish/vendor_conf.d"
    for name in ${lib.escapeShellArgs commandNames}; do
      ${lib.escapeShellArg program} install zsh --dry-run --program "$name" > "$out/share/zsh/site-functions/_$name"
      ${lib.escapeShellArg program} install bash --dry-run --program "$name" > "$out/share/bash-completion/completions/$name"
      ${lib.escapeShellArg program} install fish --dry-run --program "$name" > "$out/share/fish/vendor_conf.d/$name.fish"
    done
  '';
  # What `install HARNESS` would write into an empty home, with paths
  # relative to the home: the declaration a host that manages these files
  # includes instead of running the installer.
  harnessFragments = lib.genAttrs deployment.harnessNames (
    harness:
    generated "polylogue-${harness}-fragment.json" ''
      ${lib.escapeShellArg program} --json install ${harness} ${
        lib.optionalString (builtins.hasAttr harness cfg.harnessVersions) (
          "--harness-version " + lib.escapeShellArg cfg.harnessVersions.${harness}
        )
      } --dry-run \
        | jq --arg home "$HOME/" '[.files[] | .path |= ltrimstr($home)]' > "$out"
    ''
  );
  skill = generated "SKILL.md" ''
    jq -j '.[] | select(.role == "skill") | .content' ${harnessFragments.claude-code} > "$out"
  '';
  credentialLauncher = pkgs.writeShellScript "polylogue-voyage" ''
    key_file=${lib.escapeShellArg cfg.voyageApiKeyFile}
    if [[ -r "$key_file" ]]; then
      export VOYAGE_API_KEY="$(<"$key_file")"
    fi
    exec "$@"
  '';
in
{
  options.services.polylogue = deployment.options // {
    harnesses = lib.mkOption {
      type = lib.types.listOf (lib.types.enum deployment.installedHarnesses);
      default = [ ];
      description = ''
        Harnesses wired to the default archive at activation by `polylogue install HARNESS`:
        its hooks, MCP server and skill. Removing a harness from the list removes nothing;
        `polylogue install HARNESS --remove` is the explicit act. Hermes's configuration is
        merged by its owner from harnessFragments.hermes.
      '';
    };
    commands = lib.mkOption {
      type = lib.types.attrsOf lib.types.package;
      readOnly = true;
      default = commands;
      defaultText = lib.literalMD "one compiled command per archive";
      description = "Each archive's command: one compiled exec of the package's binary with the archive's configuration.";
    };
    harnessVersions = lib.mkOption {
      type = lib.types.attrsOf (lib.types.strMatching "[0-9]+([.][0-9]+)+");
      default = { };
      example = {
        codex = "0.179.0";
        claude-code = "2.1.355";
      };
      description = "Minimum installed versions for version-gated hook events in harnessFragments.";
    };
    harnessFragments = lib.mkOption {
      type = lib.types.attrsOf lib.types.package;
      readOnly = true;
      default = harnessFragments;
      defaultText = lib.literalMD "`polylogue install HARNESS --dry-run` per harness";
      description = ''
        Per harness, the files `polylogue install HARNESS --dry-run` prints for an empty home, as
        a JSON list of `path` (relative to the home), `role` and `content`. A host that manages the
        harness's files includes these bytes rather than writing its own. Version-gated hook events
        are included for the versions declared in harnessVersions.
      '';
    };
    skill = lib.mkOption {
      type = lib.types.package;
      readOnly = true;
      default = skill;
      defaultText = lib.literalMD "the skill file `install` writes";
      description = "The agent skill file (SKILL.md), whose body is `polylogue help --all`.";
    };
    voyageApiKeyFile = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching "/.*");
      default = null;
      description = "Optional runtime path to the raw Voyage API key, read only when starting the default archive's daemon.";
    };
    browser = {
      enable = lib.mkEnableOption "the Polylogue browser extension";
      package = lib.mkOption {
        type = lib.types.package;
        default = (packageFor pkgs.stdenv.hostPlatform.system).polylogue-extension;
        defaultText = lib.literalExpression "self.packages.<system>.polylogue-extension";
        description = "Extension package from the same build as the application.";
      };
      userDataDirectories = lib.mkOption {
        type = lib.types.listOf (lib.types.strMatching "/.*");
        default = [ "${config.xdg.configHome}/google-chrome" ];
        defaultText = lib.literalExpression ''[ "''${config.xdg.configHome}/google-chrome" ]'';
        description = "Absolute Chrome user-data directories in the home. Each receives the native messaging manifest.";
      };
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = deployment.assertions cfg ++ [
      {
        assertion = !hasDefault || cfg.archives.${selected}.sinex == null;
        message = "Home Manager's default Polylogue archive discovers sinex.toml in the archive directory. Omit archives.${toString selected}.sinex.";
      }
    ];

    home.packages = [
      cfg.package
      completions
    ]
    ++ builtins.attrValues commands
    ++ lib.optional hasDefault (
      deployment.aliases {
        inherit program;
        names = aliasNames;
      }
    );

    home.activation.polylogueHarnesses = lib.mkIf (hasDefault && cfg.harnesses != [ ]) (
      lib.hm.dag.entryAfter [ "writeBoundary" ] (
        lib.concatMapStrings (harness: ''
          run ${lib.escapeShellArg program} install ${harness}
        '') cfg.harnesses
      )
    );

    xdg.configFile = lib.mergeAttrsList (
      lib.mapAttrsToList (
        name: archive:
        let
          files = settings.configFiles (
            archive
            // lib.optionalAttrs (name != selected) {
              stateHome = "${config.xdg.stateHome}/polylogue-archives/${archive.command}";
            }
          );
        in
        lib.mapAttrs' (
          file: source: lib.nameValuePair "${configDir name archive}/${file}.toml" { inherit source; }
        ) files
      ) cfg.archives
    );

    # Each command's completion; `polylogue` last, so Alt-p opens its picker.
    programs.zsh.initContent = lib.mkIf config.programs.zsh.enable (
      lib.mkAfter (
        lib.concatMapStrings (name: ''
          source ${completions}/share/zsh/site-functions/_${name}
        '') (lib.remove "polylogue" commandNames ++ lib.optional hasDefault "polylogue")
      )
    );

    home.file = lib.mkIf (cfg.browser.enable && hasDefault) (
      let
        manifest = deployment.browserHostManifest {
          extension = cfg.browser.package;
          inherit program;
        };
      in
      lib.genAttrs
        (map (
          directory: "${directory}/NativeMessagingHosts/com.polylogue.browser_capture.json"
        ) cfg.browser.userDataDirectories)
        (_: {
          source = manifest;
        })
    );
    xdg.dataFile."polylogue/extension" = lib.mkIf (cfg.browser.enable && hasDefault) {
      # Chrome records the resolved directory on install. Keep the
      # directory itself stable and link the files into it.
      recursive = true;
      source = "${cfg.browser.package}/share/polylogue/extension";
    };

    systemd.user.services = lib.mapAttrs' (
      name: archive:
      lib.nameValuePair archive.command {
        Unit = deployment.unitConfig // {
          Description = "Polylogue archive ${archive.command}";
        };
        Service = deployment.serviceConfig cfg // {
          ExecStart = systemdUtils.escapeSystemdExecArgs (
            lib.optional (name == selected && cfg.voyageApiKeyFile != null) credentialLauncher
            ++ [ program ]
            ++ configArgs name archive
            ++ deployment.daemonArguments archive
          );
          Environment = lib.optional (name == selected) "POLYLOGUE_MCP_SOCKET=%t/polylogue-mcp.sock";
        };
        Install.WantedBy = lib.optional cfg.autoStart "default.target";
      }
    ) cfg.archives;
  };
}
