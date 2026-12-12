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
  additionalCommands = lib.mapAttrsToList (
    name: archive:
    pkgs.writeShellScriptBin archive.command ''
      exec -a "$0" ${lib.escapeShellArgs ([ program ] ++ configArgs name archive)} "$@"
    ''
  ) (removeAttrs cfg.archives (lib.optional hasDefault selected));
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
    readSources = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Read session sources. Disable to serve existing data without capturing from sources.";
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
    ]
    ++ additionalCommands
    ++ lib.optional hasDefault (
      deployment.aliases {
        inherit program;
        names = [ cfg.archives.${selected}.command ] ++ lib.remove "polylogue" deployment.aliasNames;
      }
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

    programs.zsh.initContent = lib.mkIf config.programs.zsh.enable (
      lib.mkAfter ''
        source <(${lib.escapeShellArg program} install zsh --dry-run --program polylogue)
      ''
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
        Unit.Description = "Polylogue archive ${archive.command}";
        Service = deployment.serviceConfig cfg // {
          ExecStart = systemdUtils.escapeSystemdExecArgs (
            lib.optional (name == selected && cfg.voyageApiKeyFile != null) credentialLauncher
            ++ [ program ]
            ++ configArgs name archive
            ++ [ "daemon" ]
            ++ lib.optional (!cfg.readSources) "--no-sources"
          );
          Environment = lib.optional (name == selected) "POLYLOGUE_MCP_SOCKET=%t/polylogue-mcp.sock";
        };
        Install.WantedBy = lib.optional cfg.autoStart "default.target";
      }
    ) cfg.archives;
  };
}
