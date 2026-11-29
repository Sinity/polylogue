# Shared module interface and archive wrapper construction.
{
  lib,
  pkgs,
  packageFor,
}:
let
  inherit (lib) mkOption types;
  settings = import ./settings.nix { inherit lib pkgs; };
  commandName = types.strMatching "[A-Za-z0-9][A-Za-z0-9._+-]*";
  # A system unit runs it as User=, whose session bus is resolved here.
  failureNotice = pkgs.writeShellScript "polylogue-failure-notice" ''
    [ "''${SERVICE_RESULT:-success}" = success ] && exit 0
    export DBUS_SESSION_BUS_ADDRESS="''${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$(${pkgs.coreutils}/bin/id -u)/bus}"
    exec ${lib.getExe pkgs.libnotify} --urgency=critical 'Polylogue stopped' \
      "Service $1 ended: $SERVICE_RESULT ($EXIT_CODE $EXIT_STATUS); inspect its journal."
  '';
  archiveType = types.submodule (
    { name, ... }: {
      imports = settings.archiveType.getSubModules;
      options.command = mkOption {
        type = commandName;
        default = "polylogue-${name}";
        description = "Installed command for this archive. Use a unique shell command name.";
      };
    }
  );
  defaultArchive =
    cfg:
    if cfg.defaultArchive != null then
      cfg.defaultArchive
    else if builtins.length (builtins.attrNames cfg.archives) == 1 then
      builtins.head (builtins.attrNames cfg.archives)
    else
      null;
  aliasNames = [
    "polylogue"
    "plg"
    "plog"
  ];
in
{
  inherit defaultArchive;
  options = {
    enable = lib.mkEnableOption "Polylogue archives";
    package = mkOption {
      type = types.package;
      default = (packageFor pkgs.stdenv.hostPlatform.system).polylogue;
      defaultText = lib.literalExpression "self.packages.<system>.polylogue";
      description = "Application package shared by the daemon and every client wrapper.";
    };
    archives = mkOption {
      type = types.attrsOf archiveType;
      default = { };
      description = "Named archives. Each archive runs as a separate service.";
    };
    defaultArchive = mkOption {
      type = types.nullOr types.str;
      default = null;
      description = "Archive used by polylogue, plg and plog. The only archive is selected automatically.";
    };
    autoStart = mkOption {
      type = types.bool;
      default = true;
      description = "Start archive services with the session or system.";
    };
    watchdogSec = mkOption {
      type = types.ints.positive;
      default = 30;
      description = "Service watchdog interval in seconds.";
    };
    cpuWeight = mkOption {
      type = types.ints.between 1 10000;
      default = 100;
      description = "Relative CPU weight. Interactive work normally has weight 100; the daemon answers requests and catches up on equal terms unless this is lowered.";
    };
    ioWeight = mkOption {
      type = types.ints.between 1 10000;
      default = 100;
      description = "Relative I/O weight, on equal terms with interactive work (100) unless changed. No memory limit is imposed.";
    };
  };
  assertions =
    cfg:
    let
      names = map (archive: archive.command) (builtins.attrValues cfg.archives);
      selected = defaultArchive cfg;
    in
    [
      {
        assertion = cfg.archives != { };
        message = "Polylogue needs at least one declared archive.";
      }
      {
        assertion = selected != null && builtins.hasAttr selected cfg.archives;
        message = "Select services.polylogue.defaultArchive when declaring several archives.";
      }
      {
        assertion =
          builtins.length names == builtins.length (lib.unique names)
          && !builtins.any (name: builtins.elem name aliasNames) names;
        message = "Polylogue archive commands must be unique and distinct from polylogue, plg and plog.";
      }
    ];
  serviceConfig = cfg: {
    Type = "notify";
    NotifyAccess = "main";
    WatchdogSec = cfg.watchdogSec;
    # A clean exit nobody asked for (an out-of-memory responder's SIGTERM)
    # restarts too; a stop asked of the service manager never does.
    Restart = "always";
    RestartSec = "5s";
    RestartSteps = 5;
    RestartMaxDelaySec = "5min";
    # 78: the archive's format is refused; 74: the disk failed a sync of the
    # register, and writing stays stopped until the machine reboots.
    RestartPreventExitStatus = "74 78";
    # Runs after every end of the daemon. OnFailure= would miss the ends the
    # service manager restarts, which never enter the failed state.
    ExecStopPost = "-${failureNotice} %n";
    # A stop or restart signals the daemon only: the `polylogue host`
    # processes of hosted sessions, and headless resumed runs, keep their
    # agents running, and the next daemon reattaches to them.
    KillMode = "process";
    CPUWeight = cfg.cpuWeight;
    IOWeight = cfg.ioWeight;
  };
  wrapper = settings.wrapper;
  browserHostManifest =
    {
      extension,
      program,
    }:
    pkgs.runCommand "com.polylogue.browser_capture.json" { nativeBuildInputs = [ pkgs.jq ]; } ''
      id=$(cat ${extension}/share/polylogue/extension-id)
      jq --arg path ${lib.escapeShellArg program} \
        --arg id "$id" \
        '. + {path: $path, allowed_origins: ["chrome-extension://" + $id + "/"]}' \
        ${../../extension/native-host.json} > "$out"
    '';
  aliases =
    {
      cfg,
      selected,
      wrappers,
    }:
    pkgs.runCommand "polylogue-default-commands" { } ''
      mkdir -p "$out/bin"
      ${lib.concatMapStringsSep "\n" (name: ''
        ln -s ${lib.escapeShellArg "${wrappers.${selected}}/bin/${cfg.archives.${selected}.command}"} "$out/bin/${name}"
      '') aliasNames}
    '';
}
