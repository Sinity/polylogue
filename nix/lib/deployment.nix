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
      options.readSources = mkOption {
        type = types.bool;
        default = true;
        description = "Read session sources. Disable to serve the archive's data without capturing (the daemon runs with --no-sources).";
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
  harnessNames = [
    "claude-code"
    "codex"
    "gemini-cli"
    "hermes"
  ];
in
{
  inherit defaultArchive aliasNames harnessNames;
  # Hermes's config.yaml is its owner's to merge; install refuses to edit it.
  installedHarnesses = lib.remove "hermes" harnessNames;
  options = {
    enable = lib.mkEnableOption "Polylogue archives";
    package = mkOption {
      type = types.package;
      default = (packageFor pkgs.stdenv.hostPlatform.system).polylogue;
      defaultText = lib.literalExpression "self.packages.<system>.polylogue";
      description = "Application package shared by the daemon and its clients.";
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
      default = 20;
      description = "Relative CPU weight. Interactive work normally has weight 100.";
    };
    ioWeight = mkOption {
      type = types.ints.between 1 10000;
      default = 20;
      description = "Relative I/O weight. No memory limit is imposed.";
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
    RestartSec = "1s";
    RestartSteps = 6;
    RestartMaxDelaySec = "2min";
    # 78: the archive's format is refused; 74: the disk failed a sync of the
    # register, and writing stays stopped until the machine reboots.
    RestartPreventExitStatus = "74 78";
    # A clean stop drains queued writes before the daemon exits.
    TimeoutStopSec = "15min";
    # Runs after every end of the daemon. OnFailure= would miss the ends the
    # service manager restarts, which never enter the failed state.
    ExecStopPost = "-${failureNotice} %n";
    # A stop or restart signals the daemon only: the `polylogue host`
    # processes of hosted sessions, and headless resumed runs, keep their
    # agents running, and the next daemon reattaches to them.
    KillMode = "process";
    CPUWeight = cfg.cpuWeight;
    IOWeight = cfg.ioWeight;
    IOSchedulingClass = "idle";
  };
  # Restarts never stop: with Restart=always and backoff, a start limit
  # would leave the archive down after a burst of clean exits.
  unitConfig = {
    StartLimitIntervalSec = 0;
  };
  daemonArguments = archive: [ "daemon" ] ++ lib.optional (!archive.readSources) "--no-sources";
  wrapper = settings.wrapper;
  # One compiled exec of the package's binary: hooks start the archive
  # command twice per tool call, so it carries no shell.
  command =
    {
      name,
      program,
      arguments ? [ ],
    }:
    pkgs.runCommand name { nativeBuildInputs = [ pkgs.makeBinaryWrapper ]; } ''
      makeBinaryWrapper ${lib.escapeShellArg program} "$out/bin/${name}" --inherit-argv0 ${
        lib.concatMapStringsSep " " (flag: "--add-flag ${lib.escapeShellArg flag}") arguments
      }
    '';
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
    { program, names }:
    pkgs.runCommand "polylogue-default-commands" { } ''
      mkdir -p "$out/bin"
      ${lib.concatMapStringsSep "\n" (name: ''
        ln -s ${lib.escapeShellArg program} "$out/bin/${name}"
      '') names}
    '';
}
