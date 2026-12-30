# Both deployment modules use the startup boundary's three file schemas.
{ lib, pkgs }:
let
  inherit (lib) mkOption types;
  absolutePath = types.strMatching "/.*";
  nullableOption =
    type: description:
    mkOption {
      type = types.nullOr type;
      default = null;
      inherit description;
    };
  commandType = types.submodule {
    options = {
      program = mkOption {
        type = absolutePath;
        description = "Executable path. Arguments are passed separately.";
      };
      arguments = nullableOption (types.listOf types.str) "Arguments passed to the executable.";
    };
  };
  deploymentType = types.submodule {
    options = {
      http = mkOption {
        default = { };
        type = types.submodule {
          options = {
            listen = nullableOption types.str "HTTP socket address, or off for no web reader.";
            auth_token_file = nullableOption absolutePath "File containing the HTTP bearer token.";
            tls_cert = nullableOption absolutePath "PEM certificate chain the HTTP listener serves TLS with; set with tls_key. A non-loopback listen address needs both and the token file.";
            tls_key = nullableOption absolutePath "PEM private key of tls_cert.";
          };
        };
      };
      cloud = nullableOption (types.submodule {
        options = {
          sessions = nullableOption absolutePath "Directory with the hosted-session/1 files of the program that launches cloud sessions. It must exist. Omit for cloud/sessions in Polylogue's state directory.";
          snapshots = nullableOption absolutePath "Directory with the providers' records of cloud sessions which that program retrieved. It must exist. Omit for cloud/snapshots in Polylogue's state directory.";
        };
      }) "Where another program delivers what it retrieved of cloud sessions.";
      day = nullableOption (types.submodule {
        options = {
          zone = nullableOption types.str "Named time zone for a standalone archive. Omit for the host's zone.";
          start = nullableOption types.str "Logical day start as HH:MM:SS. Omit for 04:00:00.";
        };
      }) "Standalone logical day. Primary mode obtains its day from Sinex.";
    };
  };
  sinexType = types.submodule {
    options = {
      mode = mkOption {
        type = types.enum [
          "standalone"
          "primary"
        ];
        description = "Archive storage mode. Primary mode is not built in this version: Polylogue refuses to start with it.";
      };
    };
  };
  noticesType = types.submodule {
    options = {
      outlets = mkOption {
        default = { };
        type = types.submodule {
          options = {
            away_command = nullableOption commandType "Command that receives each notice the route function sends away, as JSON on standard input.";
            open_command = nullableOption commandType "Command that opens a reference the operator opened from a notification: the reference is its last argument, the activation token is in XDG_ACTIVATION_TOKEN.";
            deadline_ms = nullableOption types.ints.positive "Notification delivery deadline in milliseconds.";
            values = mkOption {
              default = { };
              type = types.attrsOf (
                types.submodule {
                  options.kind = mkOption {
                    type = types.enum [ "file" ];
                    default = "file";
                  };
                  options.path = mkOption {
                    type = absolutePath;
                    description = "File the named notice outlet may update.";
                  };
                }
              );
              description = "Named value outlets available to authored rules.";
            };
            actions = mkOption {
              default = { };
              type = types.attrsOf commandType;
              description = "Named action commands available to authored rules.";
            };
          };
        };
      };
    };
  };
  omitDefaults =
    value:
    if builtins.isAttrs value then
      lib.filterAttrs (_: item: item != null && item != { }) (lib.mapAttrs (_: omitDefaults) value)
    else
      value;
  render =
    archive:
    assert lib.assertMsg (
      archive.sinex == null || archive.sinex.mode != "primary" || archive.settings.day == null
    ) "Primary Polylogue archives obtain their logical day from Sinex; omit settings.day.";
    omitDefaults (
      {
        polylogue =
          archive.settings
          // {
            archive = archive.path;
          }
          # An additional archive has its own spools and collector state.
          // lib.optionalAttrs ((archive.stateHome or null) != null) {
            state_home = archive.stateHome;
          };
        notices = archive.notices;
      }
      // lib.optionalAttrs (archive.sinex != null) { sinex = archive.sinex; }
    );
  configFiles =
    archive: lib.mapAttrs (name: (pkgs.formats.toml { }).generate "${name}.toml") (render archive);
  configDirectory =
    archive:
    pkgs.linkFarm "polylogue-config" (
      lib.mapAttrsToList (name: path: {
        name = "polylogue/${name}.toml";
        inherit path;
      }) (configFiles archive)
    );
in
{
  inherit render configFiles configDirectory;
  archiveType = types.submodule {
    options = {
      path = mkOption {
        type = absolutePath;
        description = "Absolute archive directory.";
      };
      settings = mkOption {
        type = deploymentType;
        default = { };
        description = "Deployment values accepted by polylogue.toml.";
      };
      sinex = nullableOption sinexType ''
        Mode for a deployment with an explicit config file. Home Manager's default archive
        discovers its mode file in the archive directory. Omit for standalone storage.
      '';
      notices = mkOption {
        type = noticesType;
        default = { };
        description = "Notice delivery outlets. Attention preferences remain authored settings.";
      };
    };
  };
  # The installed name is stable across configuration changes. Services use
  # that profile path and put only the application in their restart trigger.
  # Each archive's spools and collector state are its own: the default
  # archive's polylogue.toml names stateHome itself, where an installation
  # has always kept them, and each additional archive's names
  # stateHome/polylogue-archives/COMMAND. A caller's `--state-home`, after
  # the wrapper's arguments, overrides it (docs/installing.md, several
  # archives on one machine).
  wrapper =
    {
      name,
      package,
      archive,
      home,
      configHome,
      dataHome,
      stateHome,
      # The default archive keeps stateHome; additional archives take their own.
      default,
      cacheHome,
      runtimeDir,
    }:
    pkgs.runCommand name { nativeBuildInputs = [ pkgs.makeBinaryWrapper ]; } ''
      # Repository identity and commit capture run git. The caller's git
      # comes first; a service's minimal PATH falls back to this one.
      makeBinaryWrapper ${lib.getExe package} "$out/bin/${name}" --inherit-argv0 \
        --set HOME ${lib.escapeShellArg home} \
        --set XDG_CONFIG_HOME ${lib.escapeShellArg configHome} \
        --set XDG_DATA_HOME ${lib.escapeShellArg dataHome} \
        --set XDG_CACHE_HOME ${lib.escapeShellArg cacheHome} \
        --set XDG_RUNTIME_DIR ${lib.escapeShellArg runtimeDir} \
        --suffix PATH : ${lib.getBin pkgs.gitMinimal}/bin \
        ${lib.concatMapStringsSep " " (flag: "--add-flag ${lib.escapeShellArg flag}") [
          "--archive"
          archive.path
          "--config"
          "${
            configDirectory (
              archive
              // {
                stateHome = if default then stateHome else "${stateHome}/polylogue-archives/${name}";
              }
            )
          }/polylogue/polylogue.toml"
        ]}
    '';
}
