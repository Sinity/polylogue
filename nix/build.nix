{
  pkgs,
  crane,
  toolchain,
  source,
  revision,
}:
let
  lib = pkgs.lib;
  craneLib = (crane.mkLib pkgs).overrideToolchain toolchain;
  workspace = (builtins.fromTOML (builtins.readFile ../Cargo.toml)).workspace.package;
  common = {
    src = source;
    pname = "polylogue";
    version = workspace.version;
    CARGO_PROFILE = "release";
    # Retain line tables through the final link so the package can split them
    # out. Apply the same profile to the reusable compiler artifacts.
    CARGO_PROFILE_RELEASE_DEBUG = "line-tables-only";
    CARGO_PROFILE_RELEASE_STRIP = "none";
    nativeBuildInputs = [ pkgs.pkg-config ];
    buildInputs = [ pkgs.zstd ];
    strictDeps = true;
  };
  # The dependency build compiles exactly the graph the package consumes
  # (its package, features and profile, no test targets), so a change to
  # Polylogue's own source recompiles only workspace crates.
  packageArgs = "--locked -p polylogue";
  packageArtifacts = craneLib.buildDepsOnly (
    common
    // {
      src = craneLib.cleanCargoSource source;
      cargoExtraArgs = packageArgs;
      # The package consumes codegen artifacts, not cargo-check metadata.
      buildPhaseCargoCommand = "cargoWithProfile build ${packageArgs}";
      doCheck = false;
    }
  );
  # The binary runs the git it finds on PATH. The system-service wrapper
  # provides a fallback (lib/settings.nix).
  polylogue = craneLib.buildPackage (
    common
    // {
      # Build identity belongs to the application, not the dependency cache.
      POLYLOGUE_REVISION = revision;
      cargoArtifacts = packageArtifacts;
      cargoExtraArgs = packageArgs;
      cargoBuildCommand = "cargoWithProfile rustc";
      cargoBuildExtraArgs = "--bin polylogue -- -C link-arg=-Wl,--build-id=sha1";
      separateDebugInfo = true;
      # The standard strip hook can run before the debug output is extracted.
      # Strip the runtime only after the fixup hooks have populated that output.
      dontStrip = true;
      postFixup = ''
        "$STRIP" --strip-all "$out/bin/polylogue"
      '';
      doCheck = false;
      doInstallCargoArtifacts = false;
      meta.mainProgram = "polylogue";
    }
  );
  extensionVersion = (builtins.fromJSON (builtins.readFile ../extension/package.json)).version;
  extension =
    pkgs.runCommand "polylogue-extension-${extensionVersion}"
      {
        nativeBuildInputs = [
          pkgs.nodejs_22
          pkgs.zip
          pkgs.unzip
          pkgs.jq
        ];
      }
      ''
        node ${../extension}/scripts/validate-manifest.mjs
        node ${../extension}/scripts/build.mjs --revision ${lib.escapeShellArg revision} --out "$out"
        mkdir -p "$out/share/polylogue/extension"
        chrome=$(jq -r '.artifacts.chrome' "$out/build-manifest.json")
        unzip -q "$out/$chrome" -d "$out/share/polylogue/extension"
        jq -er '.chrome_extension_id' "$out/build-manifest.json" > "$out/share/polylogue/extension-id"
      '';
  checks = {
    settings = import ./checks/settings.nix { inherit pkgs; };
    inherit polylogue;
    fmt = craneLib.cargoFmt {
      inherit (common) src pname version;
      cargoExtraArgs = "--all";
    };
    inherit extension;
    nix-fmt =
      pkgs.runCommand "polylogue-nix-format"
        {
          nativeBuildInputs = [ pkgs.nixfmt ];
        }
        ''
          find ${
            lib.fileset.toSource {
              root = ../.;
              fileset = lib.fileset.fileFilter (file: file.hasExt "nix") ../.;
            }
          } -name '*.nix' -print0 | xargs -0 -r nixfmt --check
          touch "$out"
        '';
    behavior = import ./checks/behavior.nix { inherit pkgs polylogue revision; };
  };
in
{
  packages = {
    inherit polylogue;
    polylogue-dependencies = packageArtifacts;
    polylogue-extension = extension;
    default = polylogue;
  };
  inherit checks;
}
