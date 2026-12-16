{
  pkgs,
  crane,
  toolchain,
  source,
  revision,
}:
let
  lib = pkgs.lib;
  installGitHooks = ''
    if [ -d .githooks ] && git rev-parse --is-inside-work-tree >/dev/null 2>&1 \
      && ! git config --get core.hooksPath >/dev/null; then
      git config --local core.hooksPath .githooks
    fi
  '';
  craneLib = (crane.mkLib pkgs).overrideToolchain toolchain;
  # sccache hashes every CARGO_* variable, so a target directory chosen per
  # checkout through CARGO_TARGET_DIR would make every checkout miss the
  # others' entries; the compiler never reads it.
  sccacheRustc = pkgs.writeShellScript "sccache-rustc" ''
    # Cargo has already chosen incrementality for this particular crate.
    # Keep those units local, including when Cargo chose it by profile.
    for compiler_arg in "$@"; do
      case "$compiler_arg" in incremental=*|-Cincremental=*) exec "$@" ;; esac
    done
    # sccache rejects an inherited 1 even for rustc -vV. Match the
    # environment of a non-incremental job for its cacheable dependencies.
    if [ "''${CARGO_INCREMENTAL:-}" = 1 ]; then
      export CARGO_INCREMENTAL=0
    fi
    unset CARGO_TARGET_DIR
    exec "''${SCCACHE_CLIENT:-${lib.getExe pkgs.sccache}}" "$@"
  '';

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
  # The store tests require the latest numbered snapshot to match the
  # compiled declarations. Publish exactly those numbers for release tools.
  snapshots = ../crates/store/src/schema/snapshots;
  latest = lib.last (
    lib.naturalSort (
      lib.filter (s: builtins.match "[0-9]+" s != null) (builtins.attrNames (builtins.readDir snapshots))
    )
  );
  numbers = builtins.fromJSON (builtins.readFile (snapshots + "/${latest}/numbers.json"));
  formats = pkgs.writeText "polylogue-formats.json" (
    builtins.toJSON {
      durable = numbers.formats;
      rebuild = builtins.listToAttrs (
        map (pair: lib.nameValuePair (builtins.head pair) (builtins.elemAt pair 1)) numbers.rules
      );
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
      postInstall = ''
        install -Dm444 ${formats} "$out/share/polylogue/formats.json"
      '';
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
    compiler-cache = pkgs.runCommand "polylogue-compiler-cache" { } ''
      export CARGO_INCREMENTAL=1 CARGO_TARGET_DIR=/checkout/target
      export SCCACHE_CLIENT=${pkgs.writeShellScript "mock-sccache" ''
        set -eu
        test "$CARGO_INCREMENTAL" = 0
        test -z "''${CARGO_TARGET_DIR+x}"
        exec env VIA_CACHE=1 "$@"
      ''}
      local_unit='test -z "$VIA_CACHE" && test "$CARGO_INCREMENTAL" = 1 && test "$CARGO_TARGET_DIR" = /checkout/target'
      cached_unit='test "$VIA_CACHE" = 1'
      ${sccacheRustc} bash -c "$local_unit" rustc -C incremental=/checkout/state
      ${sccacheRustc} bash -c "$local_unit" rustc -Cincremental=/checkout/state
      ${sccacheRustc} bash -c "$cached_unit" rustc --crate-type lib
      ${sccacheRustc} bash -c "$cached_unit" rustc -vV
      CARGO_INCREMENTAL=0 ${sccacheRustc} bash -c "$cached_unit" rustc --crate-type lib
      touch "$out"
    '';
    settings = import ./checks/settings.nix { inherit pkgs; };
    formats = pkgs.runCommand "polylogue-release-formats" { } ''
      ${pkgs.jq}/bin/jq -e --slurpfile snapshot ${snapshots}/${latest}/numbers.json '
        (.durable == $snapshot[0].formats) and
        (.rebuild == ($snapshot[0].rules | map({key: .[0], value: .[1]}) | from_entries)) and
        (all(.durable[], .rebuild[]; type == "number" and . > 0))
      ' ${formats}
      cp ${formats} "$out"
    '';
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
  formatShell = pkgs.mkShellNoCC {
    packages = [
      toolchain
      pkgs.git
      pkgs.diffutils
    ];
    shellHook = installGitHooks;
  };
  devShell = craneLib.devShell {
    # Entering the shell needs check tools, not a VM image or its driver.
    checks = lib.removeAttrs checks [ "behavior" ];
    packages = [
      toolchain
      pkgs.git
      pkgs.cargo-nextest
      pkgs.cargo-hakari
      pkgs.sccache
      pkgs.cargo-llvm-cov
      pkgs.cargo-fuzz
      pkgs.cargo-deny
      pkgs.nodejs_22
      pkgs.python3
      pkgs.zip
      pkgs.gcc
      pkgs.pkg-config
      pkgs.zstd
      pkgs.dbus
      pkgs.sqlite
      pkgs.zsh
      pkgs.fish
      pkgs.jq
      pkgs.mold
      pkgs.perf
      # CPU profiles for `cargo xtask bench profile`.
      pkgs.samply
      # Table and index sizes of an archive's databases.
      pkgs.sqlite-analyzer
    ];
    RUST_SRC_PATH = "${toolchain}/lib/rustlib/src/rust/library";
    LLVM_COV = "${toolchain}/lib/rustlib/${pkgs.stdenv.hostPlatform.rust.rustcTarget}/bin/llvm-cov";
    LLVM_PROFDATA = "${toolchain}/lib/rustlib/${pkgs.stdenv.hostPlatform.rust.rustcTarget}/bin/llvm-profdata";
    TZDIR = "${pkgs.tzdata}/share/zoneinfo";
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS = "-C link-arg=-fuse-ld=mold -C link-arg=-Wl,--compress-debug-sections=zlib";
    shellHook = ''
      # Where the host runs a shared compiler cache server (SCCACHE_DIR and
      # SCCACHE_SERVER_UDS name it and its socket exists), compilations go
      # through it. The shell never starts, waits for or stops a server: one
      # started by a job's compilation would end with that job. Without it,
      # builds run uncached.
      if [ -n "''${SCCACHE_DIR:-}" ] && [ -S "''${SCCACHE_SERVER_UDS:-}" ] && [ -z "''${RUSTC_WRAPPER:-}" ]; then
        if [ -x "''${SCCACHE_CLIENT:-${lib.getExe pkgs.sccache}}" ]; then
          export RUSTC_WRAPPER=${sccacheRustc}
          # A server lost mid-run falls back to a local compilation.
          export SCCACHE_IGNORE_SERVER_IO_ERROR=1
        fi
      fi
    ''
    + installGitHooks;
  };
}
