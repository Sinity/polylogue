{
  pkgs,
  homeManager,
  homeModule,
  polylogue,
}:
let
  # Home Manager's activation uses an unquoted HOME.
  # Keep the account path simple and exercise literal paths in Polylogue.
  home = "/home/alice";
  special = "${home}/workspace %x";
  expected = {
    HOME = home;
    XDG_CONFIG_HOME = "${home}/.config";
    XDG_DATA_HOME = "${special}/data";
    XDG_STATE_HOME = "${special}/state";
    XDG_CACHE_HOME = "${special}/cache";
    XDG_RUNTIME_DIR = "/run/user/1000";
    archive = "${special}/archive $USER";
    second = "${special}/second archive $USER";
  };
  # The default archive keeps the state directory an installation has always
  # used; an upgrade must read the token, collector progress and unread spool
  # lines already there.
  mainLock = "${expected.XDG_STATE_HOME}/polylogue/daemon.lock";
  existingState = pkgs.writeShellScript "polylogue-existing-state" ''
    set -eu
    state=${pkgs.lib.escapeShellArg "${expected.XDG_STATE_HOME}/polylogue"}
    mkdir -p "$state/drive/ai-studio"
    printf '{}' > "$state/drive/token.json"
    printf '%s' '{"version":1,"accepted":{},"undownloadable_revisions":{"prompt":{"revision":"2026-01-01T00:00:00Z"}}}' \
      > "$state/drive/ai-studio/.revisions.json"
    # An unread hook line, written where hooks wrote before this version.
    printf '%s' '{"session_id":"0b6f8e2a-4c1d-4e3f-9a8b-7c6d5e4f3a2b","hook_event_name":"SessionStart","source":"startup","cwd":"${home}"}' \
      | ${home}/.nix-profile/bin/polylogue --state-home ${pkgs.lib.escapeShellArg expected.XDG_STATE_HOME} internal hook SessionStart --harness claude-code
    test -n "$(find "$state/hooks" -name '*.ndjson')"
  '';
  expectedFile = pkgs.writeText "polylogue-service-paths.json" (builtins.toJSON expected);
  withXdg =
    "runuser -u alice -- env "
    + pkgs.lib.escapeShellArgs (
      pkgs.lib.mapAttrsToList (name: value: "${name}=${value}") (
        removeAttrs expected [
          "archive"
          "second"
        ]
      )
    );
  isolationFixture = ../../examples/morrow/claude-code/projects/-home-op-morrow/7f3a2c10-0001-4000-8000-000000000001.jsonl;
  scratch = "${home}/scratch";
  startScratch = pkgs.lib.escapeShellArg ''
    ${home}/.nix-profile/bin/polylogue --archive ${scratch} \
      --state-home ${pkgs.lib.escapeShellArg expected.XDG_STATE_HOME} --listen off daemon \
      > ${home}/scratch.log 2>&1 &
    echo $!
  '';
  # A one-commit repository with an origin remote, made at build time: the
  # guest has no git of its own. `root` holds the commit the hook must report.
  gitFixture =
    pkgs.runCommand "polylogue-git-fixture"
      {
        nativeBuildInputs = [ pkgs.gitMinimal ];
        GIT_AUTHOR_NAME = "Morrow";
        GIT_AUTHOR_EMAIL = "morrow@example.invalid";
        GIT_AUTHOR_DATE = "2026-01-01T00:00:00Z";
        GIT_COMMITTER_NAME = "Morrow";
        GIT_COMMITTER_EMAIL = "morrow@example.invalid";
        GIT_COMMITTER_DATE = "2026-01-01T00:00:00Z";
      }
      ''
        export HOME="$TMPDIR"
        git init --quiet --template= --initial-branch=main "$out/repo"
        cd "$out/repo"
        echo morrow > README
        git add README
        git commit --quiet --message start
        git remote add origin https://example.invalid/morrow.git
        git rev-parse HEAD > "$out/root"
      '';
in
pkgs.testers.runNixOSTest {
  name = "polylogue-user-service";
  nodes.machine = {
    # The daemon takes the logical day's zone from the host's named zone.
    time.timeZone = "UTC";
    imports = [ homeManager.nixosModules.home-manager ];
    users.users.alice = {
      isNormalUser = true;
      uid = 1000;
      linger = true;
      inherit home;
    };
    home-manager = {
      useGlobalPkgs = true;
      useUserPackages = false;
      users.alice = {
        imports = [ homeModule ];
        home.stateVersion = "26.05";
        home.packages = [ pkgs.gitMinimal ];
        xdg = {
          enable = true;
          dataHome = expected.XDG_DATA_HOME;
          stateHome = expected.XDG_STATE_HOME;
          cacheHome = expected.XDG_CACHE_HOME;
        };
        services.polylogue = {
          enable = true;
          package = polylogue;
          # Started by the test once the existing state is in place.
          autoStart = false;
          defaultArchive = "main";
          # Two declared archives start together; each reads its own state
          # directory, so both serve (docs/installing.md, several archives).
          archives.main = {
            path = expected.archive;
            settings.http.listen = "127.0.0.1:0";
          };
          archives.second = {
            path = expected.second;
            settings.http.listen = "127.0.0.1:0";
          };
        };
      };
    };
    environment.systemPackages = [ pkgs.python3 ];
  };
  testScript = ''
    import json


    def catches_up():
        """The restarted daemon has nothing left to read, and nothing is wrong
        but the unusable token, once its collector has come to it."""
        _, reply = machine.execute(${builtins.toJSON withXdg} + " ${home}/.nix-profile/bin/polylogue --json status --wait 60s")
        value = json.loads(reply)["value"]
        assert value["caught_up"], reply
        token = ${builtins.toJSON "ai-studio collector: Drive token ${expected.XDG_STATE_HOME}/polylogue/drive/token.json: "}
        assert all(p.startswith(token) for p in value["headline"].get("problems", [])), reply


    machine.start()
    machine.wait_for_unit("multi-user.target")
    machine.wait_for_unit("user@1000.service")
    machine.wait_for_unit("home-manager-alice.service")
    systemctl = "runuser -u alice -- env XDG_RUNTIME_DIR=/run/user/1000 systemctl --user"
    # A lingering manager can have started before activation wrote environment.d.
    machine.succeed(systemctl + " daemon-reload")
    # Both manual units must be installed and idle before the first start.
    for unit in ("polylogue-main.service", "polylogue-second.service"):
        assert machine.succeed(systemctl + " show --value -p LoadState " + unit).strip() == "loaded"
        assert machine.succeed(systemctl + " show --value -p ActiveState " + unit).strip() == "inactive"

    machine.succeed("runuser -u alice -- ${pkgs.python3}/bin/python3 ${./isolation.py} ${polylogue}/bin/polylogue ${home} ${isolationFixture}")
    machine.succeed("runuser -u alice -- ${existingState}")
    machine.succeed(systemctl + " start polylogue-main.service polylogue-second.service")
    machine.wait_until_succeeds(systemctl + " is-active polylogue-main.service")
    machine.wait_until_succeeds(systemctl + " is-active polylogue-second.service")
    pid = int(machine.succeed(systemctl + " show --value --property=MainPID polylogue-main.service"))
    second = int(machine.succeed(systemctl + " show --value --property=MainPID polylogue-second.service"))
    try:
        machine.succeed(${builtins.toJSON withXdg} + " ${pkgs.python3}/bin/python3 ${./services.py} ${pkgs.lib.escapeShellArg "${home}/.nix-profile/bin"} " + str(pid) + " " + str(second) + " ${expectedFile} ${gitFixture}")
        # Neither unit was restarted: both still run their first process.
        for unit, main in (("polylogue-main", pid), ("polylogue-second", second)):
            machine.succeed("test $(" + systemctl + " show --value --property=NRestarts " + unit + ".service) = 0")
            machine.succeed("test -e /proc/" + str(main))
        # Explicitly give the scratch daemon the stopped unit's state home.
        # The unit must refuse that state lock, then recover on its own.
        machine.succeed(systemctl + " stop polylogue-main.service")
        scratch_pid = int(machine.succeed(${builtins.toJSON "${withXdg} sh -c ${startScratch}"}))
        try:
            machine.wait_until_succeeds("sed -n 2p ${pkgs.lib.escapeShellArg mainLock} | grep -qxF ${pkgs.lib.escapeShellArg scratch}")
            machine.succeed(systemctl + " start --no-block polylogue-main.service")
            machine.wait_until_succeeds("journalctl --no-pager -o cat _SYSTEMD_USER_UNIT=polylogue-main.service _UID=1000 | grep -F 'the daemon of ${scratch} reads its sources from this state directory' >/dev/null")
            machine.wait_until_succeeds("test $(" + systemctl + " show --value --property=NRestarts polylogue-main.service) -ge 1")
        finally:
            machine.succeed("kill " + str(scratch_pid))
        machine.wait_until_succeeds(systemctl + " is-active polylogue-main.service", timeout=120)
        machine.wait_until_succeeds("sed -n 2p ${pkgs.lib.escapeShellArg mainLock} | grep -qxF ${pkgs.lib.escapeShellArg expected.archive}")
        pid = int(machine.succeed(systemctl + " show --value --property=MainPID polylogue-main.service"))
        # polylogue_survives_graceful_disruptions: a terminate signal nobody
        # asked the manager for is a clean exit, and the unit comes back; so
        # it does after the user manager it depends on re-executes.
        restarts = int(machine.succeed(systemctl + " show --value --property=NRestarts polylogue-main.service"))
        machine.succeed("kill -TERM " + str(pid))
        machine.wait_until_succeeds("test $(" + systemctl + " show --value --property=NRestarts polylogue-main.service) -gt " + str(restarts), timeout=120)
        machine.wait_until_succeeds(systemctl + " is-active polylogue-main.service", timeout=120)
        pid = int(machine.succeed(systemctl + " show --value --property=MainPID polylogue-main.service"))
        catches_up()
        machine.succeed(systemctl + " daemon-reexec")
        machine.wait_until_succeeds(systemctl + " is-active polylogue-main.service polylogue-second.service", timeout=120)
        catches_up()
        pid = int(machine.succeed(systemctl + " show --value --property=MainPID polylogue-main.service"))
    finally:
        machine.succeed(systemctl + " stop polylogue-main.service polylogue-second.service")
    machine.fail("test -e /proc/" + str(pid))
    machine.succeed("test $(" + systemctl + " show --value --property=ExecMainStatus polylogue-main.service) = 0")
  '';
}
