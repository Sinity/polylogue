{
  pkgs,
  polylogue,
  revision,
}:
pkgs.testers.runNixOSTest {
  name = "polylogue-package-behavior";
  nodes.machine = {
    # The daemon takes the logical day's zone from the host's named zone.
    time.timeZone = "UTC";
    # A newcomer's account: no Polylogue configuration, a user manager.
    users.users.newcomer = {
      isNormalUser = true;
      uid = 1001;
      linger = true;
    };
    environment.systemPackages = [
      polylogue
      pkgs.python3
    ];
  };
  testScript = ''
    machine.start()
    machine.wait_for_unit("multi-user.target")
    machine.succeed("${pkgs.python3}/bin/python3 ${./behavior.py} ${polylogue}/bin/polylogue ${pkgs.lib.escapeShellArg revision}")
    machine.wait_for_unit("user@1001.service")
    machine.succeed("runuser -u newcomer -- env HOME=/home/newcomer XDG_RUNTIME_DIR=/run/user/1001 ${pkgs.python3}/bin/python3 ${./newcomer.py} ${polylogue}/bin/polylogue ${../../docs/installing.md}")
  '';
}
