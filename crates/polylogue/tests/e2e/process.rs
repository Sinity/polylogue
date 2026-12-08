/// Every subprocess receives a synthetic deployment and a small explicit
/// environment, including indirect children such as the Python client.
pub(crate) struct Fixture {
    sandbox: polylogue_testkit::Sandbox,
    archive: std::path::PathBuf,
    /// `XDG_RUNTIME_DIR` for every process, in place of the sandbox's.
    runtime: Option<std::path::PathBuf>,
    /// `XDG_STATE_HOME` for every process, in place of the sandbox's.
    state: Option<std::path::PathBuf>,
}
impl Fixture {
    /// The sandbox's root is `config`'s parent.
    pub(crate) fn new(
        archive: &std::path::Path,
        home: &std::path::Path,
        config: &std::path::Path,
    ) -> Self {
        let root = config.parent().expect("fixture configuration has a parent");
        assert!(archive.is_absolute() && home.is_absolute() && config.is_absolute());
        Self {
            sandbox: polylogue_testkit::Sandbox::with_home(root, home, config).unwrap(),
            archive: archive.into(),
            runtime: None,
            state: None,
        }
    }
    /// Every process of this fixture, the daemon and its clients alike,
    /// gets `runtime` as its runtime directory.
    pub(crate) fn with_runtime(mut self, runtime: std::path::PathBuf) -> Self {
        std::fs::create_dir_all(&runtime).unwrap();
        self.runtime = Some(runtime);
        self
    }
    /// A state directory beside the archive, for a second archive's daemon
    /// in a sandbox whose state directory another daemon reads
    /// (docs/installing.md, several archives on one machine).
    pub(crate) fn with_own_state(mut self) -> Self {
        let mut name = self.archive.file_name().unwrap_or_default().to_os_string();
        name.push(".state");
        let state = self.archive.with_file_name(name);
        std::fs::create_dir_all(&state).unwrap();
        self.state = Some(state);
        self
    }
    fn runtime(&self) -> std::path::PathBuf {
        self.runtime
            .clone()
            .unwrap_or_else(|| self.sandbox.runtime())
    }
    pub(crate) fn archive(&self) -> &std::path::Path {
        &self.archive
    }
    pub(crate) fn sandbox(&self) -> &polylogue_testkit::Sandbox {
        &self.sandbox
    }
    /// Where the archive's daemon answers: `daemon.sock` in its runtime
    /// directory, `$XDG_RUNTIME_DIR/polylogue/KEY`, KEY being the first 12
    /// hex digits of BLAKE3 over the archive's resolved path.
    pub(crate) fn socket(&self) -> std::path::PathBuf {
        let resolved = polylogue_store::Archive::resolved_root(&self.archive);
        let key = blake3::hash(resolved.as_os_str().as_encoded_bytes());
        self.runtime()
            .join("polylogue")
            .join(&key.to_hex()[..12])
            .join("daemon.sock")
    }
    pub(crate) fn environment(&self, command: &mut std::process::Command) {
        self.sandbox.create_directories().unwrap();
        self.sandbox.write_deployment(&self.archive).unwrap();
        self.sandbox
            .apply(command)
            .current_dir(self.sandbox.root())
            // A terminal read pages through $PAGER; no one reads these pages.
            .env("PAGER", "cat")
            .env("XDG_RUNTIME_DIR", self.runtime());
        if let Some(state) = &self.state {
            command.env("XDG_STATE_HOME", state);
        }
    }
    pub(crate) fn command(&self) -> std::process::Command {
        let mut command = std::process::Command::new(crate::BIN);
        self.environment(&mut command);
        command
            .arg("--archive")
            .arg(&self.archive)
            .arg("--config")
            .arg(self.sandbox.deployment());
        command
    }
    /// The CLI run as the operator: on a terminal of its own (standard input
    /// on a new pseudo-terminal that `setsid --ctty` makes its controlling
    /// terminal) and with no harness identity, which the daemon's evidence
    /// rules take as the operator. Standard output and error are captured.
    pub(crate) fn operator_output(&self, args: &[&str]) -> std::process::Output {
        use rustix::pty::{OpenptFlags, grantpt, ioctl_tiocgptpeer, openpt, unlockpt};
        let flags = OpenptFlags::RDWR | OpenptFlags::NOCTTY | OpenptFlags::CLOEXEC;
        let master = openpt(flags).unwrap();
        grantpt(&master).unwrap();
        unlockpt(&master).unwrap();
        let terminal = std::fs::File::from(ioctl_tiocgptpeer(&master, flags).unwrap());
        let mut command = std::process::Command::new("setsid");
        self.environment(&mut command);
        command
            .args(["--ctty", "--wait"])
            .arg(crate::BIN)
            .arg("--archive")
            .arg(&self.archive)
            .arg("--config")
            .arg(self.sandbox.deployment())
            .args(args)
            .stdin(terminal)
            .output()
            .unwrap()
    }
    /// Chrome's native-host argument occupies argv[1]. Its explicit fixture
    /// deployment is selected through isolated XDG_CONFIG_HOME instead.
    pub(crate) fn native_command(&self) -> std::process::Command {
        let mut command = std::process::Command::new(crate::BIN);
        self.environment(&mut command);
        command
    }
}
