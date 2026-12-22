use super::*;
use std::net::TcpListener;

#[test]
fn host_must_name_this_listener() {
    let loopback: SocketAddr = "127.0.0.1:8765".parse().unwrap();
    assert!(host_allowed(Some("127.0.0.1:8765"), loopback, false));
    assert!(host_allowed(Some("localhost:8765"), loopback, false));
    assert!(host_allowed(Some("[::1]:8765"), loopback, false));
    assert!(!host_allowed(Some("evil.example:8765"), loopback, false));
    assert!(!host_allowed(Some("127.0.0.1:8766"), loopback, false));
    assert!(!host_allowed(Some("127.0.0.1"), loopback, false));
    assert!(!host_allowed(Some("[::1]"), loopback, false));
    assert!(!host_allowed(Some("localhost:"), loopback, false));
    assert!(!host_allowed(None, loopback, false));
    // Off loopback any name at the listener's port reaches it; the token
    // guards it there.
    let remote: SocketAddr = "192.0.2.7:8765".parse().unwrap();
    assert!(host_allowed(Some("reader.example:8765"), remote, false));
    assert!(host_allowed(Some("192.0.2.7:8765"), remote, false));
    assert!(!host_allowed(Some("reader.example:8766"), remote, false));
    assert!(!host_allowed(None, remote, false));
}

/// On a loopback bind only this user's processes are admitted; off
/// loopback every peer is, and its socket owner is not even read.
#[test]
fn admission_checks_the_owner_on_loopback_only() {
    let loopback: std::net::IpAddr = "127.0.0.1".parse().unwrap();
    let remote: std::net::IpAddr = "192.0.2.7".parse().unwrap();
    assert!(admits(loopback, || Some(1000), 1000));
    assert!(!admits(loopback, || Some(1001), 1000));
    assert!(!admits(loopback, || None, 1000));
    assert!(admits(remote, || panic!("not read off loopback"), 1000));
}

#[test]
fn the_cookie_is_named_after_the_archive() {
    let name = cookie_name("abc123");
    assert_eq!(
        cookie_token(Some("x=1; polylogue_abc123=tok; y=2"), &name),
        Some("tok")
    );
    assert_eq!(cookie_token(Some("polylogue_other=tok"), &name), None);
    assert_eq!(cookie_token(None, &name), None);
}

#[test]
fn secrets_compare_whole() {
    assert!(same_secret("abc", "abc"));
    assert!(!same_secret("abc", "abd"));
    assert!(!same_secret("abc", "abcd"));
}

#[test]
fn a_local_connection_is_owned_by_this_uid() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server, peer) = listener.accept().unwrap();
    assert_eq!(peer, client.local_addr().unwrap());
    assert_eq!(socket_owner(peer, server.local_addr().unwrap()), my_uid());
    assert!(my_uid().is_some());
    // The client end is this process's own descriptor.
    assert_eq!(
        peer_process(peer, server.local_addr().unwrap()),
        Some(std::process::id())
    );
}

/// A peer whose socket no process holds any more is not identified.
#[test]
fn a_closed_peer_is_not_identified() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server, peer) = listener.accept().unwrap();
    drop(client);
    assert_eq!(peer_process(peer, server.local_addr().unwrap()), None);
}

/// A closed connection from the same port stays listed in `TIME_WAIT` under
/// uid 0, and the port can also carry another user's connection elsewhere;
/// only the live entry with both ends names the owner, wherever it is listed.
#[test]
fn only_the_live_entry_with_both_ends_names_the_owner() {
    let table = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0100007F:9C40 0100007F:1F90 06 00000000:00000000 03:00000F9A 00000000     0        0 0 3 0000000000000000
   1: 0100007F:9C40 0100007F:0050 01 00000000:00000000 00:00000000 00000000  1001        0 4242 1 0000000000000000 20 4 30 10 -1
   2: 0100007F:9C40 0100007F:1F90 01 00000000:00000000 00:00000000 00000000  1000        0 4343 1 0000000000000000 20 4 30 10 -1
";
    let entry = |local, remote| socket_in(table, local, remote).map(|s| (s.uid, s.inode));
    assert_eq!(entry("0100007F:9C40", "0100007F:1F90"), Some((1000, 4343)));
    assert_eq!(entry("0100007F:9C40", "0100007F:0050"), Some((1001, 4242)));
    assert_eq!(entry("0100007F:9C41", "0100007F:1F90"), None);
}

#[test]
fn the_archive_path_is_scrubbed() {
    let root = Path::new("/home/x/.local/share/polylogue");
    assert_eq!(
        scrub("file /home/x/.local/share/polylogue/blobs/ab", root),
        "file [archive]/blobs/ab"
    );
}

#[test]
fn access_files_are_private() {
    let dir = tempfile::tempdir().unwrap();
    let rt = dir.path().join("k");
    write_access_files(&rt, Some("tok"), &loopback(1234)).unwrap();
    assert_eq!(fs::read_to_string(rt.join("token")).unwrap(), "tok");
    assert_eq!(fs::read_to_string(rt.join("port")).unwrap(), "1234");
    assert_eq!(
        fs::read_to_string(rt.join("origin")).unwrap(),
        "http://127.0.0.1:1234"
    );
    let mode = fs::metadata(rt.join("token")).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600);
}

#[test]
fn rewriting_access_files_restricts_existing_files_and_ignores_stale_temporary_paths() {
    let dir = tempfile::tempdir().unwrap();
    let token = dir.path().join("token");
    let other = dir.path().join("other");
    fs::write(&token, "old").unwrap();
    fs::set_permissions(&token, fs::Permissions::from_mode(0o644)).unwrap();
    fs::write(&other, "unchanged").unwrap();
    std::os::unix::fs::symlink(&other, dir.path().join("token.tmp")).unwrap();
    write_access_files(dir.path(), Some("new"), &loopback(4321)).unwrap();
    assert_eq!(fs::read_to_string(token).unwrap(), "new");
    assert_eq!(fs::read_to_string(other).unwrap(), "unchanged");
    assert_eq!(
        fs::metadata(dir.path().join("token"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
}

/// The origin of a plain listener on 127.0.0.1.
fn loopback(port: u16) -> Origin {
    Origin::of(std::net::Ipv4Addr::LOCALHOST.into(), port, None)
}

#[test]
fn reader_location_uses_the_written_origin_and_requires_a_live_own_listener() {
    let dir = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    write_access_files(dir.path(), Some("synthetic-reader-token"), &loopback(port)).unwrap();
    assert_eq!(
        reader_url_in(dir.path(), None).unwrap(),
        format!("http://127.0.0.1:{port}/auth#synthetic-reader-token")
    );
    // A listener without a token (a loopback bind) is opened directly, and
    // a token left by an earlier listener is removed.
    write_access_files(dir.path(), None, &loopback(port)).unwrap();
    assert!(!dir.path().join("token").exists());
    assert_eq!(
        reader_url_in(dir.path(), None).unwrap(),
        format!("http://127.0.0.1:{port}/")
    );
    std::fs::remove_file(dir.path().join("origin")).unwrap();
    assert_eq!(
        reader_url_in(dir.path(), None).unwrap_err().kind(),
        io::ErrorKind::NotFound
    );
    write_access_files(dir.path(), Some("synthetic-reader-token"), &loopback(0)).unwrap();
    let error = reader_url_in(dir.path(), None).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::NotConnected);
    assert_eq!(error.to_string(), "no reader listens on the recorded port");
}

#[test]
fn the_origin_follows_the_bind_and_the_certificate() {
    let names = ["reader.example.ts.net".to_owned(), "localhost".to_owned()];
    let v4 = std::net::Ipv4Addr::LOCALHOST.into();
    let v6 = std::net::Ipv6Addr::LOCALHOST.into();
    let tailnet: std::net::IpAddr = "100.64.0.7".parse().unwrap();
    let wildcard = std::net::Ipv4Addr::UNSPECIFIED.into();
    let origin = |bind, names: Option<&[String]>| Origin::of(bind, 8765, names).to_string();
    assert_eq!(origin(v4, None), "http://127.0.0.1:8765");
    assert_eq!(origin(v6, None), "http://[::1]:8765");
    // Off loopback the certificate's first DNS name, which a browser checks.
    assert_eq!(
        origin(tailnet, Some(&names)),
        "https://reader.example.ts.net:8765"
    );
    assert_eq!(
        origin(wildcard, Some(&names)),
        "https://reader.example.ts.net:8765"
    );
    // On loopback `localhost` when the certificate names it.
    assert_eq!(origin(v4, Some(&names)), "https://localhost:8765");
    assert_eq!(origin(v4, Some(&names[..1])), "https://127.0.0.1:8765");
    // A certificate without a DNS name: the bound address.
    assert_eq!(origin(tailnet, Some(&[])), "https://100.64.0.7:8765");
}

#[test]
fn every_listener_on_the_port_counts() {
    let table = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 00000000:1F4D 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 1
   1: 0101A8C0:1F4D 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1001        0 2
   2: 0100007F:1F4D 0100007F:9C40 01 00000000:00000000 00:00000000 00000000  1003        0 4
   3: 0100007F:1F4E 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1004        0 5
";
    // Listeners on any address at the port, and nothing that is not
    // listening or is on another port.
    assert_eq!(listeners_in(table, 0x1F4D), [1000, 1001]);
    assert_eq!(listeners_in(table, 0x1F4F), Vec::<u32>::new());
}

#[test]
fn archive_path_substitution_preserves_colliding_keys_and_other_source_text() {
    let root = std::path::Path::new("/synthetic/archive");
    let token = format!("ghp_{}", "q".repeat(36));
    let mut value = serde_json::json!({
        "[archive]": "existing", "/synthetic/archive": "host key",
        "source": [token.clone(), "/synthetic/archive/blobs/example", ""]
    });
    super::scrub_value(&mut value, root);
    assert_eq!(value["[archive]"], "existing");
    assert_eq!(value["[archive] #2"], "host key");
    assert_eq!(
        value["source"],
        serde_json::json!([token, "[archive]/blobs/example", ""])
    );
}

#[test]
fn reader_location_agrees_with_daemon_paths_with_and_without_xdg_runtime_dir() {
    for explicit_runtime in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let state = dir.path().join("state");
        let runtime = dir.path().join("session-runtime");
        let mut values = vec![
            ("HOME".into(), home.into_os_string()),
            ("XDG_STATE_HOME".into(), state.clone().into_os_string()),
        ];
        if explicit_runtime {
            values.push(("XDG_RUNTIME_DIR".into(), runtime.clone().into_os_string()));
        }
        let paths = crate::config::Paths::resolve(&crate::config::EnvSnapshot::from_values(values))
            .unwrap();
        let archive = dir.path().join("archive");
        fs::create_dir(&archive).unwrap();
        let expected = if explicit_runtime {
            runtime
        } else {
            state.join("runtime")
        }
        .join("polylogue")
        .join(crate::runtime_dir::archive_path_hash(&archive));
        assert_eq!(paths.runtime_dir(&archive), expected);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        // The daemon writes through Paths; the client reads through its own entry point.
        write_access_files(
            &paths.runtime_dir(&archive),
            Some("synthetic-reader-token"),
            &loopback(port),
        )
        .unwrap();
        assert_eq!(
            reader_url(&paths, &archive).unwrap(),
            format!("http://127.0.0.1:{port}/auth#synthetic-reader-token")
        );
    }
}

/// A browser leaves the scheme's default port out of `Host` and `Origin`.
#[test]
fn a_default_port_may_be_left_out() {
    let https: SocketAddr = "192.0.2.7:443".parse().unwrap();
    assert!(host_allowed(Some("reader.example"), https, true));
    assert!(!host_allowed(Some("reader.example"), https, false));
    let http: SocketAddr = "127.0.0.1:80".parse().unwrap();
    assert!(host_allowed(Some("localhost"), http, false));
    assert!(host_allowed(Some("[::1]"), http, false));
    assert!(!host_allowed(Some("localhost"), http, true));
    assert!(same_authority(
        "reader.example",
        Some("reader.example:443"),
        true
    ));
    assert!(!same_authority(
        "reader.example",
        Some("reader.example:8443"),
        true
    ));
}
