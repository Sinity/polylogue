//! The listener under TLS, through real connections: a certificate made
//! here, a TLS client that trusts only it, and plain TCP beside it.
use super::*;
use crate::config::TlsFiles;
use std::io::{Read, Write};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_rustls::rustls;

/// A self-signed certificate for `names` and its key, as PEM and DER.
struct Issued {
    cert: String,
    key: String,
    der: rustls::pki_types::CertificateDer<'static>,
}

fn issued(names: &[&str]) -> Issued {
    let key = rcgen::KeyPair::generate().unwrap();
    let cert = rcgen::CertificateParams::new(
        names
            .iter()
            .map(|name| (*name).to_owned())
            .collect::<Vec<_>>(),
    )
    .unwrap()
    .self_signed(&key)
    .unwrap();
    Issued {
        cert: cert.pem(),
        key: key.serialize_pem(),
        der: cert.der().clone(),
    }
}

/// Puts the pair in place as a renewal does: each file replaced whole.
fn install(files: &TlsFiles, cert: &str, key: &str) {
    for (path, text) in [(&files.cert, cert), (&files.key, key)] {
        let staged = path.with_extension("new");
        std::fs::write(&staged, text).unwrap();
        std::fs::rename(staged, path).unwrap();
    }
}

/// A daemon whose web listener serves TLS on loopback with `first`.
struct Served {
    files: TlsFiles,
    server: Server,
    runtime: crate::daemon::service::Runtime,
    _dir: tempfile::TempDir,
}

impl Served {
    fn start(first: &Issued) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let files = TlsFiles {
            cert: dir.path().join("cert.pem"),
            key: dir.path().join("key.pem"),
        };
        install(&files, &first.cert, &first.key);
        let engine = crate::test_daemon::empty_home(dir.path().to_owned(), 1);
        let archive = dir.path().join("archive");
        let mut deployment = (*crate::config::Config::for_test(&engine, &archive)).clone();
        deployment.http.tls = Some(files.clone());
        let runtime =
            crate::test_daemon::start_with_deployment(Arc::new(deployment), engine).unwrap();
        let server = start_on(Arc::clone(&runtime.daemon), 0).unwrap();
        Self {
            files,
            server,
            runtime,
            _dir: dir,
        }
    }

    fn stop(mut self) {
        self.runtime.stop_accepting();
        self.server.shutdown().unwrap();
        self.runtime.shutdown().unwrap();
    }
}

/// Sends `request` over TLS to `localhost`, trusting only `trusted`; the
/// certificate the server presented and the raw response.
async fn exchange(
    port: u16,
    trusted: &rustls::pki_types::CertificateDer<'static>,
    request: &str,
) -> std::io::Result<(Vec<u8>, String)> {
    let mut roots = rustls::RootCertStore::empty();
    roots.add(trusted.clone()).unwrap();
    let config = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .unwrap()
    .with_root_certificates(roots)
    .with_no_client_auth();
    let connector = tokio_rustls::TlsConnector::from(Arc::new(config));
    let tcp = tokio::net::TcpStream::connect(("127.0.0.1", port)).await?;
    let name = rustls::pki_types::ServerName::try_from("localhost").unwrap();
    let mut stream = connector.connect(name, tcp).await?;
    let presented = stream.get_ref().1.peer_certificates().unwrap()[0].to_vec();
    stream.write_all(request.as_bytes()).await?;
    let mut response = Vec::new();
    // The server may close without close_notify; what arrived is the answer.
    if let Err(error) = stream.read_to_end(&mut response).await
        && error.kind() != std::io::ErrorKind::UnexpectedEof
    {
        return Err(error);
    }
    Ok((presented, String::from_utf8_lossy(&response).into_owned()))
}

fn get_asset(port: u16) -> String {
    format!("GET /assets/shell.js HTTP/1.1\r\nHost: localhost:{port}\r\nConnection: close\r\n\r\n")
}

#[test]
fn the_listener_serves_tls_and_answers_plain_http_with_nothing_useful() {
    let first = issued(&["localhost"]);
    let served = Served::start(&first);
    let port = served.server.origin.port;
    rt().block_on(async {
        let (presented, response) = exchange(port, &first.der, &get_asset(port)).await.unwrap();
        assert_eq!(presented, first.der.to_vec());
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    });
    let mut plain = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    plain
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    write!(plain, "{}", get_asset(port)).unwrap();
    let mut answer = Vec::new();
    if let Err(error) = plain.read_to_end(&mut answer) {
        assert_eq!(error.kind(), std::io::ErrorKind::ConnectionReset);
    }
    assert!(
        !answer.starts_with(b"HTTP/"),
        "plain HTTP got {:?}",
        String::from_utf8_lossy(&answer)
    );
    // Status names the TLS origin; the certificate names localhost, so the
    // handed-out address does too.
    let web = served.runtime.daemon.web.locked().clone().unwrap();
    assert!(web.tls);
    assert_eq!(web.origin, format!("https://localhost:{port}"));
    assert_eq!(
        std::fs::read_to_string(served.server.directory.join("origin")).unwrap(),
        web.origin
    );
    served.stop();
}

#[test]
fn a_client_stalled_in_its_handshake_does_not_delay_the_next() {
    let first = issued(&["localhost"]);
    let served = Served::start(&first);
    let port = served.server.origin.port;
    // Connected and silent: its handshake never starts.
    let stalled = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    // A second one sends half a ClientHello.
    let mut halfway = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    halfway
        .write_all(&[0x16, 0x03, 0x01, 0x01, 0x00, 0x01])
        .unwrap();
    let started = Instant::now();
    rt().block_on(async {
        let (_, response) = exchange(port, &first.der, &get_asset(port)).await.unwrap();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    });
    assert!(
        started.elapsed() < crate::web::tls::HANDSHAKE_LIMIT / 2,
        "the next client waited {:?}",
        started.elapsed()
    );
    drop((stalled, halfway));
    served.stop();
}

#[test]
fn a_replaced_certificate_is_served_to_the_next_connection_and_a_broken_one_is_reported() {
    let first = issued(&["localhost"]);
    let served = Served::start(&first);
    let port = served.server.origin.port;
    let renewed = issued(&["localhost"]);
    let runtime = rt();
    runtime.block_on(async {
        exchange(port, &first.der, &get_asset(port)).await.unwrap();
        install(&served.files, &renewed.cert, &renewed.key);
        let (presented, _) = exchange(port, &renewed.der, &get_asset(port))
            .await
            .unwrap();
        assert_eq!(presented, renewed.der.to_vec());
    });
    // A renewal whose key belongs to another certificate is refused; the
    // pair in service stays, and the log and status say so.
    let other = issued(&["localhost"]);
    install(&served.files, &other.cert, &renewed.key);
    runtime.block_on(async {
        let (presented, _) = exchange(port, &renewed.der, &get_asset(port))
            .await
            .unwrap();
        assert_eq!(presented, renewed.der.to_vec());
    });
    let problem = served
        .runtime
        .daemon
        .web
        .locked()
        .as_ref()
        .and_then(|web| web.certificate_problem.clone())
        .unwrap();
    assert!(problem.contains("does not serve certificate"), "{problem}");
    assert!(
        problem.contains("previous certificate is still served"),
        "{problem}"
    );
    // This exchange checks the reported TLS state. The default status budget
    // can otherwise expire while the hosted test shard schedules this read.
    let status = format!(
        "GET /api/v1/status?deadline=null HTTP/1.1\r\nHost: localhost:{port}\r\nConnection: close\r\n\r\n"
    );
    runtime.block_on(async {
        let (_, response) = exchange(port, &renewed.der, &status).await.unwrap();
        assert!(
            response.contains("does not serve certificate"),
            "{response}"
        );
        assert!(response.contains("\"degraded\""), "{response}");
    });
    // A pair that loads again clears the problem.
    install(&served.files, &other.cert, &other.key);
    runtime.block_on(async {
        let (presented, _) = exchange(port, &other.der, &get_asset(port)).await.unwrap();
        assert_eq!(presented, other.der.to_vec());
    });
    assert_eq!(
        served
            .runtime
            .daemon
            .web
            .locked()
            .as_ref()
            .unwrap()
            .certificate_problem,
        None
    );
    served.stop();
}

/// Sign-in serves a listener off loopback, where the token guards it; the
/// exchange is the one that listener's router answers under TLS.
#[test]
fn sign_in_over_tls_sets_a_secure_cookie_and_wants_an_https_origin() {
    let first = issued(&["localhost"]);
    let served = Served::start(&first);
    let port = served.server.origin.port;
    let web = Arc::new(Web {
        daemon: Arc::clone(&served.runtime.daemon),
        key: "abc123def456".into(),
        token: Some("synthetic-token".into()),
        port,
    });
    let sign_in = |origin: String| {
        Http::post("/auth")
            .header(header::HOST, format!("localhost:{port}"))
            .header(header::ORIGIN, origin)
            .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
            .body(Body::from("token=synthetic-token"))
            .unwrap()
    };
    rt().block_on(async {
        let response = router(Arc::clone(&web))
            .oneshot(sign_in(format!("https://localhost:{port}")))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NO_CONTENT);
        let cookies: Vec<&str> = response
            .headers()
            .get_all(header::SET_COOKIE)
            .iter()
            .map(|cookie| cookie.to_str().unwrap())
            .collect();
        assert!(!cookies.is_empty());
        assert!(
            cookies
                .iter()
                .all(|cookie| cookie.ends_with("; Secure") || cookie.contains("; Secure;")),
            "{cookies:?}"
        );
        let response = router(web)
            .oneshot(sign_in(format!("http://localhost:{port}")))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
    });
    served.stop();
}
