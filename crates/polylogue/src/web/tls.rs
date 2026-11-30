//! The web listener's TLS: a certificate chain and key from two PEM files
//! (`[http] tls_cert` and `tls_key`), reread when either file changes so a
//! renewed certificate is served without a restart. A renewed pair that
//! does not load leaves the previous one in service; the daemon log and
//! `status` say so until the files load.

use crate::config::TlsFiles;
use polylogue_model::LockExt as _;
use std::os::unix::fs::MetadataExt;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio_rustls::rustls;
use tokio_rustls::rustls::pki_types::pem::PemObject;
use tokio_rustls::rustls::pki_types::{CertificateDer, PrivateKeyDer};
use tokio_rustls::rustls::sign::CertifiedKey;

/// How long a client has to finish its handshake before it is dropped.
pub(super) const HANDSHAKE_LIMIT: Duration = Duration::from_secs(10);

/// How often the files are checked when no connection arrives, so a renewal
/// that does not load reaches the log and `status` without traffic.
pub(super) const CHECK_EVERY: Duration = Duration::from_secs(60);

/// A certificate chain and its key, loaded and checked to match.
pub(crate) struct Pair {
    key: Arc<CertifiedKey>,
    /// The DNS names of the end-entity certificate, wildcards left out, in
    /// the certificate's order.
    pub names: Vec<String>,
}

impl Pair {
    /// Reads and parses both files; the problem names the file at fault.
    pub(crate) fn load(files: &TlsFiles) -> Result<Self, String> {
        let cert_problem = |problem: &dyn std::fmt::Display| {
            format!("TLS certificate {}: {problem}", files.cert.display())
        };
        let chain = CertificateDer::pem_file_iter(&files.cert)
            .map_err(|error| cert_problem(&error))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| cert_problem(&error))?;
        if chain.is_empty() {
            return Err(cert_problem(&"holds no PEM certificate"));
        }
        let key = PrivateKeyDer::from_pem_file(&files.key)
            .map_err(|error| format!("TLS key {}: {error}", files.key.display()))?;
        let key = CertifiedKey::from_der(chain, key, &provider()).map_err(|error| {
            format!(
                "TLS key {} does not serve certificate {}: {error}",
                files.key.display(),
                files.cert.display()
            )
        })?;
        let names = webpki::EndEntityCert::try_from(&key.cert[0])
            .map(|cert| {
                cert.valid_dns_names()
                    .filter(|name| !name.starts_with('*'))
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self {
            key: Arc::new(key),
            names,
        })
    }
}

/// The ring provider, which reqwest builds too.
fn provider() -> rustls::crypto::CryptoProvider {
    rustls::crypto::ring::default_provider()
}

/// What identifies a file's contents without reading it.
type Stamp = Option<[(u64, u64, i64, i64, u64); 2]>;

fn stamp(files: &TlsFiles) -> Stamp {
    let one = |path: &std::path::Path| {
        let meta = std::fs::metadata(path).ok()?;
        Some((
            meta.dev(),
            meta.ino(),
            meta.mtime(),
            meta.mtime_nsec(),
            meta.len(),
        ))
    };
    Some([one(&files.cert)?, one(&files.key)?])
}

/// The pair in service and the files it came from.
pub(crate) struct Certificates {
    files: TlsFiles,
    state: Mutex<State>,
    /// The listener as `status` reports it; its certificate problem is set
    /// here.
    listening: super::Listening,
}

struct State {
    /// The files' stamp when the pair in service was loaded.
    loaded: Stamp,
    key: Arc<CertifiedKey>,
    /// The stamp of files that did not load, so they are not reread until
    /// they change again.
    refused: Option<Stamp>,
}

impl std::fmt::Debug for Certificates {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Certificates")
            .field("files", &self.files)
            .finish_non_exhaustive()
    }
}

impl Certificates {
    /// Loads the pair; its DNS names come back with it.
    pub(crate) fn load(
        files: TlsFiles,
        listening: super::Listening,
    ) -> Result<(Arc<Self>, Vec<String>), String> {
        let loaded = stamp(&files);
        let pair = Pair::load(&files)?;
        let certificates = Arc::new(Self {
            files,
            state: Mutex::new(State {
                loaded,
                key: pair.key,
                refused: None,
            }),
            listening,
        });
        Ok((certificates, pair.names))
    }

    /// The server configuration that resolves every handshake to the pair
    /// in service, checking the files first.
    pub(crate) fn server_config(self: &Arc<Self>) -> Result<Arc<rustls::ServerConfig>, String> {
        let mut config = rustls::ServerConfig::builder_with_provider(Arc::new(provider()))
            .with_safe_default_protocol_versions()
            .map_err(|error| error.to_string())?
            .with_no_client_auth()
            .with_cert_resolver(Arc::clone(self) as Arc<dyn rustls::server::ResolvesServerCert>);
        // The server speaks HTTP/1.1 only.
        config.alpn_protocols = vec![b"http/1.1".to_vec()];
        Ok(Arc::new(config))
    }

    /// The pair to serve: the files are reread when they changed since the
    /// pair in service or since a pair that did not load.
    pub(crate) fn current(&self) -> Arc<CertifiedKey> {
        let mut state = self.state.locked();
        let now = stamp(&self.files);
        if now == state.loaded || Some(now) == state.refused {
            return Arc::clone(&state.key);
        }
        let loaded = now.ok_or_else(|| {
            format!(
                "TLS files {} and {} cannot be read",
                self.files.cert.display(),
                self.files.key.display()
            )
        });
        match loaded.and_then(|_| Pair::load(&self.files)) {
            Ok(pair) => {
                state.loaded = now;
                state.key = pair.key;
                state.refused = None;
                if let Some(web) = self.listening.locked().as_mut() {
                    web.certificate_problem = None;
                }
                polylogue_store::log!(
                    info,
                    "web reader: serving the TLS certificate reread from {}",
                    self.files.cert.display()
                );
            }
            Err(problem) => {
                state.refused = Some(now);
                let problem = format!("{problem}; the previous certificate is still served");
                polylogue_store::log!(warning, "web reader: {problem}");
                if let Some(web) = self.listening.locked().as_mut() {
                    web.certificate_problem = Some(problem);
                }
            }
        }
        Arc::clone(&state.key)
    }
}

impl rustls::server::ResolvesServerCert for Certificates {
    fn resolve(&self, _hello: rustls::server::ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(self.current())
    }
}
