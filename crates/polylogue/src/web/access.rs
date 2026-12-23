//! Who may talk to the HTTP port. Loopback
//! alone does not stop a web page in the operator's browser from reaching
//! the port, so every request is checked:
//!
//! - the `Host` header names this listener (stops DNS rebinding);
//! - on a loopback bind, the connection's peer belongs to the operator's
//!   uid, and nothing else is asked;
//! - off loopback, where any peer connects, every route but sign-in and the
//!   assets needs the archive's access token, as the cookie named after the
//!   archive key or a bearer header.

use std::fs;
use std::io;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

pub(super) fn verify_platform() -> io::Result<()> {
    if cfg!(target_os = "linux") {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "the web reader requires Linux TCP owner and peer process evidence",
        ))
    }
}

/// Where a browser reaches the listener.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Origin {
    pub tls: bool,
    /// A DNS name, an IPv4 address or a bracketed IPv6 address.
    pub host: String,
    pub port: u16,
}

impl Origin {
    /// The listener's origin. Under TLS a browser checks the name against
    /// the certificate, so off loopback the host is the certificate's first
    /// DNS name and on loopback `localhost` when the certificate names it;
    /// otherwise it is the bound address (loopback for a wildcard bind).
    pub fn of(bind: std::net::IpAddr, port: u16, names: Option<&[String]>) -> Self {
        let address = |ip: std::net::IpAddr| match ip {
            std::net::IpAddr::V4(v4) if v4.is_unspecified() => "127.0.0.1".to_owned(),
            std::net::IpAddr::V6(v6) if v6.is_unspecified() => "[::1]".to_owned(),
            std::net::IpAddr::V4(v4) => v4.to_string(),
            std::net::IpAddr::V6(v6) => format!("[{v6}]"),
        };
        let named = names.and_then(|names| {
            if bind.is_loopback() {
                names
                    .iter()
                    .find(|name| name.eq_ignore_ascii_case("localhost"))
            } else {
                names.first()
            }
        });
        Self {
            tls: names.is_some(),
            host: named.cloned().unwrap_or_else(|| address(bind)),
            port,
        }
    }
}

impl std::fmt::Display for Origin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let scheme = if self.tls { "https" } else { "http" };
        write!(f, "{scheme}://{}:{}", self.host, self.port)
    }
}

/// Writes the port and origin files, and the token file for a listener
/// that has a token (mode 0600), for clients that open the reader.
pub fn write_access_files(dir: &Path, token: Option<&str>, origin: &Origin) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    match token {
        Some(token) => write_private(&dir.join("token"), token)?,
        None => match fs::remove_file(dir.join("token")) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => {}
        },
    }
    write_private(&dir.join("origin"), &origin.to_string())?;
    write_private(&dir.join("port"), &origin.port.to_string())
}

fn write_private(path: &Path, text: &str) -> io::Result<()> {
    polylogue_engine::atomic_write::write_atomic(path, text.as_bytes(), None)
}

/// The running reader's entry point, as written by that archive's daemon:
/// its sign-in with the token where it has one. Verify the listener before
/// disclosing its token.
pub fn reader_url(paths: &crate::config::Paths, root: &Path) -> io::Result<String> {
    let dir = paths.runtime_dir(root);
    reader_url_in(&dir, None)
}

/// As [`reader_url`], opening `session`'s page. A listener with a token is
/// entered through its sign-in, which names no page.
pub(crate) fn reader_url_in(
    dir: &Path,
    session: Option<&polylogue_model::SessionId>,
) -> io::Result<String> {
    verify_platform()?;
    let token = match fs::read_to_string(dir.join("token")) {
        Ok(token) => Some(token),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    let port = fs::read_to_string(dir.join("port"))?
        .trim()
        .parse::<u16>()
        .map_err(|error| {
            io::Error::other(format!("the reader port file is unreadable: {error}"))
        })?;
    let origin = fs::read_to_string(dir.join("origin"))?;
    let Some(me) = my_uid() else {
        return Err(io::Error::other("cannot read this uid"));
    };
    let owners = listener_owners(port);
    if owners.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotConnected,
            "no reader listens on the recorded port",
        ));
    }
    if owners.iter().any(|owner| *owner != me) {
        return Err(io::Error::other(
            "another user owns a listener on the recorded port",
        ));
    }
    Ok(match token {
        Some(token) => format!("{}/auth#{}", origin.trim(), token.trim()),
        None => {
            let mut url = reqwest::Url::parse(origin.trim()).map_err(io::Error::other)?;
            if let (Some(session), Ok(mut path)) = (session, url.path_segments_mut()) {
                path.clear().push("s").push(&session.to_string());
            }
            url.into()
        }
    })
}

/// Whether a `Host` header (or an origin's authority) names this
/// listener. An authority without a port names the scheme's default port:
/// 443 under TLS, 80 without.
pub fn host_allowed(host: Option<&str>, listen: SocketAddr, tls: bool) -> bool {
    let Some((name, port)) = host.and_then(|host| authority(host, tls)) else {
        return false;
    };
    if port != listen.port() {
        return false;
    }
    // Off loopback the listener answers whatever name reaches it; every
    // route but sign-in and assets needs the token there, which a rebound
    // page does not have. On loopback, where no token is asked, only the
    // loopback names are answered, so a rebound page cannot reach it.
    !listen.ip().is_loopback()
        || ["127.0.0.1", "localhost", "[::1]"]
            .iter()
            .any(|known| known.eq_ignore_ascii_case(name))
}

/// Whether an origin's authority and the `Host` header name the same
/// place, a default port written or not.
pub fn same_authority(origin: &str, host: Option<&str>, tls: bool) -> bool {
    host.and_then(|host| authority(host, tls))
        .zip(authority(origin, tls))
        .is_some_and(|((a, p), (b, q))| a.eq_ignore_ascii_case(b) && p == q)
}

/// The name and port of `host[:port]`, with the scheme's default port.
fn authority(host: &str, tls: bool) -> Option<(&str, u16)> {
    let (name, port) = if host.starts_with('[') {
        let end = host.find(']')? + 1;
        (&host[..end], &host[end..])
    } else {
        host.find(':')
            .map_or((host, ""), |at| (&host[..at], &host[at..]))
    };
    if name.is_empty() {
        return None;
    }
    let port = match port {
        "" => {
            if tls {
                443
            } else {
                80
            }
        }
        port => port.strip_prefix(':')?.parse().ok()?,
    };
    Some((name, port))
}

/// Whether an accepted connection is admitted. On a loopback bind only
/// this user's own processes are (`owner` reads the peer socket's owner);
/// off loopback every peer is, since a token is mandatory there and is
/// asked for on every route but sign-in and assets.
pub fn admits(bind: std::net::IpAddr, owner: impl FnOnce() -> Option<u32>, uid: u32) -> bool {
    !bind.is_loopback() || owner() == Some(uid)
}

/// The cookie that carries the token for this archive. Cookies are not
/// kept apart by port (RFC 6265 §8.5), so the name carries the key.
pub fn cookie_name(key: &str) -> String {
    format!("polylogue_{key}")
}

/// The token from a `Cookie` header, if it carries this archive's cookie.
pub fn cookie_token<'a>(header: Option<&'a str>, name: &str) -> Option<&'a str> {
    header?.split(';').find_map(|part| {
        let (k, v) = part.trim().split_once('=')?;
        (k == name).then_some(v)
    })
}

/// Compares in time independent of where the inputs first differ.
pub fn same_secret(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

/// The uid that owns the peer's end of an accepted connection, from
/// `/proc/net/tcp{,6}`: the entry whose local address is `peer` and whose
/// remote address is `server`, this listener's end. Both ends must match:
/// the kernel keeps closed connections in `TIME_WAIT` under uid 0, and one
/// local port can carry connections to other destinations owned by other
/// users.
pub fn socket_owner(peer: SocketAddr, server: SocketAddr) -> Option<u32> {
    peer_socket(peer, server).map(|socket| socket.uid)
}

/// The process holding the peer's end of an accepted loopback connection:
/// the one with a descriptor on the socket [`socket_owner`] finds. TCP has
/// no peer credential, so the socket's inode is looked up in every
/// process's descriptors; `None` when no process of this user holds it (it
/// exited, or `/proc` hides it). A socket shared by several processes is
/// held by the first found.
pub fn peer_process(peer: SocketAddr, server: SocketAddr) -> Option<u32> {
    let inode = peer_socket(peer, server)?.inode;
    if inode == 0 {
        return None;
    }
    let target = std::ffi::OsString::from(format!("socket:[{inode}]"));
    fs::read_dir("/proc").ok()?.flatten().find_map(|entry| {
        let pid: u32 = entry.file_name().to_str()?.parse().ok()?;
        fs::read_dir(entry.path().join("fd"))
            .ok()?
            .flatten()
            .any(|fd| fs::read_link(fd.path()).is_ok_and(|link| link.as_os_str() == target))
            .then_some(pid)
    })
}

/// The owner and inode of a `/proc/net/tcp{,6}` entry.
struct PeerSocket {
    uid: u32,
    inode: u64,
}

/// The table entry of the peer's end of an accepted connection.
fn peer_socket(peer: SocketAddr, server: SocketAddr) -> Option<PeerSocket> {
    let (file, local, remote) = match (peer, server) {
        (SocketAddr::V4(p), SocketAddr::V4(s)) => ("/proc/net/tcp", v4_hex(p), v4_hex(s)),
        (SocketAddr::V6(p), SocketAddr::V6(s)) => ("/proc/net/tcp6", v6_hex(p), v6_hex(s)),
        _ => return None,
    };
    socket_in(&fs::read_to_string(file).ok()?, &local, &remote).or_else(|| {
        // An IPv4 peer that connected from a dual-stack socket is listed as
        // v4-mapped v6.
        let (SocketAddr::V4(p), SocketAddr::V4(s)) = (peer, server) else {
            return None;
        };
        let mapped = |a: std::net::SocketAddrV4| {
            std::net::SocketAddrV6::new(a.ip().to_ipv6_mapped(), a.port(), 0, 0)
        };
        socket_in(
            &fs::read_to_string("/proc/net/tcp6").ok()?,
            &v6_hex(mapped(p)),
            &v6_hex(mapped(s)),
        )
    })
}

/// The uids owning the sockets listening on `port`, on any address. A
/// client sends the token only when every one is its own, so it never
/// reaches another user's listener on the recorded port, whichever address
/// the origin's name resolves to.
fn listener_owners(port: u16) -> Vec<u32> {
    ["/proc/net/tcp", "/proc/net/tcp6"]
        .iter()
        .filter_map(|file| fs::read_to_string(file).ok())
        .flat_map(|table| listeners_in(&table, port))
        .collect()
}

/// The uids of the sockets listening on `port` in a `/proc/net/tcp` table.
/// State `0A` is LISTEN.
fn listeners_in(table: &str, port: u16) -> Vec<u32> {
    let suffix = format!(":{port:04X}");
    table
        .lines()
        .skip(1)
        .filter_map(|line| {
            let cols: Vec<&str> = line.split_whitespace().collect();
            (cols.get(1)?.ends_with(&suffix) && cols.get(3)? == &"0A")
                .then(|| cols.get(7)?.parse().ok())?
        })
        .collect()
}

/// The uid of the live socket with these local and remote addresses in a
/// `/proc/net/tcp` table. State `06` is `TIME_WAIT`, which has no owner.
fn socket_in(table: &str, local: &str, remote: &str) -> Option<PeerSocket> {
    table.lines().skip(1).find_map(|line| {
        let cols: Vec<&str> = line.split_whitespace().collect();
        (cols.get(1)? == &local && cols.get(2)? == &remote && cols.get(3)? != &"06").then(|| {
            Some(PeerSocket {
                uid: cols.get(7)?.parse().ok()?,
                inode: cols.get(9)?.parse().ok()?,
            })
        })?
    })
}

fn v4_hex(a: std::net::SocketAddrV4) -> String {
    // The kernel prints the address as a host-order u32 in hex.
    let n = u32::from_ne_bytes(a.ip().octets());
    format!("{n:08X}:{:04X}", a.port())
}

fn v6_hex(a: std::net::SocketAddrV6) -> String {
    let o = a.ip().octets();
    let words: String = o
        .chunks(4)
        .map(|c| format!("{:08X}", u32::from_ne_bytes([c[0], c[1], c[2], c[3]])))
        .collect();
    format!("{words}:{:04X}", a.port())
}

/// The calling process's uid.
pub fn my_uid() -> Option<u32> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|l| l.strip_prefix("Uid:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

/// Replaces the archive directory's path with `[archive]` in text served
/// to the browser.
pub fn scrub(text: &str, root: &Path) -> String {
    let root = root.to_string_lossy();
    if root.is_empty() || root == "/" {
        return text.to_owned();
    }
    text.replace(root.as_ref(), "[archive]")
}

/// HTTP hides this host path even when it occurs in a stored value or key.
pub(super) fn scrub_value(value: &mut serde_json::Value, root: &Path) {
    match value {
        serde_json::Value::String(text) => *text = scrub(text, root),
        serde_json::Value::Array(values) => {
            values.iter_mut().for_each(|value| scrub_value(value, root))
        }
        serde_json::Value::Object(object) => {
            let original = std::mem::take(object);
            // Original keys keep their names when a transformed key collides.
            let (unchanged, changed): (Vec<_>, Vec<_>) = original
                .into_iter()
                .map(|(key, value)| (scrub(&key, root), key, value))
                .partition(|(scrubbed, key, _)| scrubbed == key);
            for (base, _, mut value) in unchanged.into_iter().chain(changed) {
                scrub_value(&mut value, root);
                let mut key = base.clone();
                let mut ordinal = 2;
                while object.contains_key(&key) {
                    key = format!("{base} #{ordinal}");
                    ordinal += 1;
                }
                object.insert(key, value);
            }
        }
        _ => {}
    }
}

/// Only one declared media type is accepted; parameters such as UTF-8 do
/// not change the body format. Duplicate headers cannot select a parser.
pub(super) fn content_type(headers: &axum::http::HeaderMap, expected: &str) -> bool {
    let mut values = headers.get_all(axum::http::header::CONTENT_TYPE).iter();
    let Some(value) = values.next() else {
        return false;
    };
    values.next().is_none()
        && value.to_str().ok().is_some_and(|value| {
            value
                .split(';')
                .next()
                .is_some_and(|value| value.trim().eq_ignore_ascii_case(expected))
        })
}

#[cfg(test)]
mod tests;
