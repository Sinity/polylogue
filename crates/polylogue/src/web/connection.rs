//! A connection, plain or TLS, carries its disconnect signal into each HTTP
//! request.
use axum::extract::connect_info::Connected;
use polylogue_store::cancellation::Cancellation;
use std::io;
use std::os::fd::AsFd;
use std::pin::Pin;
use std::task::{Context, Poll};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

/// The connection's disconnect signal, and its two ends (the peer's, then
/// this listener's) when the socket could name them.
#[derive(Clone, Debug)]
pub(super) struct Peer(
    pub Cancellation,
    pub Option<(std::net::SocketAddr, std::net::SocketAddr)>,
);

impl Connected<axum::serve::IncomingStream<'_, super::OwnerListener>> for Peer {
    fn connect_info(stream: axum::serve::IncomingStream<'_, super::OwnerListener>) -> Self {
        stream.io().peer.clone()
    }
}

/// The connection's byte stream: plain TCP, or TLS over it.
pub(super) enum Stream {
    Plain(tokio::net::TcpStream),
    Tls(Box<tokio_rustls::server::TlsStream<tokio::net::TcpStream>>),
}

impl Stream {
    fn tcp(&self) -> &tokio::net::TcpStream {
        match self {
            Self::Plain(stream) => stream,
            Self::Tls(stream) => stream.get_ref().0,
        }
    }
}

pub(super) struct Connection {
    stream: Stream,
    peer: Peer,
    watch: tokio::task::JoinHandle<()>,
}

impl Connection {
    /// `cancellation` is cancelled when the peer disconnects; it derives
    /// from the archive's stop request, so a stop reaches it too.
    pub(super) fn new(stream: Stream, cancellation: Cancellation) -> io::Result<Self> {
        let report = |error: &io::Error| {
            polylogue_store::log!(warning, "web reader connection setup failed: {error}");
        };
        let owned = stream
            .tcp()
            .as_fd()
            .try_clone_to_owned()
            .inspect_err(report)?;
        // SAFETY: this privately owned descriptor stays open and unchanged
        // until AsyncFd is dropped.
        #[allow(unsafe_code)]
        let fd = unsafe { tokio::io::unix::AsyncFd::register(owned) }
            .map_err(io::Error::from)
            .inspect_err(report)?;
        let ends = stream
            .tcp()
            .peer_addr()
            .ok()
            .zip(stream.tcp().local_addr().ok());
        let peer = Peer(cancellation, ends);
        let cancellation = peer.0.clone();
        let watch = tokio::spawn(async move {
            loop {
                match fd.readable().await {
                    Ok(mut ready) => {
                        if ready.ready().is_read_closed() || ready.ready().is_error() {
                            cancellation.cancel();
                            break;
                        }
                        ready.clear_ready();
                    }
                    Err(_) => {
                        cancellation.cancel();
                        break;
                    }
                }
            }
        });
        Ok(Self {
            stream,
            peer,
            watch,
        })
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        self.peer.0.cancel();
        self.watch.abort();
    }
}

impl AsyncRead for Connection {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match &mut self.stream {
            Stream::Plain(stream) => Pin::new(stream).poll_read(cx, buffer),
            Stream::Tls(stream) => Pin::new(stream.as_mut()).poll_read(cx, buffer),
        }
    }
}

impl AsyncWrite for Connection {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        match &mut self.stream {
            Stream::Plain(stream) => Pin::new(stream).poll_write(cx, bytes),
            Stream::Tls(stream) => Pin::new(stream.as_mut()).poll_write(cx, bytes),
        }
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match &mut self.stream {
            Stream::Plain(stream) => Pin::new(stream).poll_flush(cx),
            Stream::Tls(stream) => Pin::new(stream.as_mut()).poll_flush(cx),
        }
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match &mut self.stream {
            Stream::Plain(stream) => Pin::new(stream).poll_shutdown(cx),
            Stream::Tls(stream) => Pin::new(stream.as_mut()).poll_shutdown(cx),
        }
    }
}
