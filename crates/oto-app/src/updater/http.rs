//! A tiny synchronous HTTPS client for the updater.
//!
//! On macOS this is an ephemeral `NSURLSession` (no cookies, no credentials, no cache), so it
//! honours the system's proxy settings, PAC files and trust roots, which apps launched from
//! Finder or a LaunchAgent don't get from `HTTPS_PROXY`. A delegate validates every redirect
//! hop (`https://` only, port 443, no credentials, at most 5 hops) before it is followed, and
//! enforces the byte cap on each chunk as it arrives, so an oversized or endless response is
//! cut off early. Requests carry `User-Agent: Oto/<version>` and nothing that identifies the
//! machine or user.
//!
//! On Linux it is `ureq` 3 over `rustls` (ring provider) trusting the system's roots through
//! `rustls-platform-verifier`, with the same invariants: `ureq` follows no redirects itself and
//! keeps no cookies; [`transfer`] validates every hop, counts them, caps the body as it streams,
//! and bounds connect, idle and total time, checking the cancel flag between chunks.

// Built without the `updater` feature (distro packages), Linux has no transport: the shared
// bookkeeping below is then only used by the tests.
#![cfg_attr(all(target_os = "linux", not(feature = "updater")), allow(dead_code))]

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc;
use std::time::Duration;

/// Connect/request and whole-request timeout for `update.json`.
pub const MANIFEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Idle timeout while downloading the archive.
pub const ARCHIVE_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
/// Whole-download timeout for the archive.
pub const ARCHIVE_TIMEOUT: Duration = Duration::from_secs(300);

/// The error a cancelled transfer returns.
pub const CANCELLED: &str = "Cancelled.";

/// The `User-Agent` every request carries.
pub fn user_agent() -> String {
    format!("Oto/{}", env!("CARGO_PKG_VERSION"))
}

/// Synchronous HTTPS GETs. Implementations validate `url` and every redirect with
/// [`oto_sign::manifest::validate_redirect_url`].
pub trait Transport: Send + Sync {
    /// The body of `url`, at most `max_bytes`. Status other than 200 is an error.
    fn get_bytes(
        &self,
        url: &str,
        max_bytes: usize,
        cancel: &AtomicBool,
    ) -> Result<Vec<u8>, String>;

    /// Streams `url` into a new file `dest` (mode 0600, replaced if present). Fails, removing
    /// `dest`, unless exactly `expected_size` bytes arrive; never accepts more than `max_bytes`.
    /// `on_progress(received, expected_size)` is called from the calling thread.
    fn download_file(
        &self,
        url: &str,
        dest: &Path,
        expected_size: u64,
        max_bytes: u64,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(u64, u64),
    ) -> Result<(), String>;
}

/// The transport for this platform.
pub fn system_transport() -> Box<dyn Transport> {
    #[cfg(target_os = "macos")]
    {
        Box::new(UrlSessionTransport)
    }
    #[cfg(all(target_os = "linux", feature = "updater"))]
    {
        Box::new(UreqTransport::new())
    }
    #[cfg(not(any(target_os = "macos", all(target_os = "linux", feature = "updater"))))]
    {
        Box::new(UnsupportedTransport)
    }
}

/// Where the received bytes go.
pub(crate) enum Sink {
    Memory(Vec<u8>),
    File(std::fs::File),
}

/// Transfer bookkeeping shared by the delegate (on the session's queue) and the waiting caller.
pub(crate) struct Progress {
    sink: Sink,
    max_bytes: u64,
    received: u64,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    hops: usize,
    /// The first error; later ones are ignored.
    error: Option<String>,
    done: bool,
}

impl Progress {
    fn new(sink: Sink, max_bytes: u64) -> Self {
        Self {
            sink,
            max_bytes,
            received: 0,
            hops: 0,
            error: None,
            done: false,
        }
    }

    fn fail(&mut self, e: impl Into<String>) {
        if self.error.is_none() {
            self.error = Some(e.into());
        }
    }

    /// Redirect hop to `url`: true if it may be followed.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    fn redirect(&mut self, url: Option<&str>) -> bool {
        self.hops += 1;
        if self.hops > oto_sign::manifest::MAX_REDIRECTS {
            self.fail("Too many redirects.");
            return false;
        }
        match url.map(oto_sign::manifest::validate_redirect_url) {
            Some(Ok(())) => true,
            Some(Err(e)) => {
                self.fail(format!("Refused a redirect: {e}"));
                false
            }
            None => {
                self.fail("Refused a redirect without a URL.");
                false
            }
        }
    }

    /// Response headers: true to receive the body.
    fn response(&mut self, status: Option<i64>, expected_len: i64) -> bool {
        match status {
            Some(200) => {}
            Some(s) => {
                self.fail(format!("The server answered HTTP {s}."));
                return false;
            }
            None => {
                self.fail("Not an HTTP response.");
                return false;
            }
        }
        if expected_len > 0 && expected_len as u64 > self.max_bytes {
            self.fail("The download is larger than expected.");
            return false;
        }
        true
    }

    /// One chunk: false to cancel the transfer.
    fn data(&mut self, chunk: &[u8]) -> bool {
        if self.error.is_some() {
            return false;
        }
        let len = chunk.len() as u64;
        if self.received + len > self.max_bytes {
            self.fail("The download is larger than expected.");
            return false;
        }
        let res = match &mut self.sink {
            Sink::Memory(v) => {
                v.extend_from_slice(chunk);
                Ok(())
            }
            Sink::File(f) => std::io::Write::write_all(f, chunk),
        };
        if let Err(e) = res {
            self.fail(format!("Couldn't save the download: {e}"));
            return false;
        }
        self.received += len;
        true
    }

    fn complete(&mut self, error: Option<String>) {
        if let Some(e) = error {
            self.fail(e);
        }
        self.done = true;
    }
}

#[cfg(not(any(target_os = "macos", all(target_os = "linux", feature = "updater"))))]
pub struct UnsupportedTransport;

#[cfg(not(any(target_os = "macos", all(target_os = "linux", feature = "updater"))))]
impl Transport for UnsupportedTransport {
    fn get_bytes(&self, _: &str, _: usize, _: &AtomicBool) -> Result<Vec<u8>, String> {
        Err("Checking for updates isn't supported on this platform yet.".into())
    }
    fn download_file(
        &self,
        _: &str,
        _: &Path,
        _: u64,
        _: u64,
        _: &AtomicBool,
        _: &mut dyn FnMut(u64, u64),
    ) -> Result<(), String> {
        Err("Updating isn't supported on this platform yet.".into())
    }
}

#[cfg(target_os = "macos")]
pub use macos::UrlSessionTransport;

// ---------------------------------------------------------------------------------------------
// Redirects, caps, timeouts and cancellation over any one-request fetcher (Linux)

/// One HTTP response, with no redirect followed.
#[cfg_attr(not(all(target_os = "linux", feature = "updater")), allow(dead_code))]
pub(crate) struct Response {
    pub status: u16,
    /// The `Location` header, for a redirect.
    pub location: Option<String>,
    /// The `Content-Length` header, if any.
    pub content_length: Option<u64>,
    pub body: Box<dyn std::io::Read + Send>,
}

/// Makes one GET request to an already validated `https://` URL, following no redirects and
/// sending no cookies or credentials. [`transfer`] does everything else.
#[cfg_attr(not(all(target_os = "linux", feature = "updater")), allow(dead_code))]
pub(crate) trait Fetch: Send + Sync {
    fn open(&self, url: &str) -> Result<Response, String>;
}

/// Bounds of one transfer.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(all(target_os = "linux", feature = "updater")), allow(dead_code))]
pub(crate) struct Limits {
    pub max_bytes: u64,
    /// No byte (or response) for this long fails the transfer.
    pub idle: Duration,
    /// The whole transfer, redirects included.
    pub total: Duration,
}

/// What the request worker reports.
enum Msg {
    /// A `200` response announcing this length.
    Head(Option<u64>),
    Chunk(Vec<u8>),
    Done,
    Failed(String),
}

/// A URI reference split into its RFC 3986 components (appendix B): scheme, authority, path,
/// query and fragment. Absent components are `None`; the path is always there (maybe empty).
struct UriRef<'a> {
    scheme: Option<&'a str>,
    authority: Option<&'a str>,
    path: &'a str,
    query: Option<&'a str>,
    fragment: Option<&'a str>,
}

impl<'a> UriRef<'a> {
    fn parse(s: &'a str) -> Self {
        let (s, fragment) = match s.split_once('#') {
            Some((a, f)) => (a, Some(f)),
            None => (s, None),
        };
        let (s, query) = match s.split_once('?') {
            Some((a, q)) => (a, Some(q)),
            None => (s, None),
        };
        // A scheme is `ALPHA *( ALPHA / DIGIT / "+" / "-" / "." )` before the first `:`, which
        // must come before any `/`.
        let (scheme, s) = match s.split_once(':') {
            Some((sc, rest))
                if sc.starts_with(|c: char| c.is_ascii_alphabetic())
                    && sc
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')) =>
            {
                (Some(sc), rest)
            }
            _ => (None, s),
        };
        let (authority, path) = match s.strip_prefix("//") {
            Some(rest) => {
                let end = rest.find('/').unwrap_or(rest.len());
                (Some(&rest[..end]), &rest[end..])
            }
            None => (None, s),
        };
        Self {
            scheme,
            authority,
            path,
            query,
            fragment,
        }
    }
}

/// RFC 3986 §5.2.4: removes `.` and `..` segments from `path`.
fn remove_dot_segments(path: &str) -> String {
    let mut input = path;
    let mut out = String::with_capacity(path.len());
    let pop_last = |out: &mut String| {
        let cut = out.rfind('/').unwrap_or(0);
        out.truncate(cut);
    };
    while !input.is_empty() {
        if let Some(rest) = input.strip_prefix("../") {
            input = rest;
        } else if let Some(rest) = input.strip_prefix("./") {
            input = rest;
        } else if input.starts_with("/./") {
            input = &input[2..];
        } else if input == "/." {
            input = "/";
        } else if input.starts_with("/../") {
            input = &input[3..];
            pop_last(&mut out);
        } else if input == "/.." {
            input = "/";
            pop_last(&mut out);
        } else if input == "." || input == ".." {
            input = "";
        } else {
            // Move the first segment (with its leading `/`, if any) to the output.
            let from = usize::from(input.starts_with('/'));
            let end = input[from..].find('/').map_or(input.len(), |i| from + i);
            out.push_str(&input[..end]);
            input = &input[end..];
        }
    }
    out
}

/// RFC 3986 §5.2.3: merges a relative-path reference with the base's path.
fn merge_paths(base_authority: bool, base_path: &str, rel: &str) -> String {
    if base_authority && base_path.is_empty() {
        format!("/{rel}")
    } else {
        let dir = base_path.rfind('/').map_or("", |i| &base_path[..=i]);
        format!("{dir}{rel}")
    }
}

/// Resolves a `Location` against the URL that answered with it, per RFC 3986 §5.2 (absolute,
/// scheme-relative, absolute-path, relative-path, query-only and fragment-only references, with
/// dot segments removed). The result is validated by the caller.
#[cfg_attr(not(all(target_os = "linux", feature = "updater")), allow(dead_code))]
pub(crate) fn resolve_location(base: &str, location: &str) -> String {
    let b = UriRef::parse(base);
    let r = UriRef::parse(location);
    let (scheme, authority, path, query);
    if r.scheme.is_some() {
        scheme = r.scheme;
        authority = r.authority;
        path = remove_dot_segments(r.path);
        query = r.query;
    } else {
        scheme = b.scheme;
        if r.authority.is_some() {
            authority = r.authority;
            path = remove_dot_segments(r.path);
            query = r.query;
        } else {
            authority = b.authority;
            if r.path.is_empty() {
                path = b.path.to_owned();
                query = r.query.or(b.query);
            } else {
                path = if r.path.starts_with('/') {
                    remove_dot_segments(r.path)
                } else {
                    remove_dot_segments(&merge_paths(b.authority.is_some(), b.path, r.path))
                };
                query = r.query;
            }
        }
    }
    // §5.3: recomposition.
    let mut out = String::with_capacity(base.len() + location.len());
    if let Some(s) = scheme {
        out.push_str(s);
        out.push(':');
    }
    if let Some(a) = authority {
        out.push_str("//");
        out.push_str(a);
    }
    out.push_str(&path);
    if let Some(q) = query {
        out.push('?');
        out.push_str(q);
    }
    if let Some(f) = r.fragment {
        out.push('#');
        out.push_str(f);
    }
    out
}

/// Follows up to [`oto_sign::manifest::MAX_REDIRECTS`] redirects, validating every hop with
/// [`oto_sign::manifest::validate_redirect_url`] before requesting it, then streams the `200`
/// body to `tx`.
fn request_worker(fetch: &dyn Fetch, first: &str, max_bytes: u64, tx: &mpsc::SyncSender<Msg>) {
    let mut url = first.to_owned();
    let mut hops = 0;
    let fail = |e: String| {
        let _ = tx.send(Msg::Failed(e));
    };
    let mut resp = loop {
        let r = match fetch.open(&url) {
            Ok(r) => r,
            Err(e) => return fail(e),
        };
        if !matches!(r.status, 301 | 302 | 303 | 307 | 308) {
            break r;
        }
        hops += 1;
        if hops > oto_sign::manifest::MAX_REDIRECTS {
            return fail("Too many redirects.".into());
        }
        let Some(loc) = r.location else {
            return fail("Refused a redirect without a URL.".into());
        };
        let next = resolve_location(&url, &loc);
        if let Err(e) = oto_sign::manifest::validate_redirect_url(&next) {
            return fail(format!("Refused a redirect: {e}"));
        }
        url = next;
    };
    if resp.status != 200 {
        return fail(format!("The server answered HTTP {}.", resp.status));
    }
    if resp.content_length.is_some_and(|n| n > max_bytes) {
        return fail("The download is larger than expected.".into());
    }
    if tx.send(Msg::Head(resp.content_length)).is_err() {
        return;
    }
    let mut buf = vec![0u8; 64 * 1024];
    let mut got = 0u64;
    loop {
        match resp.body.read(&mut buf) {
            Ok(0) => {
                let _ = tx.send(Msg::Done);
                return;
            }
            Ok(n) => {
                got += n as u64;
                // Never read (much) past the cap, even if the caller is slow to notice.
                if got > max_bytes {
                    return fail("The download is larger than expected.".into());
                }
                if tx.send(Msg::Chunk(buf[..n].to_vec())).is_err() {
                    return;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return fail(format!("The download failed: {e}")),
        }
    }
}

/// Runs one GET of `url` (validated first) through `fetch` into `sink`. The request runs on a
/// worker thread; this thread enforces the byte cap per chunk, the idle and total timeouts, and
/// checks `cancel` between chunks and at least every 100 ms, so cancelling or a stalled server
/// never blocks the caller beyond that. A worker left behind ends at its own timeouts.
#[cfg_attr(not(all(target_os = "linux", feature = "updater")), allow(dead_code))]
pub(crate) fn transfer(
    fetch: std::sync::Arc<dyn Fetch>,
    url: &str,
    sink: Sink,
    limits: Limits,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(u64),
) -> Result<Progress, String> {
    use std::sync::atomic::Ordering;
    use std::time::Instant;
    oto_sign::manifest::validate_redirect_url(url)?;
    if cancel.load(Ordering::Relaxed) {
        return Err(CANCELLED.into());
    }
    let (tx, rx) = mpsc::sync_channel(8);
    let first = url.to_owned();
    let max = limits.max_bytes;
    std::thread::Builder::new()
        .name("oto-update-http".into())
        .spawn(move || request_worker(&*fetch, &first, max, &tx))
        .map_err(|e| format!("Couldn't start the download: {e}"))?;
    let mut p = Progress::new(sink, limits.max_bytes);
    let start = Instant::now();
    let mut last = start;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED.into());
        }
        let now = Instant::now();
        if now.duration_since(start) >= limits.total || now.duration_since(last) >= limits.idle {
            return Err("The download timed out.".into());
        }
        let wait = Duration::from_millis(100)
            .min(limits.total.saturating_sub(now.duration_since(start)))
            .min(limits.idle.saturating_sub(now.duration_since(last)));
        match rx.recv_timeout(wait) {
            Ok(Msg::Head(len)) => {
                let len = len.map_or(-1, |n| i64::try_from(n).unwrap_or(i64::MAX));
                if !p.response(Some(200), len) {
                    return Err(p.error.take().unwrap_or_default());
                }
                last = Instant::now();
            }
            Ok(Msg::Chunk(c)) => {
                if !p.data(&c) {
                    return Err(p.error.take().unwrap_or_default());
                }
                last = Instant::now();
                on_progress(p.received);
            }
            Ok(Msg::Done) => {
                p.complete(None);
                on_progress(p.received);
                return Ok(p);
            }
            Ok(Msg::Failed(e)) => return Err(e),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err("The connection closed unexpectedly.".into());
            }
        }
    }
}

#[cfg(all(target_os = "linux", feature = "updater"))]
pub use linux::UreqTransport;

#[cfg(all(target_os = "linux", feature = "updater"))]
mod linux {
    use super::{
        ARCHIVE_IDLE_TIMEOUT, ARCHIVE_TIMEOUT, Fetch, Limits, MANIFEST_TIMEOUT, Response, Sink,
        Transport, transfer, user_agent,
    };
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    /// Connecting (DNS included) may take this long.
    pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

    /// One `ureq` agent per transfer: HTTPS only, no redirects followed (the caller validates
    /// each hop), no cookies (the `cookies` feature is off), no credentials (URLs with userinfo
    /// are refused before any request), `rustls` with the ring provider and the system's roots.
    pub(crate) struct UreqFetch {
        agent: ureq::Agent,
    }

    impl UreqFetch {
        pub fn new(idle: Duration, total: Duration) -> Self {
            use ureq::tls::{RootCerts, TlsConfig, TlsProvider};
            // Plan 0005 pins the ring provider (no aws-lc C build). rustls 0.23.48 deprecates its
            // constructor only for lacking post-quantum key exchange, which these downloads don't
            // rely on: every byte is checked against the Ed25519-signed manifest anyway.
            #[allow(deprecated)]
            let provider = rustls::crypto::ring::default_provider();
            let tls = TlsConfig::builder()
                .provider(TlsProvider::Rustls)
                .root_certs(RootCerts::PlatformVerifier)
                .unversioned_rustls_crypto_provider(Arc::new(provider))
                .build();
            let config = ureq::Agent::config_builder()
                .https_only(true)
                .max_redirects(0)
                .max_redirects_will_error(false)
                .save_redirect_history(false)
                .http_status_as_error(false)
                .user_agent(user_agent())
                .timeout_resolve(Some(CONNECT_TIMEOUT))
                .timeout_connect(Some(CONNECT_TIMEOUT))
                .timeout_send_request(Some(idle))
                .timeout_recv_response(Some(idle))
                // The caller's idle bound, per transport read, so a stalled body ends the worker
                // (and closes its socket) when the caller gives up on it, not at `total`.
                // (`timeout_recv_body` is a budget for the whole body, which would cut off large
                // downloads.)
                .timeout_per_read(Some(idle))
                .timeout_global(Some(total))
                .tls_config(tls)
                .build();
            Self {
                agent: config.new_agent(),
            }
        }

        #[cfg(test)]
        pub fn config(&self) -> &ureq::config::Config {
            self.agent.config()
        }
    }

    impl Fetch for UreqFetch {
        fn open(&self, url: &str) -> Result<Response, String> {
            oto_sign::manifest::validate_redirect_url(url)?;
            let resp = self
                .agent
                .get(url)
                .call()
                .map_err(|e| format!("Couldn't reach the update server: {e}"))?;
            let status = resp.status().as_u16();
            let header = |name: &str| {
                resp.headers()
                    .get(name)
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned)
            };
            let location = header("location");
            let content_length = header("content-length").and_then(|v| v.trim().parse().ok());
            let body = Box::new(resp.into_body().into_reader());
            Ok(Response {
                status,
                location,
                content_length,
                body,
            })
        }
    }

    /// The Linux [`Transport`].
    pub struct UreqTransport {
        manifest: Arc<dyn Fetch>,
        archive: Arc<dyn Fetch>,
    }

    impl UreqTransport {
        pub fn new() -> Self {
            Self {
                manifest: Arc::new(UreqFetch::new(MANIFEST_TIMEOUT, MANIFEST_TIMEOUT)),
                archive: Arc::new(UreqFetch::new(ARCHIVE_IDLE_TIMEOUT, ARCHIVE_TIMEOUT)),
            }
        }
    }

    impl Transport for UreqTransport {
        fn get_bytes(
            &self,
            url: &str,
            max_bytes: usize,
            cancel: &AtomicBool,
        ) -> Result<Vec<u8>, String> {
            let p = transfer(
                self.manifest.clone(),
                url,
                Sink::Memory(Vec::new()),
                Limits {
                    max_bytes: max_bytes as u64,
                    idle: MANIFEST_TIMEOUT,
                    total: MANIFEST_TIMEOUT,
                },
                cancel,
                &mut |_| {},
            )?;
            match p.sink {
                Sink::Memory(v) => Ok(v),
                Sink::File(_) => unreachable!(),
            }
        }

        fn download_file(
            &self,
            url: &str,
            dest: &Path,
            expected_size: u64,
            max_bytes: u64,
            cancel: &AtomicBool,
            on_progress: &mut dyn FnMut(u64, u64),
        ) -> Result<(), String> {
            super::download_with(
                self.archive.clone(),
                url,
                dest,
                expected_size,
                Limits {
                    max_bytes: max_bytes.min(expected_size),
                    idle: ARCHIVE_IDLE_TIMEOUT,
                    total: ARCHIVE_TIMEOUT,
                },
                cancel,
                on_progress,
            )
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn the_real_transport_refuses_insecure_urls_before_connecting() {
            let t = UreqTransport::new();
            let no = AtomicBool::new(false);
            for url in [
                "http://github.com/x",
                "https://a@github.com/x",
                "https://a:b@github.com/x",
                "https://github.com:8443/x",
                "https://github.com:80/x",
                "ftp://x/y",
                "file:///etc/passwd",
            ] {
                let e = t.get_bytes(url, 10, &no).unwrap_err();
                assert!(!e.contains("reach"), "{url}: {e}");
            }
            // Fetch itself refuses too, whoever calls it.
            let f = UreqFetch::new(Duration::from_secs(1), Duration::from_secs(1));
            assert!(f.open("http://github.com/").is_err());
        }

        #[test]
        fn the_agent_follows_nothing_and_keeps_its_bounds() {
            let f = UreqFetch::new(Duration::from_secs(7), Duration::from_secs(9));
            let c = f.config();
            assert!(c.https_only());
            assert_eq!(c.max_redirects(), 0);
            assert!(!c.max_redirects_will_error());
            assert!(!c.http_status_as_error());
            assert_eq!(c.timeouts().connect, Some(CONNECT_TIMEOUT));
            assert_eq!(c.timeouts().recv_response, Some(Duration::from_secs(7)));
            assert_eq!(c.timeout_per_read(), Some(Duration::from_secs(7)));
            assert_eq!(c.timeouts().recv_body, None, "large bodies aren't cut off");
            assert_eq!(c.timeouts().global, Some(Duration::from_secs(9)));
        }
    }
}

/// Streams `url` into a new private file `dest` through [`transfer`]; fails, removing `dest`,
/// unless exactly `expected_size` bytes arrive.
#[cfg_attr(not(all(target_os = "linux", feature = "updater")), allow(dead_code))]
pub(crate) fn download_with(
    fetch: std::sync::Arc<dyn Fetch>,
    url: &str,
    dest: &Path,
    expected_size: u64,
    limits: Limits,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(u64, u64),
) -> Result<(), String> {
    let file = create_private_file(dest)?;
    let res = transfer(fetch, url, Sink::File(file), limits, cancel, &mut |n| {
        on_progress(n, expected_size)
    })
    .and_then(|p| finish_file(p.sink, p.received, expected_size));
    if res.is_err() {
        let _ = std::fs::remove_file(dest);
    }
    res
}

#[cfg(target_os = "macos")]
mod macos {
    use super::{CANCELLED, Progress, Sink, Transport, user_agent};
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    use block2::DynBlock;
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2::{AnyThread, DefinedClass, define_class, msg_send};
    use objc2_foundation::{
        NSData, NSError, NSHTTPURLResponse, NSMutableURLRequest, NSObject, NSObjectProtocol,
        NSOperationQueue, NSString, NSURL, NSURLRequest, NSURLRequestCachePolicy, NSURLResponse,
        NSURLSession, NSURLSessionConfiguration, NSURLSessionDataDelegate, NSURLSessionDataTask,
        NSURLSessionDelegate, NSURLSessionResponseDisposition, NSURLSessionTask,
        NSURLSessionTaskDelegate,
    };

    struct Shared {
        state: Mutex<Progress>,
        cv: Condvar,
    }

    impl Shared {
        fn with<R>(&self, f: impl FnOnce(&mut Progress) -> R) -> R {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let r = f(&mut g);
            self.cv.notify_all();
            r
        }
    }

    struct Ivars {
        shared: Arc<Shared>,
    }

    define_class!(
        // SAFETY: NSObject has no subclassing requirements and `Delegate` has no Drop impl.
        #[unsafe(super(NSObject))]
        #[name = "OtoUpdateURLSessionDelegate"]
        #[ivars = Ivars]
        struct Delegate;

        unsafe impl NSObjectProtocol for Delegate {}

        unsafe impl NSURLSessionDelegate for Delegate {}

        unsafe impl NSURLSessionTaskDelegate for Delegate {
            #[unsafe(method(URLSession:task:willPerformHTTPRedirection:newRequest:completionHandler:))]
            unsafe fn will_redirect(
                &self,
                _session: &NSURLSession,
                _task: &NSURLSessionTask,
                _response: &NSHTTPURLResponse,
                request: &NSURLRequest,
                completion: &DynBlock<dyn Fn(*mut NSURLRequest)>,
            ) {
                let url = request
                    .URL()
                    .and_then(|u| u.absoluteString())
                    .map(|s| s.to_string());
                let follow = self.ivars().shared.with(|p| p.redirect(url.as_deref()));
                let next: *mut NSURLRequest = if follow {
                    (request as *const NSURLRequest).cast_mut()
                } else {
                    std::ptr::null_mut()
                };
                completion.call((next,));
            }

            #[unsafe(method(URLSession:task:didCompleteWithError:))]
            fn did_complete(
                &self,
                _session: &NSURLSession,
                _task: &NSURLSessionTask,
                error: Option<&NSError>,
            ) {
                let e = error.map(|e| e.localizedDescription().to_string());
                self.ivars().shared.with(|p| p.complete(e));
            }
        }

        unsafe impl NSURLSessionDataDelegate for Delegate {
            #[unsafe(method(URLSession:dataTask:didReceiveResponse:completionHandler:))]
            unsafe fn did_receive_response(
                &self,
                _session: &NSURLSession,
                _task: &NSURLSessionDataTask,
                response: &NSURLResponse,
                completion: &DynBlock<dyn Fn(NSURLSessionResponseDisposition)>,
            ) {
                let status = response
                    .downcast_ref::<NSHTTPURLResponse>()
                    .map(|r| r.statusCode() as i64);
                let len = response.expectedContentLength();
                let ok = self.ivars().shared.with(|p| p.response(status, len));
                completion.call((if ok {
                    NSURLSessionResponseDisposition::Allow
                } else {
                    NSURLSessionResponseDisposition::Cancel
                },));
            }

            #[unsafe(method(URLSession:dataTask:didReceiveData:))]
            fn did_receive_data(
                &self,
                _session: &NSURLSession,
                task: &NSURLSessionDataTask,
                data: &NSData,
            ) {
                let chunk = data.to_vec();
                if !self.ivars().shared.with(|p| p.data(&chunk)) {
                    task.cancel();
                }
            }
        }
    );

    // SAFETY: the only state is `Arc<Shared>`, behind a mutex.
    unsafe impl Send for Delegate {}
    unsafe impl Sync for Delegate {}

    impl Delegate {
        fn new(shared: Arc<Shared>) -> Retained<Self> {
            let this = Self::alloc().set_ivars(Ivars { shared });
            // SAFETY: NSObject's designated initializer.
            unsafe { msg_send![super(this), init] }
        }
    }

    /// `NSURLSession` with an ephemeral configuration and no cookie, credential or cache
    /// storage. One session per transfer, invalidated when it ends.
    pub struct UrlSessionTransport;

    impl UrlSessionTransport {
        #[allow(clippy::too_many_arguments)]
        fn run(
            &self,
            url: &str,
            sink: Sink,
            max_bytes: u64,
            idle: Duration,
            total: Duration,
            cancel: &AtomicBool,
            on_progress: &mut dyn FnMut(u64),
        ) -> Result<Progress, String> {
            oto_sign::manifest::validate_redirect_url(url)?;
            let ns_url = NSURL::URLWithString(&NSString::from_str(url))
                .ok_or_else(|| format!("Invalid URL {url}"))?;

            let config = NSURLSessionConfiguration::ephemeralSessionConfiguration();
            config.setHTTPCookieStorage(None);
            config.setURLCredentialStorage(None);
            config.setURLCache(None);
            config.setHTTPShouldSetCookies(false);
            config.setRequestCachePolicy(NSURLRequestCachePolicy::ReloadIgnoringLocalCacheData);
            config.setTimeoutIntervalForRequest(idle.as_secs_f64());
            config.setTimeoutIntervalForResource(total.as_secs_f64());

            let request = NSMutableURLRequest::requestWithURL(&ns_url);
            request.setValue_forHTTPHeaderField(
                Some(&NSString::from_str(&user_agent())),
                &NSString::from_str("User-Agent"),
            );
            request.setHTTPShouldHandleCookies(false);
            request.setCachePolicy(NSURLRequestCachePolicy::ReloadIgnoringLocalCacheData);
            request.setTimeoutInterval(idle.as_secs_f64());

            let shared = Arc::new(Shared {
                state: Mutex::new(Progress::new(sink, max_bytes)),
                cv: Condvar::new(),
            });
            let delegate = Delegate::new(shared.clone());
            let queue = NSOperationQueue::new();
            queue.setMaxConcurrentOperationCount(1);
            // SAFETY: the queue is a private serial queue; the delegate is thread-safe.
            let session = unsafe {
                NSURLSession::sessionWithConfiguration_delegate_delegateQueue(
                    &config,
                    Some(ProtocolObject::from_ref(&*delegate)),
                    Some(&queue),
                )
            };
            let task = session.dataTaskWithRequest(&request);
            task.resume();

            // A hard stop a little after the session's own resource timeout.
            let deadline = Instant::now() + total + Duration::from_secs(10);
            let mut cancelled = false;
            let mut g = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if g.done {
                    break;
                }
                if !cancelled && (cancel.load(Ordering::Relaxed) || Instant::now() >= deadline) {
                    cancelled = true;
                    g.fail(if cancel.load(Ordering::Relaxed) {
                        CANCELLED
                    } else {
                        "The download timed out."
                    });
                    task.cancel();
                }
                let received = g.received;
                drop(g);
                on_progress(received);
                g = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                if g.done {
                    break;
                }
                g = shared
                    .cv
                    .wait_timeout(g, Duration::from_millis(100))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
            drop(g);
            // Releases the session's strong reference to the delegate.
            session.finishTasksAndInvalidate();
            let mut progress = {
                let mut g = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::replace(&mut *g, Progress::new(Sink::Memory(Vec::new()), 0))
            };
            drop(delegate);
            on_progress(progress.received);
            if let Some(e) = progress.error.take() {
                return Err(e);
            }
            Ok(progress)
        }
    }

    impl Transport for UrlSessionTransport {
        fn get_bytes(
            &self,
            url: &str,
            max_bytes: usize,
            cancel: &AtomicBool,
        ) -> Result<Vec<u8>, String> {
            let p = self.run(
                url,
                Sink::Memory(Vec::new()),
                max_bytes as u64,
                super::MANIFEST_TIMEOUT,
                super::MANIFEST_TIMEOUT,
                cancel,
                &mut |_| {},
            )?;
            match p.sink {
                Sink::Memory(v) => Ok(v),
                Sink::File(_) => unreachable!(),
            }
        }

        fn download_file(
            &self,
            url: &str,
            dest: &Path,
            expected_size: u64,
            max_bytes: u64,
            cancel: &AtomicBool,
            on_progress: &mut dyn FnMut(u64, u64),
        ) -> Result<(), String> {
            let file = super::create_private_file(dest)?;
            let res = self
                .run(
                    url,
                    Sink::File(file),
                    max_bytes.min(expected_size),
                    super::ARCHIVE_IDLE_TIMEOUT,
                    super::ARCHIVE_TIMEOUT,
                    cancel,
                    &mut |n| on_progress(n, expected_size),
                )
                .and_then(|p| super::finish_file(p.sink, p.received, expected_size));
            if res.is_err() {
                let _ = std::fs::remove_file(dest);
            }
            res
        }
    }
}

/// A new file at `path` (any old one replaced), mode 0600.
fn create_private_file(path: &Path) -> Result<std::fs::File, String> {
    let _ = std::fs::remove_file(path);
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    o.open(path)
        .map_err(|e| format!("Couldn't create {}: {e}", path.display()))
}

/// Checks the byte count and flushes the file to disk.
fn finish_file(sink: Sink, received: u64, expected: u64) -> Result<(), String> {
    if received != expected {
        return Err(format!(
            "The download is incomplete ({received} of {expected} bytes)."
        ));
    }
    if let Sink::File(f) = sink {
        f.sync_all()
            .map_err(|e| format!("Couldn't save the download: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    /// Serves fixed bodies by URL, enforcing the same caps as the real transport.
    #[derive(Default)]
    pub(crate) struct FakeTransport {
        pub bodies: Mutex<HashMap<String, Vec<u8>>>,
        pub requests: Mutex<Vec<String>>,
    }

    impl FakeTransport {
        pub fn serve(&self, url: &str, body: Vec<u8>) {
            self.bodies.lock().unwrap().insert(url.into(), body);
        }
        fn body(&self, url: &str) -> Result<Vec<u8>, String> {
            oto_sign::manifest::validate_redirect_url(url)?;
            self.requests.lock().unwrap().push(url.into());
            self.bodies
                .lock()
                .unwrap()
                .get(url)
                .cloned()
                .ok_or_else(|| "The server answered HTTP 404.".into())
        }
    }

    impl Transport for FakeTransport {
        fn get_bytes(&self, url: &str, max: usize, cancel: &AtomicBool) -> Result<Vec<u8>, String> {
            if cancel.load(Ordering::Relaxed) {
                return Err(CANCELLED.into());
            }
            let mut p = Progress::new(Sink::Memory(Vec::new()), max as u64);
            if !p.data(&self.body(url)?) {
                return Err(p.error.unwrap());
            }
            match p.sink {
                Sink::Memory(v) => Ok(v),
                Sink::File(_) => unreachable!(),
            }
        }
        fn download_file(
            &self,
            url: &str,
            dest: &Path,
            expected: u64,
            max: u64,
            cancel: &AtomicBool,
            on_progress: &mut dyn FnMut(u64, u64),
        ) -> Result<(), String> {
            let body = self.body(url)?;
            let mut p = Progress::new(Sink::File(create_private_file(dest)?), max.min(expected));
            let res = (|| {
                for chunk in body.chunks(1000) {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(CANCELLED.to_string());
                    }
                    if !p.data(chunk) {
                        return Err(p.error.clone().unwrap());
                    }
                    on_progress(p.received, expected);
                }
                let received = p.received;
                finish_file(
                    std::mem::replace(&mut p.sink, Sink::Memory(vec![])),
                    received,
                    expected,
                )
            })();
            if res.is_err() {
                let _ = std::fs::remove_file(dest);
            }
            res
        }
    }

    #[test]
    fn redirects_are_validated_and_bounded() {
        let mut p = Progress::new(Sink::Memory(vec![]), 10);
        assert!(p.redirect(Some("https://release-assets.githubusercontent.com/x?sig=1")));
        assert!(!p.redirect(Some("http://example.com/x")));
        assert!(p.error.as_deref().unwrap().contains("Refused a redirect"));

        let mut p = Progress::new(Sink::Memory(vec![]), 10);
        assert!(!p.redirect(Some("https://user:pw@example.com/")));
        let mut p = Progress::new(Sink::Memory(vec![]), 10);
        assert!(!p.redirect(Some("https://example.com:8443/")));
        let mut p = Progress::new(Sink::Memory(vec![]), 10);
        assert!(!p.redirect(None));

        let mut p = Progress::new(Sink::Memory(vec![]), 10);
        for _ in 0..oto_sign::manifest::MAX_REDIRECTS {
            assert!(p.redirect(Some("https://example.com/")));
        }
        assert!(!p.redirect(Some("https://example.com/")));
        assert_eq!(p.error.as_deref(), Some("Too many redirects."));
    }

    #[test]
    fn the_byte_cap_applies_per_chunk_and_to_the_announced_length() {
        let mut p = Progress::new(Sink::Memory(vec![]), 10);
        assert!(p.response(Some(200), 10));
        assert!(p.data(b"12345"));
        assert!(p.data(b"67890"));
        assert!(!p.data(b"x"));
        assert_eq!(p.received, 10);
        assert!(p.error.as_deref().unwrap().contains("larger"));
        // After an error nothing more is accepted.
        assert!(!p.data(b""));

        let mut p = Progress::new(Sink::Memory(vec![]), 10);
        assert!(!p.response(Some(200), 11));
        let mut p = Progress::new(Sink::Memory(vec![]), 10);
        assert!(
            p.response(Some(200), -1),
            "unknown length is capped while receiving"
        );
        let mut p = Progress::new(Sink::Memory(vec![]), 10);
        assert!(!p.response(Some(404), 3));
        assert_eq!(p.error.as_deref(), Some("The server answered HTTP 404."));
        let mut p = Progress::new(Sink::Memory(vec![]), 10);
        assert!(!p.response(None, 3));
    }

    #[test]
    fn completion_keeps_the_first_error() {
        let mut p = Progress::new(Sink::Memory(vec![]), 1);
        p.fail("first");
        p.complete(Some("cancelled".into()));
        assert!(p.done);
        assert_eq!(p.error.as_deref(), Some("first"));
    }

    #[test]
    fn files_must_be_complete_and_private() {
        let dir = std::env::temp_dir().join(format!("oto-http-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("x.part");
        std::fs::write(&path, "old").unwrap();
        let f = create_private_file(&path).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        assert!(finish_file(Sink::File(f), 3, 4).is_err());
        assert!(finish_file(Sink::Memory(vec![]), 4, 4).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- transfer(): redirects, caps, timeouts and cancellation over a scripted fetcher ---

    /// A body that yields `chunks` one by one, sleeping `delay` before each.
    struct SlowBody {
        chunks: std::collections::VecDeque<Vec<u8>>,
        delay: Duration,
    }

    impl std::io::Read for SlowBody {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            std::thread::sleep(self.delay);
            match self.chunks.pop_front() {
                None => Ok(0),
                Some(c) => {
                    let n = c.len().min(buf.len());
                    buf[..n].copy_from_slice(&c[..n]);
                    if n < c.len() {
                        self.chunks.push_front(c[n..].to_vec());
                    }
                    Ok(n)
                }
            }
        }
    }

    #[derive(Clone)]
    enum Scripted {
        Redirect(Option<&'static str>, u16),
        Ok {
            chunks: Vec<Vec<u8>>,
            delay: Duration,
            announce: bool,
        },
        Status(u16),
        Hang(Duration),
    }

    #[derive(Default)]
    struct ScriptedFetch {
        routes: Mutex<HashMap<String, Scripted>>,
        opened: Mutex<Vec<String>>,
    }

    impl ScriptedFetch {
        fn route(self, url: &str, r: Scripted) -> Self {
            self.routes.lock().unwrap().insert(url.into(), r);
            self
        }
        fn ok(self, url: &str, body: &[u8]) -> Self {
            self.route(
                url,
                Scripted::Ok {
                    chunks: body.chunks(4).map(<[u8]>::to_vec).collect(),
                    delay: Duration::ZERO,
                    announce: true,
                },
            )
        }
    }

    impl Fetch for ScriptedFetch {
        fn open(&self, url: &str) -> Result<Response, String> {
            // The worker only ever asks for validated URLs.
            oto_sign::manifest::validate_redirect_url(url).expect("validated before fetching");
            self.opened.lock().unwrap().push(url.into());
            let r = self.routes.lock().unwrap().get(url).cloned();
            let empty = || Box::new(std::io::empty()) as Box<dyn std::io::Read + Send>;
            Ok(match r {
                None => Response {
                    status: 404,
                    location: None,
                    content_length: None,
                    body: empty(),
                },
                Some(Scripted::Redirect(loc, status)) => Response {
                    status,
                    location: loc.map(str::to_owned),
                    content_length: None,
                    body: empty(),
                },
                Some(Scripted::Status(status)) => Response {
                    status,
                    location: None,
                    content_length: None,
                    body: empty(),
                },
                Some(Scripted::Hang(d)) => {
                    std::thread::sleep(d);
                    return Err("hung".into());
                }
                Some(Scripted::Ok {
                    chunks,
                    delay,
                    announce,
                }) => Response {
                    status: 200,
                    location: None,
                    content_length: announce.then(|| chunks.iter().map(|c| c.len() as u64).sum()),
                    body: Box::new(SlowBody {
                        chunks: chunks.into(),
                        delay,
                    }),
                },
            })
        }
    }

    const LIMITS: Limits = Limits {
        max_bytes: 1000,
        idle: Duration::from_secs(5),
        total: Duration::from_secs(10),
    };

    fn get(f: ScriptedFetch, url: &str, limits: Limits) -> (Result<Vec<u8>, String>, Vec<String>) {
        let f = std::sync::Arc::new(f);
        let no = AtomicBool::new(false);
        let r = transfer(
            f.clone(),
            url,
            Sink::Memory(vec![]),
            limits,
            &no,
            &mut |_| {},
        )
        .map(|p| match p.sink {
            Sink::Memory(v) => v,
            Sink::File(_) => unreachable!(),
        });
        let opened = f.opened.lock().unwrap().clone();
        (r, opened)
    }

    const A: &str = "https://github.com/deepso7/oto/releases/latest/download/update.json";

    #[test]
    fn transfer_refuses_bad_urls_before_any_request() {
        for bad in [
            "http://github.com/x",
            "https://user@github.com/x",
            "https://user:pw@github.com/x",
            "https://github.com:8443/x",
            "https://github.com:80/x",
            "ftp://github.com/x",
        ] {
            let (r, opened) = get(ScriptedFetch::default(), bad, LIMITS);
            assert!(r.is_err(), "{bad}");
            assert!(opened.is_empty(), "{bad}: {opened:?}");
        }
    }

    #[test]
    fn transfer_follows_up_to_five_validated_hops() {
        let f = ScriptedFetch::default()
            .route(
                A,
                Scripted::Redirect(Some("https://objects.githubusercontent.com/a"), 302),
            )
            .route(
                "https://objects.githubusercontent.com/a",
                Scripted::Redirect(Some("/b?sig=1"), 301),
            )
            .route(
                "https://objects.githubusercontent.com/b?sig=1",
                Scripted::Redirect(Some("c"), 307),
            )
            .route(
                "https://objects.githubusercontent.com/c",
                Scripted::Redirect(Some("//cdn.example.com:443/d"), 308),
            )
            .route(
                "https://cdn.example.com:443/d",
                Scripted::Redirect(Some("https://cdn.example.com/e"), 303),
            )
            .ok("https://cdn.example.com/e", b"hello world");
        let (r, opened) = get(f, A, LIMITS);
        assert_eq!(r.unwrap(), b"hello world");
        assert_eq!(opened.len(), 6, "{opened:?}");

        // A sixth hop is refused.
        let mut f = ScriptedFetch::default();
        let urls: Vec<String> = (0..7)
            .map(|i| format!("https://h{i}.example.com/"))
            .collect();
        for w in urls.windows(2) {
            let next: &'static str = Box::leak(w[1].clone().into_boxed_str());
            f = f.route(&w[0], Scripted::Redirect(Some(next), 302));
        }
        let (r, opened) = get(f, &urls[0], LIMITS);
        assert_eq!(r.unwrap_err(), "Too many redirects.");
        assert_eq!(opened.len(), 6);
    }

    #[test]
    fn every_redirect_hop_is_validated_before_it_is_requested() {
        for (loc, why) in [
            (Some("http://evil.example.com/x"), "https"),
            (Some("https://user:pw@evil.example.com/x"), "credentials"),
            (Some("https://evil.example.com:8443/x"), "port"),
            (Some("https://evil.example.com/a b"), "whitespace"),
            (None, "without a URL"),
        ] {
            let f = ScriptedFetch::default().route(A, Scripted::Redirect(loc, 302));
            let (r, opened) = get(f, A, LIMITS);
            let e = r.unwrap_err();
            assert!(e.starts_with("Refused a redirect"), "{loc:?}: {e}");
            assert!(e.contains(why), "{loc:?}: {e}");
            assert_eq!(opened, [A], "the bad hop was never requested");
        }
    }

    #[test]
    fn transfer_caps_bytes_while_streaming_and_by_announced_length() {
        let body = vec![7u8; 1001];
        // Announced too large: refused before the body.
        let (r, _) = get(ScriptedFetch::default().ok(A, &body), A, LIMITS);
        assert_eq!(r.unwrap_err(), "The download is larger than expected.");
        // Not announced: cut off as it streams.
        let f = ScriptedFetch::default().route(
            A,
            Scripted::Ok {
                chunks: body.chunks(100).map(<[u8]>::to_vec).collect(),
                delay: Duration::ZERO,
                announce: false,
            },
        );
        let (r, _) = get(f, A, LIMITS);
        assert_eq!(r.unwrap_err(), "The download is larger than expected.");
        // Exactly the cap is fine.
        let (r, _) = get(ScriptedFetch::default().ok(A, &body[..1000]), A, LIMITS);
        assert_eq!(r.unwrap().len(), 1000);
        // Other statuses are errors.
        let (r, _) = get(
            ScriptedFetch::default().route(A, Scripted::Status(500)),
            A,
            LIMITS,
        );
        assert_eq!(r.unwrap_err(), "The server answered HTTP 500.");
    }

    #[test]
    fn transfer_bounds_idle_and_total_time() {
        let quick = Limits {
            max_bytes: 1000,
            idle: Duration::from_millis(200),
            total: Duration::from_secs(5),
        };
        // No response at all.
        let t = std::time::Instant::now();
        let f = ScriptedFetch::default().route(A, Scripted::Hang(Duration::from_secs(3)));
        let (r, _) = get(f, A, quick);
        assert_eq!(r.unwrap_err(), "The download timed out.");
        assert!(t.elapsed() < Duration::from_secs(2));
        // A body that stalls between chunks.
        let f = ScriptedFetch::default().route(
            A,
            Scripted::Ok {
                chunks: vec![b"a".to_vec(), b"b".to_vec()],
                delay: Duration::from_millis(600),
                announce: true,
            },
        );
        let (r, _) = get(f, A, quick);
        assert_eq!(r.unwrap_err(), "The download timed out.");
        // A body that trickles (never idle) but exceeds the total.
        let trickle = Limits {
            max_bytes: 1000,
            idle: Duration::from_millis(500),
            total: Duration::from_millis(400),
        };
        let f = ScriptedFetch::default().route(
            A,
            Scripted::Ok {
                chunks: vec![b"a".to_vec(); 20],
                delay: Duration::from_millis(50),
                announce: true,
            },
        );
        let t = std::time::Instant::now();
        let (r, _) = get(f, A, trickle);
        assert_eq!(r.unwrap_err(), "The download timed out.");
        assert!(t.elapsed() < Duration::from_millis(900));
    }

    #[test]
    fn transfer_cancels_between_chunks_and_removes_the_file() {
        let dir = std::env::temp_dir().join(format!("oto-http-cancel-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("x.part");
        let f = std::sync::Arc::new(ScriptedFetch::default().route(
            A,
            Scripted::Ok {
                chunks: vec![vec![1u8; 10]; 50],
                delay: Duration::from_millis(20),
                announce: true,
            },
        ));
        let cancel = AtomicBool::new(false);
        let mut seen = Vec::new();
        let t = std::time::Instant::now();
        let r = download_with(f, A, &dest, 500, LIMITS, &cancel, &mut |got, total| {
            seen.push(got);
            assert_eq!(total, 500);
            if got >= 30 {
                cancel.store(true, Ordering::Relaxed);
            }
        });
        assert_eq!(r.unwrap_err(), CANCELLED);
        assert!(t.elapsed() < Duration::from_millis(800));
        assert!(seen.iter().all(|&n| n <= 50), "{seen:?}");
        assert!(!dest.exists());
        // Cancelled before starting: no request at all.
        let f = std::sync::Arc::new(ScriptedFetch::default().ok(A, b"x"));
        let r = transfer(
            f.clone(),
            A,
            Sink::Memory(vec![]),
            LIMITS,
            &AtomicBool::new(true),
            &mut |_| {},
        );
        assert!(r.is_err());
        assert!(f.opened.lock().unwrap().is_empty());
        // A complete download of exactly the expected size, private.
        let f = std::sync::Arc::new(ScriptedFetch::default().ok(A, b"0123456789"));
        download_with(
            f,
            A,
            &dest,
            10,
            LIMITS,
            &AtomicBool::new(false),
            &mut |_, _| {},
        )
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"0123456789");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&dest).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        // A short body is an error.
        let f = std::sync::Arc::new(ScriptedFetch::default().ok(A, b"01234"));
        assert!(
            download_with(
                f,
                A,
                &dest,
                10,
                LIMITS,
                &AtomicBool::new(false),
                &mut |_, _| {}
            )
            .is_err()
        );
        assert!(!dest.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn locations_resolve_like_a_browser() {
        let base = "https://a.example.com/x/y/z?q=1#f";
        assert_eq!(
            resolve_location(base, "https://b.example.com/"),
            "https://b.example.com/"
        );
        assert_eq!(
            resolve_location(base, "//c.example.com/p"),
            "https://c.example.com/p"
        );
        assert_eq!(
            resolve_location(base, "/p?s=2"),
            "https://a.example.com/p?s=2"
        );
        assert_eq!(resolve_location(base, "w"), "https://a.example.com/x/y/w");
        assert_eq!(
            resolve_location("https://a.example.com", "w"),
            "https://a.example.com/w"
        );
        // Query-only keeps the base path; fragment-only keeps the base path and query.
        assert_eq!(
            resolve_location(base, "?s=2"),
            "https://a.example.com/x/y/z?s=2"
        );
        assert_eq!(
            resolve_location(base, "#g"),
            "https://a.example.com/x/y/z?q=1#g"
        );
        assert_eq!(
            resolve_location(base, ""),
            "https://a.example.com/x/y/z?q=1"
        );
        // Dot segments are removed, never climbing above the root.
        assert_eq!(
            resolve_location(base, "./a/../b"),
            "https://a.example.com/x/y/b"
        );
        assert_eq!(resolve_location(base, "../w"), "https://a.example.com/x/w");
        assert_eq!(resolve_location(base, ".."), "https://a.example.com/x/");
        assert_eq!(resolve_location(base, "/../x"), "https://a.example.com/x");
        assert_eq!(
            resolve_location(base, "../../../../g"),
            "https://a.example.com/g"
        );
        assert_eq!(
            resolve_location(base, "https://b.example.com/a/./b/../c"),
            "https://b.example.com/a/c"
        );
        assert_eq!(
            resolve_location(base, "//c.example.com/a/../p?x#y"),
            "https://c.example.com/p?x#y"
        );
        // A `://` inside the query doesn't make a relative reference absolute.
        assert_eq!(
            resolve_location(base, "/r?to=https://evil.example/"),
            "https://a.example.com/r?to=https://evil.example/"
        );
        // A non-https scheme stays what it is, for the caller to refuse.
        assert_eq!(
            resolve_location(base, "http://a.example.com/p"),
            "http://a.example.com/p"
        );
    }

    #[test]
    fn rfc3986_normal_examples_resolve() {
        // RFC 3986 §5.4.1 (http scheme kept, as the RFC has it).
        let base = "http://a/b/c/d;p?q";
        for (r, want) in [
            ("g:h", "g:h"),
            ("g", "http://a/b/c/g"),
            ("./g", "http://a/b/c/g"),
            ("g/", "http://a/b/c/g/"),
            ("/g", "http://a/g"),
            ("//g", "http://g"),
            ("?y", "http://a/b/c/d;p?y"),
            ("g?y", "http://a/b/c/g?y"),
            ("#s", "http://a/b/c/d;p?q#s"),
            ("g#s", "http://a/b/c/g#s"),
            ("g?y#s", "http://a/b/c/g?y#s"),
            (";x", "http://a/b/c/;x"),
            ("g;x", "http://a/b/c/g;x"),
            ("g;x?y#s", "http://a/b/c/g;x?y#s"),
            ("", "http://a/b/c/d;p?q"),
            (".", "http://a/b/c/"),
            ("./", "http://a/b/c/"),
            ("..", "http://a/b/"),
            ("../", "http://a/b/"),
            ("../g", "http://a/b/g"),
            ("../..", "http://a/"),
            ("../../", "http://a/"),
            ("../../g", "http://a/g"),
            // §5.4.2, abnormal.
            ("../../../g", "http://a/g"),
            ("/./g", "http://a/g"),
            ("/../g", "http://a/g"),
            ("g.", "http://a/b/c/g."),
            (".g", "http://a/b/c/.g"),
            ("g..", "http://a/b/c/g.."),
            ("..g", "http://a/b/c/..g"),
            ("./../g", "http://a/b/g"),
            ("./g/.", "http://a/b/c/g/"),
            ("g/./h", "http://a/b/c/g/h"),
            ("g/../h", "http://a/b/c/h"),
            ("g;x=1/./y", "http://a/b/c/g;x=1/y"),
            ("g;x=1/../y", "http://a/b/c/y"),
            ("g?y/./x", "http://a/b/c/g?y/./x"),
            ("g#s/../x", "http://a/b/c/g#s/../x"),
        ] {
            assert_eq!(resolve_location(base, r), want, "{r:?}");
        }
    }

    #[test]
    fn the_user_agent_says_only_the_version() {
        assert_eq!(user_agent(), format!("Oto/{}", env!("CARGO_PKG_VERSION")));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_real_transport_refuses_insecure_urls_before_connecting() {
        let t = UrlSessionTransport;
        let no = AtomicBool::new(false);
        for url in ["http://github.com/x", "https://a@github.com/x", "ftp://x/y"] {
            assert!(t.get_bytes(url, 10, &no).is_err(), "{url}");
        }
    }
}
