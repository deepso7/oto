//! One Oto per session on Linux: the running app owns the session-bus name `dev.oto.app` and
//! answers `Activate(token)` on it; a second launch hands its activation token over and exits.
//! Without a session bus the same protocol runs over `$XDG_RUNTIME_DIR/oto-app.sock` (`0600`).
//! Rune's own `single_instance` does nothing on Linux.
//!
//! Two ways to claim, so updates and rollbacks stay safe:
//! - [`Mode::Normal`] (a normal or restored start): `DO_NOT_QUEUE | ALLOW_REPLACEMENT`. If
//!   another Oto owns the name, forward to it and exit; the owner can be replaced.
//! - [`Mode::Replace`] (an update's new build, only once its update committed):
//!   `REPLACE_EXISTING | DO_NOT_QUEUE | ALLOW_REPLACEMENT`, taking the name (or the socket) from
//!   the build it replaces. That outgoing build ignores losing it: it doesn't claim again and
//!   doesn't stop its shutdown.

use std::io::{BufRead, BufReader, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

use zbus::fdo::{RequestNameFlags, RequestNameReply};

/// The well-known bus name, the app id and the `.desktop` file's name.
pub const BUS_NAME: &str = "dev.oto.app";
pub const OBJECT_PATH: &str = "/dev/oto/app";
/// The socket's file name in `$XDG_RUNTIME_DIR`.
pub const SOCKET_NAME: &str = "oto-app.sock";
/// How long a launch tries the session bus before using the socket.
const BUS_TIMEOUT: Duration = Duration::from_secs(2);
/// The longest activation line the socket reads.
const MAX_LINE: u64 = 4096;

/// Called with the forwarded activation token (empty means none), on a background thread.
pub type OnActivate = Arc<dyn Fn(Option<String>) + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Normal,
    Replace,
}

impl Mode {
    pub fn flags(self) -> RequestNameFlags {
        match self {
            Mode::Normal => RequestNameFlags::DO_NOT_QUEUE | RequestNameFlags::ALLOW_REPLACEMENT,
            Mode::Replace => {
                RequestNameFlags::REPLACE_EXISTING
                    | RequestNameFlags::DO_NOT_QUEUE
                    | RequestNameFlags::ALLOW_REPLACEMENT
            }
        }
    }
}

/// What claiming came to.
#[derive(Debug)]
pub enum Claim {
    /// This process is the one Oto now. Keep it alive for as long as the app runs.
    Primary(Instance),
    /// Another Oto owns it and was asked to show itself.
    Forwarded,
}

/// Where the claim lives.
#[derive(Debug)]
pub enum Via {
    Bus,
    Socket(PathBuf),
}

/// The running app's claim. Dropping it gives up the bus name or stops answering the socket.
#[derive(Debug)]
pub struct Instance {
    pub via: Via,
    stop: Option<Stop>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// How dropping an [`Instance`] tells its thread to finish.
#[derive(Debug)]
enum Stop {
    /// The bus thread awaits this, then releases the name.
    Bus(tokio::sync::oneshot::Sender<()>),
    /// The socket thread polls the other end of this pair beside its listener: closing it wakes
    /// the thread, which stops accepting and closes the listener. (Connecting to the socket's
    /// path would not do: after a replacing start it leads to the new build.)
    Socket(UnixStream),
}

impl Drop for Instance {
    fn drop(&mut self) {
        match self.stop.take() {
            Some(Stop::Bus(stop)) => {
                let _ = stop.send(());
            }
            Some(Stop::Socket(wake)) => drop(wake),
            None => {}
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The token this launch was given, to hand to the running Oto.
pub fn own_token() -> String {
    std::env::var("XDG_ACTIVATION_TOKEN")
        .or_else(|_| std::env::var("DESKTOP_STARTUP_ID"))
        .unwrap_or_default()
}

/// `$XDG_RUNTIME_DIR/oto-app.sock`.
pub fn default_socket() -> Option<PathBuf> {
    std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|d| d.is_absolute())
        .map(|d| d.join(SOCKET_NAME))
}

/// Claims on the session bus, falling back to the socket when there is no session bus.
pub fn claim(mode: Mode, on_activate: OnActivate) -> Result<Claim, String> {
    let token = own_token();
    match claim_bus(None, mode, &token, on_activate.clone()) {
        Ok(c) => Ok(c),
        Err(BusError::Unavailable(e)) => {
            let path = default_socket()
                .ok_or_else(|| format!("no session bus ({e}) and no XDG_RUNTIME_DIR"))?;
            claim_socket(&path, mode, &token, on_activate)
        }
        Err(BusError::Failed(e)) => Err(e),
    }
}

/// Why the bus claim didn't settle it.
#[derive(Debug)]
pub enum BusError {
    /// No session bus to talk to: use the socket.
    Unavailable(String),
    /// The bus answered, but not usably.
    Failed(String),
}

struct Activator {
    on_activate: OnActivate,
}

#[zbus::interface(name = "dev.oto.app")]
impl Activator {
    /// Shows Oto, with the activation token of the launch that asked when it has one.
    fn activate(&self, token: &str) {
        (self.on_activate)(Some(token.to_owned()).filter(|t| !t.is_empty()));
    }
}

/// Claims `dev.oto.app` on the bus at `address` (`None`: the session bus) on a thread of its
/// own that serves `Activate` for as long as the [`Instance`] lives.
pub fn claim_bus(
    address: Option<&str>,
    mode: Mode,
    token: &str,
    on_activate: OnActivate,
) -> Result<Claim, BusError> {
    let address = address.map(str::to_owned);
    let token = token.to_owned();
    let (tx, rx) = mpsc::sync_channel(1);
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let thread = std::thread::Builder::new()
        .name("oto-instance".into())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(e) => {
                    let _ = tx.send(Err(BusError::Unavailable(e.to_string())));
                    return;
                }
            };
            rt.block_on(async move {
                let builder = match &address {
                    Some(a) => zbus::connection::Builder::address(a.as_str()),
                    None => zbus::connection::Builder::session(),
                };
                let built = builder
                    .serve_at(OBJECT_PATH, Activator { on_activate })
                    .build();
                let conn = match tokio::time::timeout(BUS_TIMEOUT, built).await {
                    Ok(Ok(c)) => c,
                    Ok(Err(e)) => {
                        let _ = tx.send(Err(BusError::Unavailable(e.to_string())));
                        return;
                    }
                    Err(_) => {
                        let _ = tx.send(Err(BusError::Unavailable("session bus timed out".into())));
                        return;
                    }
                };
                let reply = conn.request_name_with_flags(BUS_NAME, mode.flags()).await;
                match reply {
                    Ok(RequestNameReply::PrimaryOwner | RequestNameReply::AlreadyOwner) => {
                        let _ = tx.send(Ok(true));
                        // Serve `Activate` until the instance goes. Losing the name to an update's
                        // new build changes nothing here: zbus forgets the name, and this build
                        // neither claims it again nor stops its shutdown.
                        let _ = stop_rx.await;
                        let _ = conn.release_name(BUS_NAME).await;
                    }
                    // zbus reports `Exists` as `NameTaken`.
                    Ok(RequestNameReply::Exists) | Err(zbus::Error::NameTaken)
                        if mode == Mode::Normal =>
                    {
                        // A wedged owner must not hold this launch forever.
                        let forwarded = tokio::time::timeout(
                            BUS_TIMEOUT,
                            conn.call_method(
                                Some(BUS_NAME),
                                OBJECT_PATH,
                                Some(BUS_NAME),
                                "Activate",
                                &(token.as_str(),),
                            ),
                        )
                        .await;
                        let _ = tx.send(match forwarded {
                            Ok(Ok(_)) => Ok(false),
                            Ok(Err(e)) => Err(BusError::Failed(format!(
                                "Oto is already running but didn\u{2019}t answer: {e}"
                            ))),
                            Err(_) => Err(BusError::Failed(
                                "Oto is already running but didn\u{2019}t answer in time".into(),
                            )),
                        });
                    }
                    Ok(other) => {
                        let _ = tx.send(Err(BusError::Failed(format!(
                            "couldn\u{2019}t claim {BUS_NAME}: {other:?}"
                        ))));
                    }
                    Err(e) => {
                        let _ = tx.send(Err(BusError::Failed(e.to_string())));
                    }
                }
            });
        })
        .map_err(|e| BusError::Unavailable(e.to_string()))?;
    match rx.recv() {
        Ok(Ok(true)) => Ok(Claim::Primary(Instance {
            via: Via::Bus,
            stop: Some(Stop::Bus(stop_tx)),
            thread: Some(thread),
        })),
        Ok(Ok(false)) => {
            let _ = thread.join();
            Ok(Claim::Forwarded)
        }
        Ok(Err(e)) => {
            let _ = thread.join();
            Err(e)
        }
        Err(_) => {
            let _ = thread.join();
            Err(BusError::Unavailable("instance thread exited".into()))
        }
    }
}

/// The line a launch sends over the socket.
fn activate_line(token: &str) -> String {
    format!("activate {}\n", token.trim())
}

/// The token in an activation line; `None` for anything else.
fn parse_line(line: &str) -> Option<Option<String>> {
    let rest = line
        .trim_end_matches(['\r', '\n'])
        .strip_prefix("activate")?;
    if !rest.is_empty() && !rest.starts_with(' ') {
        return None;
    }
    let token = rest.trim();
    Some((!token.is_empty()).then(|| token.to_owned()))
}

fn forward(path: &Path, token: &str) -> std::io::Result<()> {
    let mut s = connect_within(path, BUS_TIMEOUT)?;
    s.set_write_timeout(Some(BUS_TIMEOUT))?;
    s.write_all(activate_line(token).as_bytes())
}

/// `connect`s to `path`, giving up with `TimedOut` after `timeout`: a wedged owner whose
/// backlog is full must not hold `<socket>.lock` (and with it every later claim) forever.
/// Returns a blocking stream.
fn connect_within(path: &Path, timeout: Duration) -> std::io::Result<UnixStream> {
    use std::os::fd::{FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;
    let deadline = std::time::Instant::now() + timeout;
    // SAFETY: sockaddr_un is plain data; all-zero is a valid (empty) value.
    let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
    let bytes = path.as_os_str().as_bytes();
    if bytes.len() >= addr.sun_path.len() || bytes.contains(&0) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "socket path too long",
        ));
    }
    for (d, b) in addr.sun_path.iter_mut().zip(bytes) {
        *d = *b as libc::c_char;
    }
    let len = (std::mem::size_of::<libc::sa_family_t>() + bytes.len() + 1) as libc::socklen_t;
    // SAFETY: plain socket creation; the result is checked and owned at once.
    let fd = unsafe {
        libc::socket(
            libc::AF_UNIX,
            libc::SOCK_STREAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
            0,
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` is a fresh descriptor nothing else owns.
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    let left = || deadline.saturating_duration_since(std::time::Instant::now());
    let timed_out = || std::io::Error::new(std::io::ErrorKind::TimedOut, "connect timed out");
    loop {
        // SAFETY: `addr` is a valid sockaddr_un of `len` bytes.
        let r = unsafe {
            libc::connect(
                fd.as_raw_fd(),
                (&addr as *const libc::sockaddr_un).cast(),
                len,
            )
        };
        if r == 0 {
            break;
        }
        let e = std::io::Error::last_os_error();
        match e.raw_os_error() {
            Some(libc::EINTR) => continue,
            // The owner's backlog is full: retry until the deadline.
            Some(libc::EAGAIN) => {
                if left().is_zero() {
                    return Err(timed_out());
                }
                std::thread::sleep(left().min(Duration::from_millis(10)));
            }
            Some(libc::EINPROGRESS) => {
                let mut p = libc::pollfd {
                    fd: fd.as_raw_fd(),
                    events: libc::POLLOUT,
                    revents: 0,
                };
                let ms = left().as_millis().min(i32::MAX as u128) as i32;
                // SAFETY: one valid pollfd.
                match unsafe { libc::poll(&mut p, 1, ms) } {
                    0 => return Err(timed_out()),
                    n if n < 0 => {
                        let e = std::io::Error::last_os_error();
                        if e.kind() != std::io::ErrorKind::Interrupted {
                            return Err(e);
                        }
                        continue;
                    }
                    _ => {}
                }
                let mut err: libc::c_int = 0;
                let mut l = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
                // SAFETY: `err` and `l` are valid for writes of the sizes given.
                if unsafe {
                    libc::getsockopt(
                        fd.as_raw_fd(),
                        libc::SOL_SOCKET,
                        libc::SO_ERROR,
                        (&mut err as *mut libc::c_int).cast(),
                        &mut l,
                    )
                } < 0
                {
                    return Err(std::io::Error::last_os_error());
                }
                if err != 0 {
                    return Err(std::io::Error::from_raw_os_error(err));
                }
                break;
            }
            _ => return Err(e),
        }
    }
    let s = UnixStream::from(fd);
    s.set_nonblocking(false)?;
    Ok(s)
}

/// Binds `path` owner-only. The runtime dir is already the user's alone; the mode makes the
/// socket so even elsewhere.
fn bind(path: &Path) -> std::io::Result<UnixListener> {
    let l = UnixListener::bind(path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    Ok(l)
}

/// Holds an exclusive `flock` on `<socket>.lock` (`0600`, beside the socket) until dropped, so
/// concurrent claims of one socket take turns at binding, forwarding and reclaiming it.
fn lock_claim(path: &Path) -> std::io::Result<std::fs::File> {
    let mut name = path.as_os_str().to_owned();
    name.push(".lock");
    // std opens with `O_CLOEXEC` already.
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(PathBuf::from(name))?;
    loop {
        // SAFETY: `file` owns a valid descriptor for the whole call.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } == 0 {
            return Ok(file);
        }
        let e = std::io::Error::last_os_error();
        if e.kind() != std::io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
}

/// The socket protocol, with the same outcomes as the bus: a normal start forwards to a live
/// owner (and takes over a stale socket file); a replacing start takes the path over at once.
pub fn claim_socket(
    path: &Path,
    mode: Mode,
    token: &str,
    on_activate: OnActivate,
) -> Result<Claim, String> {
    let fail = |e: std::io::Error| format!("couldn\u{2019}t claim {}: {e}", path.display());
    // Released once this launch listens or has forwarded.
    let _lock = lock_claim(path).map_err(fail)?;
    let listener = match mode {
        Mode::Replace => {
            // The outgoing build keeps its listener on the old, now unlinked, socket: nothing
            // reaches it any more, and it doesn't notice.
            match std::fs::remove_file(path) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(fail(e)),
                _ => {}
            }
            bind(path).map_err(fail)?
        }
        Mode::Normal => match bind(path) {
            Ok(l) => l,
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => match forward(path, token) {
                Ok(()) => return Ok(Claim::Forwarded),
                // Nobody listens: a crashed Oto's socket file (or it just went).
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::NotFound
                    ) =>
                {
                    match std::fs::remove_file(path) {
                        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                            return Err(fail(e));
                        }
                        _ => {}
                    }
                    bind(path).map_err(fail)?
                }
                // Someone may be there but didn't take it: never unlink a live owner's socket.
                Err(e) => return Err(fail(e)),
            },
            Err(e) => return Err(fail(e)),
        },
    };
    let (wake, woken) = UnixStream::pair().map_err(fail)?;
    listener.set_nonblocking(true).map_err(fail)?;
    let thread = std::thread::Builder::new()
        .name("oto-instance".into())
        .spawn(move || serve_socket(listener, woken, on_activate))
        .map_err(fail)?;
    Ok(Claim::Primary(Instance {
        via: Via::Socket(path.to_owned()),
        stop: Some(Stop::Socket(wake)),
        thread: Some(thread),
    }))
}

/// Answers activation lines on the (non-blocking) `listener` until `woken` becomes readable
/// (its other end was closed by dropping the [`Instance`]); then closes the listener.
fn serve_socket(listener: UnixListener, woken: UnixStream, on_activate: OnActivate) {
    loop {
        let mut fds = [
            libc::pollfd {
                fd: listener.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: woken.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        // SAFETY: two valid pollfds, both descriptors owned for the whole call.
        if unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) } < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return;
        }
        if fds[1].revents != 0 {
            return;
        }
        if fds[0].revents & (libc::POLLERR | libc::POLLNVAL) != 0 {
            return;
        }
        loop {
            let conn = match listener.accept() {
                Ok((c, _)) => c,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                // `WouldBlock` (drained) or a transient error: back to polling.
                Err(_) => break,
            };
            // Accepted sockets don't inherit `O_NONBLOCK` on Linux; make sure.
            if conn.set_nonblocking(false).is_err() {
                continue;
            }
            let _ = conn.set_read_timeout(Some(BUS_TIMEOUT));
            let mut line = String::new();
            if BufReader::new(std::io::Read::take(conn, MAX_LINE))
                .read_line(&mut line)
                .is_ok()
                && let Some(token) = parse_line(&line)
            {
                on_activate(token);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sni::tests::TestBus;
    use std::sync::Mutex;

    type Seen = Arc<Mutex<Vec<Option<String>>>>;

    /// A scratch directory under the system temp dir, removed on drop (also when a test
    /// panics).
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("oto-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn recorder() -> (OnActivate, Seen) {
        let seen: Seen = Arc::default();
        let s = seen.clone();
        (Arc::new(move |t| s.lock().unwrap().push(t)), seen)
    }

    fn wait_for(seen: &Seen, n: usize) -> Vec<Option<String>> {
        for _ in 0..100 {
            if seen.lock().unwrap().len() >= n {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        seen.lock().unwrap().clone()
    }

    fn owner(address: &str) -> Option<String> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let c = zbus::connection::Builder::address(address)
                .build()
                .await
                .unwrap();
            c.call_method(
                Some("org.freedesktop.DBus"),
                "/org/freedesktop/DBus",
                Some("org.freedesktop.DBus"),
                "GetNameOwner",
                &(BUS_NAME,),
            )
            .await
            .ok()
            .and_then(|m| m.body().deserialize::<String>().ok())
        })
    }

    #[test]
    fn flags_match_the_plan() {
        let normal = Mode::Normal.flags();
        assert!(normal.contains(RequestNameFlags::DO_NOT_QUEUE));
        assert!(normal.contains(RequestNameFlags::ALLOW_REPLACEMENT));
        assert!(!normal.contains(RequestNameFlags::REPLACE_EXISTING));
        let replace = Mode::Replace.flags();
        assert!(replace.contains(RequestNameFlags::REPLACE_EXISTING));
        assert!(replace.contains(RequestNameFlags::DO_NOT_QUEUE));
        assert!(replace.contains(RequestNameFlags::ALLOW_REPLACEMENT));
    }

    #[test]
    fn activation_lines_round_trip() {
        assert_eq!(
            parse_line(&activate_line("abc_123")),
            Some(Some("abc_123".into()))
        );
        assert_eq!(parse_line(&activate_line("")), Some(None));
        assert_eq!(parse_line("activate\n"), Some(None));
        assert_eq!(parse_line("activated x\n"), None);
        assert_eq!(parse_line("quit\n"), None);
    }

    #[test]
    fn bus_claim_forwards_and_replaces() {
        let Some(bus) = TestBus::start() else {
            eprintln!("skipped: no dbus-daemon");
            return;
        };
        let addr = Some(bus.address.as_str());
        let (a_cb, a_seen) = recorder();
        let a = match claim_bus(addr, Mode::Normal, "", a_cb) {
            Ok(Claim::Primary(i)) => i,
            _ => panic!("the first Oto owns the name"),
        };
        let a_owner = owner(&bus.address).expect("owned");

        // A second normal launch forwards its token and exits.
        let (b_cb, b_seen) = recorder();
        let r = claim_bus(addr, Mode::Normal, "token-b", b_cb);
        assert!(matches!(r, Ok(Claim::Forwarded)), "{:?}", r.err());
        assert_eq!(wait_for(&a_seen, 1), vec![Some("token-b".into())]);
        assert!(b_seen.lock().unwrap().is_empty());
        // Tokenless.
        let (c_cb, _) = recorder();
        assert!(matches!(
            claim_bus(addr, Mode::Normal, "", c_cb),
            Ok(Claim::Forwarded)
        ));
        assert_eq!(wait_for(&a_seen, 2)[1], None);

        // An update's committed new build replaces it.
        let (new_cb, new_seen) = recorder();
        let new = match claim_bus(addr, Mode::Replace, "", new_cb) {
            Ok(Claim::Primary(i)) => i,
            _ => panic!("the new build takes the name"),
        };
        let new_owner = owner(&bus.address).expect("owned");
        assert_ne!(new_owner, a_owner);
        // The outgoing build ignores NameLost: it doesn't take the name back.
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(owner(&bus.address).as_deref(), Some(new_owner.as_str()));

        // Later launches reach the new build only.
        let (d_cb, _) = recorder();
        assert!(matches!(
            claim_bus(addr, Mode::Normal, "token-d", d_cb),
            Ok(Claim::Forwarded)
        ));
        assert_eq!(wait_for(&new_seen, 1), vec![Some("token-d".into())]);
        assert_eq!(a_seen.lock().unwrap().len(), 2);

        // The outgoing build still shuts down cleanly afterwards.
        drop(a);
        assert_eq!(owner(&bus.address).as_deref(), Some(new_owner.as_str()));
        drop(new);
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(owner(&bus.address), None);
    }

    #[test]
    fn no_bus_is_unavailable() {
        let r = claim_bus(
            Some("unix:path=/nonexistent/oto-test-bus"),
            Mode::Normal,
            "",
            Arc::new(|_| {}),
        );
        assert!(matches!(r, Err(BusError::Unavailable(_))));
    }

    #[test]
    fn socket_claim_forwards_replaces_and_is_owner_only() {
        let scratch = Scratch::new("instance-test");
        let dir = &scratch.0;
        let path = dir.join(SOCKET_NAME);

        let (a_cb, a_seen) = recorder();
        let a = match claim_socket(&path, Mode::Normal, "", a_cb) {
            Ok(Claim::Primary(i)) => i,
            _ => panic!("first claim"),
        };
        assert!(matches!(a.via, Via::Socket(_)));
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let (b_cb, _) = recorder();
        assert!(matches!(
            claim_socket(&path, Mode::Normal, "token-b", b_cb),
            Ok(Claim::Forwarded)
        ));
        assert_eq!(wait_for(&a_seen, 1), vec![Some("token-b".into())]);

        // Replace takes the path; launches reach the new build, never the old one.
        let (new_cb, new_seen) = recorder();
        let _new = match claim_socket(&path, Mode::Replace, "", new_cb) {
            Ok(Claim::Primary(i)) => i,
            _ => panic!("replace"),
        };
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let (d_cb, _) = recorder();
        assert!(matches!(
            claim_socket(&path, Mode::Normal, "token-d", d_cb),
            Ok(Claim::Forwarded)
        ));
        assert_eq!(wait_for(&new_seen, 1), vec![Some("token-d".into())]);
        assert_eq!(a_seen.lock().unwrap().len(), 1);
        drop(a);

        // A stale socket file (its Oto died) is taken over by a normal start.
        let stale = dir.join("stale.sock");
        drop(UnixListener::bind(&stale).unwrap());
        let (e_cb, _) = recorder();
        assert!(matches!(
            claim_socket(&stale, Mode::Normal, "", e_cb),
            Ok(Claim::Primary(_))
        ));
    }

    #[test]
    fn dropping_a_socket_instance_stops_answering() {
        let scratch = Scratch::new("instance-drop");
        let path = scratch.0.join(SOCKET_NAME);
        let (a_cb, a_seen) = recorder();
        let a = match claim_socket(&path, Mode::Normal, "", a_cb) {
            Ok(Claim::Primary(i)) => i,
            _ => panic!("first claim"),
        };
        let start = std::time::Instant::now();
        drop(a);
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "the listener thread is joined promptly"
        );
        // Nobody listens any more: a connect is refused, nothing reaches the dropped instance.
        let e = connect_within(&path, Duration::from_millis(200)).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::ConnectionRefused);
        // A normal start takes the leftover socket file over cleanly and gets the launches.
        let (b_cb, b_seen) = recorder();
        let _b = match claim_socket(&path, Mode::Normal, "", b_cb) {
            Ok(Claim::Primary(i)) => i,
            other => panic!("reclaim: {other:?}"),
        };
        assert!(matches!(
            claim_socket(&path, Mode::Normal, "token-c", Arc::new(|_| {})),
            Ok(Claim::Forwarded)
        ));
        assert_eq!(wait_for(&b_seen, 1), vec![Some("token-c".into())]);
        assert!(a_seen.lock().unwrap().is_empty());
    }

    #[test]
    fn dropping_a_replaced_socket_instance_leaves_the_new_owner() {
        let scratch = Scratch::new("instance-drop-replaced");
        let path = scratch.0.join(SOCKET_NAME);
        let a = match claim_socket(&path, Mode::Normal, "", Arc::new(|_| {})) {
            Ok(Claim::Primary(i)) => i,
            _ => panic!("first claim"),
        };
        let (new_cb, new_seen) = recorder();
        let _new = match claim_socket(&path, Mode::Replace, "", new_cb) {
            Ok(Claim::Primary(i)) => i,
            _ => panic!("replace"),
        };
        // The outgoing build's listener is on the unlinked socket; dropping it must not wait on
        // (or disturb) the new owner at the path.
        let start = std::time::Instant::now();
        drop(a);
        assert!(start.elapsed() < Duration::from_secs(1));
        assert!(matches!(
            claim_socket(&path, Mode::Normal, "t", Arc::new(|_| {})),
            Ok(Claim::Forwarded)
        ));
        assert_eq!(wait_for(&new_seen, 1), vec![Some("t".into())]);
    }

    #[test]
    fn a_wedged_owner_times_out_without_losing_its_socket() {
        let scratch = Scratch::new("instance-wedged");
        let dir = &scratch.0;
        let path = dir.join(SOCKET_NAME);
        let _ = std::fs::remove_file(&path);
        // A listener that never accepts, with the smallest backlog.
        let l = UnixListener::bind(&path).unwrap();
        // SAFETY: `l` owns a valid listening socket.
        assert_eq!(unsafe { libc::listen(l.as_raw_fd(), 0) }, 0);
        let mut parked = Vec::new();
        let full = loop {
            match connect_within(&path, Duration::from_millis(50)) {
                Ok(c) => parked.push(c),
                Err(e) => break e,
            }
            assert!(parked.len() < 16, "the backlog never filled");
        };
        assert_eq!(full.kind(), std::io::ErrorKind::TimedOut);
        // A normal claim gives up within its budget and leaves the live owner's socket.
        let start = std::time::Instant::now();
        let r = claim_socket(&path, Mode::Normal, "t", Arc::new(|_| {}));
        assert!(matches!(&r, Err(e) if e.contains("timed out")), "{r:?}");
        assert!(start.elapsed() < BUS_TIMEOUT + Duration::from_secs(1));
        assert!(path.exists());
        // The lock was released: a replacing start still gets through.
        let (cb, seen) = recorder();
        let _new = match claim_socket(&path, Mode::Replace, "", cb) {
            Ok(Claim::Primary(i)) => i,
            _ => panic!("replace"),
        };
        assert!(matches!(
            claim_socket(&path, Mode::Normal, "after", Arc::new(|_| {})),
            Ok(Claim::Forwarded)
        ));
        assert_eq!(wait_for(&seen, 1), vec![Some("after".into())]);
        drop((parked, l));
    }

    #[test]
    fn racing_normal_claims_on_a_stale_socket_leave_one_primary() {
        const N: usize = 8;
        let scratch = Scratch::new("instance-race");
        let dir = &scratch.0;
        let path = dir.join(SOCKET_NAME);
        let lock = dir.join(format!("{SOCKET_NAME}.lock"));
        for _ in 0..20 {
            // A crashed Oto's socket file.
            drop(UnixListener::bind(&path).unwrap());
            let (cb, seen) = recorder();
            let barrier = Arc::new(std::sync::Barrier::new(N));
            let racers: Vec<_> = (0..N)
                .map(|i| {
                    let (path, cb, barrier) = (path.clone(), cb.clone(), barrier.clone());
                    std::thread::spawn(move || {
                        barrier.wait();
                        claim_socket(&path, Mode::Normal, &format!("t{i}"), cb)
                    })
                })
                .collect();
            let results: Vec<_> = racers.into_iter().map(|t| t.join().unwrap()).collect();
            let primaries = results
                .iter()
                .filter(|r| matches!(r, Ok(Claim::Primary(_))))
                .count();
            let forwarded = results
                .iter()
                .filter(|r| matches!(r, Ok(Claim::Forwarded)))
                .count();
            assert_eq!((primaries, forwarded), (1, N - 1), "{results:?}");
            // Every forward reached the one primary still listening on the path.
            assert_eq!(wait_for(&seen, N - 1).len(), N - 1);
            let mode = std::fs::metadata(&lock).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
            drop(results);
            std::fs::remove_file(&path).unwrap();
        }
    }
}
