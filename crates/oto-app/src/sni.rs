//! The StatusNotifierItem side of the Linux tray: is there a tray host to show an item, and did
//! the item Oto just made reach it? Rune's `Tray::new` registers its item asynchronously and
//! drops registration errors, so Oto checks for itself, over its own session-bus connection.
//!
//! Every wait here subscribes first and probes second, so a host or item that appears between
//! the two is never missed.

use std::time::Duration;

use futures_util::StreamExt;
use futures_util::stream::SelectAll;
use tokio::time::{Instant, timeout_at};
use zbus::message::Type as MsgType;
use zbus::{Connection, MatchRule, MessageStream};

pub const WATCHER: &str = "org.kde.StatusNotifierWatcher";
pub const WATCHER_PATH: &str = "/StatusNotifierWatcher";
pub const ITEM_IFACE: &str = "org.kde.StatusNotifierItem";
/// Where an item lives when its registration names only a bus name.
pub const DEFAULT_ITEM_PATH: &str = "/StatusNotifierItem";
const DBUS: &str = "org.freedesktop.DBus";
const DBUS_PATH: &str = "/org/freedesktop/DBus";
const PROPERTIES: &str = "org.freedesktop.DBus.Properties";

/// How long a new item has to show up in the watcher with our `Id`, all lookups included.
pub const VERIFY_BUDGET: Duration = Duration::from_secs(2);
/// At login (`--autostart`), how long Oto waits for a tray host (GNOME's AppIndicator
/// extension loads after session start) before opening its window instead.
pub const AUTOSTART_HOST_WAIT: Duration = Duration::from_secs(10);
/// One D-Bus round trip, so a wedged peer can't hold the tray thread.
const CALL_TIMEOUT: Duration = Duration::from_millis(1500);

/// An entry of `RegisteredStatusNotifierItems` or a `StatusNotifierItemRegistered` argument:
/// `bus_name` or `bus_name/object/path`. Returns `(bus_name, object_path)`, the path defaulting
/// to [`DEFAULT_ITEM_PATH`]. `None` for an entry that names no bus.
pub fn parse_item_entry(entry: &str) -> Option<(String, String)> {
    let entry = entry.trim();
    match entry.find('/') {
        None if !entry.is_empty() => Some((entry.to_owned(), DEFAULT_ITEM_PATH.to_owned())),
        Some(i) if i > 0 => {
            let path = &entry[i..];
            Some((entry[..i].to_owned(), path.to_owned()))
        }
        _ => None,
    }
}

fn signal_rule(interface: &'static str, member: &'static str) -> zbus::Result<MatchRule<'static>> {
    MatchRule::builder()
        .msg_type(MsgType::Signal)
        .interface(interface)
        .member(member)
        .build()
}

/// The signals that say a tray host came or went: the watcher's name changing owner, and the
/// watcher's own host signals.
pub struct HostSignals(SelectAll<MessageStream>);

impl HostSignals {
    /// The next change, or `None` once the connection is gone.
    pub async fn next(&mut self) -> Option<()> {
        loop {
            match self.0.next().await {
                Some(Ok(_)) => return Some(()),
                Some(Err(_)) => continue,
                None => return None,
            }
        }
    }

    /// Waits for a change until `deadline`; false when it passed without one.
    pub async fn next_before(&mut self, deadline: Instant) -> bool {
        matches!(timeout_at(deadline, self.next()).await, Ok(Some(())))
    }
}

/// Subscribes to every signal that changes [`host_registered`]'s answer. Call before probing.
pub async fn subscribe_host(conn: &Connection) -> zbus::Result<HostSignals> {
    let owner = MatchRule::builder()
        .msg_type(MsgType::Signal)
        .sender(DBUS)
        .interface(DBUS)
        .member("NameOwnerChanged")
        .arg(0, WATCHER)
        .build()?;
    let mut all = SelectAll::new();
    all.push(MessageStream::for_match_rule(owner, conn, None).await?);
    for member in [
        "StatusNotifierHostRegistered",
        "StatusNotifierHostUnregistered",
    ] {
        all.push(MessageStream::for_match_rule(signal_rule(WATCHER, member)?, conn, None).await?);
    }
    Ok(HostSignals(all))
}

/// `org.freedesktop.DBus.Properties.Get(interface, name)` on `dest` at `path`.
async fn get_property(
    conn: &Connection,
    dest: &str,
    path: &str,
    interface: &str,
    name: &str,
    deadline: Instant,
) -> Option<zbus::OwnedVariant> {
    let body = (interface, name);
    let call = conn.call_method(Some(dest), path, Some(PROPERTIES), "Get", &body);
    let msg = timeout_at(deadline, call).await.ok()?.ok()?;
    msg.body().deserialize::<zbus::OwnedVariant>().ok()
}

/// Whether some connection owns `name` right now. Asks the bus, so it never starts a service.
async fn has_owner(conn: &Connection, name: &str, deadline: Instant) -> bool {
    let body = (name,);
    let call = conn.call_method(Some(DBUS), DBUS_PATH, Some(DBUS), "NameHasOwner", &body);
    match timeout_at(deadline, call).await {
        Ok(Ok(msg)) => msg.body().deserialize::<bool>().unwrap_or(false),
        _ => false,
    }
}

/// A tray host is up: the watcher exists and says a host registered with it. No owner of
/// [`WATCHER`] means no host.
pub async fn host_registered(conn: &Connection) -> bool {
    let deadline = Instant::now() + CALL_TIMEOUT;
    if !has_owner(conn, WATCHER, deadline).await {
        return false;
    }
    get_property(
        conn,
        WATCHER,
        WATCHER_PATH,
        WATCHER,
        "IsStatusNotifierHostRegistered",
        deadline,
    )
    .await
    .and_then(|v| bool::try_from(v).ok())
    .unwrap_or(false)
}

/// The watcher's `RegisteredStatusNotifierItems`.
async fn registered_items(conn: &Connection, deadline: Instant) -> Vec<String> {
    get_property(
        conn,
        WATCHER,
        WATCHER_PATH,
        WATCHER,
        "RegisteredStatusNotifierItems",
        deadline,
    )
    .await
    .and_then(|v| Vec::<String>::try_from(v).ok())
    .unwrap_or_default()
}

/// The `Id` of the item an entry names, if it answers before `deadline`.
async fn item_id(conn: &Connection, entry: &str, deadline: Instant) -> Option<String> {
    let (bus, path) = parse_item_entry(entry)?;
    get_property(conn, &bus, &path, ITEM_IFACE, "Id", deadline)
        .await
        .and_then(|v| String::try_from(v).ok())
}

/// Makes an item with `create` and waits, within [`VERIFY_BUDGET`] (or `budget`), for the
/// watcher to list an item whose `Id` is exactly `id`. Subscribes to
/// `StatusNotifierItemRegistered` before `create` runs, then checks the items already registered
/// and every new registration. Returns what `create` made and whether it was seen.
pub async fn create_and_verify<T, E>(
    conn: &Connection,
    id: &str,
    budget: Duration,
    create: impl FnOnce() -> Result<T, E>,
) -> Result<(T, bool), E> {
    let deadline = Instant::now() + budget;
    let mut registered = match signal_rule(WATCHER, "StatusNotifierItemRegistered") {
        Ok(rule) => MessageStream::for_match_rule(rule, conn, None).await.ok(),
        Err(_) => None,
    };
    let made = create()?;
    let mut seen: Vec<String> = Vec::new();
    for entry in registered_items(conn, deadline).await {
        if seen.contains(&entry) {
            continue;
        }
        if item_id(conn, &entry, deadline).await.as_deref() == Some(id) {
            return Ok((made, true));
        }
        seen.push(entry);
    }
    let Some(stream) = registered.as_mut() else {
        return Ok((made, false));
    };
    loop {
        let msg = match timeout_at(deadline, stream.next()).await {
            Ok(Some(Ok(msg))) => msg,
            Ok(Some(Err(_))) => continue,
            Ok(None) | Err(_) => return Ok((made, false)),
        };
        let Ok(entry) = msg.body().deserialize::<String>() else {
            continue;
        };
        // A watcher may name only the bus; then the sender is the item's own bus.
        let entry = if entry.starts_with('/') {
            match msg.header().sender() {
                Some(s) => format!("{s}{entry}"),
                None => continue,
            }
        } else {
            entry
        };
        if item_id(conn, &entry, deadline).await.as_deref() == Some(id) {
            return Ok((made, true));
        }
    }
}

/// A unique `TraySpec.id` for one attempt at showing the tray item.
pub fn attempt_id(pid: u32, attempt: u32) -> String {
    format!("dev.oto.app-{pid}-{attempt}")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::process::{Child, Command, Stdio};
    use std::sync::{Arc, Mutex};

    #[test]
    fn entries_split_into_bus_and_path() {
        assert_eq!(
            parse_item_entry(":1.42"),
            Some((":1.42".into(), "/StatusNotifierItem".into()))
        );
        assert_eq!(
            parse_item_entry("org.kde.StatusNotifierItem-12-1"),
            Some((
                "org.kde.StatusNotifierItem-12-1".into(),
                "/StatusNotifierItem".into()
            ))
        );
        assert_eq!(
            parse_item_entry(":1.42/org/ayatana/NotificationItem/oto"),
            Some((":1.42".into(), "/org/ayatana/NotificationItem/oto".into()))
        );
        assert_eq!(parse_item_entry(""), None);
        assert_eq!(parse_item_entry("/StatusNotifierItem"), None);
    }

    #[test]
    fn attempt_ids_are_unique_per_process_and_attempt() {
        assert_eq!(attempt_id(42, 1), "dev.oto.app-42-1");
        assert_ne!(attempt_id(42, 1), attempt_id(42, 2));
        assert_ne!(attempt_id(42, 1), attempt_id(43, 1));
    }

    /// A private session bus for one test: `dbus-daemon` on a socket in a scratch directory,
    /// gone when dropped. `None` (and the test skips) where `dbus-daemon` isn't installed.
    pub(crate) struct TestBus {
        child: Child,
        pub address: String,
    }

    impl TestBus {
        pub(crate) fn start() -> Option<TestBus> {
            let mut child = Command::new("dbus-daemon")
                .args(["--session", "--nofork", "--nopidfile", "--print-address=1"])
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .ok()?;
            let mut line = String::new();
            BufReader::new(child.stdout.take()?)
                .read_line(&mut line)
                .ok()?;
            let address = line.trim().to_owned();
            if address.is_empty() {
                let _ = child.kill();
                return None;
            }
            Some(TestBus { child, address })
        }

        pub(crate) async fn connect(&self) -> Connection {
            zbus::connection::Builder::address(self.address.as_str())
                .build()
                .await
                .unwrap()
        }
    }

    impl Drop for TestBus {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    /// A minimal StatusNotifierWatcher with a host flag and an item list.
    struct Watcher {
        host: Arc<Mutex<bool>>,
        items: Arc<Mutex<Vec<String>>>,
    }

    #[zbus::interface(name = "org.kde.StatusNotifierWatcher")]
    impl Watcher {
        #[zbus(property)]
        fn is_status_notifier_host_registered(&self) -> bool {
            *self.host.lock().unwrap()
        }
        #[zbus(property)]
        fn registered_status_notifier_items(&self) -> Vec<String> {
            self.items.lock().unwrap().clone()
        }
        #[zbus(property)]
        fn protocol_version(&self) -> i32 {
            0
        }
        #[zbus(signal)]
        async fn status_notifier_item_registered(
            emitter: &zbus::object_server::SignalEmitter<'_>,
            service: &str,
        ) -> zbus::Result<()>;
        #[zbus(signal)]
        async fn status_notifier_host_registered(
            emitter: &zbus::object_server::SignalEmitter<'_>,
        ) -> zbus::Result<()>;
        #[zbus(signal)]
        async fn status_notifier_host_unregistered(
            emitter: &zbus::object_server::SignalEmitter<'_>,
        ) -> zbus::Result<()>;
    }

    /// A StatusNotifierItem that only answers `Id`.
    struct Item(String);

    #[zbus::interface(name = "org.kde.StatusNotifierItem")]
    impl Item {
        #[zbus(property)]
        fn id(&self) -> String {
            self.0.clone()
        }
    }

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    }

    async fn watcher(
        bus: &TestBus,
        host: bool,
    ) -> (Connection, Arc<Mutex<bool>>, Arc<Mutex<Vec<String>>>) {
        let host = Arc::new(Mutex::new(host));
        let items = Arc::new(Mutex::new(Vec::new()));
        let conn = zbus::connection::Builder::address(bus.address.as_str())
            .serve_at(
                WATCHER_PATH,
                Watcher {
                    host: host.clone(),
                    items: items.clone(),
                },
            )
            .name(WATCHER)
            .build()
            .await
            .unwrap();
        (conn, host, items)
    }

    async fn item(bus: &TestBus, path: &str, id: &str) -> Connection {
        zbus::connection::Builder::address(bus.address.as_str())
            .serve_at(path, Item(id.to_owned()))
            .build()
            .await
            .unwrap()
    }

    #[test]
    fn no_watcher_means_no_host_and_signals_track_the_watcher() {
        let Some(bus) = TestBus::start() else {
            eprintln!("skipped: no dbus-daemon");
            return;
        };
        rt().block_on(async {
            let me = bus.connect().await;
            let mut signals = subscribe_host(&me).await.unwrap();
            assert!(!host_registered(&me).await, "no watcher, no host");
            // A watcher without a host yet: its name appearing is a change, still no host.
            let (w, host, _) = watcher(&bus, false).await;
            let soon = Instant::now() + Duration::from_secs(2);
            assert!(signals.next_before(soon).await, "NameOwnerChanged arrives");
            assert!(!host_registered(&me).await);
            // The host registers: the watcher's signal arrives and the probe says yes.
            *host.lock().unwrap() = true;
            let emitter = zbus::object_server::SignalEmitter::new(&w, WATCHER_PATH).unwrap();
            Watcher::status_notifier_host_registered(&emitter)
                .await
                .unwrap();
            assert!(
                signals
                    .next_before(Instant::now() + Duration::from_secs(2))
                    .await
            );
            assert!(host_registered(&me).await);
            // The host goes.
            *host.lock().unwrap() = false;
            Watcher::status_notifier_host_unregistered(&emitter)
                .await
                .unwrap();
            assert!(
                signals
                    .next_before(Instant::now() + Duration::from_secs(2))
                    .await
            );
            assert!(!host_registered(&me).await);
            // The watcher goes: its name loses its owner, a change, and no host.
            *host.lock().unwrap() = true;
            drop(emitter);
            w.close().await.unwrap();
            assert!(
                signals
                    .next_before(Instant::now() + Duration::from_secs(2))
                    .await
            );
            assert!(!host_registered(&me).await);
        });
    }

    #[test]
    fn an_item_counts_only_when_its_id_matches_exactly() {
        let Some(bus) = TestBus::start() else {
            eprintln!("skipped: no dbus-daemon");
            return;
        };
        rt().block_on(async {
            let me = bus.connect().await;
            let (w, _, items) = watcher(&bus, true).await;
            // Another app's item and an item with a near-miss id are already registered.
            let other = item(&bus, DEFAULT_ITEM_PATH, "org.example.other").await;
            let near = item(&bus, "/org/ayatana/NotificationItem/x", "dev.oto.app-1-10").await;
            items.lock().unwrap().extend([
                other.unique_name().unwrap().to_string(),
                format!(
                    "{}/org/ayatana/NotificationItem/x",
                    near.unique_name().unwrap()
                ),
            ]);

            // Registered before the check reads the list.
            let c = item(&bus, DEFAULT_ITEM_PATH, "dev.oto.app-1-2").await;
            items
                .lock()
                .unwrap()
                .push(c.unique_name().unwrap().to_string());
            let (_, seen) =
                create_and_verify(&me, "dev.oto.app-1-2", VERIFY_BUDGET, || Ok::<_, ()>(()))
                    .await
                    .unwrap();
            assert!(seen, "found in RegisteredStatusNotifierItems");

            // Registered after: found through the signal, with a bus/path entry.
            let late = item(&bus, "/custom/path", "dev.oto.app-1-3").await;
            let late_entry = format!("{}/custom/path", late.unique_name().unwrap());
            let emitter = zbus::object_server::SignalEmitter::new(&w, WATCHER_PATH)
                .unwrap()
                .into_owned();
            let announce = async {
                tokio::time::sleep(Duration::from_millis(300)).await;
                Watcher::status_notifier_item_registered(&emitter, &late_entry)
                    .await
                    .unwrap();
            };
            let check =
                create_and_verify(&me, "dev.oto.app-1-3", VERIFY_BUDGET, || Ok::<_, ()>(()));
            let ((_, seen), ()) = tokio::join!(async { check.await.unwrap() }, announce);
            assert!(seen, "found through StatusNotifierItemRegistered");

            // Only near misses and other ids: not seen, within the budget.
            let started = std::time::Instant::now();
            let (_, seen) =
                create_and_verify(&me, "dev.oto.app-1-1", Duration::from_millis(500), || {
                    Ok::<_, ()>(())
                })
                .await
                .unwrap();
            assert!(!seen);
            assert!(started.elapsed() < Duration::from_secs(2));
        });
    }

    #[test]
    fn no_watcher_means_unverified_quickly() {
        let Some(bus) = TestBus::start() else {
            eprintln!("skipped: no dbus-daemon");
            return;
        };
        rt().block_on(async {
            let me = bus.connect().await;
            let started = std::time::Instant::now();
            let (_, seen) =
                create_and_verify(&me, "dev.oto.app-1-1", VERIFY_BUDGET, || Ok::<_, ()>(()))
                    .await
                    .unwrap();
            assert!(!seen);
            assert!(started.elapsed() <= VERIFY_BUDGET + Duration::from_millis(500));
        });
    }
}
