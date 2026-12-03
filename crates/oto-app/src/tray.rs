//! The menu-bar status item. On macOS it's `tray-icon`'s `NSStatusItem`, made on Rune's main
//! thread from an `AppHandle::update` once the event loop runs (Rune's own `Tray` has no macOS
//! backend yet). A left click toggles the popover under the item; a right click opens the menu:
//! the switch, Open Oto, Check for Updates (or Update to vX.Y.Z), Quit.
//!
//! On Linux it's Rune's StatusNotifierItem, shown only once a tray host is known to display it
//! (see [`linux`] and `sni.rs`); without a host the app shows its window instead, and switches
//! between the two as hosts come and go.

use std::time::{Duration, Instant};

use rune::AppHandle;

use crate::state::State;

/// The status item's glyph, in points: the menu bar draws images 22 pt tall.
pub const GLYPH_PT: (u32, u32) = (26, 22);

/// The status item's glyph: the Oto mark (packaging/brand), simplified for the menu bar. Two
/// faint, uneven noise bars go into the o and two even voice bars come out. A template image,
/// so macOS tints it; off draws it all faint. `scale` pixels per point, straight RGBA, returned
/// with its pixel width and height.
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
pub fn glyph(scale: u32, on: bool) -> (u32, u32, Vec<u8>) {
    glyph_rgb(scale, on, [0, 0, 0])
}

/// [`glyph`] in one colour. GNOME draws a tray pixmap as is (it doesn't tint an alpha-only
/// template the way macOS does), so Linux asks for a light glyph that reads on its dark panel.
pub fn glyph_rgb(scale: u32, on: bool, rgb: [u8; 3]) -> (u32, u32, Vec<u8>) {
    let (w, h) = (GLYPH_PT.0 * scale, GLYPH_PT.1 * scale);
    let s = scale as f32;
    let (cx, mid) = (w as f32 / 2.0, h as f32 / 2.0);
    let r = s; // bar half-width: 2 pt bars
    // Bars as (centre offset from the o, half-height, opacity), in points.
    let bars = [
        (-10.75, 3.0, 0.45),
        (-7.25, 6.5, 0.45),
        (7.25, 6.0, 1.0),
        (10.75, 3.0, 1.0),
    ];
    let (ring_r, ring_half_w) = (3.25 * s, 1.0 * s);
    let dim = if on { 1.0 } else { 0.4 };
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    const SS: usize = 4;
    for y in 0..h {
        for x in 0..w {
            let mut cover = 0.0f32;
            for sy in 0..SS {
                for sx in 0..SS {
                    let fx = x as f32 + (sx as f32 + 0.5) / SS as f32;
                    let fy = y as f32 + (sy as f32 + 0.5) / SS as f32;
                    let ring = ((fx - cx).hypot(fy - mid) - ring_r).abs() <= ring_half_w;
                    // Bars are vertical capsules centred on the middle line.
                    let bar = bars.iter().find(|(off, half, _)| {
                        let dy = ((fy - mid).abs() - (half * s - r)).max(0.0);
                        (fx - (cx + off * s)).hypot(dy) <= r
                    });
                    cover += if ring { 1.0 } else { bar.map_or(0.0, |b| b.2) };
                }
            }
            let a = cover / (SS * SS) as f32 * dim;
            let i = ((y * w + x) * 4) as usize;
            if a > 0.0 {
                rgba[i..i + 3].copy_from_slice(&rgb);
            }
            rgba[i + 3] = (a * 255.0).round() as u8;
        }
    }
    (w, h, rgba)
}

/// A press on the status item right after the popover hid for losing focus is the same click
/// that hid it: don't reopen.
const REOPEN_GUARD: Duration = Duration::from_millis(400);

pub fn hid_recently(hidden_at: Option<Instant>) -> bool {
    hidden_at.is_some_and(|t| t.elapsed() < REOPEN_GUARD)
}

/// Shows the window, under the status item when there is one, else where it was.
pub fn show_window(s: &mut State, h: &AppHandle<State>) {
    if !h.is_visible() {
        s.window_opened();
    }
    if let Some((x, y)) = s.tray.as_ref().and_then(|t| t.popover_origin(s.size)) {
        // On `DisplayTarget::Primary` Rune's `Rect` is a global rect, in points from the primary
        // display's top-left, that may sit on any display (rune `OverlayPlacement::Rect`; its
        // macOS `overlay_rect_on` offsets the rect from the first screen's frame and doesn't
        // clamp it). So the status item's own display needs no separate target.
        h.place(
            rune::DisplayTarget::Primary,
            rune::OverlayPlacement::Rect {
                x,
                y,
                width: s.size.0,
                height: s.size.1,
            },
        );
    }
    h.open();
}

/// How far below its display's top edge a status item's bottom can sit and still be in the
/// menu bar (which is 24 to 40 pt tall). A new item's window sits elsewhere until it's given a
/// place.
const MENU_BAR_MAX: f64 = 64.0;
/// The gap under the menu bar, and the margin kept to the display's side edges.
const GAP: f64 = 6.0;
const MARGIN: f64 = 8.0;

/// Where a popover of `size` goes under a status item: its top-left in points from the primary
/// display's top-left, y down (negative on displays left of or above the primary). Centred on
/// the item, [`GAP`] below the item (and below the display's menu bar, when taller than the
/// button), kept [`MARGIN`] inside the side edges of the item's display.
///
/// Inputs are AppKit rects, `[x, y, width, height]` with y up from the primary display's
/// bottom-left: the status item's button (or window), and its display's frame and visible
/// frame when known. `None` when the item isn't in a menu bar yet.
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
pub fn popover_origin(
    primary_height: f64,
    item: [f64; 4],
    display: Option<([f64; 4], [f64; 4])>,
    size: (f32, f32),
) -> Option<(f32, f32)> {
    let top_down = |r: [f64; 4]| primary_height - r[1] - r[3];
    let item_top = top_down(item);
    let item_bottom = item_top + item[3];
    // Measured from the top of the item's own display: other displays' tops needn't be level
    // with the primary's. Checking the bottom tolerates status item windows on macOS 26/27
    // whose frame extends a few points above the display's top edge.
    let display_top = display.map_or(0.0, |(frame, _)| top_down(frame));
    let bottom_below = item_bottom - display_top;
    if item[2] <= 0.0 || item[3] <= 0.0 || bottom_below <= 0.0 || bottom_below > MENU_BAR_MAX {
        return None;
    }
    let width = f64::from(size.0);
    let mut x = item[0] + item[2] / 2.0 - width / 2.0;
    let mut bar_bottom = item_bottom;
    if let Some((_, visible)) = display {
        x = x
            .min(visible[0] + visible[2] - width - MARGIN)
            .max(visible[0] + MARGIN);
        // The button (22 pt) sits inside a taller menu bar (30 pt on macOS 27, 37 pt on
        // notched displays): keep the gap below the menu bar itself, not just the button.
        let visible_top = top_down(visible);
        if visible_top - display_top <= MENU_BAR_MAX {
            bar_bottom = bar_bottom.max(visible_top);
        }
    }
    Some((x as f32, (bar_bottom + GAP) as f32))
}

/// The menu's update item without an offer.
pub const CHECK_FOR_UPDATES: &str = "Check for Updates\u{2026}";

/// The menu's update item: with an offer, the popover shows it; otherwise Settings opens on
/// General (the Updates card) and a manual check starts.
pub fn update_item(s: &mut State, h: &AppHandle<State>) {
    if s.update.info().is_some() {
        s.close_settings();
    } else {
        s.open_general_settings();
        s.check_for_updates(true);
    }
    show_window(s, h);
}

/// Shows the window for another launch of Oto (single-instance activation), with that launch's
/// activation token when it had one, so Wayland lets the window take focus.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn present(s: &mut State, h: &AppHandle<State>, token: Option<String>) {
    if !h.is_visible() {
        s.window_opened();
    }
    match token {
        Some(t) => h.activate(t),
        None => show_window(s, h),
    }
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn toggle_window(s: &mut State, h: &AppHandle<State>) {
    if h.is_visible() {
        // A hidden popover must not keep the mic or the speakers.
        s.stop_hear_test();
        h.hide();
    } else if !hid_recently(s.hidden_at) {
        show_window(s, h);
    }
}

#[cfg(target_os = "macos")]
pub use mac::Tray;

#[cfg(target_os = "macos")]
mod mac {
    use objc2::MainThreadMarker;
    use objc2_app_kit::NSScreen;
    use rune::AppHandle;
    use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuItem, PredefinedMenuItem};
    use tray_icon::{
        Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent,
    };

    use crate::state::State;

    pub struct Tray {
        icon: TrayIcon,
        toggle: CheckMenuItem,
        update: MenuItem,
    }

    fn icon(on: bool) -> Icon {
        let (w, h, rgba) = super::glyph(2, on);
        Icon::from_rgba(rgba, w, h).expect("glyph size matches")
    }

    impl Tray {
        /// Must run on the main thread with the event loop running.
        pub fn new(h: AppHandle<State>, enabled: bool) -> Result<Tray, String> {
            let toggle =
                CheckMenuItem::with_id("toggle", "Noise Cancellation", true, enabled, None);
            let open = MenuItem::with_id("open", "Open Oto…", true, None);
            let update = MenuItem::with_id("update", super::CHECK_FOR_UPDATES, true, None);
            let quit = MenuItem::with_id("quit", "Quit Oto", true, None);
            let menu = Menu::new();
            menu.append_items(&[
                &toggle,
                &PredefinedMenuItem::separator(),
                &open,
                &update,
                &PredefinedMenuItem::separator(),
                &quit,
            ])
            .map_err(|e| e.to_string())?;
            let icon = TrayIconBuilder::new()
                .with_id("oto")
                .with_icon_templated(icon(enabled))
                .with_tooltip("Oto")
                .with_menu(Box::new(menu))
                .with_menu_on_left_click(false)
                .build()
                .map_err(|e| e.to_string())?;

            let menu_h = h.clone();
            MenuEvent::set_event_handler(Some(move |e: MenuEvent| {
                let h = menu_h.clone();
                match e.id().as_ref() {
                    "toggle" => h.update(|s, _| s.toggle()),
                    "open" => {
                        let h2 = h.clone();
                        h.update(move |s, _| super::show_window(s, &h2));
                    }
                    "update" => {
                        let h2 = h.clone();
                        h.update(move |s, _| super::update_item(s, &h2));
                    }
                    "quit" => h.update(|s, tx| {
                        s.shutdown();
                        tx.quit();
                    }),
                    _ => {}
                }
            }));
            TrayIconEvent::set_event_handler(Some(move |e: TrayIconEvent| {
                if let TrayIconEvent::Click {
                    button: MouseButton::Left,
                    button_state: MouseButtonState::Up,
                    ..
                } = e
                {
                    let h2 = h.clone();
                    h.update(move |s, _| super::toggle_window(s, &h2));
                }
            }));
            Ok(Tray {
                icon,
                toggle,
                update,
            })
        }

        pub fn set_enabled(&self, on: bool) {
            self.toggle.set_checked(on);
            let _ = self.icon.set_icon_templated(Some(icon(on)));
        }

        /// The update item's label: `None` is "Check for Updates…".
        pub fn set_update_label(&self, label: Option<&str>) {
            self.update
                .set_text(label.unwrap_or(super::CHECK_FOR_UPDATES));
        }

        /// Where a `size` window goes under the status item; see [`super::popover_origin`].
        pub fn popover_origin(&self, size: (f32, f32)) -> Option<(f32, f32)> {
            let mtm = MainThreadMarker::new()?;
            let button = self.icon.ns_status_item()?.button(mtm)?;
            let window = button.window()?;
            let primary = NSScreen::screens(mtm).firstObject()?.frame().size.height;
            let rect =
                |r: objc2_foundation::NSRect| [r.origin.x, r.origin.y, r.size.width, r.size.height];
            // Use the button's screen rect rather than `window.frame()`: on macOS 26/27
            // `NSStatusBarWindow` extends above and below the menu bar.
            let button_rect =
                window.convertRectToScreen(button.convertRect_toView(button.bounds(), None));
            let display = window
                .screen()
                .map(|s| (rect(s.frame()), rect(s.visibleFrame())));
            super::popover_origin(primary, rect(button_rect), display, size)
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux::Tray;

#[cfg(target_os = "linux")]
pub mod linux {
    use std::sync::Mutex;
    use std::time::Duration;

    use rune::{AppHandle, TrayEvent, TrayIcon, TrayItem, TraySpec};
    use tokio::time::Instant;

    use crate::sni;
    use crate::state::State;

    /// The glyph's colour: light, for GNOME's dark top bar (and most others).
    const GLYPH_RGB: [u8; 3] = [0xF2, 0xF2, 0xF2];
    /// How long after asking for the window Oto checks whether it could make one.
    const WINDOW_CHECK: Duration = Duration::from_secs(3);
    /// Host signals tend to come in bursts (the watcher's name, then a host): settle first.
    const SETTLE: Duration = Duration::from_millis(150);
    /// The first wait before reconnecting to a session bus that went; it doubles up to twice this.
    const RECONNECT: Duration = Duration::from_secs(1);

    /// The tray item, once a host is known to show it.
    pub struct Tray {
        inner: rune::Tray,
        /// This attempt's `TraySpec.id`.
        id: String,
        /// The switch's state and the update item's label, which the menu is rebuilt from.
        menu: Mutex<(bool, Option<String>)>,
    }

    /// The menu: the switch says what picking it does, as GNOME shows no checkmarks.
    pub fn menu(enabled: bool, update_label: Option<&str>) -> Vec<TrayItem> {
        vec![
            TrayItem::action(
                "toggle",
                if enabled {
                    "Turn Noise Cancellation Off"
                } else {
                    "Turn Noise Cancellation On"
                },
            ),
            TrayItem::Separator,
            TrayItem::action("open", "Open Oto\u{2026}"),
            TrayItem::action("update", update_label.unwrap_or(super::CHECK_FOR_UPDATES)),
            TrayItem::Separator,
            TrayItem::action("quit", "Quit Oto"),
        ]
    }

    pub fn tooltip(enabled: bool) -> &'static str {
        if enabled {
            "Oto \u{2014} On"
        } else {
            "Oto \u{2014} Off"
        }
    }

    fn spec(id: &str, enabled: bool) -> TraySpec {
        let (w, h, rgba) = super::glyph_rgb(2, true, GLYPH_RGB);
        TraySpec::new(id, "Oto", TrayIcon::rgba(w, h, rgba))
            .tooltip(tooltip(enabled))
            .menu(menu(enabled, None))
    }

    impl Tray {
        pub fn set_enabled(&self, on: bool) {
            let mut m = self.menu.lock().unwrap();
            m.0 = on;
            self.inner.set_menu(menu(m.0, m.1.as_deref()));
            self.inner.set_tooltip(tooltip(on));
        }

        /// The update item's label: `None` is "Check for Updates…".
        pub fn set_update_label(&self, label: Option<&str>) {
            let mut m = self.menu.lock().unwrap();
            m.1 = label.map(str::to_owned);
            self.inner.set_menu(menu(m.0, m.1.as_deref()));
        }

        /// Wayland doesn't let apps place windows, and Rune's tray has no item position.
        pub fn popover_origin(&self, _: (f32, f32)) -> Option<(f32, f32)> {
            None
        }
    }

    /// A click on the item: shows the window with the host's activation token (or without,
    /// where the host gave none), or hides a focused one. The click that just hid it for
    /// losing focus doesn't bring it back.
    pub fn activate(s: &mut State, h: &AppHandle<State>, token: Option<String>) {
        if h.is_visible() && s.focused {
            s.stop_hear_test();
            h.hide();
            return;
        }
        if super::hid_recently(s.hidden_at) {
            return;
        }
        s.window_opened();
        match token {
            Some(t) => h.activate(t),
            None => h.open(),
        }
    }

    fn on_event(h: &AppHandle<State>, e: TrayEvent) {
        let h2 = h.clone();
        match e {
            TrayEvent::Activate { token } => h.update(move |s, _| activate(s, &h2, token)),
            TrayEvent::Menu(id) => match id.as_str() {
                "toggle" => h.update(|s, _| s.toggle()),
                "open" => h.update(move |s, _| super::show_window(s, &h2)),
                "update" => h.update(move |s, _| super::update_item(s, &h2)),
                "quit" => h.update(|s, tx| {
                    s.shutdown();
                    tx.quit();
                }),
                _ => {}
            },
            _ => {}
        }
    }

    /// What the user reads when the window can't be made: Rune draws with Vulkan on Linux.
    pub fn window_error_message(e: &str) -> String {
        format!(
            "Oto couldn\u{2019}t open its window ({e}). Oto draws with Vulkan: install your \
             graphics driver\u{2019}s Vulkan support (on Ubuntu and Debian: sudo apt install \
             mesa-vulkan-drivers), then open Oto again."
        )
    }

    /// Opens the window as the fallback for having no tray, and checks it really opened: with
    /// no window and no tray Oto would be unreachable, so it says why and quits instead.
    pub fn open_window(s: &mut State, h: &AppHandle<State>) {
        if !h.is_visible() {
            s.window_opened();
        }
        h.open();
        let h = h.clone();
        std::thread::spawn(move || {
            std::thread::sleep(WINDOW_CHECK);
            let Some(e) = h.window_error() else { return };
            let msg = window_error_message(&e);
            eprintln!("oto: {msg}");
            h.update(|s, tx| {
                if s.tray.is_none() && !s.popover {
                    crate::WINDOW_FAILED.store(true, std::sync::atomic::Ordering::Release);
                    s.shutdown();
                    tx.quit();
                }
            });
        });
    }

    /// No tray: the window, with its own close button.
    fn fallback(h: &AppHandle<State>, why: &str) {
        eprintln!("oto: {why}; showing Oto\u{2019}s window instead");
        let h2 = h.clone();
        h.update(move |s, _| {
            s.tray = None;
            s.popover = false;
            open_window(s, &h2);
        });
    }

    /// Makes a tray item with a fresh id and installs it if the host shows it in time.
    async fn install(conn: &zbus::Connection, h: &AppHandle<State>, attempt: &mut u32) -> bool {
        *attempt += 1;
        let id = sni::attempt_id(std::process::id(), *attempt);
        let events = h.clone();
        let made = sni::create_and_verify(conn, &id, sni::VERIFY_BUDGET, || {
            rune::Tray::new(spec(&id, true), move |e| on_event(&events, e))
        })
        .await;
        let inner = match made {
            Ok((t, true)) => t,
            Ok((_, false)) => {
                eprintln!("oto: the tray host didn\u{2019}t list Oto\u{2019}s icon ({id}) in time");
                return false;
            }
            Err(e) => {
                eprintln!("oto: couldn\u{2019}t make a tray icon: {e}");
                return false;
            }
        };
        let tray = Tray {
            inner,
            id,
            menu: Mutex::new((true, None)),
        };
        eprintln!("oto: tray icon {} is up", tray.id);
        let h2 = h.clone();
        h.update(move |s, _| {
            tray.set_enabled(s.prefs.enabled);
            tray.set_update_label(s.update_label().as_deref());
            s.tray = Some(tray);
            s.popover = true;
            // A fallback window that's up stays up, now a popover: it hides on losing focus
            // once it has had focus.
            s.focused_since_open = s.focused;
            crate::ui_ready();
            if s.onboarding() && !h2.is_visible() {
                crate::open_setup_soon(&h2);
            }
        });
        true
    }

    /// The tray host went: drop the item and show the window.
    fn lost(h: &AppHandle<State>) {
        eprintln!("oto: the tray host went away; showing Oto\u{2019}s window");
        let h2 = h.clone();
        h.update(move |s, _| {
            s.tray = None;
            s.popover = false;
            open_window(s, &h2);
        });
    }

    /// What host tracking drives: the tray item, or the window instead.
    trait Ui {
        /// Makes and installs a tray item; whether the host shows it.
        async fn install(&mut self, conn: &zbus::Connection) -> bool;
        /// No tray at start: the window.
        fn fallback(&mut self, why: &str);
        /// The tray item went: the window.
        fn lost(&mut self);
    }

    struct AppUi {
        h: AppHandle<State>,
        attempt: u32,
    }

    impl Ui for AppUi {
        async fn install(&mut self, conn: &zbus::Connection) -> bool {
            install(conn, &self.h, &mut self.attempt).await
        }
        fn fallback(&mut self, why: &str) {
            fallback(&self.h, why);
        }
        fn lost(&mut self) {
            lost(&self.h);
        }
    }

    /// Tracks tray hosts for as long as the app runs. Each time `connect` gives a session bus
    /// it subscribes, then probes, then follows host changes; when that bus goes the window
    /// comes back at once (a hidden popover would be unreachable), and the bus is retried after
    /// `retry`, doubling up to twice that. The window is asked for at start only, or on losing
    /// the item, so retries never reopen a window the user closed.
    async fn track(
        ui: &mut impl Ui,
        mut connect: impl AsyncFnMut() -> Result<zbus::Connection, String>,
        autostart: bool,
        retry: Duration,
    ) {
        let mut first = true;
        let mut wait = retry;
        loop {
            let session = match connect().await {
                // Subscribe first, then probe: a host that appears in between still wakes us.
                Ok(conn) => match sni::subscribe_host(&conn).await {
                    Ok(signals) => Ok((conn, signals)),
                    Err(e) => Err(format!("couldn\u{2019}t watch for a tray host ({e})")),
                },
                Err(e) => Err(e),
            };
            match session {
                Err(why) if first => ui.fallback(&why),
                Err(_) => {}
                Ok((conn, mut signals)) => {
                    wait = retry;
                    let mut present = sni::host_registered(&conn).await;
                    if first && !present && autostart {
                        // At login the tray extension may not have loaded yet.
                        let deadline = Instant::now() + sni::AUTOSTART_HOST_WAIT;
                        while !present && signals.next_before(deadline).await {
                            present = sni::host_registered(&conn).await;
                        }
                    }
                    let mut shown = present && ui.install(&conn).await;
                    if first && !shown {
                        ui.fallback(if present {
                            "the tray host didn\u{2019}t show Oto\u{2019}s icon"
                        } else {
                            "no tray host (on GNOME, the AppIndicator extension shows tray icons)"
                        });
                    }
                    while signals.next().await.is_some() {
                        tokio::time::sleep(SETTLE).await;
                        while signals.next_before(Instant::now() + SETTLE).await {}
                        let now = sni::host_registered(&conn).await;
                        if now && !shown {
                            shown = ui.install(&conn).await;
                        } else if !now && shown {
                            shown = false;
                            ui.lost();
                        }
                    }
                    // The session bus went, and the item with it.
                    eprintln!("oto: lost the session bus; reconnecting");
                    if shown {
                        ui.lost();
                    }
                }
            }
            first = false;
            tokio::time::sleep(wait).await;
            wait = (wait * 2).min(retry * 2);
        }
    }

    async fn run(h: AppHandle<State>, autostart: bool) {
        let connect = async || {
            let built = tokio::time::timeout(
                Duration::from_secs(3),
                zbus::connection::Builder::session().build(),
            )
            .await;
            match built {
                Ok(Ok(c)) => Ok(c),
                Ok(Err(e)) => Err(format!("no session bus ({e})")),
                Err(_) => Err("the session bus didn\u{2019}t answer".to_owned()),
            }
        };
        let mut ui = AppUi { h, attempt: 0 };
        track(&mut ui, connect, autostart, RECONNECT).await;
    }

    /// Starts tracking tray hosts on a thread of its own: the item when a host shows it, the
    /// window otherwise, switching as hosts come and go. `autostart` waits for a host first.
    pub fn start(h: AppHandle<State>, autostart: bool) {
        let h2 = h.clone();
        let spawned = std::thread::Builder::new()
            .name("oto-tray".into())
            .spawn(move || {
                match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt.block_on(run(h2, autostart)),
                    Err(e) => fallback(&h2, &format!("no tray thread ({e})")),
                }
            });
        if let Err(e) = spawned {
            fallback(&h, &format!("no tray thread ({e})"));
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn the_menu_says_what_the_switch_does() {
            let labels = |m: Vec<TrayItem>| -> Vec<String> {
                m.into_iter()
                    .map(|i| match i {
                        TrayItem::Action { label, .. } => label,
                        _ => "-".into(),
                    })
                    .collect()
            };
            assert_eq!(
                labels(menu(true, None)),
                [
                    "Turn Noise Cancellation Off",
                    "-",
                    "Open Oto\u{2026}",
                    "Check for Updates\u{2026}",
                    "-",
                    "Quit Oto"
                ]
            );
            let off = labels(menu(false, Some("Update to v0.2.0\u{2026}")));
            assert_eq!(off[0], "Turn Noise Cancellation On");
            assert_eq!(off[3], "Update to v0.2.0\u{2026}");
            assert_eq!(tooltip(true), "Oto \u{2014} On");
            assert_eq!(tooltip(false), "Oto \u{2014} Off");
        }

        #[test]
        fn the_glyph_is_light() {
            let (w, h, rgba) = super::super::glyph_rgb(2, true, GLYPH_RGB);
            assert_eq!(rgba.len(), (w * h * 4) as usize);
            let inked: Vec<&[u8]> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| &p[..])
                .filter(|p| p[3] > 0)
                .collect();
            assert!(!inked.is_empty());
            assert!(inked.iter().all(|p| p[..3] == GLYPH_RGB));
            // A valid tray spec (Rune checks the pixel count).
            let _ = spec("dev.oto.app-1-1", true);
        }

        /// A StatusNotifierWatcher with a host registered.
        struct HostedWatcher;

        #[zbus::interface(name = "org.kde.StatusNotifierWatcher")]
        impl HostedWatcher {
            #[zbus(property)]
            fn is_status_notifier_host_registered(&self) -> bool {
                true
            }
        }

        #[derive(Clone, Debug, PartialEq)]
        enum Ev {
            Install,
            Fallback,
            Lost,
        }

        struct FakeUi(std::sync::Arc<Mutex<Vec<Ev>>>);

        impl Ui for FakeUi {
            async fn install(&mut self, _: &zbus::Connection) -> bool {
                self.0.lock().unwrap().push(Ev::Install);
                true
            }
            fn fallback(&mut self, _: &str) {
                self.0.lock().unwrap().push(Ev::Fallback);
            }
            fn lost(&mut self) {
                self.0.lock().unwrap().push(Ev::Lost);
            }
        }

        #[test]
        fn losing_the_bus_shows_the_window_and_a_new_bus_brings_the_tray_back() {
            use crate::sni::tests::TestBus;
            use std::sync::Arc;
            let Some(first) = TestBus::start() else {
                eprintln!("skipped: no dbus-daemon");
                return;
            };
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async {
                let watch = async |bus: &TestBus| {
                    zbus::connection::Builder::address(bus.address.as_str())
                        .serve_at(sni::WATCHER_PATH, HostedWatcher)
                        .name(sni::WATCHER)
                        .build()
                        .await
                        .unwrap()
                };
                let _w1 = watch(&first).await;
                let address: Arc<Mutex<Option<String>>> =
                    Arc::new(Mutex::new(Some(first.address.clone())));
                let events: Arc<Mutex<Vec<Ev>>> = Arc::default();
                let wait_for = async |want: &[Ev]| {
                    for _ in 0..200 {
                        if events.lock().unwrap().as_slice() == want {
                            return;
                        }
                        tokio::time::sleep(Duration::from_millis(20)).await;
                    }
                    assert_eq!(events.lock().unwrap().as_slice(), want);
                };
                let a = address.clone();
                let connect = async || {
                    let addr = a.lock().unwrap().clone().ok_or("no bus")?;
                    zbus::connection::Builder::address(addr.as_str())
                        .build()
                        .await
                        .map_err(|e| e.to_string())
                };
                let mut ui = FakeUi(events.clone());
                let tracker = track(&mut ui, connect, false, Duration::from_millis(50));
                let script = async {
                    wait_for(&[Ev::Install]).await;

                    // The session bus dies while the item (and the hidden popover) is up.
                    *address.lock().unwrap() = None;
                    drop(first);
                    wait_for(&[Ev::Install, Ev::Lost]).await;

                    // A session bus comes back with a host: the tray is back, no extra window.
                    let second = TestBus::start().unwrap();
                    let _w2 = watch(&second).await;
                    *address.lock().unwrap() = Some(second.address.clone());
                    wait_for(&[Ev::Install, Ev::Lost, Ev::Install]).await;
                };
                tokio::select! {
                    _ = tracker => unreachable!("tracking never ends"),
                    _ = script => {}
                }
            });
        }

        #[test]
        fn a_failed_window_says_vulkan() {
            let m = window_error_message("no suitable GPU adapter");
            assert!(m.contains("no suitable GPU adapter") && m.contains("Vulkan"));
            assert!(m.contains("mesa-vulkan-drivers"));
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub use other::Tray;

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod other {
    use rune::AppHandle;

    use crate::state::State;

    /// TODO(linux): Rune's own `rune::Tray` (StatusNotifierItem) once Linux is in scope.
    pub struct Tray;

    impl Tray {
        pub fn new(_: AppHandle<State>, _: bool) -> Result<Tray, String> {
            Err("no tray on this platform yet".into())
        }
        pub fn set_enabled(&self, _: bool) {}
        pub fn set_update_label(&self, _: Option<&str>) {}
        pub fn popover_origin(&self, _: (f32, f32)) -> Option<(f32, f32)> {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glyph_is_the_mark_and_dims_when_off() {
        let (w, h, on) = glyph(2, true);
        let (_, _, off) = glyph(2, false);
        assert_eq!((w, h), (52, 44));
        assert_eq!(on.len(), (w * h * 4) as usize);
        let alpha = |v: &[u8], x: u32, y: u32| v[((y * w + x) * 4 + 3) as usize];
        // The o is centred, solid on its rim and empty in the middle; the corners are empty.
        assert_eq!(alpha(&on, 26, 22), 0);
        assert_eq!(alpha(&on, 26 + 6, 22), 255);
        assert_eq!(alpha(&on, 0, 0), 0);
        // Voice bars (right) are solid, noise bars (left) faint, about the o.
        let (voice, noise) = (alpha(&on, 26 + 14, 22), alpha(&on, 26 - 14, 22));
        assert_eq!(voice, 255);
        assert!((100..140).contains(&noise), "{noise}");
        // Off dims everything.
        assert!(alpha(&off, 26 + 6, 22) < 128);
        // The glyph stays within the canvas, with no clipped ink at the edges.
        for y in 0..h {
            assert_eq!(alpha(&on, 0, y), 0);
            assert_eq!(alpha(&on, w - 1, y), 0);
        }
    }

    const PRIMARY: [f64; 4] = [0.0, 0.0, 1512.0, 982.0];
    const SIZE: (f32, f32) = (340.0, 400.0);

    /// A display's visible frame: its frame less a 24 pt menu bar.
    fn visible(frame: [f64; 4]) -> [f64; 4] {
        [frame[0], frame[1], frame[2], frame[3] - 24.0]
    }

    /// A 30 pt status item in the menu bar of `frame`, its left edge at `x`.
    fn item(frame: [f64; 4], x: f64) -> [f64; 4] {
        [x, frame[1] + frame[3] - 24.0, 30.0, 24.0]
    }

    #[test]
    fn popover_sits_under_the_item_on_the_primary_display() {
        let at = popover_origin(
            PRIMARY[3],
            item(PRIMARY, 1000.0),
            Some((PRIMARY, visible(PRIMARY))),
            SIZE,
        );
        assert_eq!(at, Some((1015.0 - 170.0, 30.0)));
        // Near the right edge it stays 8 pt inside the display.
        let at = popover_origin(
            PRIMARY[3],
            item(PRIMARY, 1470.0),
            Some((PRIMARY, visible(PRIMARY))),
            SIZE,
        );
        assert_eq!(at, Some((1512.0 - 340.0 - 8.0, 30.0)));
    }

    #[test]
    fn popover_follows_the_item_to_a_display_left_of_and_above_the_primary() {
        // 1920x1080, left of the primary, its top 498 pt above the primary's.
        let left = [-1920.0, 400.0, 1920.0, 1080.0];
        let at = popover_origin(
            PRIMARY[3],
            item(left, -300.0),
            Some((left, visible(left))),
            SIZE,
        );
        // Global points from the primary's top-left: both negative here.
        assert_eq!(at, Some((-285.0 - 170.0, -498.0 + 24.0 + 6.0)));
        // Clamped to that display's edges, not the primary's.
        let at = popover_origin(
            PRIMARY[3],
            item(left, -1915.0),
            Some((left, visible(left))),
            SIZE,
        );
        assert_eq!(at, Some((-1912.0, -468.0)));
        let at = popover_origin(
            PRIMARY[3],
            item(left, -40.0),
            Some((left, visible(left))),
            SIZE,
        );
        assert_eq!(at, Some((-348.0, -468.0)));
    }

    #[test]
    fn popover_follows_the_item_to_a_display_whose_top_is_lower() {
        // Right of the primary, its top 402 pt below the primary's: further down than any
        // menu bar is tall, measured from the primary's top.
        let right = [1512.0, -500.0, 1920.0, 1080.0];
        let at = popover_origin(
            PRIMARY[3],
            item(right, 3000.0),
            Some((right, visible(right))),
            SIZE,
        );
        assert_eq!(at, Some((3015.0 - 170.0, 402.0 + 30.0)));
    }

    #[test]
    fn popover_sits_under_taller_macos27_menu_bar_and_overhanging_window() {
        // 2560x1440 with a 30 pt menu bar and 67 pt bottom dock.
        let frame = [0.0, 0.0, 2560.0, 1440.0];
        let visible = [0.0, 67.0, 2560.0, 1343.0];
        // The 22 pt status bar button sits inside the 30 pt menu bar: the popover keeps GAP
        // below the menu bar itself (30 + 6 = 36), not just below the button (25 + 6 = 31).
        let button = [2095.0, 1415.0, 46.0, 22.0];
        assert_eq!(
            popover_origin(frame[3], button, Some((frame, visible)), SIZE),
            Some((2095.0 + 23.0 - 170.0, 36.0))
        );
        // Even if given an NSStatusBarWindow whose top extends above the display (1406 + 39 =
        // 1445 > 1440), the item is still recognized as in the menu bar.
        let overhanging_win = [2095.0, 1406.0, 46.0, 39.0];
        assert_eq!(
            popover_origin(frame[3], overhanging_win, Some((frame, visible)), SIZE),
            Some((2095.0 + 23.0 - 170.0, 40.0))
        );
        // Auto-hidden menu bar: visibleFrame covers the full height, so y follows the button.
        assert_eq!(
            popover_origin(frame[3], button, Some((frame, frame)), SIZE),
            Some((2095.0 + 23.0 - 170.0, 31.0))
        );
    }

    #[test]
    fn an_item_without_a_place_gives_no_position() {
        // Zero-sized, or parked away from its display's menu bar.
        let display = Some((PRIMARY, visible(PRIMARY)));
        assert_eq!(
            popover_origin(982.0, [10.0, 958.0, 0.0, 24.0], display, SIZE),
            None
        );
        assert_eq!(
            popover_origin(982.0, [10.0, 958.0, 30.0, 0.0], display, SIZE),
            None
        );
        assert_eq!(
            popover_origin(982.0, [10.0, 0.0, 30.0, 24.0], display, SIZE),
            None
        );
        assert_eq!(
            popover_origin(982.0, [10.0, 1000.0, 30.0, 24.0], display, SIZE),
            None
        );
        // No display known: judged against the primary's top, and not clamped.
        assert_eq!(
            popover_origin(982.0, item(PRIMARY, 1500.0), None, SIZE),
            Some((1345.0, 30.0))
        );
        assert_eq!(
            popover_origin(982.0, [10.0, 0.0, 30.0, 24.0], None, SIZE),
            None
        );
    }
}
