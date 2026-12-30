//! The popover's screens: onboarding, main and settings. Built from Rune's neutral tokens and
//! rune-kit's Select, SegmentedControl, Switch and Button; the big switch and the meter are
//! drawn here.

use rune::tok::{self, Theme, motion, type_};
use rune::{Color, Cx, Cycle, El, Icon, SystemMaterial, TextStyle, col, el, icon, row, text};
use rune_kit::{
    Button, ButtonVariant, ControlSize, IconButton, IconButtonVariant, Kit, Placement, Select,
    StateColors,
};

use crate::meter::{BAR_H, BAR_W};
use crate::permission::Mic;
use crate::state::{
    DRIVER_PAUSE, DriverUiState, EngineState, HEAR_TEST, HearTest, Install, MODES, NEEDS_PIPEWIRE,
    Open, PIPEWIRE_MISSING, Page, SETTINGS_TABS, STRENGTHS, SettingsTab, State, UpdateState,
    VOICE_PRESETS, install_mode_note, openable_url, tier_name, update_driver_note,
};
use crate::updater::apply::InstallMode;
use crate::updater::verify::UNRECOGNIZED_KEY_MESSAGE;

pub const WIDTH: f32 = 340.0;
/// The popover's corner radius; main.rs gives the window the same.
pub const RADIUS: f32 = if cfg!(target_os = "linux") {
    15.0
} else {
    26.0
};
const PAD: f32 = 16.0;
/// A tile's side padding.
const TILE_PX: f32 = 14.0;
/// A tile's content width.
const CARD_INNER: f32 = WIDTH - 2.0 * PAD - 2.0 * TILE_PX;
const TILE_RADIUS: f32 = if cfg!(target_os = "linux") {
    12.0
} else {
    16.0
};

const H1: TextStyle = TextStyle::new(19.0, 680.0).lh(24.0).tracking(-0.2);
const BRAND: TextStyle = TextStyle::new(18.0, 700.0).lh(22.0).tracking(-0.1);
const TITLE: TextStyle = TextStyle::new(14.0, 620.0).lh(18.0);
const HERO: TextStyle = TextStyle::new(18.0, 680.0).lh(22.0).tracking(-0.15);
const BODY: TextStyle = type_::BODY.lh(18.0);
const LABEL: TextStyle = TextStyle::new(10.5, 600.0).lh(13.0).tracking(0.7);
const CAPTION: TextStyle = TextStyle::new(11.5, 440.0).lh(15.0).tracking(0.05);
const CAPTION_NUM: TextStyle = TextStyle::new(11.0, 500.0).lh(15.0).features("'tnum' 1");
const PILL: TextStyle = TextStyle::new(12.0, 560.0).lh(14.0);

/// The brand mark from packaging/brand/oto-mark.svg on a 24 grid: noise in (faint, ragged),
/// the o, and voice out (even).
static MARK: Icon = Icon {
    name: "oto-mark",
    view: 24.0,
    body: r#"<g stroke="currentColor" stroke-width="1.25" stroke-linecap="round" fill="none"><path d="M0.81 10.54V13.46M2.51 8.59V15.41M4.22 11.03V12.97M5.92 7.62V16.38" stroke-opacity=".45"/><circle cx="12" cy="12" r="3.16" stroke-width="1.75"/><path d="M18.08 9.81V14.19M19.78 8.11V15.89M21.49 9.81V14.19M23.19 11.27V12.73"/></g>"#,
};
static POWER: Icon = Icon {
    name: "oto-power",
    view: 16.0,
    body: r#"<path d="M8 2.25V7.25" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/><path d="M4.6 4.35A5.1 5.1 0 1 0 11.4 4.35" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" fill="none"/>"#,
};
static SLIDERS: Icon = Icon {
    name: "oto-sliders",
    view: 16.0,
    body: r#"<path d="M2.5 5H8.5M12.5 5H13.5M2.5 11H3.5M7.5 11H13.5" stroke="currentColor" stroke-width="1.25" stroke-linecap="round"/><circle cx="10.5" cy="5" r="1.75" stroke="currentColor" stroke-width="1.25"/><circle cx="5.5" cy="11" r="1.75" stroke="currentColor" stroke-width="1.25"/>"#,
};
static CHEVRON_LEFT: Icon = Icon {
    name: "oto-chevron-left",
    view: 16.0,
    body: r#"<path d="M9.5 4L5.5 8L9.5 12" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>"#,
};
/// The brand colours, swappable while we try palettes. `OTO_SCHEME=ocean` picks Summer Ocean
/// Breeze; anything else is Ember, the app icon's orange and the website's theme.
#[derive(Clone, Copy)]
struct Scheme {
    /// Switches and focus rings, light and dark.
    accent: (&'static str, &'static str),
    /// Active power control and processed waveform.
    signal: &'static str,
    /// Muted: the state line when Oto is on but silencing the mic.
    alert: Option<(&'static str, &'static str)>,
}

/// Ember: the orange app icon (packaging/brand) and tryo.to's theme (web/theme.css), in hex.
const EMBER: Scheme = Scheme {
    // The site's accent: oklch(57% 0.19 38) light, oklch(72.7% 0.176 41.2) dark.
    accent: ("#CE3E00", "#FF7A45"),
    signal: "#FF692F",
    // The spectrogram's magenta (--oto-heat-2), so a muted mic doesn't read as the orange brand.
    alert: Some(("#941861", "#E670AB")),
};

/// Summer Ocean Breeze: Strawberry Red, Honeydew, Frosted Blue, Steel Blue, Deep Space Blue.
const OCEAN: Scheme = Scheme {
    accent: ("#457B9D", "#6FA3C2"),
    signal: "#599BC1",
    alert: Some(("#C42634", "#F0606B")),
};

fn scheme() -> Scheme {
    static S: std::sync::OnceLock<Scheme> = std::sync::OnceLock::new();
    *S.get_or_init(|| match std::env::var("OTO_SCHEME").as_deref() {
        Ok("ocean") => OCEAN,
        _ => EMBER,
    })
}

/// Everything a piece needs to paint itself. The popover is Liquid Glass; what sits on it is
/// translucent so the glass shows through.
struct Paint {
    t: Theme,
    k: Kit,
    dark: bool,
    accent: Color,
    green: Color,
    amber: Color,
    hair: f32,
    /// Solid Linux surface and fallback for headless macOS renders.
    backdrop: Color,
    /// Translucent cards on macOS, solid on Linux.
    platter: Color,
    bevel: (Color, Color),
    well: Color,
    signal: Color,
    hero: Color,
}

impl Paint {
    fn new(dark: bool, scale: f32) -> Paint {
        let hex = |s: &str| rune::color::hex(s).unwrap_or(Color::BLACK);
        let w = Color::WHITE;
        let sc = scheme();
        let pick = |(l, d): (&str, &str)| hex(if dark { d } else { l });
        let linux = cfg!(target_os = "linux");
        let accent = pick(sc.accent);
        let t = tok::theme(dark);
        let (platter, backdrop) = if linux {
            (pick(("#FFFFFF", "#323235")), pick(("#F6F6F8", "#242427")))
        } else {
            (
                w.alpha(if dark { 0.085 } else { 0.8 }),
                pick(("#C4CCDD", "#171922")),
            )
        };
        let bevel = if linux {
            (Color::TRANSPARENT, Color::TRANSPARENT)
        } else {
            (w.alpha(if dark { 0.13 } else { 0.55 }), w.alpha(0.035))
        };
        let well = if dark {
            w.alpha(0.09)
        } else {
            Color::BLACK.alpha(0.085)
        };
        let field = if dark { w.alpha(0.08) } else { w.alpha(0.6) };
        let menu = pick(("#FFFFFF", "#303038"));
        let mut k = Kit::neutral(dark);
        // Fields and neutral buttons sit on tiles, so they are translucent too; lists stay solid.
        k.c.bg_base = field;
        k.c.bg_button_neutral = field;
        k.c.layer_01 = menu;
        k.c.border_focus = accent;
        // A scheme with its own alert colour tints warnings with it, so a muted mic reads as one
        // colour from the hero line to the banner.
        if let Some(a) = sc.alert {
            let c = pick(a);
            k.c.warning.fg = c;
            k.c.warning.icon = c;
            k.c.warning.bg = c.alpha(if dark { 0.22 } else { 0.12 });
            k.c.warning.border = c.alpha(if dark { 0.4 } else { 0.3 });
        }
        k.c.bg_accent = accent;
        if !linux {
            k.radius.sm = 12.0;
            k.radius.md = 14.0;
            k.radius.lg = 16.0;
        }
        Paint {
            t,
            k,
            dark,
            accent,
            green: rune::oklch(if dark { 0.74 } else { 0.62 }, 0.17, 152.0),
            amber: sc.alert.map_or(
                // Light mode is darker so the small muted line keeps its contrast on a pale tile.
                rune::oklch(if dark { 0.8 } else { 0.5 }, 0.13, 65.0),
                pick,
            ),
            hair: 1.0 / scale,
            backdrop,
            platter,
            bevel,
            well,
            signal: hex(sc.signal),
            hero: pick(("#191B2C", "#0B0B12")),
        }
    }
}

pub fn view(s: &State, cx: &mut Cx<State>) -> El {
    let p = Paint::new(cx.system_dark(), cx.env().scale);
    let mut layer = Vec::new();
    let body = if s.onboarding() {
        onboarding(s, &p)
    } else {
        match s.page {
            Page::Main => main_page(s, &p, &mut layer),
            Page::Settings => settings_page(s, &p, &mut layer),
        }
    };
    let glass = cfg!(target_os = "macos") && s.popover;
    let mut window = col()
        .key("window")
        .w_full()
        .radius(RADIUS)
        .continuous_corners()
        .fill(p.backdrop.alpha(if glass {
            if p.dark { 0.55 } else { 0.38 }
        } else {
            1.0
        }))
        .padding(PAD)
        .pt(12.0)
        .child(body)
        .on_layout(|s: &mut State, r: [f32; 4]| s.size = (r[2], r[3]));
    if glass {
        // Native glass replaces its own fill. Tint it with the content layer above.
        window = col()
            .key("glass")
            .w_full()
            .radius(RADIUS)
            .fill(p.backdrop)
            .system_material(SystemMaterial::Glass)
            .child(window);
    } else if cfg!(target_os = "linux") {
        window = window.border(p.hair, p.t.separator);
    }
    el().key("root").w_full().child(window).children(layer)
}

/// In the Linux fallback window, closing quits because there is no tray to reopen it.
fn window_close(p: &Paint) -> El {
    IconButton::new(p.k.glyph.close)
        .variant(IconButtonVariant::GhostMuted)
        .label("Quit Oto")
        .on_press(|s: &mut State, tx: &mut rune::Tx| {
            s.shutdown();
            tx.quit();
        })
        .build(&p.k)
        .key("window-close")
}

/// Shared card surface for the main panel and settings.
fn tile(p: &Paint, key: &str) -> El {
    col()
        .key(key)
        .w_full()
        .radius(TILE_RADIUS)
        .continuous_corners()
        .fill(p.platter)
        .border_gradient(p.hair, p.bevel.0, p.bevel.1)
}

fn card(p: &Paint, key: &str) -> El {
    tile(p, key).px(TILE_PX).py(6.0)
}

fn separator(p: &Paint, key: &str) -> El {
    el().key(key)
        .w_full()
        .h(p.hair)
        .fill(p.t.separator)
        .a11y_hidden()
}

fn caption(p: &Paint, key: &str, s: impl Into<String>) -> El {
    text(s.into())
        .key(key)
        .font(CAPTION)
        .color(p.t.text_secondary)
        .wrap()
        .w_full()
}

fn logo(p: &Paint, size: f32) -> El {
    icon(&MARK, size).key("logo").color(p.signal).a11y_hidden()
}

fn header(s: &State, p: &Paint, title: &str, leading: Option<El>, trailing: Option<El>) -> El {
    let navigation = |button: El| {
        if cfg!(target_os = "macos") {
            button
                .size(32.0, 32.0)
                .radius(16.0)
                .fill(Color::WHITE.alpha(if p.dark { 0.13 } else { 0.6 }))
                .border_gradient(p.hair, p.bevel.0, p.bevel.1)
                .shadow(1.0, 3.0, Color::BLACK.alpha(0.10))
        } else {
            button
        }
    };
    let brand = leading.is_none();
    let mut r = row()
        .key("header")
        .w_full()
        .h(32.0)
        .px(2.0)
        .center_y()
        .gap(9.0);
    if let Some(back) = leading {
        r = r.child(navigation(back));
    } else {
        r = r.child(el().size(38.0, 30.0).center().child(logo(p, 38.0)));
    }
    let title = text(title)
        .key("title")
        .font(if brand { BRAND } else { TITLE })
        .color(p.t.text)
        .role("heading");
    let mut area = row().grow(1.0).shrink().center_y().h(30.0);
    if !brand {
        area = area.center();
    }
    if s.window_bar() {
        area = area.key("window-bar").window_drag();
    }
    r = r.child(area.child(title));
    if !brand && !s.window_bar() {
        r = r.child(el().size(28.0, 28.0).a11y_hidden());
    }
    if let Some(t) = trailing {
        r = r.child(navigation(t));
    }
    if s.window_bar() {
        r = r.child(window_close(p).size(26.0, 26.0).radius(13.0).fill(p.well));
    }
    r
}

/// A capsule segmented control: a sliding raised pill over a recessed track. Segments are keyed
/// `segment{i}`, as rune-kit's are.
fn pills(
    p: &Paint,
    label: &str,
    labels: &[&str],
    selected: Option<usize>,
    width: f32,
    pick: fn(&mut State, usize),
) -> El {
    let h = 32.0;
    let inset = 3.0;
    let radius = if cfg!(target_os = "linux") {
        9.0
    } else {
        h / 2.0
    };
    let n = labels.len().max(1);
    let seg = width / n as f32;
    let mut r = row()
        .role("radiogroup")
        .label(label)
        .focus_group()
        .w(width)
        .h(h)
        .radius(radius)
        .fill(if p.dark {
            Color::BLACK.alpha(0.22)
        } else {
            p.well
        });
    if let Some(i) = selected {
        r = r.child(
            el().key("indicator")
                .absolute(seg * i as f32 + inset, inset)
                .size(seg - 2.0 * inset, h - 2.0 * inset)
                .radius(radius - inset)
                .fill(if p.dark {
                    Color::WHITE.alpha(0.16)
                } else {
                    Color::WHITE
                })
                .border_gradient(
                    p.hair,
                    Color::WHITE.alpha(if p.dark { 0.22 } else { 1.0 }),
                    Color::WHITE.alpha(0.0),
                )
                .shadow(
                    1.0,
                    3.0,
                    Color::BLACK.alpha(if p.dark { 0.25 } else { 0.1 }),
                )
                .motion(motion::SNAPPY)
                .a11y_hidden(),
        );
    }
    for (i, l) in labels.iter().enumerate() {
        let on = selected == Some(i);
        r = r.child(
            row()
                .key(format!("segment{i}"))
                .role("radio")
                .label(*l)
                .checked(on)
                .focusable(true)
                .focus_selected(on)
                .position_in_set(i + 1, n)
                .focus_ring(2.0, 1.0, p.accent)
                .radius(h / 2.0)
                .hover(if on { Color::TRANSPARENT } else { p.t.hover })
                .w(seg)
                .h(h)
                .center()
                .px(6.0)
                .press_scale(0.97)
                .on_press(move |s: &mut State| pick(s, i))
                .child(
                    text(*l)
                        .key("label")
                        .font(PILL)
                        .color(if on { p.t.text } else { p.t.text_secondary })
                        .truncate()
                        .a11y_hidden(),
                ),
        );
    }
    r
}

/// A switch drawn here rather than rune-kit's: the kit's off track is the card's own colour in
/// the light theme, which leaves an off switch all but invisible on a card.
fn switch(
    p: &Paint,
    key: &str,
    label: &str,
    on: bool,
    (w, h): (f32, f32),
    toggle: Option<fn(&mut State)>,
) -> El {
    let inset = 2.0;
    let k = h - 2.0 * inset;
    let mut e = el()
        .key(key)
        .role("switch")
        .label(label)
        .checked(on)
        .focusable(toggle.is_some())
        .disabled(toggle.is_none())
        .focus_ring(2.0, 2.0, p.accent)
        .size(w, h)
        .radius(h / 2.0)
        .fill(if on {
            p.accent
        } else if p.dark {
            Color::WHITE.alpha(0.14)
        } else {
            p.t.control_off
        })
        .motion(motion::SNAPPY)
        .child(
            el().key("knob")
                .size(k, k)
                .absolute(if on { w - k - inset } else { inset }, inset)
                .radius(k / 2.0)
                .fill(p.t.knob)
                .shadow(1.0, 3.0, p.t.knob_shadow)
                .shadow(0.0, 0.5, p.t.edge)
                .a11y_hidden(),
        );
    e = match toggle {
        Some(f) => e.on_press(f),
        // Can't be changed right now: dimmed, and a press does nothing.
        None => e.opacity(0.45),
    };
    e
}

/// One ripple ring's brightness over a breath: swells in, then fades as the next ring takes it.
static BREATH: [(f32, f32); 4] = [(0.0, 0.0), (0.22, 1.0), (0.6, 0.25), (1.0, 0.0)];
/// Seconds per breath of the ripple.
const BREATH_S: f32 = 2.6;

/// While Oto is cleaning a call, rings breathe out from the power button.
fn power_button(p: &Paint, label: &str, on: bool, lit: bool, breathing: bool) -> El {
    let d = 46.0;
    let button = el()
        .key("switch")
        .role("switch")
        .label(label)
        .checked(on)
        .focusable(true)
        .focus_ring(2.0, 2.0, if lit { Color::WHITE } else { p.accent })
        .size(d, d)
        .center()
        .radius(d / 2.0)
        .fill(if lit {
            p.signal
        } else if on {
            p.amber
        } else {
            p.t.text_secondary
        })
        .shadow(
            if on { 3.0 } else { 0.0 },
            if on { 10.0 } else { 0.0 },
            Color::BLACK.alpha(if on { 0.22 } else { 0.0 }),
        )
        .hover(if on { Color::TRANSPARENT } else { p.t.hover })
        .press_scale(0.96)
        .motion(motion::SNAPPY)
        .on_press(|s: &mut State| s.toggle())
        .child(icon(&POWER, 26.0).color(Color::WHITE).a11y_hidden());
    let mut wrap = el().key("power").size(d, d);
    if breathing {
        for (i, ring) in [54.0f32, 64.0, 74.0].into_iter().enumerate() {
            let at = (d - ring) / 2.0;
            wrap = wrap.child(
                el().key(format!("ring{i}"))
                    .absolute(at, at)
                    .size(ring, ring)
                    .radius(ring / 2.0)
                    .border(1.0, p.signal.alpha(0.55 - 0.12 * i as f32))
                    .cycle(Cycle {
                        period: BREATH_S,
                        phase: 0.16 * i as f32,
                        stops: &BREATH,
                        // Reduce Motion: the rings hold still, but still show Oto is working.
                        still: 0.6 - 0.15 * i as f32,
                        fps: 30.0,
                    })
                    .a11y_hidden(),
            );
        }
    }
    wrap.child(button)
}

/// A settings-sized switch; `enabled` false shows it dimmed and inert.
fn small_switch(
    p: &Paint,
    key: &str,
    label: &str,
    on: bool,
    enabled: bool,
    toggle: fn(&mut State),
) -> El {
    switch(p, key, label, on, (38.0, 22.0), enabled.then_some(toggle))
}

fn field_row(p: &Paint, key: &str, label: &str, control: El) -> El {
    row()
        .key(key)
        .w_full()
        .h(36.0)
        .center_y()
        .justify_between()
        .gap(12.0)
        .child(text(label).key("label").font(BODY).color(p.t.text).shrink())
        .child(control)
}

/// A small label over a full-width control.
fn labelled(p: &Paint, key: &str, label: &str, control: El) -> El {
    col()
        .key(key)
        .w_full()
        .gap(5.0)
        .child(
            text(label)
                .key("label")
                .font(PILL)
                .color(p.t.text)
                .a11y_hidden(),
        )
        .child(control)
}

/// A status colour's background, thinned so the glass reads through it.
fn tint(c: &StateColors) -> Color {
    c.bg.alpha(c.bg.a * 0.7)
}

fn error_banner(p: &Paint, msg: &str, dismiss: fn(&mut State)) -> El {
    let c = &p.k.c;
    row()
        .key("error")
        .role("alert")
        .w_full()
        .pl(12.0)
        .pr(6.0)
        .py(6.0)
        .gap(8.0)
        .center_y()
        .radius(12.0)
        .continuous_corners()
        .fill(tint(&c.danger))
        .border(p.hair, c.danger.border)
        .child(
            text(msg.to_owned())
                .key("message")
                .font(CAPTION)
                .color(c.danger.fg)
                .wrap()
                .grow(1.0)
                .shrink(),
        )
        .child(
            IconButton::new(p.k.glyph.close)
                .variant(IconButtonVariant::GhostMuted)
                .control_size(ControlSize::Small)
                .label("Dismiss")
                .on_press(dismiss)
                .build(&p.k)
                .key("dismiss"),
        )
}

/// A notice's button: its label and what it does.
type Action<'a> = (&'a str, fn(&mut State));

/// A message that isn't an error of the moment: what's missing, and the button that fixes it.
fn notice(p: &Paint, key: &str, c: &StateColors, msg: &str, action: Option<Action>) -> El {
    let mut r = row()
        .key(key)
        .role("status")
        .w_full()
        .pl(12.0)
        .pr(8.0)
        .py(8.0)
        .gap(10.0)
        .center_y()
        .radius(12.0)
        .continuous_corners()
        .fill(tint(c))
        .border(p.hair, c.border)
        .child(
            text(msg.to_owned())
                .key("message")
                .font(CAPTION)
                .color(c.fg)
                .wrap()
                .grow(1.0)
                .shrink(),
        );
    if let Some((label, f)) = action {
        r = r.child(
            Button::new(label)
                .control_size(ControlSize::Small)
                .on_press(f)
                .build(&p.k)
                .key(format!("{key}-action")),
        );
    }
    r
}

/// A banner button: its key, label, action and whether it can be pressed now.
type BannerButton = (&'static str, String, fn(&mut State), bool);

/// A notice with a title line, an optional detail, a row of buttons and an optional dismiss:
/// the update and driver banners.
fn banner(
    p: &Paint,
    (key, c, urgent): (&str, &StateColors, bool),
    msg: &str,
    detail: Option<String>,
    buttons: Vec<BannerButton>,
    dismiss: Option<fn(&mut State)>,
) -> El {
    let mut head = row().w_full().gap(8.0).items_start().child(
        text(msg.to_owned())
            .key(format!("{key}-message"))
            .font(LABEL)
            .color(c.fg)
            .wrap()
            .grow(1.0)
            .shrink(),
    );
    if let Some(f) = dismiss {
        head = head.child(
            IconButton::new(p.k.glyph.close)
                .variant(IconButtonVariant::GhostMuted)
                .control_size(ControlSize::Small)
                .label("Dismiss")
                .on_press(f)
                .build(&p.k)
                .key(format!("{key}-dismiss")),
        );
    }
    let mut b = col()
        .key(key)
        .role(if urgent { "alert" } else { "status" })
        .w_full()
        .pl(12.0)
        .pr(8.0)
        .py(8.0)
        .gap(6.0)
        .radius(12.0)
        .continuous_corners()
        .fill(tint(c))
        .border(p.hair, c.border)
        .child(head);
    if let Some(d) = detail {
        b = b.child(
            text(d)
                .key(format!("{key}-detail"))
                .font(CAPTION)
                .color(c.fg)
                .wrap()
                .w_full(),
        );
    }
    if !buttons.is_empty() {
        let mut r = row().key(format!("{key}-actions")).w_full().gap(8.0);
        for (k, label, f, enabled) in buttons {
            r = r.child(
                Button::new(label)
                    .control_size(ControlSize::Small)
                    .disabled(!enabled)
                    .on_press(f)
                    .build(&p.k)
                    .key(k),
            );
        }
        b = b.child(r);
    }
    b
}

/// Notes joined into one detail line; `None` when there are none.
fn notes<'a>(parts: impl IntoIterator<Item = Option<&'a str>>) -> Option<String> {
    let v: Vec<&str> = parts.into_iter().flatten().collect();
    (!v.is_empty()).then(|| v.join(" "))
}

/// The app update banner on the main page: an offer, its download, the restart, or a neutral
/// note when the update couldn't be verified.
fn update_banner(s: &State, p: &Paint) -> Option<El> {
    let c = &p.k.c.info;
    let self_updatable = matches!(s.install_mode, InstallMode::SelfUpdatable { .. });
    let start: fn(&mut State) = |s| s.start_update();
    let cancel: fn(&mut State) = |s| s.cancel_update();
    Some(match &s.update {
        UpdateState::Available(info) => {
            let mode_note = (!self_updatable)
                .then(|| install_mode_note(&s.install_mode))
                .flatten();
            let label = if self_updatable {
                "Update\u{2026}"
            } else {
                "Download\u{2026}"
            };
            banner(
                p,
                ("update", c, false),
                &format!("Oto {} is available.", info.version),
                notes([update_driver_note(info, s.loaded_driver()), mode_note]),
                vec![
                    ("update-action", label.into(), start, !s.candidate_pending),
                    (
                        "update-skip",
                        "Skip This Version".into(),
                        |s| s.skip_update(),
                        true,
                    ),
                ],
                Some(|s| s.dismiss_update()),
            )
        }
        UpdateState::Downloading { info, pct } => banner(
            p,
            ("update", c, false),
            &format!("Downloading Oto {}\u{2026} {pct}%", info.version),
            None,
            vec![("update-cancel", "Cancel".into(), cancel, true)],
            None,
        ),
        UpdateState::Verifying(info) => banner(
            p,
            ("update", c, false),
            &format!("Verifying Oto {}\u{2026}", info.version),
            None,
            vec![("update-cancel", "Cancel".into(), cancel, true)],
            None,
        ),
        UpdateState::Ready(staged) => {
            let blocked = s.apply_blocked();
            banner(
                p,
                ("update", c, false),
                &format!("Oto {} is ready to install.", staged.info.version),
                notes([
                    blocked,
                    s.auto_restart_pending()
                        .then_some("Oto will restart after 5 minutes of mic inactivity."),
                    update_driver_note(&staged.info, s.loaded_driver()),
                ]),
                vec![(
                    "update-action",
                    "Restart to Update".into(),
                    |s| s.restart_to_update(),
                    blocked.is_none(),
                )],
                None,
            )
        }
        UpdateState::Applying => banner(
            p,
            ("update", c, false),
            "Restarting to update\u{2026}",
            None,
            Vec::new(),
            None,
        ),
        UpdateState::UnrecognizedKey { .. } => banner(
            p,
            ("update", &p.k.c.info, false),
            UNRECOGNIZED_KEY_MESSAGE,
            None,
            vec![("update-action", "Download\u{2026}".into(), start, true)],
            Some(|s| s.dismiss_update()),
        ),
        UpdateState::Failed(msg) => banner(
            p,
            ("update", &p.k.c.danger, false),
            "Couldn\u{2019}t update Oto.",
            Some(msg.clone()),
            vec![(
                "update-retry",
                "Try Again".into(),
                |s| s.check_for_updates(true),
                true,
            )],
            Some(|s| s.dismiss_update()),
        ),
        _ => return None,
    })
}

/// The driver banners of the state table: an update to offer (urgent when the loaded driver is
/// too old), or a restart to finish one.
fn driver_banner(s: &State, p: &Paint) -> Option<El> {
    let ui = s.driver_ui();
    if ui == DriverUiState::UpdateNeedsReboot {
        return Some(notice(
            p,
            "driver-restart",
            &p.k.c.info,
            "Restart your Mac to finish updating the audio driver.",
            None,
        ));
    }
    if !ui.offers_update() {
        return None;
    }
    let blocked = s.install_blocked();
    let outcome = match &s.install {
        Install::Failed(m) | Install::Notice(m) => Some(m.as_str()),
        _ => None,
    };
    let (key, c, urgent, msg) = if ui == DriverUiState::Incompatible {
        (
            "driver-incompatible",
            &p.k.c.warning,
            true,
            "Oto\u{2019}s audio driver is too old for this version of Oto, so Oto Microphone is off until you update it.",
        )
    } else {
        (
            "driver-update",
            &p.k.c.info,
            false,
            "Audio driver update available. Asks for your password; audio will pause briefly in all apps.",
        )
    };
    let label = if s.install == Install::Running {
        "Updating\u{2026}"
    } else {
        "Update Driver\u{2026}"
    };
    Some(banner(
        p,
        (key, c, urgent),
        msg,
        notes([outcome, blocked]),
        vec![(
            "driver-update-action",
            label.into(),
            |s| s.start_install(),
            !s.install.busy() && blocked.is_none(),
        )],
        None,
    ))
}

/// Microphone access, when Oto doesn't have it: without it macOS feeds Oto silence.
fn mic_notice(s: &State, p: &Paint) -> Option<El> {
    let c = &p.k.c;
    match s.mic {
        Mic::Authorized => None,
        Mic::NotDetermined => Some(notice(
            p,
            "mic",
            &c.info,
            "Oto needs your permission to hear the microphone.",
            Some(("Allow\u{2026}", |s| s.allow_mic())),
        )),
        Mic::Denied => Some(notice(
            p,
            "mic",
            &c.warning,
            "Oto can\u{2019}t hear your microphone. Allow it in System Settings, under Privacy & Security.",
            Some(("Open Settings", |s| s.allow_mic())),
        )),
        Mic::Restricted => Some(notice(
            p,
            "mic",
            &c.warning,
            "Microphone access is restricted on this Mac, so Oto can\u{2019}t hear it.",
            None,
        )),
    }
}

/// Voice Isolation can't run, so Oto Microphone is muted: what happened, and the way out.
fn degraded_banner(p: &Paint, title: &str, msg: &str) -> El {
    let c = &p.k.c.warning;
    col()
        .key("degraded")
        .role("alert")
        .w_full()
        .px(12.0)
        .py(10.0)
        .gap(8.0)
        .radius(12.0)
        .continuous_corners()
        .fill(tint(c))
        .border(p.hair, c.border)
        .child(
            text(title.to_owned())
                .key("degraded-title")
                .font(LABEL)
                .color(c.fg)
                .wrap()
                .w_full(),
        )
        .child(
            text(msg.to_owned())
                .key("degraded-message")
                .font(CAPTION)
                .color(c.fg)
                .wrap()
                .w_full(),
        )
        .child(
            row().w_full().child(
                Button::new("Switch to Noise Cancellation")
                    .control_size(ControlSize::Small)
                    .on_press(|s: &mut State| s.switch_to_noise_cancellation())
                    .build(&p.k)
                    .key("degraded-action"),
            ),
        )
}

/// "Hear yourself": live mic-to-speakers monitoring toggle. Compact 1-row switch at rest;
/// expands inline with live In/Out meters and Original/Cleaned switch while active.
fn hear_card(s: &State, p: &Paint) -> El {
    let title = text("Hear yourself")
        .key("hear-title")
        .font(TextStyle::new(13.0, 600.0).lh(17.0))
        .color(p.t.text);
    let active = s.hear_active();
    let blocked = s.hear_blocked();
    let toggle = small_switch(
        p,
        "hear-toggle",
        "Hear yourself",
        active,
        active || blocked.is_none(),
        State::toggle_hear_test,
    );
    match &s.hear {
        HearTest::Idle | HearTest::Failed(_) => {
            let detail = if let HearTest::Failed(msg) = &s.hear {
                text(msg.clone())
                    .key("hear-error")
                    .font(CAPTION)
                    .color(p.k.c.danger.fg)
                    .wrap()
                    .w_full()
            } else {
                caption(
                    p,
                    "hear-about",
                    blocked.unwrap_or("Listen to your mic live."),
                )
            };
            card(p, "hear").py(10.0).child(
                row()
                    .w_full()
                    .center_y()
                    .gap(10.0)
                    .child(col().grow(1.0).shrink().gap(2.0).child(title).child(detail))
                    .child(toggle),
            )
        }
        HearTest::Starting { .. } => card(p, "hear").py(10.0).child(
            row()
                .w_full()
                .center_y()
                .gap(10.0)
                .child(
                    col()
                        .grow(1.0)
                        .shrink()
                        .gap(2.0)
                        .child(title)
                        .child(caption(p, "hear-progress", "Starting\u{2026}")),
                )
                .child(toggle),
        ),
        HearTest::Active {
            cleaned,
            is_bluetooth_hfp,
        } => {
            let track = if p.dark {
                Color::BLACK.alpha(0.28)
            } else {
                p.well
            };
            let raw_c = p.t.text_secondary.alpha(0.5);
            let clean_c = if *cleaned {
                p.accent
            } else {
                p.t.text.alpha(0.7)
            };
            let meters = col()
                .key("hear-meter")
                .w_full()
                .gap(5.0)
                .child(meter_row_with_track(
                    "raw",
                    "In",
                    "Input level",
                    &s.hear_meter.raw,
                    (raw_c, p.t.text_secondary, track),
                ))
                .child(meter_row_with_track(
                    "clean",
                    "Out",
                    "Output level",
                    &s.hear_meter.clean,
                    (clean_c, p.t.text_secondary, track),
                ));
            let ab = pills(
                p,
                "Monitor output",
                &["Original", "Cleaned"],
                Some(usize::from(*cleaned)),
                CARD_INNER,
                |s, i| s.set_hear_cleaned(i == 1),
            );
            let note = if *is_bluetooth_hfp {
                caption(p, "hear-hfp", "Bluetooth hands-free mode (narrowband).")
            } else {
                caption(p, "hear-about", "Use headphones to avoid echo.")
            };
            card(p, "hear")
                .py(9.0)
                .gap(6.0)
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .justify_between()
                        .gap(10.0)
                        .child(title)
                        .child(toggle),
                )
                .child(meters)
                .child(el().key("hear-ab").w_full().child(ab))
                .child(note)
        }
    }
}

/// Stands in for the controls while there's no engine for them to control.
fn engine_card(p: &Paint, msg: &str) -> El {
    card(p, "engine")
        .py(14.0)
        .gap(6.0)
        .child(
            text("Oto isn\u{2019}t running")
                .key("engine-title")
                .font(TITLE)
                .color(p.t.text),
        )
        .child(caption(p, "engine-message", msg))
        .child(
            row().w_full().pt(6.0).child(
                Button::new("Try Again")
                    .variant(ButtonVariant::Contrast)
                    .on_press(|s: &mut State| s.retry_engine())
                    .build(&p.k)
                    .key("retry"),
            ),
        )
}

fn main_page(s: &State, p: &Paint, layer: &mut Vec<El>) -> El {
    let on = s.prefs.enabled;
    let gear = IconButton::new(&SLIDERS)
        .variant(IconButtonVariant::GhostMuted)
        .label("Settings")
        .on_press(State::open_settings)
        .build(&p.k)
        .key("settings");

    if let EngineState::Failed(msg) = &s.engine {
        let mut page = col()
            .key("main")
            .w_full()
            .gap(10.0)
            .child(header(s, p, "Oto", None, Some(gear)))
            .child(engine_card(p, msg));
        if let Some(e) = &s.error {
            page = page.child(error_banner(p, e, |s| s.dismiss_error()));
        }
        return page;
    }

    let isolating = s.isolating();
    let hero_title = if isolating {
        "Voice Isolation"
    } else {
        "Noise Cancellation"
    };
    let state_line = if !on {
        "Off · Mic passes through unchanged"
    } else if s.degraded.is_some() {
        "Muted until it can run again"
    } else if isolating && !s.offers_isolation() {
        "Muted \u{00b7} switch to Noise Cancellation"
    } else if s.clients_active && isolating {
        "On · Keeping only your voice"
    } else if s.clients_active {
        "On · Cleaning your voice"
    } else {
        "On · Ready for calls"
    };

    let mut page = col()
        .key("main")
        .w_full()
        .gap(10.0)
        .child(header(s, p, "Oto", None, Some(gear)))
        .child(hero(s, p, hero_title, state_line));
    if s.pipewire_missing() {
        page = page.child(notice(
            p,
            "pipewire-missing",
            &p.k.c.warning,
            PIPEWIRE_MISSING,
            None,
        ));
    } else if !s.driver_installed && s.driver_known && s.caps.needs_driver_install {
        page = page.child(notice(
            p,
            "driver-missing",
            &p.k.c.warning,
            "The audio driver isn\u{2019}t installed, so there is no Oto Microphone yet.",
            Some(("Set Up\u{2026}", |s| s.skipped_onboarding = false)),
        ));
    } else if let Some(n) = mic_notice(s, p).filter(|_| s.caps.needs_mic_permission) {
        page = page.child(n);
    }
    if let Some(b) = driver_banner(s, p).filter(|_| s.caps.needs_driver_install) {
        page = page.child(b);
    }
    if let Some(b) = update_banner(s, p) {
        page = page.child(b);
    }
    if on && let Some(msg) = &s.degraded {
        page = page.child(degraded_banner(
            p,
            "Voice Isolation is muting your microphone",
            msg,
        ));
    } else if s.isolating() && !s.offers_isolation() {
        let (title, msg) = if on {
            (
                "Voice Isolation is muting your microphone",
                "Voice Isolation isn\u{2019}t included in this copy of Oto, so Oto Microphone stays muted until you switch modes.",
            )
        } else {
            (
                "Voice Isolation is unavailable",
                "Voice Isolation isn\u{2019}t included in this copy of Oto. Processing is off (bypass); turning it on will mute Oto Microphone until you switch modes.",
            )
        };
        page = page.child(degraded_banner(p, title, msg));
    }
    if let Some(msg) = &s.model_notice {
        page = page.child(notice(
            p,
            "model-notice",
            &p.k.c.info,
            msg,
            Some(("OK", |s| s.model_notice = None)),
        ));
    }
    if let Some(e) = &s.error {
        page = page.child(error_banner(p, e, |s| s.dismiss_error()));
    }
    page = page.children(quick_controls(s, p, layer));
    if s.model_notice.is_some() {
        page = page.children(model_status(s, p));
    }
    page
}

/// Live history expands only while an app is recording from Oto Microphone.
fn hero(s: &State, p: &Paint, title: &str, state_line: &str) -> El {
    let on = s.prefs.enabled;
    // On but muted (Voice Isolation can't run): not lit, and the state line says so in amber.
    let muted = on && (s.degraded.is_some() || (s.isolating() && !s.offers_isolation()));
    let lit = on && !muted;
    let ink = if lit { Color::WHITE } else { p.t.text };
    let ink2 = if lit {
        Color::WHITE.alpha(0.85)
    } else if muted {
        p.amber
    } else {
        p.t.text_secondary
    };
    let mut t = tile(p, "hero").padding(15.0).gap(12.0);
    if lit {
        t = t.fill(p.hero);
    }
    let ready = matches!(s.engine, EngineState::Running)
        && s.driver_known
        && s.driver_installed
        && !(s.caps.needs_driver_install && s.driver_ui() == DriverUiState::Incompatible)
        && !(s.caps.needs_mic_permission && s.mic.blocked());
    let (status, dot) = if !ready {
        (s.status(), p.amber)
    } else {
        (
            state_line.to_owned(),
            if muted {
                p.amber
            } else if lit {
                p.green
            } else {
                ink2
            },
        )
    };
    t = t.child(
        row()
            .key("hero-top")
            .w_full()
            .center_y()
            .gap(12.0)
            .child(
                col()
                    .grow(1.0)
                    .shrink()
                    .gap(3.0)
                    .child(text(title).key("hero-title").font(HERO).color(ink))
                    .child(
                        row()
                            .w_full()
                            .center_y()
                            .gap(6.0)
                            .child(el().size(7.0, 7.0).radius(3.5).fill(dot).a11y_hidden())
                            .child(
                                text(status)
                                    .key("hero-sub")
                                    .font(CAPTION)
                                    .color(ink2)
                                    .grow(1.0)
                                    .shrink()
                                    .wrap(),
                            ),
                    ),
            )
            .child(power_button(p, title, on, lit, lit && s.clients_active)),
    );
    // Only show live meters when an app is actually recording from Oto Microphone.
    if !ready || !lit || !s.clients_active {
        return t;
    }
    let Some(history) = &s.meter.history else {
        return t;
    };
    t.child(
        col()
            .key("meter")
            .w_full()
            .gap(8.0)
            .child(waveform(
                "raw",
                "In",
                "Input level",
                &history[0],
                Color::WHITE.alpha(0.65),
            ))
            .child(waveform(
                "clean",
                "Out",
                "Cleaned level",
                &history[1],
                p.signal,
            )),
    )
}

fn waveform(key: &str, label: &str, a11y: &str, wave: &crate::meter::Wave, color: Color) -> El {
    row()
        .key(key)
        .w_full()
        .center_y()
        .child(
            text(label)
                .font(CAPTION_NUM)
                .color(color)
                .grow(1.0)
                .a11y_hidden(),
        )
        .child(
            el().key("track")
                .role("meter")
                .label(a11y)
                .size(crate::meter::COLUMNS as f32 * 4.0, crate::meter::WAVE_H)
                .children(wave.iter().enumerate().map(|(i, bar)| {
                    let [x, y, w, h] = bar.get();
                    el().key(format!("{key}-{i}"))
                        .absolute(x, y)
                        .size(w, h)
                        .radius(1.25)
                        .fill(color)
                        .live_rect(bar)
                })),
        )
}

fn meter_row_with_track(
    key: &str,
    label: &str,
    a11y: &str,
    live: &rune::Live<[f32; 4]>,
    (color, ink, track): (Color, Color, Color),
) -> El {
    row()
        .key(key)
        .w_full()
        .gap(10.0)
        .center_y()
        .child(
            text(label)
                .key("label")
                .font(CAPTION_NUM)
                .color(ink)
                .grow(1.0)
                .a11y_hidden(),
        )
        .child(
            el().key("track")
                .role("meter")
                .label(a11y)
                .size(BAR_W, BAR_H)
                .radius(BAR_H / 2.0)
                .fill(track)
                .child(
                    el().key("fill")
                        .absolute(0.0, 0.0)
                        .size(live.get()[2], BAR_H)
                        .radius(BAR_H / 2.0)
                        .fill(color)
                        .live_rect(live),
                ),
        )
}

fn model_status(s: &State, p: &Paint) -> Option<El> {
    let meta: Vec<String> = s.running_model().into_iter().chain(s.cpu()).collect();
    (!meta.is_empty()).then(|| caption(p, "model", meta.join(" · ")))
}

fn picker(s: &State, which: Open, select: Select, choose: fn(&mut State, &str)) -> Select {
    select
        .open(s.open == Some(which))
        .on_toggle(move |s: &mut State| s.toggle_open(which))
        .on_close(|s: &mut State| s.open = None)
        .on_choose(move |s: &mut State, label, _| {
            s.open = None;
            choose(s, label);
        })
}

fn quick_controls(s: &State, p: &Paint, layer: &mut Vec<El>) -> Vec<El> {
    let options: Vec<String> = s.device_options().into_iter().map(|(_, l)| l).collect();
    // Show the physical input in use, but check the saved choice (e.g. Default) in the menu.
    let device = picker(
        s,
        Open::Device,
        Select::new("device", &options)
            .label("Microphone")
            .current(Some(&s.device_label()))
            .current_label(Some(s.device_short_label())),
        State::choose_device,
    )
    .placement(Placement::TopStart)
    .match_trigger_width()
    .build(&p.k, layer)
    .w_full()
    .px(0.0)
    .justify_between();
    let routing = card(p, "routing")
        .pt(10.0)
        .pb(2.0)
        .child(caption(p, "mic-label", "Microphone").a11y_hidden())
        .child(device)
        .child(separator(p, "sep-output").mt(4.0))
        .child(field_row(
            p,
            "output-row",
            "Output",
            text(oto_engine::names::MIC_NAME).font(BODY).color(p.t.text),
        ));

    let labels = STRENGTHS.map(|(_, label)| label);
    let current = STRENGTHS
        .iter()
        .find(|(value, _)| *value == s.prefs.strength)
        .map(|(_, label)| *label);
    let strength = picker(
        s,
        Open::Strength,
        Select::new("strength", &labels)
            .label("Strength")
            .current(current),
        |s, label| {
            if let Some((value, _)) = STRENGTHS.iter().find(|(_, l)| *l == label) {
                s.set_strength(*value);
            }
        },
    )
    .placement(Placement::TopEnd)
    .build(&p.k, layer)
    .pr(0.0);
    let quick = card(p, "quick").child(field_row(p, "strength-row", "Strength", strength));
    vec![routing, quick]
}

/// Settings → Audio: mode, strength, voice enhancer, model picker and mic test.
fn audio_settings(s: &State, p: &Paint, layer: &mut Vec<El>) -> Vec<El> {
    let mut controls = card(p, "controls").py(10.0).gap(8.0);

    if s.offers_isolation() {
        let labels: Vec<&str> = MODES.iter().map(|(_, l)| *l).collect();
        let mode = pills(
            p,
            "Mode",
            &labels,
            MODES.iter().position(|(m, _)| *m == s.mode()),
            CARD_INNER,
            |s, i| s.set_mode(MODES[i].0),
        );
        let mut row = labelled(p, "mode-row", "Mode", mode);
        if s.isolating() {
            row = row.child(caption(
                p,
                "mode-about",
                "Blocks nearby voices too. Mutes your mic if unavailable.",
            ));
        }
        controls = controls.child(row);
    }

    let strength_labels: Vec<&str> = STRENGTHS.iter().map(|(_, l)| *l).collect();
    let strength = pills(
        p,
        "Strength",
        &strength_labels,
        STRENGTHS.iter().position(|(v, _)| *v == s.prefs.strength),
        CARD_INNER,
        |s, i| s.set_strength(STRENGTHS[i].0),
    );
    controls = controls.child(labelled(p, "strength-row", "Strength", strength));

    let voice = picker(
        s,
        Open::Voice,
        Select::new("voice", &VOICE_PRESETS.map(|v| v.name()))
            .label("Voice Enhancer")
            .current(Some(s.prefs.voice_preset.name())),
        |s, label| {
            if let Some(preset) = oto_engine::VoicePreset::parse(label) {
                s.set_voice_preset(preset);
            }
        },
    )
    .placement(Placement::TopEnd)
    .build(&p.k, layer)
    .pr(0.0);
    controls = controls.child(separator(p, "sep-voice")).child(field_row(
        p,
        "voice-row",
        "Voice Enhancer",
        voice,
    ));

    if s.offers_tiers() {
        let model = picker(
            s,
            Open::Model,
            Select::new("model-picker", &s.tier_options())
                .label("Noise Cancellation model")
                .current(Some(s.tier_label()))
                .help(format!(
                    "{} for most calls. Lite uses less CPU.",
                    tier_name(oto_engine::Tier::Standard)
                )),
            State::choose_tier,
        )
        .placement(Placement::TopEnd)
        .build(&p.k, layer)
        .pr(0.0);
        controls = controls.child(separator(p, "sep-model")).child(field_row(
            p,
            "model-row",
            "Model",
            model,
        ));
        if s.isolating() {
            controls = controls.child(caption(
                p,
                "model-about",
                "Used when you switch back to Noise Cancellation.",
            ));
        }
    }

    let mut out = vec![controls];
    if HEAR_TEST {
        out.push(hear_card(s, p));
    }
    out
}

/// Settings → General: login item, system microphone, updates and audio driver.
fn general_settings(s: &State, p: &Paint) -> Vec<El> {
    let login = small_switch(
        p,
        "login",
        "Start at login",
        s.prefs.start_at_login,
        s.login_available,
        |s| s.set_start_at_login(!s.prefs.start_at_login),
    );
    let mut general = card(p, "general").child(field_row(p, "login-row", "Start at login", login));
    if !s.login_available {
        general = general.child(caption(p, "login-about", crate::login::UNAVAILABLE).pb(8.0));
    }
    let system_mic = small_switch(
        p,
        "system-mic",
        "Use Oto as system microphone",
        s.prefs.system_microphone,
        s.driver_installed,
        |s| s.set_system_mic(!s.prefs.system_microphone),
    );
    general = general
        .child(separator(p, "sep-login"))
        .child(field_row(
            p,
            "system-mic-row",
            "Use Oto as system microphone",
            system_mic,
        ))
        .child(
            caption(
                p,
                "system-mic-about",
                if s.driver_installed {
                    "Restores your previous mic when turned off or quit."
                } else if s.caps.needs_driver_install {
                    "Needs the audio driver."
                } else {
                    NEEDS_PIPEWIRE
                },
            )
            .pb(6.0),
        );

    let busy = s.install.busy();
    let blocked = s.install_blocked();
    let ui = s.driver_ui();
    let present = s.driver_installed || s.driver_on_disk;
    let (driver_label, driver_about) = match ui {
        DriverUiState::NotInstalled => ("Audio driver not installed", None),
        DriverUiState::InstalledNeedsReboot => ("Audio driver needs a restart", None),
        DriverUiState::UpToDate | DriverUiState::NewerLoaded => ("Audio driver installed", None),
        DriverUiState::OnDiskOutdatedOrMissing => (
            "Audio driver needs repair",
            Some(
                "The copy on disk is missing or outdated. Reinstall to keep Oto Microphone after a restart.",
            ),
        ),
        DriverUiState::UpdateAvailable => ("Audio driver update available", None),
        DriverUiState::Incompatible => ("Audio driver needs an update", None),
        DriverUiState::UpdateNeedsReboot => (
            "Audio driver update needs a restart",
            Some("Restart your Mac to finish updating the audio driver."),
        ),
        DriverUiState::RemovedNeedsReboot => (
            "Audio driver removed",
            Some("Restart your Mac to finish removing the driver."),
        ),
        DriverUiState::Unknown if present => ("Audio driver installed", None),
        DriverUiState::Unknown => ("Audio driver not installed", None),
    };
    let driver_row = if s.newer_driver_present() {
        row().key("driver-row").w_full().h(36.0).center_y().child(
            text(driver_label)
                .key("label")
                .font(BODY)
                .color(p.t.text)
                .shrink(),
        )
    } else {
        let install = Button::new(match &s.install {
            Install::Running if ui.offers_update() => "Updating\u{2026}",
            Install::Running => "Installing\u{2026}",
            _ if ui.offers_update() => "Update\u{2026}",
            _ if present => "Reinstall\u{2026}",
            _ => "Install\u{2026}",
        })
        .control_size(ControlSize::Small)
        .disabled(busy || blocked.is_some())
        .on_press(|s: &mut State| s.start_install())
        .build(&p.k)
        .key("install");
        field_row(p, "driver-row", driver_label, install)
    };
    let mut driver = card(p, "driver").child(driver_row);
    // An install's own result says what's left to do; a healthy installed driver stays quiet.
    let about = if matches!(s.install, Install::Notice(_)) {
        None
    } else {
        driver_about
    };
    let pause = (!present || ui.offers_update()).then_some(DRIVER_PAUSE);
    if let Some(note) = notes([about, blocked.or(pause)]) {
        driver = driver.child(caption(p, "driver-about", note).pb(6.0));
    }
    if s.driver_installed || s.driver_on_disk {
        let uninstall = Button::new(if s.install == Install::Removing {
            "Removing\u{2026}"
        } else {
            "Uninstall\u{2026}"
        })
        .control_size(ControlSize::Small)
        .disabled(busy || blocked.is_some())
        .on_press(|s: &mut State| s.start_uninstall())
        .build(&p.k)
        .key("uninstall");
        driver = driver.child(separator(p, "sep-uninstall")).child(field_row(
            p,
            "uninstall-row",
            "Remove the driver",
            uninstall,
        ));
    }
    match &s.install {
        Install::Failed(msg) => {
            driver = driver.child(
                text(msg.clone())
                    .key("install-error")
                    .font(CAPTION)
                    .color(p.k.c.danger.fg)
                    .wrap()
                    .w_full()
                    .pb(6.0),
            );
        }
        Install::Notice(msg) => {
            driver = driver.child(
                text(msg.clone())
                    .key("install-notice")
                    .font(CAPTION)
                    .color(p.t.text)
                    .wrap()
                    .w_full()
                    .pb(6.0),
            );
        }
        _ => {}
    }

    let mut out = vec![general, updates_card(s, p)];
    // Linux has no driver: Oto Microphone lives in Oto's own process.
    if s.caps.needs_driver_install {
        out.push(driver);
    }
    if !s.caps.needs_driver_install {
        out.push(
            card(p, "pipewire")
                .py(12.0)
                .gap(6.0)
                .child(text("PipeWire").font(TITLE).color(p.t.text))
                .child(caption(
                    p,
                    "pipewire-status",
                    if s.pipewire_missing() {
                        PIPEWIRE_MISSING
                    } else {
                        "Oto Microphone is available while Oto runs."
                    },
                )),
        );
    }
    out.push(
        row()
            .key("about")
            .w_full()
            .pl(4.0)
            .center_y()
            .justify_end()
            .child(
                Button::new("Quit Oto")
                    .variant(ButtonVariant::Ghost)
                    .control_size(ControlSize::Small)
                    .on_press(|s: &mut State, tx: &mut rune::Tx| {
                        s.shutdown();
                        tx.quit();
                    })
                    .build(&p.k)
                    .key("quit"),
            ),
    );
    out
}

fn settings_page(s: &State, p: &Paint, layer: &mut Vec<El>) -> El {
    let back = IconButton::new(&CHEVRON_LEFT)
        .variant(IconButtonVariant::GhostMuted)
        .label("Back")
        .on_press(State::close_settings)
        .build(&p.k)
        .key("back");
    let tab_labels: Vec<&str> = SETTINGS_TABS.iter().map(|(_, l)| *l).collect();
    let tabs = pills(
        p,
        "Settings sections",
        &tab_labels,
        SETTINGS_TABS.iter().position(|(t, _)| *t == s.settings_tab),
        WIDTH - 2.0 * PAD,
        |s, i| s.set_settings_tab(SETTINGS_TABS[i].0),
    )
    .key("settings-tabs");

    let sections = match s.settings_tab {
        SettingsTab::Audio => audio_settings(s, p, layer),
        SettingsTab::General => general_settings(s, p),
    };

    let mut page = col()
        .key("settings-page")
        .w_full()
        .gap(10.0)
        .child(header(s, p, "Settings", Some(back), None))
        .child(tabs)
        .children(sections);
    if s.settings_tab == SettingsTab::Audio {
        page = page.children(model_status(s, p));
    }
    if let Some(e) = &s.error {
        page = page.child(error_banner(p, e, |s| s.dismiss_error()));
    }
    page
}

/// Settings' Updates card: automatic checks, the version with the one button that moves the
/// update on, what's happening, and the release notes.
fn updates_card(s: &State, p: &Paint) -> El {
    let auto = small_switch(
        p,
        "auto-update",
        "Check for updates automatically",
        s.prefs.check_for_updates,
        !s.candidate_pending,
        |s| s.set_check_for_updates(!s.prefs.check_for_updates),
    );
    let self_updatable = matches!(s.install_mode, InstallMode::SelfUpdatable { .. });
    let noop: fn(&mut State) = |_| {};
    let (label, action, enabled): (&str, fn(&mut State), bool) = match &s.update {
        UpdateState::Checking { .. } => ("Checking\u{2026}", noop, false),
        UpdateState::Available(_) if self_updatable => {
            ("Update\u{2026}", |s| s.start_update(), !s.candidate_pending)
        }
        UpdateState::Available(_) | UpdateState::UnrecognizedKey { .. } => {
            ("Download\u{2026}", |s| s.start_update(), true)
        }
        UpdateState::Downloading { .. } | UpdateState::Verifying(_) => {
            ("Cancel", |s| s.cancel_update(), true)
        }
        UpdateState::Ready(_) => (
            "Restart to Update",
            |s| s.restart_to_update(),
            s.apply_blocked().is_none(),
        ),
        UpdateState::Applying => ("Restarting\u{2026}", noop, false),
        _ => (
            "Check for Updates",
            |s| s.check_for_updates(true),
            !s.candidate_pending,
        ),
    };
    let button = Button::new(label)
        .control_size(ControlSize::Small)
        .disabled(!enabled)
        .on_press(action)
        .build(&p.k)
        .key("update-button");
    let mode_note = install_mode_note(&s.install_mode);
    let status: Option<String> = match &s.update {
        UpdateState::Idle => mode_note.map(str::to_owned),
        UpdateState::Checking { .. } => Some("Checking\u{2026}".into()),
        UpdateState::UpToDate => Some("Up to date".into()),
        UpdateState::Available(i) => notes([
            Some(format!("Oto {} is available.", i.version).as_str()),
            (!self_updatable).then_some(mode_note).flatten(),
        ]),
        UpdateState::Downloading { pct, .. } => Some(format!("Downloading {pct}%\u{2026}")),
        UpdateState::Verifying(_) => Some("Verifying\u{2026}".into()),
        UpdateState::Ready(_) => notes([Some("Ready to install."), s.apply_blocked()]),
        UpdateState::Applying => Some("Restarting\u{2026}".into()),
        UpdateState::UnrecognizedKey { .. } => Some(UNRECOGNIZED_KEY_MESSAGE.into()),
        UpdateState::IncompatibleOs { version, min_os } => Some(if cfg!(target_os = "linux") {
            format!("Oto {version} needs a newer Linux (glibc {min_os} or later).")
        } else {
            format!("Oto {version} needs macOS {min_os} or later.")
        }),
        UpdateState::Failed(e) => Some(e.clone()),
    };
    let mut c = card(p, "updates").child(field_row(
        p,
        "auto-update-row",
        "Check for updates automatically",
        auto,
    ));
    if self_updatable && s.prefs.check_for_updates {
        let label = "Download and install when idle";
        c = c.child(separator(p, "sep-install-idle")).child(field_row(
            p,
            "auto-install-row",
            label,
            small_switch(
                p,
                "auto-install",
                label,
                s.prefs.auto_install,
                !s.candidate_pending,
                |s| s.set_auto_install(!s.prefs.auto_install),
            ),
        ));
    }
    c = c.child(separator(p, "sep-updates")).child(field_row(
        p,
        "update-row",
        concat!("Oto ", env!("CARGO_PKG_VERSION")),
        button,
    ));
    if let Some(msg) = status {
        let failed = matches!(s.update, UpdateState::Failed(_));
        c = c.child(
            text(msg)
                .key("update-status")
                .font(CAPTION)
                .color(if failed {
                    p.k.c.danger.fg
                } else {
                    p.t.text_secondary
                })
                .wrap()
                .w_full()
                .pb(8.0),
        );
    }
    if let Some(info) = s.update.info().filter(|i| openable_url(&i.notes_url)) {
        c = c.child(
            row().w_full().pb(8.0).child(
                Button::new(format!("Release Notes for {}", info.version))
                    .variant(ButtonVariant::Ghost)
                    .control_size(ControlSize::Small)
                    .on_press(|s: &mut State| s.open_release_notes())
                    .build(&p.k)
                    .px(0.0)
                    .key("release-notes"),
            ),
        );
    }
    c
}

/// One setup step: a numbered badge that turns into a tick when the step is really done.
fn step(p: &Paint, n: usize, title: &str, detail: &str, done: bool, trailing: Option<El>) -> El {
    let badge = el()
        .key("badge")
        .size(20.0, 20.0)
        .center()
        .radius(10.0)
        .fill(if done { p.green } else { p.t.control_off })
        .a11y_hidden()
        .child(if done {
            icon(p.k.glyph.check, 12.0).color(Color::WHITE)
        } else {
            text(n.to_string())
                .font(TextStyle::new(11.0, 600.0).lh(13.0))
                .color(p.t.text)
        });
    let mut r = row()
        .key(format!("step{n}"))
        .w_full()
        .py(8.0)
        .gap(10.0)
        .items_start()
        .child(badge)
        .child(
            col()
                .grow(1.0)
                .shrink()
                .gap(2.0)
                .child(
                    text(title.to_owned())
                        .key("title")
                        .font(TextStyle::new(13.0, 600.0).lh(20.0))
                        .color(p.t.text)
                        .wrap()
                        .w_full(),
                )
                .child(caption(p, "detail", detail.to_owned())),
        );
    if let Some(t) = trailing {
        r = r.child(t);
    }
    r
}

/// Linux setup: nothing to install and no permission to ask, so just the optional system
/// microphone, and PipeWire's state.
fn onboarding_linux(s: &State, p: &Paint) -> El {
    let system_mic = small_switch(
        p,
        "system-mic",
        "Use Oto as the system microphone",
        s.prefs.system_microphone,
        s.driver_installed,
        |s| s.set_system_mic(!s.prefs.system_microphone),
    );
    let steps = card(p, "steps")
        .py(4.0)
        .child(step(
            p,
            1,
            "Oto Microphone",
            if s.driver_installed {
                "Ready. It shows up in every app\u{2019}s microphone list while Oto runs."
            } else {
                "Waits for the PipeWire audio server."
            },
            s.driver_installed,
            None,
        ))
        .child(separator(p, "sep1"))
        .child(step(
            p,
            2,
            "Use Oto as the system microphone",
            "Optional. Or choose \u{201c}Oto Microphone\u{201d} in Zoom, Meet, Discord or any app.",
            s.prefs.system_microphone && s.driver_installed,
            Some(system_mic),
        ));
    let mut page = col()
        .key("onboarding")
        .w_full()
        .gap(12.0)
        .child(header(s, p, "Oto", None, None))
        .child(
            col()
                .key("intro")
                .w_full()
                .gap(6.0)
                .pt(4.0)
                .child(text("Set up Oto Microphone").key("h1").font(H1).color(p.t.text).role("heading"))
                .child(
                    text("Oto adds a virtual microphone that removes background noise. Any app that can pick a mic can use it.")
                        .key("lede")
                        .font(BODY)
                        .color(p.t.text_secondary)
                        .wrap()
                        .w_full(),
                ),
        )
        .child(steps);
    if s.pipewire_missing() {
        page = page.child(notice(
            p,
            "pipewire-missing",
            &p.k.c.warning,
            PIPEWIRE_MISSING,
            None,
        ));
    }
    if let EngineState::Failed(msg) = &s.engine {
        page = page.child(engine_card(p, msg));
    }
    if let Some(e) = &s.error {
        page = page.child(error_banner(p, e, |s| s.dismiss_error()));
    }
    page.child(
        row()
            .key("actions")
            .w_full()
            .gap(8.0)
            .pt(4.0)
            .center_y()
            .justify_end()
            .child(
                Button::new("Done")
                    .variant(ButtonVariant::Contrast)
                    .control_size(ControlSize::Large)
                    .on_press(|s: &mut State| s.leave_onboarding())
                    .build(&p.k)
                    .key("next"),
            ),
    )
}

fn onboarding(s: &State, p: &Paint) -> El {
    if !s.caps.needs_driver_install {
        return onboarding_linux(s, p);
    }
    let restart = !s.driver_installed && s.driver_on_disk;
    let system_mic = small_switch(
        p,
        "system-mic",
        "Use Oto as the system microphone",
        s.prefs.system_microphone,
        s.driver_installed,
        |s| s.set_system_mic(!s.prefs.system_microphone),
    );
    let steps = card(p, "steps")
        .py(4.0)
        .child(step(
            p,
            1,
            "Install the audio driver",
            if s.driver_installed {
                "\u{201c}Oto Microphone\u{201d} is installed."
            } else if restart {
                "Installed. Restart your Mac to finish."
            } else {
                "Adds \u{201c}Oto Microphone\u{201d}. Asks for your password. Audio will pause briefly in all apps (or finish on your next restart if audio is playing)."
            },
            s.driver_installed,
            None,
        ))
        .child(separator(p, "sep1"))
        .child(step(
            p,
            2,
            "Allow microphone access",
            match s.mic {
                Mic::Authorized => "Oto can hear your microphone.",
                Mic::NotDetermined => {
                    "macOS asks once. Oto only listens while an app is using Oto Microphone."
                }
                Mic::Denied => {
                    "Turned off. Allow Oto in System Settings, under Privacy & Security, Microphone."
                }
                Mic::Restricted => "Microphone access is restricted on this Mac.",
            },
            s.mic == Mic::Authorized,
            None,
        ))
        .child(separator(p, "sep2"))
        .child(step(
            p,
            3,
            "Use Oto as the system microphone",
            "Optional. Or choose \u{201c}Oto Microphone\u{201d} in Zoom, Meet, Discord or any app.",
            s.prefs.system_microphone && s.driver_installed,
            Some(system_mic),
        ));

    type NextAction = (&'static str, bool, fn(&mut State));
    let newer_on_disk = !s.driver_installed && s.newer_driver_present();
    // The one button that moves setup on: whichever step is next.
    let next_action: Option<NextAction> = if newer_on_disk {
        None
    } else if !s.driver_installed {
        Some((
            match (&s.install, restart) {
                (Install::Running, _) => "Installing\u{2026}",
                (_, true) => "Install Again",
                (_, false) => "Install Driver",
            },
            !s.install.busy(),
            |s| s.start_install(),
        ))
    } else {
        Some(match s.mic {
            Mic::NotDetermined => ("Allow Microphone", !s.mic_requesting, |s| s.allow_mic()),
            Mic::Denied => ("Open Settings", true, |s| s.allow_mic()),
            Mic::Authorized | Mic::Restricted => ("Done", true, |s| s.leave_onboarding()),
        })
    };

    let mut page = col()
        .key("onboarding")
        .w_full()
        .gap(12.0)
        .child(header(s, p, "Oto", None, None))
        .child(
            col()
                .key("intro")
                .w_full()
                .gap(6.0)
                .pt(4.0)
                .child(text("Set up Oto Microphone").key("h1").font(H1).color(p.t.text).role("heading"))
                .child(
                    text("Oto adds a virtual microphone that removes background noise. Any app that can pick a mic can use it.")
                        .key("lede")
                        .font(BODY)
                        .color(p.t.text_secondary)
                        .wrap()
                        .w_full(),
                ),
        )
        .child(steps);
    match &s.install {
        Install::Failed(msg) => {
            page = page.child(error_banner(p, msg, |s| s.install = Install::Idle));
        }
        Install::Notice(msg) => page = page.child(notice(p, "restart", &p.k.c.info, msg, None)),
        _ => {}
    }
    if newer_on_disk && !matches!(s.install, Install::Notice(_)) {
        let msg = format!(
            "A newer Oto audio driver is installed. {}",
            crate::driver::REBOOT_MESSAGE
        );
        page = page.child(notice(p, "restart", &p.k.c.info, &msg, None));
    }
    if let EngineState::Failed(msg) = &s.engine {
        page = page.child(engine_card(p, msg));
    }
    if let Some(e) = &s.error {
        page = page.child(error_banner(p, e, |s| s.dismiss_error()));
    }
    let mut actions = row()
        .key("actions")
        .w_full()
        .gap(8.0)
        .pt(4.0)
        .center_y()
        .justify_between();
    actions = if matches!(next_action, Some(("Done", _, _))) {
        // Nothing left to put off.
        actions.child(el().key("no-skip").a11y_hidden())
    } else {
        actions.child(
            Button::new("Not Now")
                .variant(ButtonVariant::Ghost)
                .control_size(ControlSize::Large)
                .on_press(|s: &mut State| s.leave_onboarding())
                .build(&p.k)
                .key("skip"),
        )
    };
    if let Some((label, enabled, next)) = next_action {
        actions = actions.child(
            Button::new(label)
                .variant(ButtonVariant::Contrast)
                .control_size(ControlSize::Large)
                .disabled(!enabled)
                .on_press(next)
                .build(&p.k)
                .key("next"),
        );
    }
    page.child(actions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefs::Prefs;
    use crate::state::Request;
    use oto_engine::{Command, Strength, Tier, VoicePreset};
    use rune::{Env, Runtime};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn runtime(s: State) -> Runtime<State> {
        let mut rt = Runtime::new(s, view, (WIDTH, 900.0), Env::new(true, 2.0));
        rt.frame(0.0);
        rt
    }

    fn installed() -> State {
        let prefs = Prefs {
            onboarded: true,
            ..Prefs::default()
        };
        let mut s = State::new(prefs, true);
        s.link = crate::state::Link::Record(Vec::new());
        s
    }

    fn click(rt: &mut Runtime<State>, key: &str) {
        let (x, y) = rt.find(key).unwrap_or_else(|| panic!("no element {key}"));
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
    }

    fn requests(rt: &Runtime<State>) -> Vec<Request> {
        match &rt.state.link {
            crate::state::Link::Record(v) => v.clone(),
            _ => Vec::new(),
        }
    }

    fn sent(rt: &Runtime<State>) -> Vec<Command> {
        requests(rt)
            .into_iter()
            .filter_map(|r| match r {
                Request::Cmd(c) => Some(c),
                _ => None,
            })
            .collect()
    }

    // ----- Linux ----------------------------------------------------------------------------

    fn linux(mut s: State) -> State {
        s.caps = crate::state::LINUX_CAPS;
        s
    }

    #[test]
    fn linux_setup_has_no_driver_or_permission_step() {
        let mut s = linux(installed());
        s.prefs.onboarded = false;
        let mut rt = runtime(s);
        assert!(rt.find("onboarding").is_some());
        assert!(rt.find("step1").is_some() && rt.find("step2").is_some());
        assert!(rt.find("step3").is_none(), "no permission step");
        assert!(rt.find("skip").is_none());
        assert!(rt.find("pipewire-missing").is_none());
        click(&mut rt, "next");
        assert!(rt.state.prefs.onboarded);
        assert!(rt.find("main").is_some());
    }

    #[test]
    fn linux_without_pipewire_shows_a_banner_and_no_installer() {
        let mut s = linux(installed());
        s.prefs.onboarded = false;
        s.driver_installed = false;
        s.driver_status = oto_engine::DriverStatus::Absent;
        let mut rt = runtime(s);
        assert!(rt.find("pipewire-missing").is_some());
        assert!(rt.find("pipewire-missing-action").is_none());
        click(&mut rt, "next");
        // The main page says the same, with no way to "install" anything.
        assert!(rt.find("main").is_some());
        assert!(rt.find("pipewire-missing").is_some());
        assert!(rt.find("driver-missing").is_none());
        assert!(rt.find("driver-missing-action").is_none());
        rt.update(|s, _| s.open_general_settings());
        rt.frame(1.0);
        for key in ["install", "uninstall", "driver", "driver-row"] {
            assert!(rt.find(key).is_none(), "{key}");
        }
    }

    #[test]
    fn linux_settings_have_no_driver_card() {
        let mut s = linux(installed());
        s.driver_status = oto_engine::DriverStatus::Loaded(oto_engine::BUNDLED_DRIVER_VERSION);
        s.on_disk_version = None;
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::General;
        let rt = runtime(s);
        assert!(rt.find("login").is_some() && rt.find("system-mic").is_some());
        assert!(rt.find("driver").is_none() && rt.find("install").is_none());
        assert!(rt.find("quit").is_some());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_fallback_window_bar_quits() {
        let mut rt = runtime(linux(installed()));
        assert!(rt.find("window-bar").is_some());
        click(&mut rt, "window-close");
        assert!(sent(&rt).contains(&Command::Shutdown));
        // In the tray popover the bar is gone.
        let mut s = linux(installed());
        s.popover = true;
        let rt = runtime(s);
        assert!(rt.find("window-bar").is_none());
    }

    fn audio_settings_state() -> State {
        let mut s = installed();
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::Audio;
        s
    }

    fn general_settings_state() -> State {
        let mut s = installed();
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::General;
        s
    }

    #[test]
    fn main_page_has_quick_controls_and_hides_idle_meters() {
        let mut rt = runtime(installed());
        assert!(rt.find("switch").is_some());
        assert!(
            rt.find("controls").is_none(),
            "tuning controls live in Settings"
        );
        assert!(rt.find("hear").is_none(), "mic test lives in Settings");
        assert!(rt.find("meter").is_none(), "no empty meters while idle");
        assert!(rt.find("routing").is_some());
        assert!(rt.find("quick").is_some());
        assert!(rt.find("status").is_none());
        click(&mut rt, "settings");
        assert_eq!(rt.state.page, Page::Settings);
        assert_eq!(rt.state.settings_tab, SettingsTab::Audio);
        click(&mut rt, "back");
        assert_eq!(rt.state.page, Page::Main);
        // Live meters expand only when an app is using Oto Microphone.
        rt.update(|s, _| s.on_event(oto_engine::Event::ClientsActive(true)));
        rt.frame(1.0 / 60.0);
        assert!(rt.find("meter").is_some());
        rt.state.meter.sample(0.0, -60.0);
        rt.frame(1.0 / 30.0);
        for (key, height) in [("raw", crate::meter::WAVE_H), ("clean", 3.0)] {
            let last = format!("{key}-{}", crate::meter::COLUMNS - 1);
            let node = rt
                .elements()
                .into_iter()
                .find(|n| n.key.as_deref() == Some(&last))
                .unwrap();
            assert_eq!(node.rect[3], height);
        }
        click(&mut rt, "switch");
        assert!(rt.find("meter").is_none());
    }

    #[test]
    fn the_big_switch_toggles_the_engine() {
        let mut rt = runtime(installed());
        click(&mut rt, "switch");
        assert!(!rt.state.prefs.enabled);
        click(&mut rt, "switch");
        assert_eq!(
            sent(&rt),
            [Command::SetEnabled(false), Command::SetEnabled(true)]
        );
    }

    #[test]
    fn main_pickers_change_input_and_strength_without_opening_settings() {
        let mut s = installed();
        s.set_devices(vec![oto_engine::InputDevice {
            id: "usb".into(),
            name: "USB Mic".into(),
            is_default: false,
        }]);
        let mut rt = runtime(s);
        click(&mut rt, "device-trigger");
        click(&mut rt, "option1");
        assert_eq!(rt.state.open, None);
        click(&mut rt, "strength-trigger");
        click(&mut rt, "option2");
        assert_eq!(rt.state.open, None);
        assert_eq!(rt.state.page, Page::Main);
        assert_eq!(
            sent(&rt),
            [
                Command::SetInputDevice(Some("usb".into())),
                Command::SetStrength(Strength::Strong)
            ]
        );
    }

    #[test]
    fn strength_segments_send_strength() {
        let mut rt = runtime(audio_settings_state());
        click(&mut rt, "strength-row/segment2");
        assert_eq!(rt.state.prefs.strength, Strength::Strong);
        assert_eq!(sent(&rt), [Command::SetStrength(Strength::Strong)]);
    }

    #[test]
    fn voice_enhancer_picker_sends_the_preset() {
        let mut rt = runtime(audio_settings_state());
        assert!(
            rt.find("voice-row").is_some(),
            "the Voice Enhancer is in Audio settings"
        );
        // Off is picked by default.
        assert_eq!(rt.state.prefs.voice_preset, VoicePreset::Off);
        click(&mut rt, "voice-trigger");
        click(&mut rt, "option3");
        assert_eq!(rt.state.prefs.voice_preset, VoicePreset::Broadcast);
        click(&mut rt, "voice-trigger");
        click(&mut rt, "option3");
        click(&mut rt, "voice-trigger");
        click(&mut rt, "option1");
        assert_eq!(rt.state.prefs.voice_preset, VoicePreset::Natural);
        click(&mut rt, "voice-trigger");
        click(&mut rt, "option0");
        assert_eq!(rt.state.prefs.voice_preset, VoicePreset::Off);
        assert_eq!(
            sent(&rt),
            [
                Command::SetVoicePreset(VoicePreset::Broadcast),
                Command::SetVoicePreset(VoicePreset::Natural),
                Command::SetVoicePreset(VoicePreset::Off),
            ]
        );
        // It shows in Voice Isolation too: the enhancer runs after either model.
        let mut s = audio_settings_state();
        s.tiers = vec![Tier::Lite, Tier::Standard, Tier::Isolate];
        s.set_tier(Tier::Isolate);
        assert!(runtime(s).find("voice-row").is_some());
    }

    #[test]
    fn the_model_picker_names_the_model_that_runs() {
        let mut s = audio_settings_state();
        s.tiers = vec![Tier::Lite, Tier::Standard];
        let rt = runtime(s);
        let labels: Vec<String> = rt
            .elements()
            .into_iter()
            .flat_map(|e| [e.label, e.text])
            .flatten()
            .collect();
        let standard = oto_engine::model_for(Tier::Standard).name();
        assert!(
            labels.iter().any(|l| l.contains(standard)),
            "{standard} not in {labels:?}"
        );
        assert!(
            !labels.iter().any(|l| l.contains("DeepFilterNet3")),
            "stale model name in {labels:?}"
        );
    }

    #[test]
    fn strength_pills_work_from_the_keyboard() {
        use rune::{Key, KeyEvent, Mods};
        let press = |rt: &mut Runtime<State>, key: Key| {
            rt.key(KeyEvent {
                key,
                mods: Mods::default(),
            });
            rt.frame(1.0 / 60.0);
        };
        let focus = |rt: &Runtime<State>| {
            rt.elements()
                .into_iter()
                .find(|e| e.focused)
                .map(|e| e.path)
                .unwrap_or_default()
        };
        let mut rt = runtime(audio_settings_state());
        // Tab reaches the group at its selected segment (Balanced).
        for _ in 0..30 {
            if focus(&rt).contains("strength-row") {
                break;
            }
            press(&mut rt, Key::Tab);
        }
        assert!(focus(&rt).ends_with("segment1"), "focus: {}", focus(&rt));
        // An arrow moves within the group; Space picks.
        press(&mut rt, Key::Right);
        assert!(focus(&rt).ends_with("segment2"), "focus: {}", focus(&rt));
        press(&mut rt, Key::Text(" ".into()));
        assert_eq!(rt.state.prefs.strength, Strength::Strong);
        // Tab leaves the group rather than walking its segments.
        press(&mut rt, Key::Tab);
        assert!(
            !focus(&rt).contains("strength-row"),
            "focus: {}",
            focus(&rt)
        );
    }

    #[test]
    fn onboarding_shows_without_the_driver_and_skips() {
        let mut rt = runtime(State::new(Prefs::default(), false));
        assert!(rt.find("onboarding").is_some());
        assert!(rt.find("switch").is_none());
        click(&mut rt, "skip");
        assert!(rt.find("switch").is_some());
    }

    #[test]
    fn settings_tabs_and_back() {
        let mut rt = runtime(installed());
        click(&mut rt, "settings");
        assert_eq!(rt.state.page, Page::Settings);
        assert_eq!(rt.state.settings_tab, SettingsTab::Audio);
        assert!(rt.find("strength-row").is_some());
        assert!(rt.find("login").is_none());
        click(&mut rt, "settings-tabs/segment1");
        assert_eq!(rt.state.settings_tab, SettingsTab::General);
        assert!(rt.find("login").is_some());
        assert!(rt.find("strength-row").is_none());
        click(&mut rt, "settings-tabs/segment0");
        assert_eq!(rt.state.settings_tab, SettingsTab::Audio);
        click(&mut rt, "back");
        assert_eq!(rt.state.page, Page::Main);
    }

    #[test]
    fn install_failures_dismiss() {
        let mut s = State::new(Prefs::default(), false);
        s.install = Install::Failed("missing".into());
        let mut rt = runtime(s);
        click(&mut rt, "dismiss");
        assert_eq!(rt.state.install, Install::Idle);
    }

    #[test]
    fn errors_dismiss() {
        let mut s = installed();
        s.error = Some("Mic unplugged".into());
        let mut rt = runtime(s);
        click(&mut rt, "dismiss");
        assert_eq!(rt.state.error, None);
    }

    #[test]
    fn setup_walks_through_its_real_steps() {
        static INSTALLS: AtomicUsize = AtomicUsize::new(0);
        static ASKS: AtomicUsize = AtomicUsize::new(0);
        let mut s = State::new(Prefs::default(), false);
        s.link = crate::state::Link::Record(Vec::new());
        s.mic = Mic::NotDetermined;
        s.hooks.install = || {
            INSTALLS.fetch_add(1, Ordering::Relaxed);
        };
        s.hooks.request_mic = || {
            ASKS.fetch_add(1, Ordering::Relaxed);
        };
        let mut rt = runtime(s);
        // Step one: the driver. The system-microphone switch waits for it.
        click(&mut rt, "system-mic");
        assert!(!rt.state.prefs.system_microphone);
        click(&mut rt, "next");
        assert_eq!(INSTALLS.load(Ordering::Relaxed), 1);
        assert_eq!(rt.state.install, Install::Running);
        let probe = crate::state::Probe::new(
            oto_engine::DriverStatus::Loaded(oto_engine::BUNDLED_DRIVER_VERSION),
            Some(oto_engine::BUNDLED_DRIVER_VERSION),
            Mic::NotDetermined,
        );
        rt.update(|s, _| s.installed(crate::driver::Outcome::Installed, probe));
        rt.frame(1.0 / 60.0);
        // Step two: the permission. Setup is still up.
        assert!(rt.find("onboarding").is_some());
        click(&mut rt, "next");
        assert_eq!(ASKS.load(Ordering::Relaxed), 1);
        assert_eq!(INSTALLS.load(Ordering::Relaxed), 1);
        rt.update(|s, _| s.mic_answered(Mic::Authorized));
        rt.frame(1.0 / 60.0);
        // Step three: optional.
        click(&mut rt, "system-mic");
        assert!(rt.state.prefs.system_microphone);
        assert_eq!(requests(&rt), [Request::SystemMic(true)]);
        assert!(rt.find("skip").is_none(), "nothing left to put off");
        click(&mut rt, "next");
        assert!(rt.state.prefs.onboarded);
        assert!(rt.find("switch").is_some());
    }

    #[test]
    fn a_failed_engine_replaces_the_controls_with_a_retry() {
        static STARTS: AtomicUsize = AtomicUsize::new(0);
        let mut s = installed();
        s.hooks.start_engine = |_, _| {
            STARTS.fetch_add(1, Ordering::Relaxed);
            crate::state::Link::Record(Vec::new())
        };
        s.engine_failed("no audio hardware");
        let mut rt = runtime(s);
        assert!(rt.find("switch").is_none());
        assert!(rt.find("segment0").is_none());
        assert!(rt.find("settings").is_some(), "Quit stays reachable");
        click(&mut rt, "retry");
        assert_eq!(STARTS.load(Ordering::Relaxed), 1);
        assert_eq!(rt.state.engine, EngineState::Starting);
        assert!(rt.find("switch").is_some());
    }

    #[test]
    fn a_denied_microphone_says_so_and_opens_settings() {
        static OPENED: AtomicUsize = AtomicUsize::new(0);
        let mut s = installed();
        assert!(runtime(installed()).find("mic").is_none());
        s.mic = Mic::Denied;
        s.hooks.open_mic_settings = || {
            OPENED.fetch_add(1, Ordering::Relaxed);
            Ok(())
        };
        let mut rt = runtime(s);
        assert!(rt.find("mic").is_some());
        click(&mut rt, "mic-action");
        assert_eq!(OPENED.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn the_model_picker_is_in_settings_only_with_a_choice() {
        let mut s = audio_settings_state();
        s.tiers = vec![Tier::Standard, Tier::Isolate];
        assert!(runtime(s).find("model-row").is_none());

        let mut s = installed();
        s.tiers = vec![Tier::Lite, Tier::Standard];
        assert!(
            runtime(s).find("model-row").is_none(),
            "not on the main page"
        );

        let mut s = audio_settings_state();
        s.prefs.tier = Tier::Standard;
        s.tiers = vec![Tier::Lite, Tier::Standard];
        let mut rt = runtime(s);
        assert!(rt.find("model-row").is_some());
        // Options follow TIERS: Oto-1 Clean, Oto-1 Lite.
        click(&mut rt, "model-picker-trigger");
        assert_eq!(rt.state.open, Some(Open::Model));
        click(&mut rt, "option1");
        assert_eq!(rt.state.prefs.tier, Tier::Lite);
        assert_eq!(rt.state.open, None, "choosing closes the menu");
        assert_eq!(sent(&rt), [Command::SetTier(Tier::Lite)]);

        // What this build offers decides the default state.
        assert_eq!(
            runtime(audio_settings_state()).find("model-row").is_some(),
            oto_engine::available_tiers()
                .iter()
                .filter(|t| **t != Tier::Isolate)
                .count()
                > 1
        );
    }

    #[test]
    fn two_modes_show_only_with_voice_isolation() {
        let mut s = audio_settings_state();
        s.tiers = vec![Tier::Lite, Tier::Standard];
        assert!(runtime(s).find("mode-row").is_none());

        let mut s = audio_settings_state();
        s.tiers = vec![Tier::Lite, Tier::Standard, Tier::Isolate];
        s.set_tier(Tier::Lite);
        let mut rt = runtime(s);
        click(&mut rt, "mode-row/segment1");
        assert_eq!(rt.state.prefs.tier, Tier::Isolate);
        assert!(rt.find("mode-about").is_some());
        click(&mut rt, "mode-row/segment0");
        assert_eq!(rt.state.prefs.tier, Tier::Lite, "back to the chosen model");
        assert_eq!(
            sent(&rt),
            [
                Command::SetTier(Tier::Lite),
                Command::SetTier(Tier::Isolate),
                Command::SetTier(Tier::Lite)
            ]
        );
    }

    #[test]
    fn the_degraded_banner_switches_to_noise_cancellation() {
        use oto_engine::Event;
        let mut s = installed();
        s.tiers = vec![Tier::Lite, Tier::Standard, Tier::Isolate];
        s.set_tier(Tier::Lite);
        s.set_tier(Tier::Isolate);
        s.on_event(Event::Degraded("muted".into()));
        let mut rt = runtime(s);
        assert!(rt.find("degraded").is_some());
        assert!(rt.find("error").is_none(), "not an error banner");
        click(&mut rt, "degraded-action");
        assert_eq!(rt.state.prefs.tier, Tier::Lite);
        assert_eq!(rt.state.degraded, None);
        assert!(rt.find("degraded").is_none());
    }

    #[test]
    fn hear_yourself_starts_compares_and_stops() {
        use crate::state::HearTest;
        static STARTS: AtomicUsize = AtomicUsize::new(0);
        static STOPS: AtomicUsize = AtomicUsize::new(0);
        static RAW_PICKS: AtomicUsize = AtomicUsize::new(0);
        let mut s = audio_settings_state();
        s.hooks.start_hear_test = |_| {
            STARTS.fetch_add(1, Ordering::Relaxed);
        };
        s.hooks.stop_hear_test = || {
            STOPS.fetch_add(1, Ordering::Relaxed);
        };
        s.hooks.set_hear_cleaned = |on| {
            if !on {
                RAW_PICKS.fetch_add(1, Ordering::Relaxed);
            }
        };
        let mut rt = runtime(s);
        click(&mut rt, "hear-toggle");
        assert_eq!(STARTS.load(Ordering::Relaxed), 1);
        assert!(rt.find("hear-progress").is_some());
        rt.update(move |s, _| {
            let job = s.hear_job_for_test();
            s.hear_started(&job, Ok(true));
        });
        rt.frame(1.0 / 60.0);
        assert!(rt.find("hear-meter").is_some());
        assert!(rt.find("hear-hfp").is_some());
        click(&mut rt, "hear-ab/segment0");
        assert_eq!(RAW_PICKS.load(Ordering::Relaxed), 1);
        click(&mut rt, "hear-toggle");
        assert_eq!(STOPS.load(Ordering::Relaxed), 1);
        assert_eq!(rt.state.hear, HearTest::Idle);
    }

    #[test]
    fn hear_yourself_waits_for_the_call_to_end() {
        let mut s = audio_settings_state();
        s.on_event(oto_engine::Event::ClientsActive(true));
        s.hooks.start_hear_test = |_| panic!("a disabled switch must not start monitoring");
        let mut rt = runtime(s);
        click(&mut rt, "hear-toggle");
        assert!(rt.find("hear-about").is_some());
        assert_eq!(rt.state.hear_blocked(), Some(crate::state::HEAR_IN_CALL));
    }

    #[test]
    fn a_model_fallback_is_a_notice_with_the_running_model() {
        use oto_engine::Event;
        use oto_engine::dsp::Model;
        let mut s = installed();
        s.on_event(Event::ClientsActive(true));
        s.on_event(Event::ModelFallback {
            requested: Model::Oto1Clean,
            effective: Model::Oto1LiteClean,
            reason: "no".into(),
        });
        s.set_running(Some((Model::Oto1LiteClean, 36.0)));
        let mut rt = runtime(s);
        assert!(rt.find("error").is_none(), "not an error banner");
        assert!(rt.find("model").is_some());
        click(&mut rt, "model-notice-action");
        assert!(rt.state.model_notice.is_none());
        assert!(rt.find("model-notice").is_none());
    }

    #[test]
    fn settings_switches_and_uninstall() {
        static UNINSTALLS: AtomicUsize = AtomicUsize::new(0);
        let mut s = general_settings_state();
        s.hooks.uninstall = || {
            UNINSTALLS.fetch_add(1, Ordering::Relaxed);
        };
        let mut rt = runtime(s);
        click(&mut rt, "system-mic");
        assert_eq!(requests(&rt), [Request::SystemMic(true)]);
        click(&mut rt, "login");
        assert!(rt.state.prefs.start_at_login);
        click(&mut rt, "uninstall");
        assert_eq!(UNINSTALLS.load(Ordering::Relaxed), 1);
        assert_eq!(rt.state.install, Install::Removing);
        // Busy: neither button starts anything more.
        click(&mut rt, "uninstall");
        click(&mut rt, "install");
        assert_eq!(UNINSTALLS.load(Ordering::Relaxed), 1);
        assert_eq!(rt.state.install, Install::Removing);
    }

    #[test]
    fn start_at_login_is_disabled_with_its_reason_when_unavailable() {
        let mut s = general_settings_state();
        s.login_available = false;
        s.hooks.set_login = |_| panic!("a disabled switch must not act");
        let mut rt = runtime(s);
        assert!(rt.find("login-about").is_some());
        click(&mut rt, "login");
        assert!(!rt.state.prefs.start_at_login);
    }

    #[test]
    fn without_a_driver_the_main_page_leads_back_to_setup() {
        let mut s = State::new(Prefs::default(), false);
        s.leave_onboarding();
        let mut rt = runtime(s);
        assert!(rt.find("uninstall").is_none());
        click(&mut rt, "driver-missing-action");
        assert!(rt.find("onboarding").is_some());
    }

    fn offer(version: &str) -> crate::updater::verify::UpdateInfo {
        crate::updater::verify::UpdateInfo {
            version: version.into(),
            notes_url: format!("https://github.com/deepso7/oto/releases/tag/v{version}"),
            asset_url: String::new(),
            sha256: String::new(),
            size: 1,
            min_os: "13.0".into(),
            driver_version: oto_engine::BUNDLED_DRIVER_VERSION,
            min_driver_version: oto_engine::MIN_COMPATIBLE_DRIVER_VERSION,
            published_at: String::new(),
        }
    }

    fn updatable() -> State {
        let mut s = installed();
        s.install_mode = InstallMode::SelfUpdatable {
            bundle: "/Applications/Oto.app".into(),
        };
        s
    }

    #[test]
    fn the_update_banner_downloads_skips_and_dismisses() {
        static DOWNLOADS: AtomicUsize = AtomicUsize::new(0);
        let mut s = updatable();
        s.hooks.download_update = |_, _| {
            DOWNLOADS.fetch_add(1, Ordering::Relaxed);
        };
        s.update = UpdateState::Available(offer("9.0.0"));
        let mut rt = runtime(s);
        assert!(rt.find("update").is_some());
        click(&mut rt, "update-action");
        assert_eq!(DOWNLOADS.load(Ordering::Relaxed), 1);
        assert!(rt.find("update-cancel").is_some());
        click(&mut rt, "update-cancel");
        assert_eq!(rt.state.update, UpdateState::Available(offer("9.0.0")));
        click(&mut rt, "update-skip");
        assert_eq!(rt.state.prefs.skipped_version.as_deref(), Some("9.0.0"));
        assert!(rt.find("update").is_none());

        let mut s = updatable();
        s.update = UpdateState::Available(offer("9.0.0"));
        let mut rt = runtime(s);
        click(&mut rt, "update-dismiss");
        assert_eq!(rt.state.update, UpdateState::Idle);
        assert_eq!(rt.state.prefs.skipped_version, None);
    }

    #[test]
    fn restart_to_update_waits_for_the_call_to_end() {
        static APPLIES: AtomicUsize = AtomicUsize::new(0);
        let mut s = updatable();
        s.hooks.apply_update = |_, _, _| {
            APPLIES.fetch_add(1, Ordering::Relaxed);
        };
        s.update = UpdateState::Ready(crate::updater::verify::StagedUpdate::unowned(
            offer("9.0.0"),
            "/tmp/Oto.app".into(),
            "/tmp".into(),
        ));
        s.on_event(oto_engine::Event::ClientsActive(true));
        let mut rt = runtime(s);
        assert!(rt.find("update-detail").is_some());
        click(&mut rt, "update-action");
        assert_eq!(APPLIES.load(Ordering::Relaxed), 0);
        rt.update(|s, _| s.on_event(oto_engine::Event::ClientsActive(false)));
        rt.frame(1.0 / 60.0);
        click(&mut rt, "update-action");
        assert_eq!(APPLIES.load(Ordering::Relaxed), 1);
        assert_eq!(rt.state.update, UpdateState::Applying);
    }

    #[test]
    fn copies_that_cant_update_themselves_offer_the_download() {
        static OPENED: AtomicUsize = AtomicUsize::new(0);
        let mut s = installed();
        s.install_mode =
            InstallMode::NotifyOnly(crate::updater::apply::NotifyReason::NotInApplications);
        s.hooks.open_url = |u| {
            assert!(u.starts_with("https://github.com/deepso7/oto/releases"));
            OPENED.fetch_add(1, Ordering::Relaxed);
            Ok(())
        };
        s.update = UpdateState::Available(offer("9.0.0"));
        let mut rt = runtime(s);
        assert!(rt.find("update-detail").is_some(), "the install-mode note");
        click(&mut rt, "update-action");
        assert_eq!(OPENED.load(Ordering::Relaxed), 1);

        rt.update(|s, _| {
            s.update = UpdateState::UnrecognizedKey {
                releases_url: crate::updater::keys::RELEASES_URL.into(),
            }
        });
        rt.frame(1.0 / 60.0);
        click(&mut rt, "update-action");
        assert_eq!(OPENED.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn the_driver_update_banner_installs_but_not_mid_call() {
        static INSTALLS: AtomicUsize = AtomicUsize::new(0);
        let mut s = installed();
        s.hooks.install = || {
            INSTALLS.fetch_add(1, Ordering::Relaxed);
        };
        // A legacy (pre-'otvr') driver: loaded, but too old for this build.
        s.on_event(oto_engine::Event::DriverIncompatible {
            loaded: 0,
            min_required: oto_engine::MIN_COMPATIBLE_DRIVER_VERSION,
        });
        s.on_disk_version = Some(0);
        assert_eq!(s.driver_ui(), crate::state::DriverUiState::Incompatible);
        assert_eq!(s.error, None);
        s.on_event(oto_engine::Event::ClientsActive(true));
        let mut rt = runtime(s);
        assert!(rt.find("driver-incompatible").is_some());
        assert_eq!(rt.state.status(), "Audio driver needs an update");
        assert!(rt.find("meter").is_none());
        click(&mut rt, "driver-update-action");
        assert_eq!(INSTALLS.load(Ordering::Relaxed), 0);
        rt.update(|s, _| s.on_event(oto_engine::Event::ClientsActive(false)));
        rt.frame(1.0 / 60.0);
        click(&mut rt, "driver-update-action");
        assert_eq!(INSTALLS.load(Ordering::Relaxed), 1);
        assert_eq!(rt.state.install, Install::Running);
        // Installed, but finishing on the next restart: the banner says so.
        let p = crate::state::Probe::new(
            oto_engine::DriverStatus::Loaded(0),
            Some(oto_engine::BUNDLED_DRIVER_VERSION),
            Mic::Authorized,
        );
        rt.update(move |s, _| s.installed(crate::driver::Outcome::InstalledNeedsReboot, p));
        rt.frame(1.0 / 60.0);
        assert!(rt.find("driver-restart").is_some());
        assert!(rt.find("driver-update-action").is_none());
    }

    #[test]
    fn the_updates_card_checks_and_shows_release_notes() {
        static CHECKS: AtomicUsize = AtomicUsize::new(0);
        let mut s = updatable();
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::General;
        s.hooks.check_update = |_| {
            CHECKS.fetch_add(1, Ordering::Relaxed);
        };
        let mut rt = runtime(s);
        assert!(rt.find("release-notes").is_none());
        click(&mut rt, "auto-install");
        assert!(rt.state.prefs.auto_install);
        click(&mut rt, "auto-update");
        assert!(rt.find("auto-install").is_none());
        assert!(!rt.state.prefs.check_for_updates);
        click(&mut rt, "update-button");
        assert_eq!(CHECKS.load(Ordering::Relaxed), 1);
        assert!(rt.find("update-status").is_some(), "Checking…");
        click(&mut rt, "update-button");
        assert_eq!(CHECKS.load(Ordering::Relaxed), 1, "disabled while checking");
        let g = rt.state.update_generation();
        rt.update(move |s, _| {
            s.update_checked(
                g,
                Ok(crate::updater::verify::CheckOutcome::Available(offer(
                    "9.0.0",
                ))),
            )
        });
        rt.frame(1.0 / 60.0);
        assert!(rt.find("release-notes").is_some());
    }

    #[test]
    fn settings_hides_reinstall_when_a_newer_driver_is_loaded() {
        let cases = [
            (
                oto_engine::DriverStatus::Loaded(oto_engine::BUNDLED_DRIVER_VERSION + 1),
                None,
            ),
            (
                oto_engine::DriverStatus::Loaded(oto_engine::BUNDLED_DRIVER_VERSION),
                Some(oto_engine::BUNDLED_DRIVER_VERSION + 1),
            ),
            (
                oto_engine::DriverStatus::Loaded(
                    oto_engine::BUNDLED_DRIVER_VERSION.saturating_sub(1),
                ),
                Some(oto_engine::BUNDLED_DRIVER_VERSION + 1),
            ),
        ];
        for (loaded, on_disk) in cases {
            let mut s = general_settings_state();
            s.probed(crate::state::Probe::new(loaded, on_disk, Mic::Authorized));
            let rt = runtime(s);
            assert!(rt.find("driver-row").is_some(), "{loaded:?} / {on_disk:?}");
            assert!(
                rt.find("install").is_none(),
                "never offer a downgrade for {loaded:?} / {on_disk:?}"
            );
            assert!(rt.find("uninstall").is_some(), "{loaded:?} / {on_disk:?}");
        }
    }

    #[test]
    fn onboarding_shows_restart_guidance_instead_of_install_when_newer_driver_is_on_disk() {
        let mut s = State::new(Prefs::default(), false);
        s.probed(crate::state::Probe::new(
            oto_engine::DriverStatus::Absent,
            Some(oto_engine::BUNDLED_DRIVER_VERSION + 1),
            Mic::Authorized,
        ));
        assert!(s.onboarding());
        assert!(s.newer_driver_present());
        let rt = runtime(s);
        assert!(rt.find("onboarding").is_some());
        assert!(rt.find("restart").is_some());
        assert!(
            rt.find("next").is_none(),
            "no Install Again downgrade button"
        );
        assert!(rt.find("skip").is_some());

        // Even when an install error arrived before the follow-up probe confirmed the newer driver
        // on disk, both the error banner and the restart guidance show while the install button
        // stays hidden.
        let mut s2 = State::new(Prefs::default(), false);
        s2.installed(
            crate::driver::Outcome::Failed("A newer Oto audio driver is already installed.".into()),
            crate::state::Probe::new(
                oto_engine::DriverStatus::Absent,
                Some(oto_engine::BUNDLED_DRIVER_VERSION + 1),
                Mic::Authorized,
            ),
        );
        let rt2 = runtime(s2);
        assert!(rt2.find("error").is_some());
        assert!(rt2.find("restart").is_some());
        assert!(rt2.find("next").is_none());
    }

    #[test]
    fn update_failures_show_retry_and_dismiss_on_the_main_page() {
        static CHECKS: AtomicUsize = AtomicUsize::new(0);
        let mut s = updatable();
        s.hooks.check_update = |_| {
            CHECKS.fetch_add(1, Ordering::Relaxed);
        };
        s.update = UpdateState::Failed("Download interrupted.".into());
        let mut rt = runtime(s);
        assert!(rt.find("update").is_some());
        assert!(rt.find("update-detail").is_some());
        assert!(rt.find("update-retry").is_some());
        assert!(rt.find("update-dismiss").is_some());
        click(&mut rt, "update-retry");
        assert_eq!(CHECKS.load(Ordering::Relaxed), 1);

        rt.update(|s, _| s.update = UpdateState::Failed("Download interrupted.".into()));
        rt.frame(1.0 / 60.0);
        click(&mut rt, "update-dismiss");
        assert_eq!(rt.state.update, UpdateState::Idle);
        assert!(rt.find("update").is_none());
    }

    #[test]
    fn hear_yourself_waits_for_the_update_to_commit() {
        let mut s = audio_settings_state();
        s.candidate_pending = true;
        s.hooks.start_hear_test = |_| panic!("blocked until the update commits");
        let mut rt = runtime(s);
        click(&mut rt, "hear-toggle");
        assert_eq!(
            rt.state.hear_blocked(),
            Some(crate::state::FINISHING_UPDATE)
        );
        assert_eq!(rt.state.hear, HearTest::Idle);
    }
}
