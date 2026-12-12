//! A plain model of the PipeWire graph as `oto-pw` sees it (nodes, ports, links and the
//! `default` metadata), and the decisions made on it: who counts as a client of Oto Microphone,
//! whether the capture stream is linked to exactly the pinned mic on every port, and which
//! physical mic to capture from. No PipeWire calls here, so all of it is unit-tested.

use std::collections::{BTreeMap, BTreeSet};

/// `default.configured.audio.source`: what the user (or Oto) chose.
pub(crate) const KEY_CONFIGURED_SOURCE: &str = "default.configured.audio.source";
/// `default.audio.source`: what WirePlumber resolved the default to right now.
pub(crate) const KEY_DEFAULT_SOURCE: &str = "default.audio.source";

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct NodeG {
    pub id: u32,
    pub serial: Option<u64>,
    /// Registry global properties merged with the bound node's info properties.
    pub props: BTreeMap<String, String>,
    /// The bound proxy delivered its info (full properties) at least once.
    pub info: bool,
}

impl NodeG {
    pub fn prop(&self, k: &str) -> Option<&str> {
        self.props.get(k).map(String::as_str)
    }
    pub fn name(&self) -> Option<&str> {
        self.prop("node.name")
    }
    pub fn class(&self) -> &str {
        self.prop("media.class").unwrap_or("")
    }
    pub fn description(&self) -> String {
        self.prop("node.description")
            .or(self.prop("node.nick"))
            .or(self.name())
            .unwrap_or("")
            .to_owned()
    }
    pub fn link_group(&self) -> Option<&str> {
        self.prop("node.link-group")
    }
    fn is_true(&self, k: &str) -> bool {
        self.prop(k).is_some_and(|v| v == "true" || v == "1")
    }
    /// A passive level meter or monitor stream (pavucontrol, GNOME Settings' input level):
    /// these record from a source to show its level and must not count as a call. GNOME Settings
    /// 50 and pavucontrol set `stream.monitor` and `resample.peaks`, without a `media.role`.
    pub fn is_monitor(&self) -> bool {
        self.is_true("stream.monitor")
            || self.is_true("resample.peaks")
            || self.prop("media.role") == Some("Monitoring")
    }
    pub fn is_bluetooth(&self) -> bool {
        self.prop("device.api") == Some("bluez5")
            || self.name().is_some_and(|n| n.starts_with("bluez_"))
    }
    pub fn priority(&self) -> i64 {
        self.prop("priority.session")
            .and_then(|p| p.parse().ok())
            .unwrap_or(0)
    }
    /// Native channel count of a device node (`audio.channels`), if it says.
    pub fn channels(&self) -> Option<u32> {
        self.prop("audio.channels").and_then(|c| c.parse().ok())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PortG {
    pub id: u32,
    pub node: u32,
    pub input: bool,
}

/// `pw_link_state`, plus "not reported yet".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum LinkSt {
    #[default]
    Unknown,
    Error,
    Unlinked,
    Init,
    Negotiating,
    Allocating,
    Paused,
    Active,
}

impl LinkSt {
    #[cfg(test)]
    pub fn from_raw(s: i32) -> Self {
        match s {
            -2 => Self::Error,
            -1 => Self::Unlinked,
            0 => Self::Init,
            1 => Self::Negotiating,
            2 => Self::Allocating,
            3 => Self::Paused,
            4 => Self::Active,
            _ => Self::Unknown,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LinkG {
    pub id: u32,
    pub out_node: u32,
    pub out_port: u32,
    pub in_node: u32,
    pub in_port: u32,
    pub state: LinkSt,
    /// The bound proxy delivered its info at least once.
    pub info: bool,
}

/// The capture stream's links, judged against the pinned mic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Not every input port is linked yet (and nothing foreign is).
    Pending,
    /// Every input port carries exactly one link, each from the pinned mic.
    Verified,
    /// Something else feeds the capture stream, or a port has two links: fail closed.
    Rejected(String),
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Graph {
    pub nodes: BTreeMap<u32, NodeG>,
    pub ports: BTreeMap<u32, PortG>,
    pub links: BTreeMap<u32, LinkG>,
    /// Raw JSON of the `default` metadata keys we track; `None` when absent.
    pub configured_source: Option<String>,
    pub default_source: Option<String>,
    /// Globals (node, link, `default` metadata) whose proxy failed to bind or reported an
    /// error: the snapshot cannot be trusted until they are gone.
    pub broken: BTreeSet<u32>,
}

impl Graph {
    /// Every relevant proxy bound and healthy, and every node and link reported its info.
    /// Metadata needs no event: an empty `default` object legitimately sends none (`Unset`).
    pub fn complete(&self) -> bool {
        self.broken.is_empty()
            && self.nodes.values().all(|n| n.info)
            && self.links.values().all(|l| l.info)
    }

    pub fn node_by_name(&self, name: &str) -> Option<&NodeG> {
        self.nodes.values().find(|n| n.name() == Some(name))
    }

    /// Whether a node belongs to this engine (its own streams share `group`).
    fn is_own(&self, n: &NodeG, mic: &str, group: &str) -> bool {
        n.name() == Some(mic) || n.link_group() == Some(group)
    }

    /// Whether some app records from Oto Microphone (node `oto`): a link from it into a node
    /// that is not Oto's own and not a level meter, that has not failed.
    pub fn clients_active(&self, oto: u32, mic: &str, group: &str) -> bool {
        self.links.values().any(|l| {
            l.out_node == oto
                && !matches!(l.state, LinkSt::Error | LinkSt::Unlinked)
                && self
                    .nodes
                    .get(&l.in_node)
                    .is_some_and(|n| !self.is_own(n, mic, group) && !n.is_monitor())
        })
    }

    /// All-ports admission for the capture stream `capture`, pinned to the node with
    /// `object.serial == serial`, negotiated with `channels` input channels. Links that failed
    /// (`Error`) or were torn down (`Unlinked`) carry no audio and are ignored, as in
    /// [`clients_active`](Self::clients_active): they neither cover a port nor reject.
    pub fn verify_peer(&self, capture: u32, serial: u64, channels: u32, group: &str) -> Verdict {
        let ports: BTreeSet<u32> = self
            .ports
            .values()
            .filter(|p| p.node == capture && p.input)
            .map(|p| p.id)
            .collect();
        if ports.len() > channels as usize {
            return Verdict::Rejected(format!(
                "capture has {} input ports for {channels} channels",
                ports.len()
            ));
        }
        let mut covered: BTreeMap<u32, u32> = BTreeMap::new();
        for l in self.links.values().filter(|l| {
            l.in_node == capture && !matches!(l.state, LinkSt::Error | LinkSt::Unlinked)
        }) {
            let Some(src) = self.nodes.get(&l.out_node) else {
                return Verdict::Rejected(format!(
                    "link {} from unknown node {}",
                    l.id, l.out_node
                ));
            };
            if src.link_group() == Some(group) || l.out_node == capture {
                return Verdict::Rejected(format!("link {} from Oto's own node", l.id));
            }
            if src.serial != Some(serial) {
                return Verdict::Rejected(format!(
                    "link {} from {} (serial {:?}), not the pinned mic (serial {serial})",
                    l.id,
                    src.name().unwrap_or("?"),
                    src.serial
                ));
            }
            if !ports.contains(&l.in_port)
                && (ports.len() == channels as usize || self.ports.contains_key(&l.in_port))
            {
                return Verdict::Rejected(format!(
                    "link {} into port {} (not a capture input)",
                    l.id, l.in_port
                ));
            }
            let n = covered.entry(l.in_port).or_default();
            *n += 1;
            if *n > 1 {
                return Verdict::Rejected(format!("port {} has a second link", l.in_port));
            }
        }
        if ports.len() == channels as usize
            && channels > 0
            && ports.iter().all(|p| covered.contains_key(p))
        {
            Verdict::Verified
        } else {
            Verdict::Pending
        }
    }

    /// Physical sources the user could capture from: every `Audio/Source*` node that is not
    /// Oto Microphone or one of this engine's streams.
    pub fn sources(&self, mic: &str, group: &str) -> Vec<&NodeG> {
        self.nodes
            .values()
            .filter(|n| n.class().starts_with("Audio/Source"))
            .filter(|n| n.name().is_some() && !self.is_own(n, mic, group))
            .collect()
    }

    /// `default.audio.source`'s node name.
    pub fn default_source_name(&self) -> Option<String> {
        self.default_source
            .as_deref()
            .and_then(crate::state::json_name)
    }

    /// The physical mic to capture from, in order: `preferred`, the current default
    /// (`default.audio.source`), the remembered pre-Oto default (`restore-input`), the last
    /// physical default this process saw, the highest `priority.session` source. Never Oto.
    pub fn resolve(
        &self,
        mic: &str,
        group: &str,
        preferred: Option<&str>,
        remembered: Option<&str>,
        last_physical: Option<&str>,
    ) -> Option<String> {
        let sources = self.sources(mic, group);
        let by_name = |n: &str| {
            sources
                .iter()
                .find(|s| s.name() == Some(n))
                .and_then(|s| s.name())
                .map(str::to_owned)
        };
        let default = self.default_source_name();
        preferred
            .and_then(by_name)
            .or_else(|| default.as_deref().and_then(by_name))
            .or_else(|| remembered.and_then(by_name))
            .or_else(|| last_physical.and_then(by_name))
            .or_else(|| {
                sources
                    .iter()
                    .max_by(|a, b| a.priority().cmp(&b.priority()).then(b.id.cmp(&a.id)))
                    .and_then(|s| s.name())
                    .map(str::to_owned)
            })
    }

    /// The physical default right now, if `default.audio.source` names an eligible source.
    pub fn physical_default(&self, mic: &str, group: &str) -> Option<String> {
        let d = self.default_source_name()?;
        self.sources(mic, group)
            .iter()
            .any(|s| s.name() == Some(d.as_str()))
            .then_some(d)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub const MIC: &str = "oto_microphone";
    pub const GROUP: &str = "oto-loopback-1";

    pub fn node(id: u32, serial: u64, props: &[(&str, &str)]) -> NodeG {
        NodeG {
            id,
            serial: Some(serial),
            props: props
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            info: true,
        }
    }

    fn link(id: u32, out_node: u32, in_node: u32, in_port: u32) -> LinkG {
        LinkG {
            id,
            out_node,
            out_port: 1000 + id,
            in_node,
            in_port,
            state: LinkSt::Active,
            info: true,
        }
    }

    /// Oto Microphone (10), its capture stream (11, ports 111/112), a stereo USB mic (20,
    /// serial 200), the built-in mic (21), a call app (30) and a level meter (31).
    fn graph() -> Graph {
        let mut g = Graph::default();
        for n in [
            node(
                10,
                100,
                &[
                    ("node.name", MIC),
                    ("media.class", "Audio/Source"),
                    ("node.link-group", GROUP),
                ],
            ),
            node(
                11,
                101,
                &[
                    ("node.name", "oto_capture"),
                    ("media.class", "Stream/Input/Audio"),
                    ("node.link-group", GROUP),
                ],
            ),
            node(
                20,
                200,
                &[
                    ("node.name", "alsa_input.usb"),
                    ("media.class", "Audio/Source"),
                    ("priority.session", "1500"),
                    ("audio.channels", "2"),
                ],
            ),
            node(
                21,
                210,
                &[
                    ("node.name", "alsa_input.pci"),
                    ("media.class", "Audio/Source"),
                    ("priority.session", "2000"),
                ],
            ),
            node(
                30,
                300,
                &[
                    ("node.name", "Chromium"),
                    ("media.class", "Stream/Input/Audio"),
                ],
            ),
            node(
                31,
                310,
                &[
                    ("node.name", "gnome-control-center"),
                    ("media.class", "Stream/Input/Audio"),
                    ("stream.monitor", "true"),
                    ("resample.peaks", "true"),
                    ("port.ignore-latency", "true"),
                ],
            ),
        ] {
            g.nodes.insert(n.id, n);
        }
        for (id, input) in [(111, true), (112, true)] {
            g.ports.insert(
                id,
                PortG {
                    id,
                    node: 11,
                    input,
                },
            );
        }
        g
    }

    #[test]
    fn monitors_and_own_streams_are_not_clients() {
        let mut g = graph();
        assert!(!g.clients_active(10, MIC, GROUP));
        // A level meter (GNOME Settings, pavucontrol): ignored.
        g.links.insert(1, link(1, 10, 31, 0));
        assert!(!g.clients_active(10, MIC, GROUP));
        // pavucontrol with media.role only.
        g.nodes
            .insert(32, node(32, 320, &[("media.role", "Monitoring")]));
        g.links.insert(2, link(2, 10, 32, 0));
        assert!(!g.clients_active(10, MIC, GROUP));
        // Our own node in the link group: ignored.
        g.links.insert(3, link(3, 10, 11, 111));
        assert!(!g.clients_active(10, MIC, GROUP));
        // A call: counts, unless its link failed.
        g.links.insert(4, link(4, 10, 30, 0));
        assert!(g.clients_active(10, MIC, GROUP));
        g.links.get_mut(&4).unwrap().state = LinkSt::Error;
        assert!(!g.clients_active(10, MIC, GROUP));
        g.links.get_mut(&4).unwrap().state = LinkSt::Paused;
        assert!(g.clients_active(10, MIC, GROUP));
        // Links from other sources never count.
        g.links.remove(&4);
        g.links.insert(5, link(5, 20, 30, 0));
        assert!(!g.clients_active(10, MIC, GROUP));
    }

    #[test]
    fn peer_needs_every_port_from_the_pinned_mic() {
        let mut g = graph();
        assert_eq!(g.verify_peer(11, 200, 2, GROUP), Verdict::Pending);
        // Partial stereo: only FL linked so far.
        g.links.insert(1, link(1, 20, 11, 111));
        assert_eq!(g.verify_peer(11, 200, 2, GROUP), Verdict::Pending);
        g.links.insert(2, link(2, 20, 11, 112));
        assert_eq!(g.verify_peer(11, 200, 2, GROUP), Verdict::Verified);
        // A second link on a port, even from the same mic: rejected.
        g.links.insert(3, link(3, 20, 11, 112));
        assert!(matches!(
            g.verify_peer(11, 200, 2, GROUP),
            Verdict::Rejected(_)
        ));
        g.links.remove(&3);
        // Retargeted: a link from another device.
        g.links.insert(4, link(4, 21, 11, 111));
        assert!(matches!(
            g.verify_peer(11, 200, 2, GROUP),
            Verdict::Rejected(_)
        ));
        g.links.remove(&4);
        // Oto feeding itself.
        g.links.insert(5, link(5, 10, 11, 112));
        assert!(matches!(
            g.verify_peer(11, 200, 2, GROUP),
            Verdict::Rejected(_)
        ));
        g.links.remove(&5);
        assert_eq!(g.verify_peer(11, 200, 2, GROUP), Verdict::Verified);
        // More ports than negotiated channels: something is off, fail closed.
        g.ports.insert(
            113,
            PortG {
                id: 113,
                node: 11,
                input: true,
            },
        );
        assert!(matches!(
            g.verify_peer(11, 200, 2, GROUP),
            Verdict::Rejected(_)
        ));
        // Zero channels never verifies.
        assert_ne!(g.verify_peer(11, 200, 0, GROUP), Verdict::Verified);
    }

    #[test]
    fn failed_links_do_not_cover_ports() {
        let mut g = graph();
        g.links.insert(1, link(1, 20, 11, 111));
        g.links.insert(2, link(2, 20, 11, 112));
        assert_eq!(g.verify_peer(11, 200, 2, GROUP), Verdict::Verified);
        // FR's link failed or was torn down: that port is not covered.
        for st in [LinkSt::Error, LinkSt::Unlinked] {
            g.links.get_mut(&2).unwrap().state = st;
            assert_eq!(g.verify_peer(11, 200, 2, GROUP), Verdict::Pending, "{st:?}");
        }
        // A replacement link on the same port is not a "second link".
        g.links.insert(3, link(3, 20, 11, 112));
        assert_eq!(g.verify_peer(11, 200, 2, GROUP), Verdict::Verified);
        // Paused still counts.
        g.links.remove(&2);
        g.links.get_mut(&3).unwrap().state = LinkSt::Paused;
        assert_eq!(g.verify_peer(11, 200, 2, GROUP), Verdict::Verified);
    }

    #[test]
    fn mono_peer_and_ports_arriving_late() {
        let mut g = graph();
        g.ports.clear();
        // The link global can show up before its port: pending, not rejected.
        g.links.insert(1, link(1, 21, 11, 111));
        assert_eq!(g.verify_peer(11, 210, 1, GROUP), Verdict::Pending);
        g.ports.insert(
            111,
            PortG {
                id: 111,
                node: 11,
                input: true,
            },
        );
        assert_eq!(g.verify_peer(11, 210, 1, GROUP), Verdict::Verified);
    }

    #[test]
    fn resolver_tiers() {
        let mut g = graph();
        // 5: highest priority.session.
        assert_eq!(
            g.resolve(MIC, GROUP, None, None, None).as_deref(),
            Some("alsa_input.pci")
        );
        // 4: last physical default seen.
        assert_eq!(
            g.resolve(MIC, GROUP, None, None, Some("alsa_input.usb"))
                .as_deref(),
            Some("alsa_input.usb")
        );
        // 3: remembered beats last.
        assert_eq!(
            g.resolve(
                MIC,
                GROUP,
                None,
                Some("alsa_input.pci"),
                Some("alsa_input.usb")
            )
            .as_deref(),
            Some("alsa_input.pci")
        );
        // 2: the current default, when physical.
        g.default_source = Some(r#"{"name":"alsa_input.usb"}"#.into());
        assert_eq!(
            g.resolve(MIC, GROUP, None, Some("alsa_input.pci"), None)
                .as_deref(),
            Some("alsa_input.usb")
        );
        assert_eq!(
            g.physical_default(MIC, GROUP).as_deref(),
            Some("alsa_input.usb")
        );
        // Oto as the default is skipped.
        g.default_source = Some(r#"{"name":"oto_microphone"}"#.into());
        assert_eq!(
            g.resolve(MIC, GROUP, None, Some("alsa_input.usb"), None)
                .as_deref(),
            Some("alsa_input.usb")
        );
        assert_eq!(g.physical_default(MIC, GROUP), None);
        // 1: preferred, if present; Oto itself or a missing device is never picked.
        assert_eq!(
            g.resolve(MIC, GROUP, Some("alsa_input.usb"), None, None)
                .as_deref(),
            Some("alsa_input.usb")
        );
        assert_eq!(
            g.resolve(MIC, GROUP, Some(MIC), Some(MIC), Some(MIC))
                .as_deref(),
            Some("alsa_input.pci")
        );
        assert_eq!(
            g.resolve(MIC, GROUP, Some("gone"), None, None).as_deref(),
            Some("alsa_input.pci")
        );
        // No sources at all.
        g.nodes
            .retain(|_, n| !n.class().starts_with("Audio/Source") || n.name() == Some(MIC));
        assert_eq!(g.resolve(MIC, GROUP, None, None, None), None);
    }

    #[test]
    fn node_helpers() {
        let n = node(
            1,
            2,
            &[
                ("node.name", "bluez_input.00_11"),
                ("device.api", "bluez5"),
                ("audio.channels", "1"),
                ("node.nick", "Headset"),
            ],
        );
        assert!(n.is_bluetooth());
        assert_eq!(n.channels(), Some(1));
        assert_eq!(n.description(), "Headset");
        assert!(!n.is_monitor());
        assert_eq!(LinkSt::from_raw(4), LinkSt::Active);
        assert_eq!(LinkSt::from_raw(-2), LinkSt::Error);
    }

    #[test]
    fn snapshot_completeness() {
        let mut g = Graph::default();
        g.nodes.insert(20, node(20, 200, &[("node.name", "usb")]));
        g.links.insert(40, link(40, 20, 30, 300));
        // A bound but empty `default` metadata: complete, and the configured default is Unset.
        assert!(g.complete());
        assert_eq!(
            crate::state::RestoreValue::from_json(g.configured_source.as_deref()),
            crate::state::RestoreValue::Unset
        );
        // The metadata (or any node/link) proxy failed to bind or errored: never complete.
        g.broken.insert(50);
        assert!(!g.complete());
        g.broken.clear();
        // A bound node or link that has not reported its info yet.
        g.nodes.get_mut(&20).unwrap().info = false;
        assert!(!g.complete());
        g.nodes.get_mut(&20).unwrap().info = true;
        g.links.get_mut(&40).unwrap().info = false;
        assert!(!g.complete());
    }

    #[test]
    fn verify_peer_rejects_known_non_input_port_even_before_all_ports_arrive() {
        let mut g = graph();
        // Replace capture port 111 with a known output port so only 1 of 2 input ports exists.
        g.ports.insert(
            111,
            PortG {
                id: 111,
                node: 11,
                input: false,
            },
        );
        g.links.insert(1, link(1, 20, 11, 111));
        assert!(
            matches!(g.verify_peer(11, 200, 2, GROUP), Verdict::Rejected(_)),
            "link into a known non-input port must reject immediately"
        );
    }
}
