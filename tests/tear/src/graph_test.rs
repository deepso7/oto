//! Model-based test for `oto_engine::platform::linux::graph::Graph`.

use std::collections::{BTreeMap, BTreeSet};

use oto_engine::test_hooks::graph::{Graph, LinkG, LinkSt, NodeG, PortG, Verdict};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tear_host::{Choice, Failure, Host, HostCtx, Hosts, Sent, Test, TestInfo, World, expect_eq};

/// Planted bug gated on `ctx.bug` (never touches `crates/`).
/// When enabled, `resolve` fails to filter `oto_microphone` when it is `default.audio.source`.
const BUG: &str = "resolve-picks-oto-mic-as-default";

const MIC: &str = "oto_microphone";
const GROUP: &str = "oto-loopback-1";
const OTO_MIC_ID: u32 = 10;
const OTO_CAP_ID: u32 = 11;
const OTO_EXTRA_ID: u32 = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeRole {
    OtoMic {
        in_group: bool,
    },
    OtoCapture,
    OtoExtraSource,
    Source {
        id: u32,
        name: SourceName,
        virtual_src: bool,
        priority: PriorityKind,
        serial: SerialKind,
        in_group: bool,
    },
    Sink {
        id: u32,
    },
    CallApp {
        id: u32,
    },
    Monitor {
        id: u32,
        kind: MonitorKind,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceName {
    MicA,
    MicB,
    MicC,
    None,
}

impl SourceName {
    fn as_str(self) -> Option<&'static str> {
        match self {
            Self::MicA => Some("mic-a"),
            Self::MicB => Some("mic-b"),
            Self::MicC => Some("mic-c"),
            Self::None => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PriorityKind {
    None,
    Low,
    Mid,
    High,
}

impl PriorityKind {
    fn as_str(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Low => Some("500"),
            Self::Mid => Some("1500"),
            Self::High => Some("2000"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SerialKind {
    None,
    S200,
    S210,
    S220,
}

impl SerialKind {
    fn as_u64(self) -> Option<u64> {
        match self {
            Self::None => None,
            Self::S200 => Some(200),
            Self::S210 => Some(210),
            Self::S220 => Some(220),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MonitorKind {
    StreamMonitor,
    ResamplePeaks,
    MediaRole,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkStateKind {
    Unknown,
    Error,
    Unlinked,
    Init,
    Negotiating,
    Allocating,
    Paused,
    Active,
}

impl LinkStateKind {
    fn to_link_st(self) -> LinkSt {
        match self {
            Self::Unknown => LinkSt::Unknown,
            Self::Error => LinkSt::Error,
            Self::Unlinked => LinkSt::Unlinked,
            Self::Init => LinkSt::Init,
            Self::Negotiating => LinkSt::Negotiating,
            Self::Allocating => LinkSt::Allocating,
            Self::Paused => LinkSt::Paused,
            Self::Active => LinkSt::Active,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetaVal {
    Unset,
    OtoMic,
    OtoExtra,
    MicA,
    MicB,
    MicC,
    Missing,
    InvalidJson,
    EmptyName,
}

impl MetaVal {
    fn to_json(self) -> Option<String> {
        match self {
            Self::Unset => None,
            Self::OtoMic => Some(r#"{"name":"oto_microphone"}"#.into()),
            Self::OtoExtra => Some(r#"{"name":"oto_extra"}"#.into()),
            Self::MicA => Some(r#"{"name":"mic-a"}"#.into()),
            Self::MicB => Some(r#"{"name":"mic-b"}"#.into()),
            Self::MicC => Some(r#"{"name":"mic-c"}"#.into()),
            Self::Missing => Some(r#"{"name":"missing-mic"}"#.into()),
            Self::InvalidJson => Some("{not-json".into()),
            Self::EmptyName => Some(r#"{"name":""}"#.into()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GraphAction {
    UpsertNode {
        role: NodeRole,
        info: bool,
    },
    RemoveNode {
        id: u32,
    },
    SetNodeInfo {
        id: u32,
        info: bool,
    },
    UpsertPort {
        id: u32,
        node: u32,
        input: bool,
    },
    RemovePort {
        id: u32,
    },
    UpsertLink {
        id: u32,
        out_node: u32,
        in_node: u32,
        in_port: u32,
        state: LinkStateKind,
        info: bool,
    },
    SetLinkState {
        id: u32,
        state: LinkStateKind,
        info: bool,
    },
    RemoveLink {
        id: u32,
    },
    ToggleBroken {
        id: u32,
    },
    SetDefaultSource {
        val: MetaVal,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphReply {
    pub complete: bool,
    pub source_names: Vec<String>,
    pub resolved_default: Option<String>,
    pub physical_default: Option<String>,
    pub clients_active: bool,
    pub verify_s200_ch2: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GraphSnap {
    pub node_ids: Vec<u32>,
    pub port_ids: Vec<(u32, u32, bool)>,
    pub link_ids: Vec<u32>,
    pub broken_ids: Vec<u32>,
    pub default_source: Option<String>,
    pub complete: bool,
    pub clients_active: bool,
    pub resolved_default: Option<String>,
}

fn build_node(role: NodeRole, info: bool) -> NodeG {
    let mut props = BTreeMap::new();
    let (id, serial) = match role {
        NodeRole::OtoMic { in_group } => {
            props.insert("node.name".into(), MIC.into());
            props.insert("media.class".into(), "Audio/Source".into());
            if in_group {
                props.insert("node.link-group".into(), GROUP.into());
            }
            (OTO_MIC_ID, Some(100))
        }
        NodeRole::OtoCapture => {
            props.insert("node.name".into(), "oto_capture".into());
            props.insert("media.class".into(), "Stream/Input/Audio".into());
            props.insert("node.link-group".into(), GROUP.into());
            (OTO_CAP_ID, Some(101))
        }
        NodeRole::OtoExtraSource => {
            props.insert("node.name".into(), "oto_extra".into());
            props.insert("media.class".into(), "Audio/Source".into());
            props.insert("node.link-group".into(), GROUP.into());
            (OTO_EXTRA_ID, Some(102))
        }
        NodeRole::Source {
            id,
            name,
            virtual_src,
            priority,
            serial,
            in_group,
        } => {
            if let Some(n) = name.as_str() {
                props.insert("node.name".into(), n.into());
            }
            props.insert(
                "media.class".into(),
                if virtual_src {
                    "Audio/Source/Virtual"
                } else {
                    "Audio/Source"
                }
                .into(),
            );
            if let Some(p) = priority.as_str() {
                props.insert("priority.session".into(), p.into());
            }
            if in_group {
                props.insert("node.link-group".into(), GROUP.into());
            }
            (id, serial.as_u64())
        }
        NodeRole::Sink { id } => {
            props.insert("node.name".into(), format!("sink-{id}"));
            props.insert("media.class".into(), "Audio/Sink".into());
            (id, Some(u64::from(id) * 10))
        }
        NodeRole::CallApp { id } => {
            props.insert("node.name".into(), format!("call-app-{id}"));
            props.insert("media.class".into(), "Stream/Input/Audio".into());
            (id, Some(u64::from(id) * 10))
        }
        NodeRole::Monitor { id, kind } => {
            props.insert("node.name".into(), format!("monitor-{id}"));
            props.insert("media.class".into(), "Stream/Input/Audio".into());
            match kind {
                MonitorKind::StreamMonitor => {
                    props.insert("stream.monitor".into(), "true".into());
                }
                MonitorKind::ResamplePeaks => {
                    props.insert("resample.peaks".into(), "1".into());
                }
                MonitorKind::MediaRole => {
                    props.insert("media.role".into(), "Monitoring".into());
                }
            }
            (id, Some(u64::from(id) * 10))
        }
    };
    NodeG {
        id,
        serial,
        props,
        info,
    }
}

pub struct GraphApp {
    pub graph: Graph,
    bug_enabled: bool,
}

impl GraphApp {
    fn open(ctx: &HostCtx) -> Self {
        let mut graph = Graph::default();
        // Seed Oto mic + Oto capture + two capture input ports + one physical mic so
        // interesting topologies are reachable right away (all removable/mutable).
        let oto_mic = build_node(NodeRole::OtoMic { in_group: true }, true);
        let oto_cap = build_node(NodeRole::OtoCapture, true);
        let mic_a = build_node(
            NodeRole::Source {
                id: 20,
                name: SourceName::MicA,
                virtual_src: false,
                priority: PriorityKind::Mid,
                serial: SerialKind::S200,
                in_group: false,
            },
            true,
        );
        graph.nodes.insert(oto_mic.id, oto_mic);
        graph.nodes.insert(oto_cap.id, oto_cap);
        graph.nodes.insert(mic_a.id, mic_a);
        graph.ports.insert(
            111,
            PortG {
                id: 111,
                node: OTO_CAP_ID,
                input: true,
            },
        );
        graph.ports.insert(
            112,
            PortG {
                id: 112,
                node: OTO_CAP_ID,
                input: true,
            },
        );
        Self {
            graph,
            bug_enabled: ctx.bug.as_deref() == Some(BUG),
        }
    }

    fn resolved_default(&self) -> Option<String> {
        if self.bug_enabled && self.graph.default_source_name().as_deref() == Some(MIC) {
            return Some(MIC.to_owned());
        }
        self.graph.resolve(MIC, GROUP, None, None, None)
    }

    fn apply(&mut self, action: GraphAction) -> GraphReply {
        match action {
            GraphAction::UpsertNode { role, info } => {
                let n = build_node(role, info);
                self.graph.nodes.insert(n.id, n);
            }
            GraphAction::RemoveNode { id } => {
                self.graph.nodes.remove(&id);
            }
            GraphAction::SetNodeInfo { id, info } => {
                if let Some(n) = self.graph.nodes.get_mut(&id) {
                    n.info = info;
                }
            }
            GraphAction::UpsertPort { id, node, input } => {
                self.graph.ports.insert(id, PortG { id, node, input });
            }
            GraphAction::RemovePort { id } => {
                self.graph.ports.remove(&id);
            }
            GraphAction::UpsertLink {
                id,
                out_node,
                in_node,
                in_port,
                state,
                info,
            } => {
                self.graph.links.insert(
                    id,
                    LinkG {
                        id,
                        out_node,
                        out_port: 1000 + id,
                        in_node,
                        in_port,
                        state: state.to_link_st(),
                        info,
                    },
                );
            }
            GraphAction::SetLinkState { id, state, info } => {
                if let Some(l) = self.graph.links.get_mut(&id) {
                    l.state = state.to_link_st();
                    l.info = info;
                }
            }
            GraphAction::RemoveLink { id } => {
                self.graph.links.remove(&id);
            }
            GraphAction::ToggleBroken { id } => {
                if !self.graph.broken.remove(&id) {
                    self.graph.broken.insert(id);
                }
            }
            GraphAction::SetDefaultSource { val } => {
                self.graph.default_source = val.to_json();
            }
        }

        let source_names: Vec<String> = self
            .graph
            .sources(MIC, GROUP)
            .into_iter()
            .filter_map(|n| n.name().map(str::to_owned))
            .collect();
        let resolved_default = self.resolved_default();
        let physical_default = self.graph.physical_default(MIC, GROUP);
        let clients_active = self.graph.clients_active(OTO_MIC_ID, MIC, GROUP);
        let verify_s200_ch2 = format!("{:?}", self.graph.verify_peer(OTO_CAP_ID, 200, 2, GROUP));

        GraphReply {
            complete: self.graph.complete(),
            source_names,
            resolved_default,
            physical_default,
            clients_active,
            verify_s200_ch2,
        }
    }

    fn snapshot(&self) -> GraphSnap {
        GraphSnap {
            node_ids: self.graph.nodes.keys().copied().collect(),
            port_ids: self
                .graph
                .ports
                .values()
                .map(|p| (p.id, p.node, p.input))
                .collect(),
            link_ids: self.graph.links.keys().copied().collect(),
            broken_ids: self.graph.broken.iter().copied().collect(),
            default_source: self.graph.default_source.clone(),
            complete: self.graph.complete(),
            clients_active: self.graph.clients_active(OTO_MIC_ID, MIC, GROUP),
            resolved_default: self.resolved_default(),
        }
    }
}

pub struct GraphHost;

impl Host for GraphHost {
    type App = GraphApp;
    type Action = GraphAction;
    type Reply = GraphReply;
    type Snap = GraphSnap;

    fn open(&self, ctx: &HostCtx) -> Result<GraphApp, Failure> {
        Ok(GraphApp::open(ctx))
    }

    fn act(
        &self,
        app: &mut GraphApp,
        action: GraphAction,
        _ctx: &HostCtx,
    ) -> Result<GraphReply, Failure> {
        Ok(app.apply(action))
    }

    fn observe(&self, app: &GraphApp, _ctx: &HostCtx) -> Option<GraphSnap> {
        Some(app.snapshot())
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct GraphOracle {
    pub steps: u32,
}

pub struct GraphTest;

impl Test for GraphTest {
    type State = GraphOracle;
    type Action = GraphAction;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "pipewire-graph".to_owned(),
            description: Some(
                "Model-based test of oto-engine's Linux PipeWire Graph invariants".to_owned(),
            ),
            max_steps: Some(28),
            bug: Some(BUG.to_owned()),
            services: None,
            hosts: vec!["graph".to_owned()],
            concurrency: None,
            cover: None,
            allow_pending: None,
            processes: None,
        }
    }

    fn hosts(&self) -> Hosts {
        Hosts::new().host("graph", GraphHost)
    }

    fn state(&self) -> GraphOracle {
        GraphOracle::default()
    }

    fn choices(&self, w: &World<'_, GraphOracle>) -> Vec<Choice<GraphAction>> {
        let g = &w.app::<GraphApp>("graph").graph;
        // Node upserts: Oto nodes.
        let mut out = vec![
            Choice::exact(GraphAction::UpsertNode {
                role: NodeRole::OtoMic { in_group: true },
                info: true,
            })
            .weight(2),
            Choice::exact(GraphAction::UpsertNode {
                role: NodeRole::OtoMic { in_group: false },
                info: true,
            })
            .weight(2),
            Choice::exact(GraphAction::UpsertNode {
                role: NodeRole::OtoCapture,
                info: true,
            })
            .weight(2),
            Choice::exact(GraphAction::UpsertNode {
                role: NodeRole::OtoExtraSource,
                info: true,
            })
            .weight(2),
        ];

        // Physical / virtual / nameless / grouped sources.
        let source_templates = [
            (
                20,
                SourceName::MicA,
                false,
                PriorityKind::Mid,
                SerialKind::S200,
                false,
                true,
            ),
            (
                20,
                SourceName::MicA,
                true,
                PriorityKind::High,
                SerialKind::S200,
                false,
                false,
            ),
            (
                20,
                SourceName::None,
                false,
                PriorityKind::High,
                SerialKind::S200,
                false,
                true,
            ),
            (
                21,
                SourceName::MicB,
                false,
                PriorityKind::High,
                SerialKind::S210,
                false,
                true,
            ),
            (
                21,
                SourceName::MicB,
                true,
                PriorityKind::Low,
                SerialKind::None,
                false,
                true,
            ),
            (
                21,
                SourceName::MicB,
                false,
                PriorityKind::High,
                SerialKind::S200,
                true,
                true,
            ),
            (
                22,
                SourceName::MicC,
                true,
                PriorityKind::None,
                SerialKind::S220,
                false,
                true,
            ),
            (
                22,
                SourceName::None,
                true,
                PriorityKind::Mid,
                SerialKind::None,
                false,
                false,
            ),
        ];
        for (id, name, virtual_src, priority, serial, in_group, info) in source_templates {
            out.push(
                Choice::exact(GraphAction::UpsertNode {
                    role: NodeRole::Source {
                        id,
                        name,
                        virtual_src,
                        priority,
                        serial,
                        in_group,
                    },
                    info,
                })
                .weight(2),
            );
        }

        // Sink, call apps, and monitors.
        out.push(
            Choice::exact(GraphAction::UpsertNode {
                role: NodeRole::Sink { id: 25 },
                info: true,
            })
            .weight(1),
        );
        for id in [30, 31] {
            out.push(
                Choice::exact(GraphAction::UpsertNode {
                    role: NodeRole::CallApp { id },
                    info: true,
                })
                .weight(2),
            );
        }
        for (id, kind) in [
            (32, MonitorKind::StreamMonitor),
            (33, MonitorKind::ResamplePeaks),
            (34, MonitorKind::MediaRole),
        ] {
            out.push(
                Choice::exact(GraphAction::UpsertNode {
                    role: NodeRole::Monitor { id, kind },
                    info: true,
                })
                .weight(2),
            );
        }

        // Mutate/remove existing nodes.
        for (&id, n) in &g.nodes {
            out.push(Choice::exact(GraphAction::RemoveNode { id }).weight(2));
            out.push(Choice::exact(GraphAction::SetNodeInfo { id, info: !n.info }).weight(1));
        }

        // Ports on capture (input & output) and on another node.
        for id in [111, 112, 113, 114] {
            out.push(
                Choice::exact(GraphAction::UpsertPort {
                    id,
                    node: OTO_CAP_ID,
                    input: true,
                })
                .weight(3),
            );
            out.push(
                Choice::exact(GraphAction::UpsertPort {
                    id,
                    node: OTO_CAP_ID,
                    input: false,
                })
                .weight(2),
            );
        }
        out.push(
            Choice::exact(GraphAction::UpsertPort {
                id: 201,
                node: 20,
                input: true,
            })
            .weight(1),
        );
        for &id in g.ports.keys() {
            out.push(Choice::exact(GraphAction::RemovePort { id }).weight(2));
        }

        // Links out of Oto mic (for clients_active) and into capture (for verify_peer).
        let link_templates = [
            // Capture links from pinned mic (20), other mic (21), Oto own (10/11/12), unknown (99).
            (1, 20, OTO_CAP_ID, 111, LinkStateKind::Active),
            (2, 20, OTO_CAP_ID, 112, LinkStateKind::Active),
            (3, 20, OTO_CAP_ID, 112, LinkStateKind::Paused), // duplicate port
            (3, 20, OTO_CAP_ID, 113, LinkStateKind::Init),   // output or 3rd port
            (3, 20, OTO_CAP_ID, 201, LinkStateKind::Active), // port belonging to node 20
            (3, 20, OTO_CAP_ID, 999, LinkStateKind::Active), // unknown port
            (4, 21, OTO_CAP_ID, 111, LinkStateKind::Negotiating), // wrong mic / serial
            (4, OTO_MIC_ID, OTO_CAP_ID, 111, LinkStateKind::Active), // Oto own node
            (4, OTO_CAP_ID, OTO_CAP_ID, 111, LinkStateKind::Active), // self-link
            (4, OTO_EXTRA_ID, OTO_CAP_ID, 112, LinkStateKind::Allocating), // Oto group node
            (4, 99, OTO_CAP_ID, 111, LinkStateKind::Active), // unknown src node
            // Outgoing links from Oto mic (10) to apps, monitors, Oto own, unknown.
            (5, OTO_MIC_ID, 30, 0, LinkStateKind::Active),
            (5, OTO_MIC_ID, 31, 0, LinkStateKind::Paused),
            (6, OTO_MIC_ID, 32, 0, LinkStateKind::Active),
            (6, OTO_MIC_ID, 33, 0, LinkStateKind::Init),
            (6, OTO_MIC_ID, 34, 0, LinkStateKind::Unknown),
            (7, OTO_MIC_ID, OTO_CAP_ID, 111, LinkStateKind::Active),
            (7, OTO_MIC_ID, OTO_EXTRA_ID, 0, LinkStateKind::Active),
            (7, OTO_MIC_ID, 99, 0, LinkStateKind::Active),
            // Link from physical mic to call app (must NOT affect Oto clients_active).
            (8, 20, 30, 0, LinkStateKind::Active),
        ];
        for (id, out_node, in_node, in_port, state) in link_templates {
            out.push(
                Choice::exact(GraphAction::UpsertLink {
                    id,
                    out_node,
                    in_node,
                    in_port,
                    state,
                    info: true,
                })
                .weight(3),
            );
        }

        // Mutate existing link states or remove links (pick concise representative transitions).
        let states = [
            LinkStateKind::Unknown,
            LinkStateKind::Error,
            LinkStateKind::Unlinked,
            LinkStateKind::Init,
            LinkStateKind::Negotiating,
            LinkStateKind::Allocating,
            LinkStateKind::Paused,
            LinkStateKind::Active,
        ];
        for (&id, l) in &g.links {
            // Cycle to next state + key active/failed states so all 8 LinkSt variants are reachable
            // without sending 8*N choices per step.
            let cur_idx = match l.state {
                LinkSt::Unknown => 0,
                LinkSt::Error => 1,
                LinkSt::Unlinked => 2,
                LinkSt::Init => 3,
                LinkSt::Negotiating => 4,
                LinkSt::Allocating => 5,
                LinkSt::Paused => 6,
                LinkSt::Active => 7,
            };
            let next_st = states[(cur_idx + 1) % states.len()];
            out.push(
                Choice::exact(GraphAction::SetLinkState {
                    id,
                    state: next_st,
                    info: l.info,
                })
                .weight(2),
            );
            for key_st in [
                LinkStateKind::Active,
                LinkStateKind::Error,
                LinkStateKind::Unlinked,
            ] {
                if key_st != next_st && key_st.to_link_st() != l.state {
                    out.push(
                        Choice::exact(GraphAction::SetLinkState {
                            id,
                            state: key_st,
                            info: l.info,
                        })
                        .weight(1),
                    );
                }
            }
            out.push(
                Choice::exact(GraphAction::SetLinkState {
                    id,
                    state: states[cur_idx],
                    info: !l.info,
                })
                .weight(1),
            );
            out.push(Choice::exact(GraphAction::RemoveLink { id }).weight(3));
        }

        // Broken globals.
        for id in [OTO_MIC_ID, OTO_CAP_ID, 20, 50] {
            out.push(Choice::exact(GraphAction::ToggleBroken { id }).weight(1));
        }

        // Metadata updates.
        for val in [
            MetaVal::Unset,
            MetaVal::OtoMic,
            MetaVal::OtoExtra,
            MetaVal::MicA,
            MetaVal::MicB,
            MetaVal::MicC,
            MetaVal::Missing,
            MetaVal::InvalidJson,
            MetaVal::EmptyName,
        ] {
            out.push(Choice::exact(GraphAction::SetDefaultSource { val }).weight(2));
        }

        out
    }

    fn act(&self, w: &mut World<'_, GraphOracle>, action: GraphAction) -> Result<(), Failure> {
        w.send("graph", action);
        Ok(())
    }

    fn reply(
        &self,
        w: &mut World<'_, GraphOracle>,
        _sent: &Sent,
        reply: Value,
    ) -> Result<(), Failure> {
        let reply: GraphReply = serde_json::from_value(reply)
            .map_err(|e| Failure::assert("reply-decode", format!("bad reply: {e}")))?;
        w.state.steps += 1;

        // Check reply-level resolved_default never returns Oto (catches planted bug too).
        if reply.resolved_default.as_deref() == Some(MIC) {
            return Err(Failure::assert(
                "resolve-never-returns-oto-mic",
                "resolve() returned oto_microphone",
            ));
        }
        Ok(())
    }

    fn check(&self, w: &World<'_, GraphOracle>) -> Result<(), Failure> {
        let g = &w.app::<GraphApp>("graph").graph;

        // 0. `complete()` invariant.
        let expected_complete = g.broken.is_empty()
            && g.nodes.values().all(|n| n.info)
            && g.links.values().all(|l| l.info);
        expect_eq!("graph-complete-exact", g.complete(), expected_complete);

        // 1. `sources()` invariant.
        let sources = g.sources(MIC, GROUP);
        let source_ids: BTreeSet<u32> = sources.iter().map(|n| n.id).collect();
        let source_names: BTreeSet<&str> = sources.iter().filter_map(|n| n.name()).collect();
        for n in &sources {
            if n.name().is_none() {
                return Err(Failure::assert(
                    "sources-have-name",
                    format!("sources() returned node {} without node.name", n.id),
                ));
            }
            if n.name() == Some(MIC) {
                return Err(Failure::assert(
                    "sources-exclude-oto-mic",
                    format!("sources() returned oto_microphone (node {})", n.id),
                ));
            }
            if n.link_group() == Some(GROUP) {
                return Err(Failure::assert(
                    "sources-exclude-group",
                    format!("sources() returned node {} in GROUP", n.id),
                ));
            }
            if !n.class().starts_with("Audio/Source") {
                return Err(Failure::assert(
                    "sources-are-audio-sources",
                    format!(
                        "sources() returned node {} with class {:?}",
                        n.id,
                        n.class()
                    ),
                ));
            }
        }
        // Completeness of sources(): no eligible source omitted.
        for n in g.nodes.values() {
            let eligible = n.class().starts_with("Audio/Source")
                && n.name().is_some()
                && n.name() != Some(MIC)
                && n.link_group() != Some(GROUP);
            expect_eq!(
                "sources-exact-membership",
                source_ids.contains(&n.id),
                eligible
            );
        }

        // 2. `resolve(...)` invariant across a matrix of inputs.
        let opts = [
            None,
            Some(MIC),
            Some("oto_extra"),
            Some("mic-a"),
            Some("mic-b"),
            Some("mic-c"),
            Some("missing"),
        ];
        for &pref in &opts {
            for &rem in &[None, Some(MIC), Some("mic-a"), Some("mic-b")] {
                for &last in &[None, Some(MIC), Some("mic-b"), Some("mic-c")] {
                    let res = g.resolve(MIC, GROUP, pref, rem, last);
                    if sources.is_empty() {
                        expect_eq!("resolve-none-when-no-sources", res, None::<String>);
                    } else {
                        let Some(name) = res else {
                            return Err(Failure::assert(
                                "resolve-some-when-sources-exist",
                                format!(
                                    "resolve({pref:?}, {rem:?}, {last:?}) returned None despite {} sources",
                                    sources.len()
                                ),
                            ));
                        };
                        if name == MIC {
                            return Err(Failure::assert(
                                "resolve-never-oto-mic",
                                format!("resolve({pref:?}, {rem:?}, {last:?}) returned {MIC}"),
                            ));
                        }
                        if !source_names.contains(name.as_str()) {
                            return Err(Failure::assert(
                                "resolve-in-sources",
                                format!(
                                    "resolve({pref:?}, {rem:?}, {last:?}) returned {name:?} not in sources {source_names:?}"
                                ),
                            ));
                        }
                        // Never returns a node whose ONLY match is in GROUP.
                        let matching_group_only = g
                            .nodes
                            .values()
                            .filter(|n| n.name() == Some(name.as_str()))
                            .all(|n| n.link_group() == Some(GROUP));
                        if matching_group_only {
                            return Err(Failure::assert(
                                "resolve-never-group-node",
                                format!("resolve returned {name:?} which belongs to GROUP"),
                            ));
                        }
                    }
                }
            }
        }

        // 3. `physical_default()` invariant.
        let phys_def = g.physical_default(MIC, GROUP);
        let def_name = g.default_source_name();
        let expected_phys_def = def_name
            .as_ref()
            .filter(|d| source_names.contains(d.as_str()))
            .cloned();
        expect_eq!(
            "physical-default-exact",
            phys_def.clone(),
            expected_phys_def
        );
        if let Some(ref d) = phys_def
            && d == MIC
        {
            return Err(Failure::assert(
                "physical-default-never-oto",
                "physical_default() returned oto_microphone",
            ));
        }

        // 4. `clients_active()` invariant.
        let expected_clients = g.links.values().any(|l| {
            if l.out_node != OTO_MIC_ID || matches!(l.state, LinkSt::Error | LinkSt::Unlinked) {
                return false;
            }
            let Some(dst) = g.nodes.get(&l.in_node) else {
                return false;
            };
            let is_own = dst.name() == Some(MIC) || dst.link_group() == Some(GROUP);
            let is_monitor = dst
                .prop("stream.monitor")
                .is_some_and(|v| v == "true" || v == "1")
                || dst
                    .prop("resample.peaks")
                    .is_some_and(|v| v == "true" || v == "1")
                || dst.prop("media.role") == Some("Monitoring");
            !is_own && !is_monitor
        });
        expect_eq!(
            "clients-active-exact",
            g.clients_active(OTO_MIC_ID, MIC, GROUP),
            expected_clients
        );

        // 5. `verify_peer(capture, serial, channels, GROUP)` invariants across serials & channel counts.
        let cap_input_ports: BTreeSet<u32> = g
            .ports
            .values()
            .filter(|p| p.node == OTO_CAP_ID && p.input)
            .map(|p| p.id)
            .collect();

        for serial in [200u64, 210, 999] {
            for channels in [0u32, 1, 2, 3] {
                let verdict = g.verify_peer(OTO_CAP_ID, serial, channels, GROUP);

                // Compute independent ground truth for `verify_peer`.
                let active_in_links: Vec<&LinkG> = g
                    .links
                    .values()
                    .filter(|l| {
                        l.in_node == OTO_CAP_ID
                            && !matches!(l.state, LinkSt::Error | LinkSt::Unlinked)
                    })
                    .collect();

                let mut port_counts: BTreeMap<u32, usize> = BTreeMap::new();
                let mut has_bad_source = false;
                let mut has_non_cap_input_port_link = false;
                let mut has_known_wrong_port_link = false;
                for l in &active_in_links {
                    *port_counts.entry(l.in_port).or_default() += 1;
                    match g.nodes.get(&l.out_node) {
                        None => has_bad_source = true,
                        Some(src) => {
                            if src.link_group() == Some(GROUP)
                                || l.out_node == OTO_CAP_ID
                                || src.serial != Some(serial)
                            {
                                has_bad_source = true;
                            }
                        }
                    }
                    if !cap_input_ports.contains(&l.in_port) {
                        has_non_cap_input_port_link = true;
                        // Port global is already present in graph.ports, yet is NOT an input port on capture!
                        if g.ports.contains_key(&l.in_port) {
                            has_known_wrong_port_link = true;
                        }
                    }
                }
                let has_dup_port = port_counts.values().any(|&c| c > 1);
                let exact_ports = channels > 0 && cap_input_ports.len() == channels as usize;
                let all_ports_covered_once = exact_ports
                    && cap_input_ports
                        .iter()
                        .all(|p| port_counts.get(p).copied() == Some(1));

                let should_be_verified = exact_ports
                    && !has_bad_source
                    && !has_dup_port
                    && !has_non_cap_input_port_link
                    && all_ports_covered_once;

                // Safety & exact iff for Verified.
                if should_be_verified {
                    expect_eq!(
                        "verify-peer-must-verify",
                        format!("{verdict:?}"),
                        format!("{:?}", Verdict::Verified)
                    );
                } else if verdict == Verdict::Verified {
                    return Err(Failure::assert(
                        "verify-peer-false-positive",
                        format!(
                            "verify_peer(cap={OTO_CAP_ID}, serial={serial}, ch={channels}) \
                             returned Verified illegally! cap_input_ports={cap_input_ports:?}, \
                             has_bad_source={has_bad_source}, has_dup_port={has_dup_port}, \
                             has_non_cap_input_port_link={has_non_cap_input_port_link}, \
                             active_in_links={active_in_links:?}"
                        ),
                    ));
                }

                // Must reject when ports.len() > channels, bad source, dup port,
                // or unknown/non-input port when ports.len() == channels.
                let must_reject = cap_input_ports.len() > channels as usize
                    || has_bad_source
                    || has_dup_port
                    || (has_non_cap_input_port_link && cap_input_ports.len() == channels as usize);
                if must_reject && !matches!(verdict, Verdict::Rejected(_)) {
                    return Err(Failure::assert(
                        "verify-peer-must-reject",
                        format!(
                            "verify_peer(cap={OTO_CAP_ID}, serial={serial}, ch={channels}) \
                             expected Rejected, got {verdict:?}"
                        ),
                    ));
                }

                // Specifically test lines 211-213: what if ports.len() < channels and a link
                // targets a KNOWN non-input port (e.g., an output port on capture or a port
                // on another node)? Such a port has ALREADY arrived and is known invalid!
                if has_known_wrong_port_link && !matches!(verdict, Verdict::Rejected(_)) {
                    return Err(Failure::assert(
                        "verify-peer-known-non-input-port-rejected",
                        format!(
                            "verify_peer(cap={OTO_CAP_ID}, serial={serial}, ch={channels}) \
                             expected Rejected for known non-input/wrong-node port, got {verdict:?}"
                        ),
                    ));
                }
            }
        }

        Ok(())
    }
}
