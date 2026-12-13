//! Standalone `tear-host` model-based test suite for `oto-engine`:
//! - `update-recovery`: Linux update & crash-recovery state machine (`update_recovery`, `update_state`, `update_linux`)
//! - `control`: `oto_engine::control::Control<P: Platform>`
//! - `pipewire-graph`: `oto_engine::platform::linux::graph::Graph`

mod control_test;
mod graph_test;
mod update_recovery_test;

use tear_host::{ErasedTest, serve_tests};

fn main() {
    let tests: Vec<Box<dyn ErasedTest>> = vec![
        Box::new(update_recovery_test::UpdateRecoveryTest),
        Box::new(control_test::ControlTest),
        Box::new(graph_test::GraphTest),
    ];
    if let Err(err) = serve_tests(tests) {
        eprintln!("oto-tear host error: {err}");
        std::process::exit(1);
    }
}
