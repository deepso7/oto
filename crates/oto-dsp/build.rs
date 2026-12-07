//! Emits `cfg(oto1_embedded)` on non-wasm32 targets: the shipped Oto-1 and Oto-1 Lite weights
//! (~3.7 MB) are compiled into native builds only, so `oto-wasm` (which loads its `.otow` at
//! runtime) never carries them in its `.wasm`.
//!
//! Weights live outside git (fetched from `deepso7/oto-models` via `scripts/fetch-models.sh`).
//! `build.rs` stays offline and fails with instructions if any weight file is missing.

use std::path::Path;

const EMBEDDED_MODELS: &[&str] = &[
    "models/oto1_clean.otow",
    "models/oto1_isolate.otow",
    "models/oto1_lite_clean.otow",
    "models/oto1_lite_isolate.otow",
];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(oto1_embedded)");
    let wasm = std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32");
    if !wasm {
        let mut missing = Vec::new();
        for rel in EMBEDDED_MODELS {
            println!("cargo:rerun-if-changed={rel}");
            if !Path::new(rel).is_file() {
                missing.push(*rel);
            }
        }
        if !missing.is_empty() {
            panic!(
                "Missing Oto-1 model weights: {}.\n\
                 Model weights are not tracked in git; fetch them from deepso7/oto-models with:\n\
                 \n  ./scripts/fetch-models.sh\n",
                missing.join(", ")
            );
        }
        println!("cargo:rustc-cfg=oto1_embedded");
    }
}
