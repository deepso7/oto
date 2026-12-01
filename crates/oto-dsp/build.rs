//! Emits `cfg(oto1_embedded)` on non-wasm32 targets: the shipped Oto-1 and Oto-1 Lite weights
//! (~3.7 MB) are compiled into native builds only, so `oto-wasm` (which loads its `.otow` at
//! runtime) never carries them in its `.wasm`.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(oto1_embedded)");
    let wasm = std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32");
    if !wasm {
        println!("cargo:rustc-cfg=oto1_embedded");
    }
}
