//! Two jobs:
//!
//! - Emits `cfg(oto1_embedded)` when the `oto1` feature is on and the target is not wasm32: the
//!   shipped Oto-1 and Oto-1 Lite weights (~3.7 MB) are compiled into native builds only, so
//!   `oto-wasm` (which loads its `.otow` at runtime) never carries them in its `.wasm`.
//! - Links clang's runtime when the `onnx` feature pulls in ONNX Runtime on macOS: pyke's
//!   prebuilt static library calls `__isPlatformVersionAtLeast` (from `@available` checks in its
//!   CoreML code), which lives in `libclang_rt.osx.a` and rustc does not link by default.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(oto1_embedded)");
    let oto1 = std::env::var_os("CARGO_FEATURE_OTO1").is_some();
    let wasm = std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32");
    if oto1 && !wasm {
        println!("cargo:rustc-cfg=oto1_embedded");
    }

    let onnx = std::env::var_os("CARGO_FEATURE_ONNX").is_some();
    let macos = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    if !(onnx && macos) {
        return;
    }
    let out = std::process::Command::new("xcrun")
        .args(["clang", "--print-resource-dir"])
        .output()
        .expect("xcrun clang --print-resource-dir");
    let dir = String::from_utf8(out.stdout).expect("utf-8 path");
    println!("cargo:rustc-link-search=native={}/lib/darwin", dir.trim());
    println!("cargo:rustc-link-lib=static=clang_rt.osx");
}
