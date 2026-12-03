//! Rebuilds `oto-app` whenever `OTO_OFFICIAL_BUILD` changes, so a local build never keeps an
//! official build's self-update gate (or the reverse) from a stale compile. The value itself is
//! read with `option_env!` in `src/updater/keys.rs`.

fn main() {
    println!("cargo:rerun-if-env-changed=OTO_OFFICIAL_BUILD");
    println!("cargo:rerun-if-changed=build.rs");
}
