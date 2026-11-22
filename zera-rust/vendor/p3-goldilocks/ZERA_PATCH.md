# Vendored p3-goldilocks 0.2.0

Source: crates.io `p3-goldilocks` 0.2.0 from Plonky3
(https://github.com/Plonky3/Plonky3), licensed MIT OR Apache-2.0.

One change, in `src/lib.rs`: the x86-64 inline-assembly version of
`add_no_canonicalize_trashing_input` is gated on
`all(target_arch = "x86_64", not(zera))`, and the portable version on the
negation, so builds with `--cfg zera` (cargo-zera) use portable Rust. Host
assembly cannot run inside GPU loops. The workspace `Cargo.toml` uses this
copy through `[patch.crates-io]`; the `[lints]` section in `Cargo.toml` was
added to silence the unknown-cfg warning.
