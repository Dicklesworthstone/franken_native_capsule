# AGENTS.md — franken_native_capsule

This repository implements the boundary frozen by FrankenEngine ADR-0010.

## Safety boundary

- `frankenengine-native-capsule-api` and `franken-native-capsule-worker` must
  retain `#![forbid(unsafe_code)]`.
- Runtime unsafe is allowed only in the ADR-0010 exact paths under
  `crates/frankenengine-native-capsule/src/arch/*/raw_invoke.rs` and
  `crates/frankenengine-native-capsule/src/platform/*/{executable_memory,
  process_sandbox,process_supervisor,unwind_registration}.rs`.
- Every unsafe block requires a stable `NCC-SAFETY-*` invariant ID, an adjacent
  `SAFETY:` argument, and a linked focused test or platform probe.
- No build script, proc macro, generated source, example, test, or benchmark
  may contain unsafe code.
- A native fault is process-fatal. Never catch a fatal native fault and resume
  execution or relabel it as a portable-tier fallback.

## Architecture

- This repository contains no JavaScript semantics or product policy.
- The worker emits address-free sealed RCO bytes and never maps or invokes
  generated code.
- The runtime validates and activates only exact authorized RCOs. Unknown
  schema, helper, relocation, target, epoch, or resource state fails closed.
- Cranelift is pinned to `0.134.2`; `cranelift-jit` is forbidden in production.

## Work discipline

- Work only on `main`.
- Never delete a file or directory without explicit written user permission.
- Use Cargo only. After substantive changes run `cargo fmt --check`,
  `cargo check --all-targets`, `cargo clippy --all-targets -- -D warnings`, and
  `cargo test`.
- Keep claims bounded: a fixed native probe is not JavaScript semantics,
  containment, conformance, or parity evidence.

