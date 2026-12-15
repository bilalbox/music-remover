# Plan 001: Enable OpenVINO runtime-linking feature and CI verification baseline

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git diff --stat 37e2c15..HEAD -- Cargo.toml Cargo.lock .github/workflows/ci.yml`
> If any in-scope file changed since this plan was written, compare the
> "Current state" excerpts against the live code before proceeding; on a
> mismatch, treat it as a STOP condition.

## Status

- **Priority**: P1
- **Effort**: S
- **Risk**: LOW
- **Depends on**: none
- **Category**: tests
- **Planned at**: commit `37e2c15`, 2026-12-15

## Why this matters

`cargo test` and `cargo clippy` currently panic in `openvino-sys`'s build script on any machine without the OpenVINO SDK installed, blocking verification of all 16 pure-Rust unit tests (`src/plan.rs`, `src/stems.rs`, `src/stft.rs`, `src/demucs.rs`). Exposing an opt-in `runtime-linking` feature that forwards to `openvino/runtime-linking` lets tests, `cargo check`, and `cargo clippy` run anywhere—including GitHub Actions—while keeping default dynamic linking intact for release and `package.ps1` builds.

## Current state

- `Cargo.toml:1-18` — root package manifest; defines `openvino = "0.11"` with no `[features]` table:
  ```toml
  [package]
  name = "music-remover-poc"
  version = "0.1.0"
  edition = "2024"

  [[bin]]
  name = "music-remover"
  path = "src/main.rs"

  [dependencies]
  openvino = "0.11"
  anyhow = "1"
  rustfft = "6"
  num-complex = "0.4"
  clap = { version = "4", features = ["derive"] }

  [profile.release]
  opt-level = 3
  ```
- `openvino = "0.11.0"` already defines `runtime-linking = ["openvino-sys/runtime-linking"]` (verified in cargo registry manifest), which loads `openvino_c` at runtime via `libloading` instead of requiring the OpenVINO SDK at compile time.
- No `.github/workflows/` directory exists in the repository.

## Commands you will need

| Purpose   | Command | Expected on success |
|-----------|---------|---------------------|
| Unit tests | `cargo test --features runtime-linking` | exit 0, 16 passed, 0 failed |
| Lint      | `cargo clippy --all-targets --features runtime-linking -- -D warnings` | exit 0 |
| Format    | `cargo fmt --check` | exit 0 |
| YAML check | `python3 -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"` | exit 0 |

## Scope

**In scope** (the only files you should modify):
- `Cargo.toml`
- `Cargo.lock` (updated automatically by Cargo for `libloading` under `runtime-linking`)
- `.github/workflows/ci.yml` (create)

**Out of scope** (do NOT touch, even though they look related):
- `src/*.rs` — do not edit Rust source files in this plan; if `clippy` or `cargo fmt --check` fails on existing `src/*.rs`, treat that as a STOP condition and report the output.
- `launcher/` — separate Cargo package with no `openvino` dependency.
- `package.ps1`, `install.sh` — release builds should continue using default dynamic linking.

## Git workflow

- Branch: `advisor/001-runtime-linking-and-ci-baseline`
- Commit per logical unit using short imperative messages (matching `37e2c15 Initial commit: music-remover CLI`), e.g. `Add runtime-linking feature for OpenVINO` and `Add GitHub Actions CI workflow`.
- Do NOT push or open a PR unless the operator instructed it.

## Steps

### Step 1: Add opt-in `runtime-linking` feature to `Cargo.toml`

Add a `[features]` section to `Cargo.toml` with default features left empty:

```toml
[features]
runtime-linking = ["openvino/runtime-linking"]
```

Do not add `default = ["runtime-linking"]`; Windows `package.ps1` and local OpenVINO SDK builds rely on default dynamic linking.

**Verify**: `cargo test --features runtime-linking` → exits 0 and runs all 16 existing unit tests (`plan::tests`, `stems::tests`, `stft::tests`, `demucs::tests`).

### Step 2: Check clippy and rustfmt baseline

Run `cargo clippy --all-targets --features runtime-linking -- -D warnings` and `cargo fmt --check` against the untouched `src/*.rs` files to confirm the CI commands will pass on `master`.

**Verify**:
- `cargo clippy --all-targets --features runtime-linking -- -D warnings` → exits 0.
- `cargo fmt --check` → exits 0.

### Step 3: Create `.github/workflows/ci.yml`

Create `.github/workflows/ci.yml` to run on `push` and `pull_request` on `ubuntu-latest`:
- Checkout with `actions/checkout@v4`.
- Install `ffmpeg` (for `media.rs` integration tests in later plans) via `sudo apt-get update && sudo apt-get install -y ffmpeg`.
- Install Rust stable with `dtolnay/rust-toolchain@stable` (`components: clippy, rustfmt`).
- Cache Cargo dependencies with `Swatinem/rust-cache@v2`.
- Run:
  1. `cargo fmt --check`
  2. `cargo clippy --all-targets --features runtime-linking -- -D warnings`
  3. `cargo test --features runtime-linking`

**Verify**: `python3 -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"` → exits 0 (or `ruby -ryaml -e "YAML.load_file('.github/workflows/ci.yml')"` if PyYAML is absent).

## Test plan

- Existing 16 unit tests in `src/plan.rs`, `src/stems.rs`, `src/stft.rs`, and `src/demucs.rs` serve as the verification suite.
- Verification: `cargo test --features runtime-linking` → exits 0, all 16 tests pass.

## Done criteria

Machine-checkable. ALL must hold:

- [ ] `cargo test --features runtime-linking` exits 0 with all 16 existing tests passing
- [ ] `cargo clippy --all-targets --features runtime-linking -- -D warnings` exits 0
- [ ] `cargo fmt --check` exits 0
- [ ] `.github/workflows/ci.yml` exists and is valid YAML
- [ ] Only `Cargo.toml`, `Cargo.lock`, `.github/workflows/ci.yml`, and `plans/README.md` are modified (`git status`)
- [ ] `plans/README.md` status row for 001 updated

## STOP conditions

Stop and report back (do not improvise) if:

- `openvino = "0.11"` fails to compile or link when `--features runtime-linking` is enabled.
- `cargo clippy --all-targets --features runtime-linking -- -D warnings` or `cargo fmt --check` fails on existing `src/*.rs` files (do NOT edit `src/*.rs` — report the exact diagnostics).
- `Cargo.toml` has changed since commit `37e2c15`.

## Maintenance notes

- Every subsequent Rust plan (`002`–`004`, `006`, `008`–`011`) uses `--features runtime-linking` in its verification gates.
- Keep `runtime-linking` opt-in unless the project intentionally switches Windows packaging (`package.ps1`) to runtime linking as well.
