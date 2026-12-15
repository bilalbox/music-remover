# Plan 007: Compute launcher payload hash at build time

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git diff --stat 37e2c15..HEAD -- launcher/build.rs launcher/src/main.rs`
> If any in-scope file changed since this plan was written, compare the
> "Current state" excerpts against the live code before proceeding; on a
> mismatch, treat it as a STOP condition.

## Status

- **Priority**: P2
- **Effort**: S
- **Risk**: LOW
- **Depends on**: none
- **Category**: perf
- **Planned at**: commit `37e2c15`, 2026-12-15

## Why this matters

`launcher/src/main.rs` embeds the entire OpenVINO runtime + model (~150+ MB) via `include_dir!`, and `cache_base()` calls `payload_hash(&PAYLOAD)` on **every** invocation before checking `.ready`. That forces the OS to page in and hash ~150+ MB from the `.exe` on every warm launch just to compute the directory name. Additionally, `let _ = std::fs::write(&marker, b"ok");` silently ignores marker write failures (causing repeated full extractions), and the top comment still refers to `rt-<bytes>`. Computing the content hash at build time in `launcher/build.rs` eliminates the runtime hashing overhead completely.

## Current state

- `launcher/Cargo.toml:1-19`: separate Cargo package (`name = "music-remover-portable"`, `edition = "2021"`), depends on `include_dir = "0.7"` and `rayon = "1"`.
- `launcher/src/main.rs:1-33`:
  ```rust
  // The whole runtime (exe + OpenVINO DLLs + model) is embedded from ./payload at build
  // time. On first run it is unpacked to %LOCALAPPDATA%\music-remover\rt-<bytes>\ (keyed by
  // payload size, so a new build re-extracts). Subsequent runs skip straight to launching
  // the inner exe, forwarding all args, stdio, and exit code.
  ...
  fn main() {
      let base = cache_base();
      let marker = base.join(".ready");
      if !marker.exists() {
          eprintln!(
              "music-remover: first run — unpacking runtime to {} ...",
              base.display()
          );
          if let Err(e) = std::fs::create_dir_all(&base).and_then(|_| extract(&PAYLOAD, &base)) {
              eprintln!("failed to unpack runtime: {e}");
              std::process::exit(1);
          }
          let _ = std::fs::write(&marker, b"ok");
      }
  ```
- `launcher/src/main.rs:71-90`:
  ```rust
  fn cache_base() -> PathBuf {
      let root = std::env::var_os("LOCALAPPDATA")
          .map(PathBuf::from)
          .unwrap_or_else(std::env::temp_dir);
      root.join("music-remover").join(format!("rt-{:016x}", payload_hash(&PAYLOAD)))
  }

  fn payload_hash(dir: &Dir) -> u64 { ... }
  ```
- Note: `launcher/payload/` is gitignored (`.gitignore:7`) and only populated during `package.ps1 -SingleFile`.

## Commands you will need

| Purpose | Command | Expected on success |
|---------|---------|---------------------|
| Launcher check | `cargo check --manifest-path launcher/Cargo.toml` | exit 0 (when `launcher/payload` exists) |
| Launcher clippy | `cargo clippy --manifest-path launcher/Cargo.toml --all-targets -- -D warnings` | exit 0 (when `launcher/payload` exists) |
| Launcher format | `cargo fmt --manifest-path launcher/Cargo.toml --check` | exit 0 |

## Scope

**In scope** (the only files you should modify):
- `launcher/build.rs` (create)
- `launcher/src/main.rs`

**Out of scope** (do NOT touch, even though they look related):
- `package.ps1`, `src/*.rs`, root `Cargo.toml`.
- Do NOT leave a `launcher/payload/` directory behind after verification.

## Git workflow

- Branch: `advisor/007-launcher-build-time-payload-hash`
- Commit message style: `Compute launcher payload hash at build time`
- Do NOT push or open a PR unless the operator instructed it.

## Steps

### Step 1: Create `launcher/build.rs`

Create `launcher/build.rs` using only `std` (zero extra build dependencies):
1. Locate `payload_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("payload")`.
2. Emit `println!("cargo:rerun-if-changed={}", payload_dir.display());`.
3. Recursively collect all files under `payload_dir` as `(relative_path_string_with_forward_slashes, full_path)`, sort by relative path so the hash is OS/filesystem-order independent. (If `payload_dir` does not exist, emit a clear `panic!("launcher/payload missing — run via package.ps1 -SingleFile")` since `include_dir!` also requires it.)
4. Hash each `(rel_path, file_bytes)` using a deterministic 64-bit FNV-1a hasher (so the hash is stable across Rust compiler versions, unlike `DefaultHasher`), and emit `cargo:rerun-if-changed=<file>` for each file (or rely on directory + file rerun directives).
5. Emit `println!("cargo:rustc-env=PAYLOAD_HASH={hash:016x}");`.

### Step 2: Update `launcher/src/main.rs`

1. Update the header comment (`lines 4-5`) from `rt-<bytes>\ (keyed by payload size, ...)` to `rt-<hash>\ (keyed by build-time content hash, ...)`.
2. In `cache_base()`: replace `format!("rt-{:016x}", payload_hash(&PAYLOAD))` with `concat!("rt-", env!("PAYLOAD_HASH"))`.
3. Remove `payload_hash` and the now-unused `std::collections::hash_map::DefaultHasher` and `std::hash::{Hash, Hasher}` imports.
4. In `main()` (`line 31`): handle the result of `std::fs::write(&marker, b"ok")`:
   ```rust
   if let Err(e) = std::fs::write(&marker, b"ok") {
       eprintln!("warning: failed to write {}: {e}", marker.display());
   }
   ```

### Step 3: Verify in an isolated temporary `launcher/payload` check

Because `include_dir!("$CARGO_MANIFEST_DIR/payload")` requires `launcher/payload` at compile time:
1. Create a temporary `launcher/payload/.placeholder` (`mkdir -p launcher/payload && : > launcher/payload/.placeholder`).
2. Run `cargo clippy --manifest-path launcher/Cargo.toml --all-targets -- -D warnings` and `cargo fmt --manifest-path launcher/Cargo.toml --check`.
3. Remove `launcher/payload` (`rm -rf launcher/payload`) immediately after verification so `git status` has no leftover untracked payload files.

**Verify**: Both `clippy` and `fmt --check` exit 0, and `git status` shows only `launcher/build.rs`, `launcher/src/main.rs` (and `plans/README.md`).

## Test plan

- `cargo clippy --manifest-path launcher/Cargo.toml --all-targets -- -D warnings` passes with temporary `launcher/payload`.
- `cargo fmt --manifest-path launcher/Cargo.toml --check` passes.

## Done criteria

Machine-checkable. ALL must hold:

- [ ] `launcher/build.rs` exists and emits `cargo:rustc-env=PAYLOAD_HASH=...`
- [ ] `grep -rn "payload_hash" launcher/src/` returns no matches
- [ ] `cargo clippy --manifest-path launcher/Cargo.toml --all-targets -- -D warnings` exits 0 (with temporary `launcher/payload`, removed afterward)
- [ ] `cargo fmt --manifest-path launcher/Cargo.toml --check` exits 0
- [ ] No `launcher/payload` directory remains in `git status`
- [ ] Only `launcher/build.rs`, `launcher/src/main.rs`, and `plans/README.md` are modified (`git status`)
- [ ] `plans/README.md` status row for 007 updated

## STOP conditions

Stop and report back (do not improvise) if:

- `launcher/src/main.rs` or `launcher/Cargo.toml` has changed since commit `37e2c15`.
- `launcher/Cargo.lock` cannot be resolved offline (if `include_dir`/`rayon` are not cached on the build machine, report that `launcher` dependencies aren't cached).

## Maintenance notes

- `package.ps1 -SingleFile` populates `launcher/payload` before running `cargo build --release --manifest-path launcher/Cargo.toml`, so `build.rs` will always see the real payload during packaging.
