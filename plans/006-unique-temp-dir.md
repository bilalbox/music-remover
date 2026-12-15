# Plan 006: Replace predictable PID-only TempDir with unique `tempfile::TempDir`

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git diff --stat 37e2c15..HEAD -- Cargo.toml Cargo.lock src/job.rs`
> If any in-scope file changed since this plan was written, compare the
> "Current state" excerpts against the live code before proceeding; on a
> mismatch, treat it as a STOP condition.

## Status

- **Priority**: P2
- **Effort**: S
- **Risk**: LOW
- **Depends on**: `plans/001-runtime-linking-and-ci-baseline.md`
- **Category**: security
- **Planned at**: commit `37e2c15`, 2026-12-15

## Why this matters

`src/job.rs:228-258` implements a custom `TempDir` using `/tmp/music-remover-<pid>` and `create_dir_all`. Because the path is predictable and reused across runs whenever PIDs wrap (or when `--keep-temp` preserved an earlier directory), a new run can collide with an existing `--keep-temp` directory—causing `media::fetch`'s `source.*` scan to fail on multiple files or deleting previously kept stems on `Drop`—and is vulnerable to `/tmp` symlink/pre-creation races on multi-user systems. Switching to `tempfile::Builder` creates an exclusive `0700` directory with a random suffix.

## Current state

- `Cargo.toml:10-15`:
  ```toml
  [dependencies]
  openvino = "0.11"
  anyhow = "1"
  rustfft = "6"
  num-complex = "0.4"
  clap = { version = "4", features = ["derive"] }
  ```
- `src/job.rs:80`, `204-207`:
  ```rust
      let mut work = TempDir::new()?;
  ...
      if spec.keep_temp {
          on_progress(Progress::KeepingTemp(work.path().to_path_buf()));
          work.keep();
      }
  ```
- `src/job.rs:228-258`:
  ```rust
  struct TempDir {
      path: PathBuf,
      keep: bool,
  }

  impl TempDir {
      fn new() -> Result<Self> {
          let p = std::env::temp_dir().join(format!("music-remover-{}", std::process::id()));
          std::fs::create_dir_all(&p)?;
          Ok(Self {
              path: p,
              keep: false,
          })
      }
      ...
  ```

## Commands you will need

| Purpose   | Command | Expected on success |
|-----------|---------|---------------------|
| Check     | `cargo check --features runtime-linking` | exit 0 |
| Tests     | `cargo test --features runtime-linking` | exit 0, all tests pass |
| Clippy    | `cargo clippy --all-targets --features runtime-linking -- -D warnings` | exit 0 |
| Format    | `cargo fmt --check` | exit 0 |

## Scope

**In scope** (the only files you should modify):
- `Cargo.toml`
- `Cargo.lock`
- `src/job.rs`

**Out of scope** (do NOT touch, even though they look related):
- `src/media.rs`, `src/plan.rs`, `src/main.rs`.

## Git workflow

- Branch: `advisor/006-unique-temp-dir`
- Commit message style: `Use tempfile::Builder for unique per-job temp directories`
- Do NOT push or open a PR unless the operator instructed it.

## Steps

### Step 1: Add `tempfile` dependency

Add `tempfile = "3"` under `[dependencies]` in `Cargo.toml`.

**Verify**: `cargo check --features runtime-linking` → exits 0.

### Step 2: Replace custom `TempDir` in `src/job.rs`

1. Remove `struct TempDir` and its `impl` / `Drop` (`src/job.rs:228-258`).
2. Add a small helper `fn create_work_dir() -> Result<tempfile::TempDir>`:
   ```rust
   fn create_work_dir() -> Result<tempfile::TempDir> {
       tempfile::Builder::new()
           .prefix("music-remover-")
           .tempdir()
           .context("creating temporary work directory")
   }
   ```
3. In `job::run`:
   - `let work = create_work_dir()?;` (no longer needs `mut` if using `work.keep()`).
   - At lines 204–207:
     ```rust
     if spec.keep_temp {
         let kept_dir = work.keep();
         on_progress(Progress::KeepingTemp(kept_dir));
     }
     ```
     Note: Check whether the resolved `tempfile` version in `Cargo.lock` provides `TempDir::keep(self) -> PathBuf` (added in `tempfile 3.15`). If an older `3.x` was resolved, `work.into_path()` is the equivalent, or specify `tempfile = "3.15"` in `Cargo.toml`.

**Verify**: `cargo clippy --all-targets --features runtime-linking -- -D warnings` → exits 0.

### Step 3: Add unit tests in `src/job.rs`

Add `#[cfg(test)] mod tests` to `src/job.rs` testing:
1. `work_dirs_are_unique_and_cleaned_on_drop`: creates two `create_work_dir()` instances simultaneously, asserts their paths differ and exist, drops one and asserts its path no longer exists.
2. `work_dir_keep_preserves_directory`: calls `.keep()` on a `create_work_dir()`, asserts the directory still exists on disk, then removes it in test cleanup.

**Verify**: `cargo test --features runtime-linking` → exits 0, all tests pass.

## Test plan

- 2 new unit tests in `src/job.rs` (`work_dirs_are_unique_and_cleaned_on_drop`, `work_dir_keep_preserves_directory`).
- Verification: `cargo test --features runtime-linking` → exits 0, all tests pass.

## Done criteria

Machine-checkable. ALL must hold:

- [ ] `cargo test --features runtime-linking` exits 0 with the 2 new `job::tests` passing
- [ ] `cargo clippy --all-targets --features runtime-linking -- -D warnings` exits 0
- [ ] `cargo fmt --check` exits 0
- [ ] `grep -rn "std::process::id()" src/` returns no matches
- [ ] Only `Cargo.toml`, `Cargo.lock`, `src/job.rs`, and `plans/README.md` are modified (`git status`)
- [ ] `plans/README.md` status row for 006 updated

## STOP conditions

Stop and report back (do not improvise) if:

- `src/job.rs` has changed since commit `37e2c15` in a way that conflicts with these steps (e.g., if Plan 004 already modified `job.rs`, verify only lines 80, 204–207, 228–258 and proceed if those match).
- `cargo` cannot resolve `tempfile` (e.g. offline environment without cached crate).

## Maintenance notes

- Plan 011 (batch inputs & playlists) will create a fresh `create_work_dir()` per item so intermediate downloads are cleaned up between items instead of accumulating across a playlist.
