# Plan 010: Default `--device` to `AUTO` with deterministic GPU-then-CPU selection

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git diff --stat 37e2c15..HEAD -- src/main.rs src/job.rs src/demucs.rs README.md install.sh`
> If any in-scope file changed since this plan was written, compare the
> "Current state" excerpts against the live code before proceeding; on a
> mismatch, treat it as a STOP condition.

## Status

- **Priority**: P2
- **Effort**: S
- **Risk**: LOW
- **Depends on**: `plans/001-runtime-linking-and-ci-baseline.md`
- **Category**: direction
- **Planned at**: commit `37e2c15`, 2026-12-15

## Why this matters

`--device` currently defaults to `"GPU"` (`src/main.rs:69`), which only works on Intel GPUs. Every Linux, AMD, or Nvidia user must pass `--device CPU` on every invocation (`README.md:100-101`, `install.sh:20`) or `compile_model` fails. Defaulting `--device` to `"AUTO"` and selecting `"GPU"` when an Intel GPU is reported by `available_devices()` (otherwise falling back to `"CPU"`) gives zero-flag portability while keeping explicit `--device GPU`/`CPU`/`NPU` strict.

## Current state

- `src/main.rs:68-70`:
  ```rust
      /// Inference device.
      #[arg(long, default_value = "GPU")]
      device: String,
  ```
- `src/job.rs:137-151`:
  ```rust
      let mut model = Demucs::new(
          &model_dir.to_string_lossy(),
          &spec.device,
          cache_str.as_deref(),
      )
      .context("initializing OpenVINO model")?;
      on_progress(Progress::ModelReady {
          device: spec.device.clone(),
          elapsed_secs: t_model.elapsed().as_secs_f32(),
          devices: model.available_devices()?,
          ...
      });
  ```
- `src/demucs.rs:58-122`:
  - `Demucs::new` creates `Core::new()`, optionally sets `CacheDir` for `&pick_device(device)`, reads the model, compiles for `pick_device(device)`, and creates `InferRequest`.
  - `Demucs::available_devices(&self)` converts `self.core.available_devices()?` into `Vec<String>`.
- `README.md:50, 97-102` and `install.sh:20` document passing `--device CPU` explicitly on Linux because `GPU` is the default.

## Commands you will need

| Purpose | Command | Expected on success |
|---------|---------|---------------------|
| Check   | `cargo check --features runtime-linking` | exit 0 |
| Tests   | `cargo test --features runtime-linking` | exit 0, all tests pass |
| Clippy  | `cargo clippy --all-targets --features runtime-linking -- -D warnings` | exit 0 |
| Format  | `cargo fmt --check` | exit 0 |

## Scope

**In scope** (the only files you should modify):
- `src/main.rs`
- `src/job.rs`
- `src/demucs.rs`
- `README.md`
- `install.sh`

**Out of scope** (do NOT touch, even though they look related):
- `src/media.rs`, `src/plan.rs`, `src/stems.rs`, `src/stft.rs`.
- `package.ps1`, `launcher/`.

## Git workflow

- Branch: `advisor/010-smart-device-fallback`
- Commit message style: `Default --device to AUTO with GPU-then-CPU selection`
- Do NOT push or open a PR unless the operator instructed it.

## Steps

### Step 1: Add pure `select_device` helper in `src/demucs.rs`

Add a pure helper function in `src/demucs.rs`:

```rust
/// Pick the target OpenVINO device. `"AUTO"` (case-insensitive) prefers `"GPU"` when
/// present in `available` (matching `"GPU"` or `"GPU.*"`), otherwise falls back to
/// `"CPU"`. Any explicit device name is returned unchanged so invalid/missing explicit
/// devices fail fast.
pub fn select_device(requested: &str, available: &[String]) -> String {
    if requested.eq_ignore_ascii_case("auto") {
        let has_gpu = available
            .iter()
            .any(|d| d == "GPU" || d.starts_with("GPU."));
        if has_gpu {
            "GPU".to_string()
        } else {
            "CPU".to_string()
        }
    } else {
        requested.to_string()
    }
}
```

Do **not** pass `"AUTO"` directly to OpenVINO's `compile_model`: OpenVINO's `AUTO` meta-plugin is optional on Linux and changes `CacheDir` and latency behavior. Resolving `"AUTO"` to `"GPU"` or `"CPU"` via `available_devices()` is deterministic and works everywhere.

### Step 2: Resolve device inside `Demucs::new` and expose `Demucs::device()`

In `src/demucs.rs`:
1. Extract `device_names(core: &Core) -> Result<Vec<String>>` from `available_devices(&self)` so `Demucs::new` can query available devices *before* `set_property` / `compile_model`.
2. In `Demucs::new`:
   - Query `let available = device_names(&core)?;`.
   - Compute `let resolved = select_device(device, &available);`.
   - Pass `&resolved` (via `pick_device(&resolved)`) to both `core.set_property(...)` and `core.compile_model(...)`.
   - Store `device: String` on `struct Demucs` and add `pub fn device(&self) -> &str { &self.device }`.

### Step 3: Report resolved device in `src/job.rs` and default `--device` to `"AUTO"` in `src/main.rs`

1. In `src/job.rs:143-151`, pass `device: model.device().to_string()` into `Progress::ModelReady` so the user always sees the actual device (`GPU` or `CPU`), not `"AUTO"`.
2. In `src/main.rs:68-70`, change `default_value = "GPU"` to `default_value = "AUTO"` and update the doc comment to `"Inference device (AUTO picks GPU if available, else CPU; or explicit GPU, CPU, NPU)."`.

### Step 4: Update `README.md` and `install.sh`

1. In `README.md:50`, update the `--device` row default to `AUTO` and description to `AUTO (GPU if available, else CPU), GPU, CPU, or NPU`.
2. In `README.md:97-102`, update the Linux example to `./target/release/music-remover clip.mp4` and explain that `AUTO` uses `CPU` when no Intel GPU is present (pass `--device CPU` only if overriding).
3. In `install.sh:20`, update the ready message from `music-remover --device CPU <input>` to `music-remover <input>`.

### Step 5: Add unit tests for `select_device` in `src/demucs.rs`

Add tests in `src/demucs.rs` (`mod tests`):
- `select_device_auto_prefers_gpu`: `("AUTO", &["CPU", "GPU"]) == "GPU"`, `("auto", &["CPU", "GPU.0"]) == "GPU"`.
- `select_device_auto_falls_back_to_cpu`: `("AUTO", &["CPU"]) == "CPU"`, `("AUTO", &[]) == "CPU"`.
- `select_device_explicit_is_strict`: `("GPU", &["CPU"]) == "GPU"`, `("NPU", &["CPU", "GPU"]) == "NPU"`.

**Verify**: `cargo test --features runtime-linking`, `cargo clippy --all-targets --features runtime-linking -- -D warnings`, `cargo fmt --check`, and `bash -n install.sh` → all exit 0.

## Test plan

- 3 new unit tests in `src/demucs.rs` (`select_device_auto_prefers_gpu`, `select_device_auto_falls_back_to_cpu`, `select_device_explicit_is_strict`).
- Verification: `cargo test --features runtime-linking` → exits 0, all tests pass.

## Done criteria

Machine-checkable. ALL must hold:

- [ ] `cargo test --features runtime-linking` exits 0 with the 3 new `select_device` tests passing
- [ ] `cargo clippy --all-targets --features runtime-linking -- -D warnings` exits 0
- [ ] `cargo fmt --check` exits 0
- [ ] `bash -n install.sh` exits 0
- [ ] Only `src/main.rs`, `src/job.rs`, `src/demucs.rs`, `README.md`, `install.sh`, and `plans/README.md` are modified (`git status`)
- [ ] `plans/README.md` status row for 010 updated

## STOP conditions

Stop and report back (do not improvise) if:

- `src/demucs.rs`, `src/job.rs`, or `src/main.rs` has drifted in a way that conflicts with these steps (note Plans 004/006/009 may have edited `main.rs` and `job.rs`; confirm the exact target lines still match).

## Maintenance notes

- Plan 011 (batch inputs & playlists) reuses `Demucs::new` once per batch, so `AUTO` resolution runs once at startup and logs the resolved device once.
