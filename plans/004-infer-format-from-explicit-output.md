# Plan 004: Infer audio format and container from explicit `-o` extension

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git diff --stat 37e2c15..HEAD -- src/main.rs src/job.rs src/plan.rs`
> If any in-scope file changed since this plan was written, compare the
> "Current state" excerpts against the live code before proceeding; on a
> mismatch, treat it as a STOP condition.

## Status

- **Priority**: P1
- **Effort**: S
- **Risk**: LOW
- **Depends on**: `plans/001-runtime-linking-and-ci-baseline.md`
- **Category**: bug
- **Planned at**: commit `37e2c15`, 2026-12-15

## Why this matters

Currently `--audio-format` defaults to `"wav"` and `--container` defaults to `Container::Mp4` in `Cli`. When a user runs `music-remover lecture.m4a -o cleaned.mp3` without also passing `--audio-format mp3`, `media::encode` sees `format == "wav"` (`src/media.rs:189`) and silently writes uncompressed 16-bit WAV bytes into `cleaned.mp3`. Likewise, `-o out.webm` without `--container webm` muxes AAC + `-movflags +faststart` into a `.webm` path. Inferring format/container from `-o`'s extension when the corresponding flag is omitted prevents silently corrupt outputs.

## Current state

- `src/main.rs:52-58`:
  ```rust
      /// Audio codec/container for audio output (e.g. wav, mp3, m4a, flac, opus).
      #[arg(long, default_value = "wav")]
      audio_format: String,

      /// Video output container. `webm` pairs well with Opus and yt-dlp WebM sources.
      #[arg(long, value_enum, default_value_t = Container::Mp4)]
      container: Container,
  ```
- `src/plan.rs:72-118`:
  ```rust
  pub struct Plan {
      pub out_video: bool,
      pub out_path: PathBuf,
  }

  impl Plan {
      pub fn resolve(
          mode: Mode,
          keep: Keep,
          audio_format: &str,
          container: Container,
          explicit_output: Option<PathBuf>,
          source_has_video: bool,
          title: &str,
          dir: &Path,
      ) -> Result<Self> {
  ```
- `src/job.rs:110-123` and `src/job.rs:187-202`:
  ```rust
      let plan = Plan::resolve(
          spec.mode,
          spec.keep,
          &spec.audio_format,
          spec.container,
          spec.output.clone(),
          source_has_video,
          &title,
          &default_dir,
      )?;
      let audio_codec = spec
          .audio_codec
          .unwrap_or_else(|| spec.container.default_codec());
  ```
  and:
  ```rust
      if plan.out_video {
          media::remux(
              &media_path,
              &kept,
              &plan.out_path,
              &RemuxOpts {
                  container: spec.container,
                  codec: audio_codec,
                  bitrate: &spec.audio_bitrate,
              },
          )
          .context("remuxing video")?;
      } else {
          media::encode(&kept, &plan.out_path, &spec.audio_format, &spec.audio_bitrate)
              .context("encoding audio")?;
      }
  ```
- Vocabulary (`CONTEXT.md`): **Plan** is "The output decision only: whether to produce video, and where to write the file. Does not select stems." Extending `Plan` with the resolved `audio_format` and `container` keeps all pure output-shape decisions in `Plan::resolve`.

## Commands you will need

| Purpose   | Command | Expected on success |
|-----------|---------|---------------------|
| Check     | `cargo check --features runtime-linking` | exit 0 |
| Tests     | `cargo test --features runtime-linking` | exit 0, all tests pass |
| Clippy    | `cargo clippy --all-targets --features runtime-linking -- -D warnings` | exit 0 |
| Format    | `cargo fmt --check` | exit 0 |

## Scope

**In scope** (the only files you should modify):
- `src/main.rs`
- `src/job.rs`
- `src/plan.rs`

**Out of scope** (do NOT touch, even though they look related):
- `src/media.rs` — `encode` and `remux` already accept `&str` and `Container`.
- `src/demucs.rs`, `src/stems.rs`, `src/stft.rs`.

## Git workflow

- Branch: `advisor/004-infer-format-from-explicit-output`
- Commit message style: `Infer audio format and video container from -o extension`
- Do NOT push or open a PR unless the operator instructed it.

## Steps

### Step 1: Make `audio_format` and `container` optional in `Cli` and `JobSpec`

1. In `src/main.rs:52-58`, change `Cli::audio_format` to `Option<String>` and `Cli::container` to `Option<Container>`. Update doc comments to note the defaults (`wav` / `mp4`, or inferred from `-o` extension when omitted).
2. In `src/job.rs:33-35`, update `JobSpec::audio_format: Option<String>` and `JobSpec::container: Option<Container>`.

**Verify**: `cargo check --features runtime-linking` fails only at `Plan::resolve` call site until Step 2 (or do Steps 1–3 together before checking).

### Step 2: Resolve `audio_format` and `container` inside `Plan::resolve` (`src/plan.rs`)

1. Add `pub audio_format: String` and `pub container: Container` to `pub struct Plan`.
2. Change `Plan::resolve` parameters `audio_format: Option<&str>` and `container: Option<Container>`.
3. Resolution rules:
   - `resolved_audio_format`:
     - If `audio_format` is `Some(f)` → `f.to_string()`.
     - Else if `explicit_output` is `Some(ref p)` and `!out_video` → `p.extension().and_then(|e| e.to_str()).filter(|e| !e.is_empty()).map(|e| e.to_ascii_lowercase()).unwrap_or_else(|| "wav".to_string())`.
     - Else → `"wav".to_string()`.
   - `resolved_container`:
     - If `container` is `Some(c)` → `c`.
     - Else if `explicit_output` is `Some(ref p)` and `out_video` → match `p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref()`: `Some("webm") => Container::Webm`, `_ => Container::Mp4`.
     - Else → `Container::Mp4`.
4. Use `resolved_container.ext()` and `&resolved_audio_format` when deriving `out_path` if `explicit_output` is `None`.

### Step 3: Update `src/job.rs` to consume `plan.container` and `plan.audio_format`

In `src/job.rs:110-123` and `187-202`:
- Pass `spec.audio_format.as_deref()` and `spec.container` to `Plan::resolve`.
- Compute `let audio_codec = spec.audio_codec.unwrap_or_else(|| plan.container.default_codec());` (note `plan.container`, not `spec.container`).
- Pass `plan.container` to `RemuxOpts` and `&plan.audio_format` to `media::encode`.

**Verify**: `cargo clippy --all-targets --features runtime-linking -- -D warnings` → exits 0.

### Step 4: Update existing tests and add inference tests in `src/plan.rs`

Update the existing `Plan::resolve` calls in `src/plan.rs:144-246` to pass `None` or `Some(...)`, and add unit tests covering:
- `infer_audio_format_from_explicit_output`: `-o /custom/name.mp3` with `audio_format: None` → `plan.audio_format == "mp3"`; `.FLAC` → `"flac"`; no extension (`/custom/name`) → `"wav"`.
- `infer_container_from_explicit_output`: `-o /custom/name.webm` with `container: None` and `source_has_video: true` → `plan.container == Container::Webm`; `-o /custom/name.mp4` → `Container::Mp4`.
- `explicit_flag_overrides_output_extension`: `-o /custom/name.dat` with `audio_format: Some("flac")` → `plan.audio_format == "flac"`.

**Verify**: `cargo test --features runtime-linking` → exits 0, all tests pass.

## Test plan

- Existing 5 tests in `src/plan.rs` updated for `Option` signature.
- 3 new tests in `src/plan.rs` (`infer_audio_format_from_explicit_output`, `infer_container_from_explicit_output`, `explicit_flag_overrides_output_extension`).
- Verification: `cargo test --features runtime-linking` → exits 0, all tests pass.

## Done criteria

Machine-checkable. ALL must hold:

- [ ] `cargo test --features runtime-linking` exits 0 with all `plan::tests` passing
- [ ] `cargo clippy --all-targets --features runtime-linking -- -D warnings` exits 0
- [ ] `cargo fmt --check` exits 0
- [ ] Only `src/main.rs`, `src/job.rs`, `src/plan.rs`, and `plans/README.md` are modified (`git status`)
- [ ] `plans/README.md` status row for 004 updated

## STOP conditions

Stop and report back (do not improvise) if:

- `src/main.rs`, `src/job.rs`, or `src/plan.rs` has changed since commit `37e2c15` in a way that conflicts with these steps.
- Any test in `src/plan.rs` or other modules fails after the refactor.

## Maintenance notes

- Plan 011 (batch inputs & playlists) will call `Plan::resolve` per item; keeping `audio_format` and `container` resolved inside `Plan` makes batch/directory output resolution straightforward.
