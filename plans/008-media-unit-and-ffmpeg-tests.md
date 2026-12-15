# Plan 008: Add unit and synthetic-ffmpeg tests for `src/media.rs`

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git diff --stat 37e2c15..HEAD -- src/media.rs`
> Note: Plans 002 and 003 also modify `src/media.rs` and are prerequisites for this plan. Verify `src/media.rs` reflects Plans 002 and 003 before starting.

## Status

- **Priority**: P2
- **Effort**: M
- **Risk**: LOW
- **Depends on**: `plans/001-runtime-linking-and-ci-baseline.md`, `plans/002-ffmpeg-buffered-stdin-and-stderr-drain.md`, `plans/003-ffprobe-attached-pic-and-status-check.md`, `plans/006-unique-temp-dir.md`
- **Category**: tests
- **Planned at**: commit `37e2c15`, 2026-12-15

## Why this matters

`src/media.rs` (298 lines) owns all external media I/O (`yt-dlp`, `ffprobe`, `ffmpeg`, and raw RIFF WAV serialization) yet has zero tests. Adding pure unit tests for WAV/PCM serialization plus synthetic `ffmpeg`-fixture integration tests (no network calls) locks in the fixes from Plans 002 and 003 and protects the highest-risk I/O boundary against regressions. Also adds a `u32` overflow guard to `write_wav` (`src/media.rs:143`) so >4 GiB audio fails cleanly instead of wrapping.

## Current state

- `src/media.rs:136-167` (`write_wav`):
  ```rust
  pub fn write_wav(path: &Path, audio: &Stereo) -> Result<()> {
      debug_assert_eq!(audio.left.len(), audio.right.len());
      let n = audio.len();
      const CHANNELS: u32 = 2;
      const BITS_PER_SAMPLE: u32 = 16;
      let block_align = CHANNELS * BITS_PER_SAMPLE / 8;
      let byte_rate = SAMPLE_RATE * block_align;
      let data_len = n as u32 * block_align;
  ```
  `n as u32 * block_align` silently truncates/wraps if `n` exceeds the 4 GiB RIFF WAV limit.
- `src/media.rs:179-184` (`wants_bitrate`):
  ```rust
  fn wants_bitrate(format: &str) -> bool {
      matches!(
          format.to_ascii_lowercase().as_str(),
          "mp3" | "m4a" | "aac" | "opus" | "ogg" | "webm"
      )
  }
  ```
- Plans 002 and 003 (prerequisites) will have already added `run_ffmpeg_with_audio_stdin`, updated `has_video_stream` to `-select_streams V` + status check, and started `#[cfg(test)] mod tests` in `src/media.rs`.
- `tempfile = "3"` is available from Plan 006.

## Commands you will need

| Purpose   | Command | Expected on success |
|-----------|---------|---------------------|
| Check     | `cargo check --features runtime-linking` | exit 0 |
| Tests     | `cargo test --features runtime-linking` | exit 0, all tests pass |
| Clippy    | `cargo clippy --all-targets --features runtime-linking -- -D warnings` | exit 0 |
| Format    | `cargo fmt --check` | exit 0 |

## Scope

**In scope** (the only files you should modify):
- `src/media.rs`

**Out of scope** (do NOT touch, even though they look related):
- `src/demucs.rs`, `src/job.rs`, `src/plan.rs`, `src/main.rs`.
- Live network tests calling `yt-dlp` — tests must be 100% offline using `ffmpeg -f lavfi` synthetic fixtures.

## Git workflow

- Branch: `advisor/008-media-unit-and-ffmpeg-tests`
- Commit message style: `Add unit and synthetic ffmpeg tests for media module`
- Do NOT push or open a PR unless the operator instructed it.

## Steps

### Step 1: Add RIFF WAV 4 GiB overflow guard in `write_wav`

In `src/media.rs:138-145`:
```rust
let n_u32 = u32::try_from(n).context("audio too long for WAV (exceeds 4 GiB RIFF limit)")?;
let data_len = n_u32
    .checked_mul(block_align)
    .and_then(|d| d.checked_add(36).map(|_| d))
    .context("audio too long for WAV (exceeds 4 GiB RIFF limit)")?;
```
Use `data_len` as before for `36 + data_len` and `Vec::with_capacity(44 + data_len as usize)`.

**Verify**: `cargo check --features runtime-linking` → exits 0.

### Step 2: Expand `#[cfg(test)] mod tests` in `src/media.rs`

Building on the test module started in Plans 002/003, ensure all of the following tests exist and pass (using `tempfile::tempdir()` for fixture isolation):

1. **Pure unit tests**:
   - `write_wav_header_and_clamping`: writes a 4-sample `Stereo` containing `[0.0, 0.5, 1.5, -1.5]`, reads raw bytes, asserts `RIFF` / `WAVE` / `fmt ` / `data` markers, `SAMPLE_RATE`, `2` channels, `16` bits/sample, `data_len == 16`, and clamped `i16` values (`32767` for `1.5`, `-32767` for `-1.5`).
   - `wants_bitrate_matches_lossy_formats`: asserts `true` for `mp3`, `MP3`, `m4a`, `aac`, `opus`, `ogg`, `webm` and `false` for `wav`, `flac`.
   - `write_f32le_stereo_interleaves_little_endian` (from Plan 002).
2. **Synthetic `ffmpeg` integration tests** (generate 0.2 s fixtures via `ffmpeg -v error -y -f lavfi ...`):
   - `decode_roundtrips_write_wav`: writes a 0.2 s 440 Hz stereo sine wave via `write_wav`, decodes via `decode`, asserts `decoded.len() == original.len()` and max sample diff `< 1e-3`.
   - `encode_mp3_and_flac_decode_back`: encodes 0.2 s stereo sine to `.mp3` and `.flac`, asserts files are non-empty and `decode` succeeds with expected approximate duration.
   - `remux_replaces_audio_in_mp4_and_webm`: generates a 0.2 s `testsrc` `.mp4` (and `.webm` if `libvpx`/`libopus` available, or `.mp4` with `libx264`/`mpeg4`), calls `remux` with `RemuxOpts`, asserts output exists, `has_video_stream(&out) == Ok(true)`, and `decode(&out)` succeeds.
   - Keep Plan 002's `encode_invalid_target_surfaces_ffmpeg_stderr` and Plan 003's `has_video_stream_*` tests.

**Verify**: `cargo test --features runtime-linking` → exits 0, all tests pass.

## Test plan

- Run `cargo test --features runtime-linking` — all existing tests plus the new `media::tests` pass.
- Verification: `cargo test --features runtime-linking` and `cargo clippy --all-targets --features runtime-linking -- -D warnings` → exit 0.

## Done criteria

Machine-checkable. ALL must hold:

- [ ] `cargo test --features runtime-linking` exits 0 with all `media::tests` passing
- [ ] `cargo clippy --all-targets --features runtime-linking -- -D warnings` exits 0
- [ ] `cargo fmt --check` exits 0
- [ ] Only `src/media.rs` and `plans/README.md` are modified (`git status`)
- [ ] `plans/README.md` status row for 008 updated

## STOP conditions

Stop and report back (do not improvise) if:

- Plans 002, 003, or 006 have not landed yet (`tempfile` or Plan 002/003 changes missing).
- `ffmpeg` on the test host lacks a required encoder for the synthetic fixture (e.g., `libx264` — try `mpeg4` for `.mp4`, or report the exact `ffmpeg` codec error).

## Maintenance notes

- CI (`.github/workflows/ci.yml` from Plan 001) installs `ffmpeg`, so these integration tests run automatically on every PR.
