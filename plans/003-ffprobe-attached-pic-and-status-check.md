# Plan 003: Fix ffprobe cover-art misclassification and status check

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git diff --stat 37e2c15..HEAD -- src/media.rs`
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

`media::has_video_stream` passes `-select_streams v` to `ffprobe`, which matches embedded album cover art (`attached_pic` streams in MP3/M4A/FLAC files). As a result, `Mode::Auto` treats audio files with cover art as videos and tries to remux them into `.mp4` (`Plan::resolve`), failing or producing broken output. Additionally, `has_video_stream` never checks `out.status.success()`, silently returning `Ok(false)` on corrupt or unreadable files instead of surfacing the `ffprobe` error.

## Current state

- `src/media.rs:79-95`:
  ```rust
  pub fn has_video_stream(path: &Path) -> Result<bool> {
      let out = Command::new("ffprobe")
          .args([
              "-v",
              "error",
              "-select_streams",
              "v",
              "-show_entries",
              "stream=codec_type",
              "-of",
              "csv=p=0",
          ])
          .arg(path)
          .output()
          .context("spawning ffprobe")?;
      Ok(String::from_utf8_lossy(&out.stdout).contains("video"))
  }
  ```
- In FFmpeg/ffprobe stream specifiers, lowercase `v` matches all video streams including `attached_pic` (album art), whereas uppercase `V` matches video streams that are **not** attached pictures, still thumbnails, or timed thumbnails.
- Repo conventions: `anyhow::{bail, Context, Result}` (`src/media.rs:9`).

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
- `src/plan.rs`, `src/job.rs`, `src/main.rs` — `has_video_stream`'s signature `Result<bool>` is unchanged.

## Git workflow

- Branch: `advisor/003-ffprobe-attached-pic-and-status-check`
- Commit message style: `Ignore attached_pic cover art and check ffprobe status in has_video_stream`
- Do NOT push or open a PR unless the operator instructed it.

## Steps

### Step 1: Switch `-select_streams v` to `V` and check `out.status.success()`

In `src/media.rs:79-95`:
1. Change `"-select_streams", "v"` to `"-select_streams", "V"`.
2. Before parsing `stdout`, check `out.status`:
   ```rust
   if !out.status.success() {
       bail!(
           "ffprobe failed for {}: {}",
           path.display(),
           String::from_utf8_lossy(&out.stderr).trim()
       );
   }
   ```
3. Return `Ok(String::from_utf8_lossy(&out.stdout).lines().any(|l| l.trim() == "video"))` (or `.contains("video")`; `.lines().any(|l| l.trim() == "video")` is cleaner).

**Verify**: `cargo check --features runtime-linking` → exits 0.

### Step 2: Add `has_video_stream` tests using synthetic `ffmpeg` fixtures

In `src/media.rs` (`#[cfg(test)] mod tests`), add tests (using a unique temp dir cleaned up after the test; skip gracefully or require `ffmpeg`+`ffprobe` on `PATH`):
1. `has_video_stream_true_for_video_mp4`: generate a 0.1 s `testsrc` + `sine` MP4 with `ffmpeg`, assert `has_video_stream(&mp4) == Ok(true)`.
2. `has_video_stream_false_for_audio_with_cover_art`: generate a 0.1 s `sine` MP3 with an attached `mjpeg` frame (`-map 0:a -map 1:v -c:a libmp3lame -c:v mjpeg -disposition:v:0 attached_pic`), assert `has_video_stream(&mp3) == Ok(false)`.
3. `has_video_stream_errors_on_missing_file`: assert `has_video_stream(Path::new("/nonexistent/file.mp4")).is_err()`.

**Verify**: `cargo test --features runtime-linking` → exits 0, all tests pass.

## Test plan

- New tests in `src/media.rs`:
  - `has_video_stream_true_for_video_mp4`
  - `has_video_stream_false_for_audio_with_cover_art`
  - `has_video_stream_errors_on_missing_file`
- Verification: `cargo test --features runtime-linking` → exits 0, all tests pass.

## Done criteria

Machine-checkable. ALL must hold:

- [ ] `grep -n '"V"' src/media.rs` matches the `-select_streams` argument in `has_video_stream`
- [ ] `cargo test --features runtime-linking` exits 0 with the 3 new `has_video_stream` tests passing
- [ ] `cargo clippy --all-targets --features runtime-linking -- -D warnings` exits 0
- [ ] `cargo fmt --check` exits 0
- [ ] Only `src/media.rs` and `plans/README.md` are modified (`git status`)
- [ ] `plans/README.md` status row for 003 updated

## STOP conditions

Stop and report back (do not improvise) if:

- `ffmpeg`/`ffprobe` on the test machine lacks `libmp3lame` (if so, use `.m4a` / `aac` + `mjpeg` `-disposition:v:0 attached_pic`, or report the codec error).
- `src/media.rs` has drifted in a way that conflicts with this plan (note Plan 002 may have modified lines 170–298; `has_video_stream` at lines 79–95 should still be intact).

## Maintenance notes

- Plan 008 builds on this test module in `src/media.rs`; reuse the same temp-dir helper if convenient.
