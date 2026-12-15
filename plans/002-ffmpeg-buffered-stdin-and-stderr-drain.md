# Plan 002: Buffer ffmpeg stdin writes and drain stderr concurrently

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

`write_f32le_stereo` currently issues two unbuffered 4-byte `write_all` syscalls per stereo frame (~26.5M syscalls for a 5-minute 44.1 kHz clip), and both `encode` and `remux` duplicate the spawn/write/wait sequence without draining `stderr` concurrently. If `ffmpeg` exits early (e.g., bad codec/container or unwritable output path), `write_f32le_stereo` returns `BrokenPipe` and `?` exits before `wait_with_output()`, discarding `ffmpeg`'s actual error message and leaking the child process; conversely, if `ffmpeg` writes >64 KB to `stderr` before EOF on `stdin`, both processes deadlock.

## Current state

- `src/media.rs` — external media toolchain adapter (`yt-dlp`, `ffprobe`, `ffmpeg`).
- `src/media.rs:169-177`:
  ```rust
  /// Interleaved little-endian f32 stereo — what ffmpeg's `f32le` demuxer expects on stdin.
  fn write_f32le_stereo(audio: &Stereo, mut w: impl Write) -> Result<()> {
      debug_assert_eq!(audio.left.len(), audio.right.len());
      for i in 0..audio.len() {
          w.write_all(&audio.left[i].to_le_bytes())?;
          w.write_all(&audio.right[i].to_le_bytes())?;
      }
      Ok(())
  }
  ```
- `src/media.rs:211-235` (`encode`) and `src/media.rs:274-298` (`remux`) duplicate this exact pattern:
  ```rust
      cmd.arg(out)
          .stdin(Stdio::piped())
          .stdout(Stdio::null())
          .stderr(Stdio::piped());

      let mut child = cmd.spawn().context("spawning ffmpeg")?;
      {
          let mut stdin = child
              .stdin
              .take()
              .context("ffmpeg stdin unavailable")?;
          write_f32le_stereo(audio, &mut stdin).context("writing float PCM to ffmpeg")?;
      }
      let output = child
          .wait_with_output()
          .context("waiting for ffmpeg encode")?;
      if !output.status.success() {
          bail!(
              "ffmpeg audio encode failed for {}: {}",
              out.display(),
              String::from_utf8_lossy(&output.stderr)
          );
      }
      Ok(())
  ```
- Repo conventions: `anyhow::{bail, Context, Result}` throughout (`src/media.rs:9`, `15-21`). `Stereo` is the left/right `Vec<f32>` buffer pair (`CONTEXT.md`).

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
- `src/media.rs::has_video_stream` — covered by Plan 003.
- `src/job.rs`, `src/plan.rs`, `src/main.rs` — callers of `media::encode` and `media::remux` keep the exact same public signatures.

## Git workflow

- Branch: `advisor/002-ffmpeg-buffered-stdin-and-stderr-drain`
- Commit message style: `Buffer ffmpeg stdin PCM writes and drain stderr concurrently`
- Do NOT push or open a PR unless the operator instructed it.

## Steps

### Step 1: Buffer `write_f32le_stereo`

In `src/media.rs:170-177`, wrap `w` in `std::io::BufWriter::with_capacity(64 * 1024, w)` inside `write_f32le_stereo` (or write through an internal `[u8; 64 * 1024]` chunk buffer) and call `flush()` before returning so all bytes are pushed to `stdin`.

**Verify**: `cargo check --features runtime-linking` → exits 0.

### Step 2: Extract `run_ffmpeg_with_audio_stdin` helper

Add a private helper in `src/media.rs`:

```rust
fn run_ffmpeg_with_audio_stdin(
    mut cmd: Command,
    audio: &Stereo,
    op: &str,
    out: &Path,
) -> Result<()> {
    cmd.arg(out)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().context("spawning ffmpeg")?;
    let mut stderr_pipe = child.stderr.take().context("ffmpeg stderr unavailable")?;
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = std::io::Read::read_to_end(&mut stderr_pipe, &mut buf);
        buf
    });

    let write_res = {
        let mut stdin = child.stdin.take().context("ffmpeg stdin unavailable")?;
        write_f32le_stereo(audio, &mut stdin)
    }; // stdin dropped here -> EOF sent to ffmpeg even if write failed

    let status = child
        .wait()
        .with_context(|| format!("waiting for ffmpeg {op}"))?;
    let stderr_bytes = stderr_handle.join().unwrap_or_default();

    if !status.success() {
        bail!(
            "ffmpeg {op} failed for {}: {}",
            out.display(),
            String::from_utf8_lossy(&stderr_bytes).trim()
        );
    }
    write_res.context("writing float PCM to ffmpeg")?;
    Ok(())
}
```

Key detail: `write_res` is **not** propagated with `?` before `child.wait()`. This guarantees the child is always reaped and `ffmpeg`'s stderr diagnostic is always surfaced when `ffmpeg` exits early with `BrokenPipe`.

**Verify**: `cargo check --features runtime-linking` → exits 0.

### Step 3: Replace duplicated spawn/write/wait blocks in `encode` and `remux`

Update `encode` (`src/media.rs:211-235`) to call `run_ffmpeg_with_audio_stdin(cmd, audio, "audio encode", out)` and `remux` (`src/media.rs:274-298`) to call `run_ffmpeg_with_audio_stdin(cmd, audio, "remux", out)`.

**Verify**: `cargo clippy --all-targets --features runtime-linking -- -D warnings` → exits 0.

### Step 4: Add unit & regression tests in `src/media.rs`

Add a `#[cfg(test)] mod tests` block at the bottom of `src/media.rs` with:
1. `write_f32le_stereo_interleaves_little_endian`: verifies exact 16-byte output for a 2-frame stereo input.
2. `encode_invalid_target_surfaces_ffmpeg_stderr`: constructs a 0.1 s `Stereo` buffer (4410 samples), calls `encode` with an invalid format/extension in a temp path (e.g. `foo.invalid_ext_xyz`), asserts `err.is_err()`, and asserts the error message is non-empty and does **not** just say `"Broken pipe"` (if `ffmpeg` is present on `PATH`, checked via `Command::new("ffmpeg").arg("-version").output().is_ok()`).

**Verify**: `cargo test --features runtime-linking` → exits 0, all tests pass.

## Test plan

- New tests in `src/media.rs`:
  - `write_f32le_stereo_interleaves_little_endian` (pure Rust, always runs)
  - `encode_invalid_target_surfaces_ffmpeg_stderr` (regression test for early-exit stderr preservation)
- Model structure after `#[cfg(test)] mod tests` in `src/stems.rs:149-235`.
- Verification: `cargo test --features runtime-linking` → exits 0, all tests pass including 2 new tests.

## Done criteria

Machine-checkable. ALL must hold:

- [ ] `cargo test --features runtime-linking` exits 0 with the 2 new tests in `src/media.rs` passing
- [ ] `cargo clippy --all-targets --features runtime-linking -- -D warnings` exits 0
- [ ] `cargo fmt --check` exits 0
- [ ] Only `src/media.rs` and `plans/README.md` are modified (`git status`)
- [ ] `plans/README.md` status row for 002 updated

## STOP conditions

Stop and report back (do not improvise) if:

- `src/media.rs` has changed since commit `37e2c15` and the target lines do not match the excerpts above.
- `cargo test --features runtime-linking` fails before your edits (e.g., Plan 001 has not landed yet).
- Any caller outside `src/media.rs` appears to need a signature change.

## Maintenance notes

- Plan 008 will expand `src/media.rs`'s `mod tests` with full synthetic `ffmpeg` round-trip tests; keep the `mod tests` structure clean and idiomatic.
- `write_f32le_stereo` takes `impl Write`; callers passing an already-buffered writer will simply double-buffer harmlessly, or `BufWriter` ensures `ChildStdin` is always buffered.
