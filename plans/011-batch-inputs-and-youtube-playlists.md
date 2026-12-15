# Plan 011: Support batch inputs and YouTube playlist URLs

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git diff --stat 37e2c15..HEAD -- src/main.rs src/job.rs src/media.rs src/plan.rs README.md`
> Note: Plans 004, 006, 009, and 010 modify some of these files and are prerequisites. Verify the live code matches the expected state after those plans before starting.

## Status

- **Priority**: P2
- **Effort**: L
- **Risk**: MED
- **Depends on**: `plans/001-runtime-linking-and-ci-baseline.md`, `plans/004-infer-format-from-explicit-output.md`, `plans/006-unique-temp-dir.md`, `plans/010-smart-device-fallback.md`
- **Category**: direction
- **Planned at**: commit `37e2c15`, 2026-12-15

## Why this matters

`music-remover` currently accepts only a single `input: String` (`src/main.rs:38`), initializes and compiles the OpenVINO `Demucs` model from scratch for each invocation (`src/job.rs:137`), and hardcodes `--no-playlist` in `yt-dlp` (`src/media.rs:32`). Accepting multiple inputs and expanding YouTube playlist URLs lets users clean entire folders or playlists in one command while paying the `Demucs` model load/compile cost only once.

## Current state

- `src/main.rs:36-43`:
  ```rust
  struct Cli {
      /// Local media file, or a URL (YouTube, etc.)
      input: String,

      /// Output file path (default: derived from the input/title next to it)
      #[arg(short, long)]
      output: Option<PathBuf>,
  ```
- `src/media.rs:28-33`:
  ```rust
  pub fn fetch(url: &str, want_video: bool, dir: &Path) -> Result<(String, PathBuf)> {
      let template = dir.join("source.%(ext)s");
      let title_file = dir.join("title.txt");
      let mut cmd = Command::new("yt-dlp");
      cmd.args(["--no-warnings", "--no-playlist"]);
  ```
- `src/job.rs:71-166`: `job::run(spec, on_progress)` owns the entire lifecycle: creates `TempDir`, fetches/validates input, resolves `Plan`, spawns `media::decode` concurrently with `Demucs::new(...)`, runs `model.separate(...)`, and writes output.
- `Demucs` (`src/demucs.rs:58-64`) holds `Core`, `CompiledModel`, `InferRequest`, and `Stft` — it is already stateless across `separate()` calls (`&mut self` only mutates `InferRequest` and `Stft` scratch buffers).
- Vocabulary (`CONTEXT.md`):
  - **Job**: "One music-removal request end-to-end: resolve the input, separate, apply **Keep**, write the output. Distinct from **Plan**, which only decides video-vs-audio and the output path."
  - **Input**: "What a **Job** operates on — a local media path, or a URL to fetch first."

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
- `src/media.rs`
- `src/plan.rs`
- `README.md`

**Out of scope** (do NOT touch, even though they look related):
- `src/demucs.rs` — reuse `Demucs::new` and `Demucs::separate` as-is.
- `src/stft.rs`, `src/stems.rs`, `launcher/`, `package.ps1`.
- Live network tests in `cargo test` — playlist parsing must be unit-tested with captured/fixture stdout strings, not live YouTube calls.

## Git workflow

- Branch: `advisor/011-batch-inputs-and-youtube-playlists`
- Commit per logical phase:
  1. `Add yt-dlp flat-playlist expansion helper in media`
  2. `Reuse Demucs model across batch jobs`
  3. `Support multiple CLI inputs and playlist flags`
- Do NOT push or open a PR unless the operator instructed it.

## Steps

### Step 1 (Spike): Validate `yt-dlp` flat-playlist output on real URLs

If `yt-dlp` is installed on the machine, run a read-only metadata check (no download) to confirm exact output lines:
- `yt-dlp --flat-playlist --print "%(webpage_url)s" --playlist-items 1-2 "<sample-playlist-url>"`
- Check whether `%(webpage_url)s` always prints full `https://www.youtube.com/watch?v=...` URLs or sometimes prints bare video IDs.

**STOP if** `yt-dlp` is not installed and you cannot verify `--flat-playlist` behavior, OR if `%(webpage_url)s` returns bare IDs instead of full URLs (report the exact output format so `parse_playlist_urls` can handle it cleanly).

### Step 2: Add playlist URL classification and expansion in `src/media.rs`

1. Add a pure helper `pub fn is_explicit_playlist_url(url: &str) -> bool` that returns `true` for URLs whose path is `/playlist` (e.g., `youtube.com/playlist?list=...`, `music.youtube.com/playlist?list=...`), and `false` for `watch?v=...&list=...` (which users often paste when they only want that single video unless they opt in with `--playlist`).
2. Add a pure parser `pub fn parse_playlist_urls(stdout: &str) -> Vec<String>` that trims non-empty lines and filters out `"NA"` / empty entries.
3. Add `pub fn expand_playlist(url: &str, playlist_items: Option<&str>) -> Result<Vec<String>>`:
   - Runs `yt-dlp --no-warnings --flat-playlist --yes-playlist --print "%(webpage_url)s"` (plus `["--playlist-items", items]` if `Some`), passing `url`.
   - Checks `out.status.success()`, bailing with `stderr` on failure.
   - Parses URLs via `parse_playlist_urls` and bails if empty.
   - Keep `media::fetch` using `--no-playlist` so each expanded entry downloads strictly one video into its own per-item `TempDir` (bounding peak disk usage to 1 video at a time).

**Verify**: `cargo check --features runtime-linking` → exits 0.

### Step 3: Validate batch `-o` output directory semantics in `src/plan.rs`

1. Add `pub fn resolve_output_dir(explicit_output: Option<&Path>, input_count: usize) -> Result<Option<PathBuf>>`:
   - If `input_count <= 1`: return `Ok(None)` (caller passes `explicit_output` straight to `Plan::resolve` as before).
   - If `input_count > 1`:
     - `None` → `Ok(None)` (each item uses its own `default_dir`).
     - `Some(p)`: if `p.is_dir()` or `p.to_string_lossy().ends_with(['/', '\\'])` (or has no extension and does not exist yet — create it with `fs::create_dir_all` in `job`), return `Ok(Some(p.to_path_buf()))`; if `p.extension().is_some()` (looks like a single file path), bail with `"-o must be a directory when processing multiple inputs"`.
2. When a batch `out_dir` is provided, pass `Some(&out_dir)` as `dir` and `explicit_output: None` to `Plan::resolve` so each item gets `<out_dir>/<sanitized-title>.<suffix>.<ext>`.

**Verify**: `cargo check --features runtime-linking` → exits 0.

### Step 4: Refactor `src/job.rs` to load `Demucs` once per batch

1. Keep `job::run(spec: JobSpec, on_progress)` working for single-item callers if helpful, or replace with `job::run_batch(batch: BatchSpec, on_item_progress) -> BatchResult`:
   - `BatchSpec` holds the shared options (`mode`, `keep`, `audio_format`, `container`, `audio_codec`, `audio_bitrate`, `output_dir: Option<PathBuf>`, `single_output: Option<PathBuf>`, `device`, `shifts`, `model`, `cache_dir`, `keep_temp`) and `inputs: Vec<Input>`.
   - Initialize `Demucs::new(...)` **once** upfront (emitting `Progress::ModelReady`), then loop over `(idx, input)` creating a fresh `TempDir` per item, running `fetch` (if `Url`), `has_video_stream`, `Plan::resolve`, `decode`, `model.separate`, `encode`/`remux`, and dropping `TempDir` at the end of each iteration.
   - Note: For a single input (`inputs.len() == 1`), you can preserve the concurrent `decode` + `Demucs::new` overlap optimization, or load `Demucs::new` first for simplicity (the startup overlap is ~1 s on local files; preserving it for `len == 1` is nice if clean, not required).
   - Record per-item `Ok(PathBuf)` or `Err(anyhow::Error)` so one bad/unavailable video in a 20-item playlist does not abort the remaining 19; return a `BatchSummary { outputs: Vec<PathBuf>, failures: Vec<(String, anyhow::Error)> }`.

**Verify**: `cargo clippy --all-targets --features runtime-linking -- -D warnings` → exits 0.

### Step 5: Update `src/main.rs` CLI and `README.md`

1. In `src/main.rs`:
   - Replace `input: String` with `#[arg(required = true)] inputs: Vec<String>`.
   - Add `--playlist` (`conflicts_with = "no_playlist"`, expands `watch?v=...&list=...` URLs too), `--no-playlist` (never expand `/playlist?list=` URLs), and `--playlist-items <SPEC>` (`Option<String>`, forwarded to `yt-dlp --playlist-items`).
   - Expand any `Input::Url` that qualifies (`!no_playlist && (playlist || media::is_explicit_playlist_url(&url))`) via `media::expand_playlist` before calling `job::run_batch`, printing `>> playlist: found N items`.
   - Print per-item headers `[1/N] <input>` when `N > 1`, and print a summary at the end; if any item failed, exit with non-zero status (`bail!("{} of {} items failed", ...)`).
2. Update `README.md` with batch file and YouTube playlist examples and the new `--playlist` / `--no-playlist` / `--playlist-items` flags.

**Verify**: `cargo test --features runtime-linking`, `cargo clippy --all-targets --features runtime-linking -- -D warnings`, and `cargo fmt --check` → all exit 0.

## Test plan

- New unit tests in `src/media.rs`:
  - `is_explicit_playlist_url_distinguishes_playlist_from_watch` (`/playlist?list=PL...` -> `true`; `/watch?v=abc&list=PL...` -> `false`; `/watch?v=abc` -> `false`)
  - `parse_playlist_urls_filters_empty_and_na`
- New unit tests in `src/plan.rs`:
  - `resolve_output_dir_rejects_file_path_for_multiple_inputs`
  - `resolve_output_dir_accepts_dir_for_multiple_inputs`
- Verification: `cargo test --features runtime-linking` → exits 0, all tests pass.

## Done criteria

Machine-checkable. ALL must hold:

- [ ] `cargo test --features runtime-linking` exits 0 with all new `media::tests` and `plan::tests` passing
- [ ] `cargo clippy --all-targets --features runtime-linking -- -D warnings` exits 0
- [ ] `cargo fmt --check` exits 0
- [ ] Only `src/main.rs`, `src/job.rs`, `src/media.rs`, `src/plan.rs`, `README.md`, and `plans/README.md` are modified (`git status`)
- [ ] `plans/README.md` status row for 011 updated

## STOP conditions

Stop and report back (do not improvise) if:

- `yt-dlp` is unavailable during the Step 1 spike, or `yt-dlp --flat-playlist --print "%(webpage_url)s"` produces relative IDs / unexpected output format for YouTube playlists.
- Plans 004, 006, or 010 have not landed yet and `src/plan.rs` / `src/job.rs` / `src/demucs.rs` are missing the expected APIs.

## Maintenance notes

- If duplicate video titles appear in a playlist when writing to a shared `-o <dir>`, `Plan::resolve` derives `<title>.<suffix>.<ext>` and `ffmpeg -y` would overwrite; consider a follow-up to disambiguate colliding output paths if users hit playlists with identical titles.
