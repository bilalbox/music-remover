# Plan 009: Clean up stale paths, package name, and contradictory docs

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git diff --stat 37e2c15..HEAD -- scripts/verify_dnr_ir.py package.ps1 Cargo.toml Cargo.lock src/main.rs`
> If any in-scope file changed since this plan was written, compare the
> "Current state" excerpts against the live code before proceeding; on a
> mismatch, treat it as a STOP condition.

## Status

- **Priority**: P3
- **Effort**: S
- **Risk**: LOW
- **Depends on**: `plans/001-runtime-linking-and-ci-baseline.md`
- **Category**: docs
- **Planned at**: commit `37e2c15`, 2026-12-15

## Why this matters

Three small pieces of prototype drift remain in the repo: `scripts/verify_dnr_ir.py` hardcodes a personal Windows temp path (`C:\Users\bilal\...`) so it fails for anyone else; `package.ps1` generates a `dist/music-remover/README.txt` claiming `ov_cache\` is created automatically on first run (contradicting `README.md:130-136` and `src/main.rs:80-84`, where `--cache-dir` is off by default); and `Cargo.toml` / `src/main.rs` still carry `music-remover-poc` and an Arc-GPU-only `about` string.

## Current state

- `scripts/verify_dnr_ir.py:13-20`:
  ```python
  ROOT = Path(__file__).resolve().parents[1]
  XML = ROOT / "models" / "htdemucs_dnr" / "htdemucs_fwd.xml"
  CKPT = Path(r"C:\Users\bilal\AppData\Local\Temp\bandit-plus\htdemucs-dnr\models\97d170e1-dbb4db15.th")


  def main() -> None:
      model = load_model(str(CKPT)).eval()
  ```
  Compare `scripts/export_htdemucs_dnr.py:155-167`, which uses `argparse` with `--checkpoint` defaulting to `ROOT / "models" / "htdemucs_dnr" / "97d170e1-dbb4db15.th"`.
- `package.ps1:79-81`:
  ```powershell
  Requires ffmpeg and yt-dlp on PATH, and an Intel GPU driver.
  The compiled-model cache is created here as ov_cache\ on first run (fast subsequent launches).
  "@ | Set-Content (Join-Path $dist "README.txt")
  ```
- `Cargo.toml:1-4`:
  ```toml
  [package]
  name = "music-remover-poc"
  version = "0.1.0"
  edition = "2024"
  ```
- `src/main.rs:31-35`:
  ```rust
  #[derive(Parser)]
  #[command(
      name = "music-remover",
      about = "Remove background music, keeping speech and sound effects (HTDemucs-DnR on the Intel Arc GPU)"
  )]
  ```

## Commands you will need

| Purpose | Command | Expected on success |
|---------|---------|---------------------|
| Python syntax | `python3 -m py_compile scripts/verify_dnr_ir.py` | exit 0 |
| Tests | `cargo test --features runtime-linking` | exit 0, all tests pass |
| Clippy | `cargo clippy --all-targets --features runtime-linking -- -D warnings` | exit 0 |
| Format | `cargo fmt --check` | exit 0 |

## Scope

**In scope** (the only files you should modify):
- `scripts/verify_dnr_ir.py`
- `package.ps1`
- `Cargo.toml`
- `Cargo.lock`
- `src/main.rs`

**Out of scope** (do NOT touch, even though they look related):
- `README.md` (updated in Plan 010), `bakeoff/`, `CONTEXT.md`, `launcher/`.

## Git workflow

- Branch: `advisor/009-cleanup-stale-docs-and-paths`
- Commit message style: `Clean up hardcoded checkpoint path, package name, and cache note`
- Do NOT push or open a PR unless the operator instructed it.

## Steps

### Step 1: Parameterize `scripts/verify_dnr_ir.py` with `argparse`

Replace the hardcoded `CKPT` and `XML` constants in `scripts/verify_dnr_ir.py:14-20` with `argparse` options matching `scripts/export_htdemucs_dnr.py:155-167`:
- `--checkpoint` defaulting to `ROOT / "models" / "htdemucs_dnr" / "97d170e1-dbb4db15.th"`
- `--xml` defaulting to `ROOT / "models" / "htdemucs_dnr" / "htdemucs_fwd.xml"`

**Verify**:
- `python3 -m py_compile scripts/verify_dnr_ir.py` → exits 0.
- `grep -rn "Users\\\\bilal" scripts/` → returns no matches.

### Step 2: Fix the `ov_cache\` claim in `package.ps1`

Update `package.ps1:80` in the generated `README.txt` to match actual CLI behavior (`--cache-dir` is off by default):
```text
Pass --cache-dir ov_cache to persist the compiled model cache if first-run startup is cold.
```

### Step 3: Rename Cargo package from `music-remover-poc` to `music-remover`

In `Cargo.toml:2`, change `name = "music-remover-poc"` to `name = "music-remover"`. Run `cargo check --features runtime-linking` so `Cargo.lock` updates cleanly.

### Step 4: Update `Cli` `about` string in `src/main.rs`

In `src/main.rs:34`, change `about` to:
`"Remove background music, keeping speech and sound effects (HTDemucs-DnR via OpenVINO)"`

**Verify**: `cargo test --features runtime-linking`, `cargo clippy --all-targets --features runtime-linking -- -D warnings`, and `cargo fmt --check` → all exit 0.

## Test plan

- `python3 -m py_compile scripts/verify_dnr_ir.py`
- `cargo test --features runtime-linking`
- Verification: all pass with zero warnings.

## Done criteria

Machine-checkable. ALL must hold:

- [ ] `python3 -m py_compile scripts/verify_dnr_ir.py` exits 0
- [ ] `grep -rn "bilal" scripts/` returns no matches
- [ ] `grep -rn "music-remover-poc" Cargo.toml` returns no matches
- [ ] `cargo test --features runtime-linking` exits 0
- [ ] `cargo clippy --all-targets --features runtime-linking -- -D warnings` exits 0
- [ ] `cargo fmt --check` exits 0
- [ ] Only `scripts/verify_dnr_ir.py`, `package.ps1`, `Cargo.toml`, `Cargo.lock`, `src/main.rs`, and `plans/README.md` are modified (`git status`)
- [ ] `plans/README.md` status row for 009 updated

## STOP conditions

Stop and report back (do not improvise) if:

- Any of the in-scope files have drifted in a way that conflicts with these targeted edits (note Plan 004 may have modified `src/main.rs` lines 52–58; line 34 should still match).

## Maintenance notes

- None; this is a self-contained cleanup.
