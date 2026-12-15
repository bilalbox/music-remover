# Plan 005: Verify SHA-256 of downloaded checkpoint before unpickling

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md` — unless a reviewer dispatched you and told you they
> maintain the index.
>
> **Drift check (run first)**: `git diff --stat 37e2c15..HEAD -- fetch-model.sh`
> If any in-scope file changed since this plan was written, compare the
> "Current state" excerpts against the live code before proceeding; on a
> mismatch, treat it as a STOP condition.

## Status

- **Priority**: P1
- **Effort**: S
- **Risk**: LOW
- **Depends on**: none
- **Category**: security
- **Planned at**: commit `37e2c15`, 2026-12-15

## Why this matters

`fetch-model.sh` downloads `97d170e1-dbb4db15.th` over HTTPS with no integrity check and passes it directly to `scripts/export_htdemucs_dnr.py`, which calls `demucs.states.load_model` (`torch.load` / Python `pickle` — arbitrary code execution on a tampered or corrupted `.th` file). Additionally, an interrupted `curl` writes directly to `$ckpt`, causing future runs to skip re-downloading a truncated file. Pinning the checkpoint's SHA-256 hash and downloading via a `.part` temp file closes both risks.

## Current state

- `fetch-model.sh:7-32`:
  ```bash
  root="$(cd "$(dirname "$0")" && pwd)"
  dest="$root/models/htdemucs_dnr"
  ckpt="$dest/97d170e1-dbb4db15.th"
  url="https://github.com/ZFTurbo/MVSEP-CDX23-Cinematic-Sound-Demixing/releases/download/v.1.0.0/97d170e1-dbb4db15.th"

  mkdir -p "$dest"

  if [ -f "$dest/htdemucs_fwd.xml" ]; then
      echo ">> model already present at $dest"
      exit 0
  fi

  if [ ! -f "$ckpt" ]; then
      echo ">> fetching 97d170e1-dbb4db15.th"
      curl -L --fail --progress-bar -o "$ckpt" "$url"
  fi

  python="python3"
  if [ -x "$root/.venv/bin/python" ]; then
      python="$root/.venv/bin/python"
  fi

  echo ">> exporting OpenVINO IR (needs torch, onnx, demucs-infer, openvino==2025.4)"
  "$python" "$root/scripts/export_htdemucs_dnr.py" --checkpoint "$ckpt" --dest "$dest"
  ```

## Commands you will need

| Purpose | Command | Expected on success |
|---------|---------|---------------------|
| Syntax check | `bash -n fetch-model.sh` | exit 0 |
| Shell lint (if installed) | `shellcheck fetch-model.sh` | exit 0 |

## Scope

**In scope** (the only files you should modify):
- `fetch-model.sh`

**Out of scope** (do NOT touch, even though they look related):
- `scripts/export_htdemucs_dnr.py`, `install.sh`, `src/*.rs`.

## Git workflow

- Branch: `advisor/005-verify-checkpoint-sha256`
- Commit message style: `Verify SHA-256 of downloaded checkpoint in fetch-model.sh`
- Do NOT push or open a PR unless the operator instructed it.

## Steps

### Step 1: Obtain the canonical SHA-256 digest of `97d170e1-dbb4db15.th`

Compute the SHA-256 digest from either:
1. A verified local copy if `models/htdemucs_dnr/97d170e1-dbb4db15.th` is present (`sha256sum models/htdemucs_dnr/97d170e1-dbb4db15.th`), OR
2. The upstream GitHub release asset (`https://github.com/ZFTurbo/MVSEP-CDX23-Cinematic-Sound-Demixing/releases/download/v.1.0.0/97d170e1-dbb4db15.th`) via the GitHub releases API (`gh release view v.1.0.0 -R ZFTurbo/MVSEP-CDX23-Cinematic-Sound-Demixing --json assets` or downloading to a temp file and hashing).

**STOP if offline and no local checkpoint exists — never guess or invent a hash.**

**Verify**: You have a 64-character lowercase hex SHA-256 digest directly observed from tool output.

### Step 2: Update `fetch-model.sh` to download atomically and verify SHA-256

In `fetch-model.sh`:
1. Define `expected_sha256="<64-hex-digest>"`.
2. Download into `"$ckpt.part"` and atomically rename `mv -f "$ckpt.part" "$ckpt"` only after `curl` succeeds (clean up `"$ckpt.part"` on failure via `trap` or `|| { rm -f "$ckpt.part"; exit 1; }`).
3. Always verify `"$ckpt"` before invoking Python (whether freshly downloaded or already on disk) using `sha256sum` (with `shasum -a 256` fallback):
   ```bash
   verify_sha256() {
       local file="$1" expected="$2" actual
       if command -v sha256sum >/dev/null 2>&1; then
           actual="$(sha256sum "$file" | awk '{print $1}')"
       elif command -v shasum >/dev/null 2>&1; then
           actual="$(shasum -a 256 "$file" | awk '{print $1}')"
       else
           echo "error: neither sha256sum nor shasum found" >&2
           return 1
       fi
       if [ "$actual" != "$expected" ]; then
           echo "error: checksum mismatch for $file" >&2
           echo "  expected: $expected" >&2
           echo "  actual:   $actual" >&2
           echo "  remove $file and re-run ./fetch-model.sh" >&2
           return 1
       fi
   }
   verify_sha256 "$ckpt" "$expected_sha256"
   ```

**Verify**: `bash -n fetch-model.sh` → exits 0.

### Step 3: Test mismatch rejection on a temporary dummy file

Run a read-only subshell sourcing/extracting `verify_sha256` against a temporary `/tmp/dummy-ckpt.th` (then removing `/tmp/dummy-ckpt.th`) to confirm mismatch exits non-zero and prints the expected diagnostic before Python is ever invoked.

**Verify**: mismatch test returns exit code 1 and prints `checksum mismatch`.

## Test plan

- `bash -n fetch-model.sh` passes.
- `verify_sha256` rejects a mismatched file with exit code 1 and accepts a matching file with exit code 0.

## Done criteria

Machine-checkable. ALL must hold:

- [ ] `bash -n fetch-model.sh` exits 0
- [ ] `grep -n "expected_sha256=" fetch-model.sh` shows a 64-char hex digest (no placeholder)
- [ ] `grep -n "ckpt.part" fetch-model.sh` shows atomic temp download
- [ ] Only `fetch-model.sh` and `plans/README.md` are modified (`git status`)
- [ ] `plans/README.md` status row for 005 updated

## STOP conditions

Stop and report back (do not improvise) if:

- Neither a local `97d170e1-dbb4db15.th` nor network access to GitHub is available to obtain the real SHA-256 digest.
- `fetch-model.sh` has changed since commit `37e2c15`.

## Maintenance notes

- If the upstream checkpoint URL or filename in `fetch-model.sh` is ever upgraded, `expected_sha256` must be updated in lockstep.
