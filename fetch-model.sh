#!/usr/bin/env bash
# Downloads ZFTurbo's HTDemucs-on-DnR checkpoint and exports the STFT-stripped
# OpenVINO IR into models/htdemucs_dnr/. Python (torch, demucs-infer, openvino
# 2025.4, onnx) is only needed for this one-time export — the shipped tool is Rust.
set -euo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
dest="$root/models/htdemucs_dnr"
ckpt="$dest/97d170e1-dbb4db15.th"
url="https://github.com/ZFTurbo/MVSEP-CDX23-Cinematic-Sound-Demixing/releases/download/v.1.0.0/97d170e1-dbb4db15.th"
expected_sha256="dbb4db154df7e45a5cb72d1659c48937e757f6d6b0eef8ca4199e6e38f8d8f37"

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

mkdir -p "$dest"

if [ -f "$dest/htdemucs_fwd.xml" ]; then
    echo ">> model already present at $dest"
    exit 0
fi

if [ ! -f "$ckpt" ]; then
    echo ">> fetching 97d170e1-dbb4db15.th"
    trap 'rm -f "$ckpt.part"' EXIT
    curl -L --fail --progress-bar -o "$ckpt.part" "$url"
    mv -f "$ckpt.part" "$ckpt"
    trap - EXIT
fi

echo ">> verifying checkpoint SHA-256"
verify_sha256 "$ckpt" "$expected_sha256"

python="python3"
if [ -x "$root/.venv/bin/python" ]; then
    python="$root/.venv/bin/python"
fi

echo ">> exporting OpenVINO IR (needs torch, onnx, demucs-infer, openvino==2025.4)"
"$python" "$root/scripts/export_htdemucs_dnr.py" --checkpoint "$ckpt" --dest "$dest"

echo ">> model ready at $dest"
