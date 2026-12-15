use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let payload_dir = manifest_dir.join("payload");
    println!("cargo:rerun-if-changed={}", payload_dir.display());

    if !payload_dir.is_dir() {
        panic!(
            "launcher/payload directory missing at {} — populate it via package.ps1 -SingleFile",
            payload_dir.display()
        );
    }

    let mut files = Vec::new();
    collect_files(&payload_dir, &payload_dir, &mut files);
    files.sort_by(|a, b| a.0.cmp(&b.0));

    // Deterministic 64-bit FNV-1a content hash over sorted relative paths + file bytes.
    let mut hash: u64 = 0xcbf29ce484222325;
    for (rel, full) in &files {
        println!("cargo:rerun-if-changed={}", full.display());
        hash = fnv1a_update(hash, rel.as_bytes());
        hash = fnv1a_update(hash, &[0]);
        let bytes =
            fs::read(full).unwrap_or_else(|e| panic!("failed to read {}: {e}", full.display()));
        hash = fnv1a_update(hash, &bytes);
    }

    println!("cargo:rustc-env=PAYLOAD_HASH={hash:016x}");
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
    let entries =
        fs::read_dir(dir).unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()));
    for entry in entries {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        if path.is_dir() {
            println!("cargo:rerun-if-changed={}", path.display());
            collect_files(root, &path, out);
        } else if path.is_file() {
            let rel = path
                .strip_prefix(root)
                .expect("strip_prefix")
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
        }
    }
}

fn fnv1a_update(mut hash: u64, data: &[u8]) -> u64 {
    for &b in data {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}
