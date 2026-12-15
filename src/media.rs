// Adapters for the external media toolchain this pipeline shells out to: yt-dlp (fetch),
// ffprobe (stream inspection), and ffmpeg (decode/encode/remux). Every ffmpeg/yt-dlp
// invocation in the project lives here.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};

use crate::plan::{AudioCodec, Container};
use crate::stems::{SAMPLE_RATE, Stereo};

/// Run a command to completion (stdio inherited), bailing with `fail_msg` on non-zero exit.
fn run_checked(cmd: &mut Command, program: &str, fail_msg: impl std::fmt::Display) -> Result<()> {
    let status = cmd
        .status()
        .with_context(|| format!("spawning {program}"))?;
    if !status.success() {
        bail!("{fail_msg}");
    }
    Ok(())
}

/// Returns `true` when `url` points explicitly to a playlist page (`/playlist?...`)
/// rather than a single video watch URL (`watch?v=...&list=...`).
pub fn is_explicit_playlist_url(url: &str) -> bool {
    let without_scheme = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let path_and_query = without_scheme
        .split_once('/')
        .map(|(_, rest)| rest)
        .unwrap_or("");
    let path = path_and_query.split(['?', '#']).next().unwrap_or("");
    path == "playlist" || path.ends_with("/playlist")
}

/// Parse `yt-dlp --flat-playlist --print "%(webpage_url)s"` stdout into individual URLs.
pub fn parse_playlist_urls(stdout: &str) -> Vec<String> {
    stdout
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && *l != "NA")
        .map(|l| {
            if l.starts_with("http://") || l.starts_with("https://") {
                l.to_string()
            } else {
                format!("https://www.youtube.com/watch?v={l}")
            }
        })
        .collect()
}

/// Expand a playlist URL into individual video URLs without downloading media.
pub fn expand_playlist(url: &str, playlist_items: Option<&str>) -> Result<Vec<String>> {
    let mut cmd = Command::new("yt-dlp");
    cmd.args([
        "--no-warnings",
        "--flat-playlist",
        "--yes-playlist",
        "--print",
        "%(webpage_url)s",
    ]);
    if let Some(items) = playlist_items {
        cmd.args(["--playlist-items", items]);
    }
    cmd.arg(url);

    let out = cmd.output().context("spawning yt-dlp for playlist")?;
    if !out.status.success() {
        bail!(
            "yt-dlp playlist expansion failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let urls = parse_playlist_urls(&String::from_utf8_lossy(&out.stdout));
    if urls.is_empty() {
        bail!("yt-dlp returned no playlist items for {url}");
    }
    Ok(urls)
}

/// Download the source and return its title, in a single yt-dlp invocation. The title is
/// captured via `--print-to-file` (a side-channel file, written after the download
/// completes) rather than a separate `--print --skip-download` metadata-only request, so
/// we only resolve/download the source once. `-o`'s live progress output still goes
/// straight to our inherited stdio.
pub fn fetch(url: &str, want_video: bool, dir: &Path) -> Result<(String, PathBuf)> {
    let template = dir.join("source.%(ext)s");
    let title_file = dir.join("title.txt");
    let mut cmd = Command::new("yt-dlp");
    cmd.args(["--no-warnings", "--no-playlist"]);
    if want_video {
        // ≤720p, WebM first so video+audio merge as a stream copy (VP9/AV1 + Opus).
        // Falls back to any ≤720p video plus best audio when WebM is unavailable.
        // Equivalent of:
        //   yt-dlp -f "bv*[height<=720][ext=webm]+ba[ext=webm]/bv*[height<=720]+ba"
        // Final remux may be mp4 or webm; merging to mp4 here can transcode.
        cmd.args([
            "-f",
            "bv*[height<=720][ext=webm]+ba[ext=webm]/bv*[height<=720]+ba",
        ]);
    } else {
        cmd.args(["-f", "bestaudio/best"]);
    }
    cmd.arg("-o")
        .arg(&template)
        .arg("--print-to-file")
        .arg("after_move:%(title)s")
        .arg(&title_file)
        .arg(url);
    run_checked(&mut cmd, "yt-dlp", "yt-dlp exited with failure")?;

    let title = std::fs::read_to_string(&title_file)
        .unwrap_or_default()
        .trim()
        .to_string();
    let title = if title.is_empty() {
        "output".to_string()
    } else {
        title
    };

    // Find the produced source.* file.
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_stem().map(|s| s == "source").unwrap_or(false))
        .collect();
    match found.len() {
        0 => bail!("yt-dlp produced no output file"),
        1 => Ok((title, found.pop().unwrap())),
        n => bail!(
            "yt-dlp produced {n} candidate output files (expected exactly 1): {:?}",
            found
        ),
    }
}

pub fn has_video_stream(path: &Path) -> Result<bool> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "V",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .context("spawning ffprobe")?;
    if !out.status.success() {
        bail!(
            "ffprobe failed for {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .any(|l| l.trim() == "video"))
}

/// Decode any input to pipeline-rate stereo.
pub fn decode(input: &Path) -> Result<Stereo> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(input)
        .args([
            "-ar",
            &SAMPLE_RATE.to_string(),
            "-ac",
            "2",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("spawning ffmpeg (is it on PATH?)")?;
    if !out.status.success() {
        bail!(
            "ffmpeg decode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let bytes = out.stdout;
    let frames = bytes.len() / 8; // 2ch * 4 bytes
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    for ch in bytes.as_chunks::<8>().0 {
        left.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        right.push(f32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]));
    }
    Ok(Stereo { left, right })
}

/// Write a 16-bit PCM stereo WAV file directly — no ffmpeg round-trip needed for a format
/// this simple (44-byte header + samples). Used for `--keep-temp` stem dumps and wav output.
pub fn write_wav(path: &Path, audio: &Stereo) -> Result<()> {
    debug_assert_eq!(audio.left.len(), audio.right.len());
    let n = audio.len();
    const CHANNELS: u32 = 2;
    const BITS_PER_SAMPLE: u32 = 16;
    let block_align = CHANNELS * BITS_PER_SAMPLE / 8;
    let byte_rate = SAMPLE_RATE * block_align;
    let n_u32 = u32::try_from(n).context("audio too long for WAV (exceeds 4 GiB RIFF limit)")?;
    let data_len = n_u32
        .checked_mul(block_align)
        .and_then(|d| d.checked_add(36).map(|_| d))
        .context("audio too long for WAV (exceeds 4 GiB RIFF limit)")?;

    let mut buf = Vec::with_capacity(44 + data_len as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_len).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size (PCM)
    buf.extend_from_slice(&1u16.to_le_bytes()); // AudioFormat = PCM
    buf.extend_from_slice(&(CHANNELS as u16).to_le_bytes());
    buf.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&(block_align as u16).to_le_bytes());
    buf.extend_from_slice(&(BITS_PER_SAMPLE as u16).to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());

    for i in 0..n {
        let l = (audio.left[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (audio.right[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&l.to_le_bytes());
        buf.extend_from_slice(&r.to_le_bytes());
    }
    std::fs::write(path, &buf).with_context(|| format!("writing wav to {}", path.display()))
}

/// Interleaved little-endian f32 stereo — what ffmpeg's `f32le` demuxer expects on stdin.
fn write_f32le_stereo(audio: &Stereo, w: impl Write) -> Result<()> {
    debug_assert_eq!(audio.left.len(), audio.right.len());
    let mut bw = std::io::BufWriter::with_capacity(64 * 1024, w);
    for i in 0..audio.len() {
        bw.write_all(&audio.left[i].to_le_bytes())?;
        bw.write_all(&audio.right[i].to_le_bytes())?;
    }
    bw.flush()?;
    Ok(())
}

/// Spawn an ffmpeg command that consumes `audio` as `f32le` on stdin, draining stderr
/// concurrently so neither pipe deadlocks and early-exit `BrokenPipe` errors never hide
/// ffmpeg's stderr diagnostic.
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
    };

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

fn wants_bitrate(format: &str) -> bool {
    matches!(
        format.to_ascii_lowercase().as_str(),
        "mp3" | "m4a" | "aac" | "opus" | "ogg" | "webm"
    )
}

/// Encode cleaned float stereo to `out`. Wav is written as 16-bit PCM; lossy formats are
/// fed f32le on stdin so ffmpeg never sees a 16-bit intermediate.
pub fn encode(audio: &Stereo, out: &Path, format: &str, bitrate: &str) -> Result<()> {
    if format.eq_ignore_ascii_case("wav") {
        return write_wav(out, audio);
    }

    let rate = SAMPLE_RATE.to_string();
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-v", "error", "-y", "-f", "f32le", "-ar", &rate, "-ac", "2", "-i", "pipe:0",
    ]);
    if wants_bitrate(format) {
        cmd.args(["-b:a", bitrate]);
    }
    run_ffmpeg_with_audio_stdin(cmd, audio, "audio encode", out)
}

/// Remux options for replacing a source video's audio with cleaned float PCM.
pub struct RemuxOpts<'a> {
    pub container: Container,
    pub codec: AudioCodec,
    pub bitrate: &'a str,
}

/// Replace the source's audio with the cleaned track (float PCM on stdin), copying video.
pub fn remux(source: &Path, audio: &Stereo, out: &Path, opts: &RemuxOpts<'_>) -> Result<()> {
    let rate = SAMPLE_RATE.to_string();
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-y", "-i"]).arg(source).args([
        "-f",
        "f32le",
        "-ar",
        &rate,
        "-ac",
        "2",
        "-i",
        "pipe:0",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        opts.codec.ffmpeg_name(),
        "-b:a",
        opts.bitrate,
        "-shortest",
    ]);
    if opts.container == Container::Mp4 {
        cmd.args(["-movflags", "+faststart"]);
    }
    run_ffmpeg_with_audio_stdin(cmd, audio, "remux", out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_sine_stereo(frames: usize, freq_hz: f32) -> Stereo {
        let mut left = Vec::with_capacity(frames);
        let mut right = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = i as f32 / SAMPLE_RATE as f32;
            let s = 0.5 * (2.0 * std::f32::consts::PI * freq_hz * t).sin();
            left.push(s);
            right.push(-s);
        }
        Stereo { left, right }
    }

    #[test]
    fn write_wav_header_and_clamping() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("clamped.wav");
        let audio = Stereo {
            left: vec![0.0, 0.5, 1.5, -1.5],
            right: vec![0.0, -0.5, -1.5, 1.5],
        };
        write_wav(&wav, &audio).unwrap();
        let bytes = std::fs::read(&wav).unwrap();
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[12..16], b"fmt ");
        assert_eq!(&bytes[36..40], b"data");
        let sample_rate = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
        let channels = u16::from_le_bytes(bytes[22..24].try_into().unwrap());
        let data_len = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
        assert_eq!(sample_rate, SAMPLE_RATE);
        assert_eq!(channels, 2);
        assert_eq!(data_len, 16);
        assert_eq!(bytes.len(), 44 + 16);

        // Frame 2: left=1.5 -> 32767, right=-1.5 -> -32767
        let l2 = i16::from_le_bytes(bytes[44 + 8..44 + 10].try_into().unwrap());
        let r2 = i16::from_le_bytes(bytes[44 + 10..44 + 12].try_into().unwrap());
        assert_eq!(l2, 32767);
        assert_eq!(r2, -32767);
    }

    #[test]
    fn write_f32le_stereo_interleaves_little_endian() {
        let audio = Stereo {
            left: vec![1.0, -0.5],
            right: vec![0.25, 2.0],
        };
        let mut out = Vec::new();
        write_f32le_stereo(&audio, &mut out).unwrap();
        assert_eq!(out.len(), 16);
        assert_eq!(&out[0..4], &1.0f32.to_le_bytes());
        assert_eq!(&out[4..8], &0.25f32.to_le_bytes());
        assert_eq!(&out[8..12], &(-0.5f32).to_le_bytes());
        assert_eq!(&out[12..16], &2.0f32.to_le_bytes());
    }

    #[test]
    fn wants_bitrate_matches_lossy_formats() {
        for fmt in ["mp3", "MP3", "m4a", "aac", "opus", "ogg", "webm"] {
            assert!(wants_bitrate(fmt), "expected wants_bitrate({fmt}) == true");
        }
        for fmt in ["wav", "WAV", "flac"] {
            assert!(
                !wants_bitrate(fmt),
                "expected wants_bitrate({fmt}) == false"
            );
        }
    }

    #[test]
    fn decode_roundtrips_write_wav() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("sine.wav");
        let orig = test_sine_stereo(SAMPLE_RATE as usize / 5, 440.0);
        write_wav(&wav, &orig).unwrap();

        let decoded = decode(&wav).unwrap();
        assert_eq!(decoded.len(), orig.len());
        let max_diff = orig
            .left
            .iter()
            .zip(decoded.left.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-3, "max_diff={max_diff}");
    }

    #[test]
    fn has_video_stream_distinguishes_video_audio_and_cover_art() {
        let dir = tempfile::tempdir().unwrap();
        let mp4 = dir.path().join("video.mp4");
        let status = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=0.2:size=64x64:rate=10",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=0.2",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
                "-shortest",
            ])
            .arg(&mp4)
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg video fixture failed");
        assert!(has_video_stream(&mp4).unwrap());

        let m4a_cover = dir.path().join("cover.m4a");
        let status = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=0.2",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=32x32:d=1",
                "-frames:v",
                "1",
                "-map",
                "0:a",
                "-map",
                "1:v",
                "-c:a",
                "aac",
                "-c:v",
                "mjpeg",
                "-disposition:v:0",
                "attached_pic",
            ])
            .arg(&m4a_cover)
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg cover-art fixture failed");
        assert!(!has_video_stream(&m4a_cover).unwrap());

        assert!(has_video_stream(&dir.path().join("missing.mp4")).is_err());
    }

    #[test]
    fn encode_mp3_and_flac_decode_back() {
        let dir = tempfile::tempdir().unwrap();
        let audio = test_sine_stereo(SAMPLE_RATE as usize / 5, 440.0);

        for (ext, fmt) in [("mp3", "mp3"), ("flac", "flac")] {
            let out = dir.path().join(format!("out.{ext}"));
            encode(&audio, &out, fmt, "192k").unwrap();
            assert!(std::fs::metadata(&out).unwrap().len() > 0);
            let decoded = decode(&out).unwrap();
            assert!(!decoded.left.is_empty());
        }
    }

    #[test]
    fn remux_replaces_audio_in_mp4() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src.mp4");
        let status = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=0.2:size=64x64:rate=10",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=0.2",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
                "-shortest",
            ])
            .arg(&src)
            .status()
            .unwrap();
        assert!(status.success());

        let audio = test_sine_stereo(SAMPLE_RATE as usize / 5, 880.0);
        let out = dir.path().join("remuxed.mp4");
        remux(
            &src,
            &audio,
            &out,
            &RemuxOpts {
                container: Container::Mp4,
                codec: AudioCodec::Aac,
                bitrate: "128k",
            },
        )
        .unwrap();
        assert!(has_video_stream(&out).unwrap());
        let decoded = decode(&out).unwrap();
        assert!(!decoded.left.is_empty());
    }

    #[test]
    fn encode_invalid_target_surfaces_ffmpeg_stderr() {
        let dir = tempfile::tempdir().unwrap();
        let bad = dir.path().join("bad.invalid_ext_xyz");
        let audio = test_sine_stereo(SAMPLE_RATE as usize / 10, 440.0);
        let err = encode(&audio, &bad, "invalid_ext_xyz", "128k").unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("ffmpeg audio encode failed"),
            "unexpected error: {msg}"
        );
        assert!(
            !msg.ends_with("Broken pipe"),
            "stderr was swallowed by BrokenPipe: {msg}"
        );
    }

    #[test]
    fn is_explicit_playlist_url_distinguishes_playlist_from_watch() {
        assert!(is_explicit_playlist_url(
            "https://www.youtube.com/playlist?list=PL123"
        ));
        assert!(is_explicit_playlist_url(
            "https://music.youtube.com/playlist?list=PL123"
        ));
        assert!(!is_explicit_playlist_url(
            "https://www.youtube.com/watch?v=abc&list=PL123"
        ));
        assert!(!is_explicit_playlist_url(
            "https://www.youtube.com/watch?v=abc"
        ));
    }

    #[test]
    fn parse_playlist_urls_filters_empty_and_na() {
        let raw = "\nhttps://www.youtube.com/watch?v=aaa\nNA\n  \ndQw4w9WgXcQ\n";
        assert_eq!(
            parse_playlist_urls(raw),
            vec![
                "https://www.youtube.com/watch?v=aaa",
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            ]
        );
    }
}
