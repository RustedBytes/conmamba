//! `conmamba`: transcribe 16 kHz WAV files with ConMamba-uk (greedy CTC).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use conmamba::{ConMamba, Device, Tokenizer, Transcriber, Transcript};

#[derive(Parser)]
#[command(version, about, long_about = None)]
struct Args {
    /// 16 kHz WAV files (channels are averaged to mono).
    #[arg(required = true)]
    audio: Vec<PathBuf>,

    /// Model weights (`conmamba.bpk`).
    #[arg(short, long, env = "CONMAMBA_WEIGHTS", default_value = "conmamba.bpk")]
    weights: PathBuf,

    /// SentencePiece model; defaults to the one bundled with the crate.
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// Compute device.
    #[arg(short, long, value_enum, default_value_t = DeviceKind::default())]
    device: DeviceKind,

    /// Output format.
    #[arg(short, long, value_enum, default_value_t = Format::Text)]
    format: Format,

    /// Longest piece fed to the model at once, in seconds (memory grows with it);
    /// longer recordings are cut at quiet points. 0 feeds whole files.
    #[arg(long, default_value_t = 30.0)]
    max_seconds: f32,

    /// Print timing (real-time factor) to stderr.
    #[arg(short, long)]
    verbose: bool,

    /// Debugging: write each piece's log-probabilities to DIR/<file stem>.<piece>.f32
    /// (raw little-endian float32, frames x 1804).
    #[arg(long, value_name = "DIR")]
    dump_log_probs: Option<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    /// `file<TAB><uk> text <en> text`, one line per file.
    Text,
    /// One line per segment: `file<TAB>start<TAB>end<TAB>language<TAB>text`.
    Segments,
    /// One JSON object per file (JSON Lines).
    Json,
}

#[derive(Clone, Copy, ValueEnum)]
enum DeviceKind {
    #[cfg(feature = "flex")]
    Flex,
    #[cfg(feature = "metal")]
    Metal,
    #[cfg(feature = "wgpu")]
    Wgpu,
    #[cfg(feature = "cuda")]
    Cuda,
}

impl Default for DeviceKind {
    #[allow(
        unreachable_code,
        reason = "only the first enabled backend's return is reachable"
    )]
    fn default() -> Self {
        #[cfg(feature = "flex")]
        return Self::Flex;
        #[cfg(feature = "metal")]
        return Self::Metal;
        #[cfg(feature = "wgpu")]
        return Self::Wgpu;
        #[cfg(feature = "cuda")]
        return Self::Cuda;
    }
}

impl DeviceKind {
    fn device(self) -> Device {
        match self {
            #[cfg(feature = "flex")]
            Self::Flex => Device::flex(),
            #[cfg(feature = "metal")]
            Self::Metal => Device::metal(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu => Device::wgpu(Default::default()),
            #[cfg(feature = "cuda")]
            Self::Cuda => Device::cuda(0),
        }
    }
}

#[derive(serde::Serialize)]
struct JsonLine<'a> {
    file: &'a Path,
    #[serde(flatten)]
    transcript: &'a Transcript,
    text: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.max_seconds.is_nan() || args.max_seconds < 0.0 {
        bail!("--max-seconds must be a non-negative number");
    }

    let tokenizer = match &args.tokenizer {
        Some(path) => Tokenizer::from_file(path)?,
        None => Tokenizer::embedded()?,
    };
    let device = args.device.device();
    let started = Instant::now();
    let model = ConMamba::from_file(&args.weights, &device).with_context(|| {
        format!(
            "loading {} (download it from the model repository)",
            args.weights.display()
        )
    })?;
    if args.verbose {
        eprintln!(
            "loaded {} in {:.2?}",
            args.weights.display(),
            started.elapsed()
        );
    }
    let max = (args.max_seconds > 0.0).then_some(args.max_seconds);
    let transcriber = Transcriber::new(model, tokenizer)?.with_max_piece_seconds(max);

    let mut out = std::io::stdout().lock();
    let mut failed = 0;
    for path in &args.audio {
        match transcribe(&transcriber, path, &args) {
            Ok(t) => print(&mut out, path, &t, args.format)?,
            Err(e) => {
                eprintln!("{}: {e:#}", path.display());
                failed += 1;
            }
        }
    }
    if failed > 0 {
        bail!("{failed} of {} files failed", args.audio.len());
    }
    Ok(())
}

fn transcribe(transcriber: &Transcriber, path: &Path, args: &Args) -> Result<Transcript> {
    let samples = conmamba::audio::read_wav(path)?;
    let started = Instant::now();
    let transcript = transcriber.transcribe(&samples)?;
    if args.verbose {
        let took = started.elapsed().as_secs_f32();
        let secs = transcript.duration;
        eprintln!(
            "{}: {secs:.1} s audio in {took:.2} s (RTF {:.3})",
            path.display(),
            took / secs
        );
    }
    if let Some(dir) = &args.dump_log_probs {
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        for (i, range) in transcriber.pieces(&samples).into_iter().enumerate() {
            let lp = transcriber.model().log_probs(&samples[range])?;
            let bytes: Vec<u8> = lp.as_slice().iter().flat_map(|v| v.to_le_bytes()).collect();
            let file = dir.join(format!("{stem}.{i}.f32"));
            std::fs::write(&file, bytes)
                .with_context(|| format!("cannot write {}", file.display()))?;
        }
    }
    Ok(transcript)
}

fn print(out: &mut impl Write, path: &Path, t: &Transcript, format: Format) -> Result<()> {
    match format {
        Format::Text => writeln!(out, "{}\t{t}", path.display())?,
        Format::Segments => {
            for s in &t.segments {
                let lang = s.language.map_or("-", |l| l.code());
                writeln!(
                    out,
                    "{}\t{:.2}\t{:.2}\t{lang}\t{}",
                    path.display(),
                    s.start,
                    s.end,
                    s.text
                )?;
            }
        }
        Format::Json => {
            let line = JsonLine {
                file: path,
                transcript: t,
                text: t.text(),
            };
            serde_json::to_writer(&mut *out, &line)?;
            writeln!(out)?;
        }
    }
    Ok(())
}
