//! Transcribes 16 kHz WAV files with the Burn port of ConMamba-uk (greedy CTC).
//!
//! ```text
//! conmamba-infer audio.wav [more.wav ...] [--weights model/conmamba.bpk] [--tokenizer tokenizer.model]
//! ```
//!
//! Output, one line per file, like the reference `transcribe.py`:
//! `audio.wav<TAB><uk> Рослини продукують кисень, ...`

mod audio;
mod ctc;
mod model;
mod tokenizer;

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use burn::tensor::{DType, Device, Int, Tensor, TensorData};
use clap::{Parser, ValueEnum};

use crate::audio::SAMPLE_RATE;
use crate::ctc::Segment;
use crate::model::Model;
use crate::tokenizer::Tokenizer;

/// Number of output classes: 1801 SentencePiece pieces + 3 language tags.
const VOCAB: usize = 1804;

#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// 16 kHz WAV files (stereo is averaged to mono).
    #[arg(required = true)]
    audio: Vec<PathBuf>,

    /// Weights written by conmamba-convert.
    #[arg(long, default_value = "model/conmamba.bpk")]
    weights: PathBuf,

    /// SentencePiece model from the Hugging Face repository.
    #[arg(long, default_value = "tokenizer.model")]
    tokenizer: PathBuf,

    /// Compute device.
    #[arg(long, value_enum, default_value_t = DeviceKind::default())]
    device: DeviceKind,

    /// Longest piece fed to the model at once, in seconds. The exported graph computes the
    /// Mamba scan in quadratic form, so memory grows with the square of the length; longer
    /// recordings are cut at the quietest point of the last few seconds before the limit.
    /// 0 feeds whole files.
    #[arg(long, default_value_t = 30.0)]
    max_seconds: f32,

    /// Print timing (real-time factor) to stderr.
    #[arg(long)]
    verbose: bool,

    /// Debugging: write each piece's log-probabilities to DIR/<file stem>.<piece>.f32
    /// (raw little-endian float32, frames x 1804), e.g. to compare with ONNX Runtime.
    #[arg(long, value_name = "DIR")]
    dump_log_probs: Option<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum)]
enum DeviceKind {
    #[cfg(feature = "flex")]
    Flex,
    #[cfg(feature = "cpu")]
    Cpu,
    #[cfg(feature = "metal")]
    Metal,
    #[cfg(feature = "wgpu")]
    Wgpu,
    #[cfg(feature = "cuda")]
    Cuda,
}

impl Default for DeviceKind {
    #[allow(unreachable_code)]
    fn default() -> Self {
        #[cfg(feature = "flex")]
        return Self::Flex;
        #[cfg(feature = "cpu")]
        return Self::Cpu;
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
            #[cfg(feature = "cpu")]
            Self::Cpu => Device::cpu(),
            #[cfg(feature = "metal")]
            Self::Metal => Device::metal(Default::default()),
            #[cfg(feature = "wgpu")]
            Self::Wgpu => Device::wgpu(Default::default()),
            #[cfg(feature = "cuda")]
            Self::Cuda => Device::cuda(0),
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.max_seconds >= 0.0,
        "--max-seconds must not be negative"
    );

    let tokenizer = Tokenizer::from_file(&args.tokenizer)?;
    ensure!(
        tokenizer.len() + ctc::LANGUAGES.len() == VOCAB,
        "{} has {} pieces; the model expects {}",
        args.tokenizer.display(),
        tokenizer.len(),
        VOCAB - ctc::LANGUAGES.len()
    );
    if !args.weights.is_file() {
        bail!(
            "{} not found (run conmamba-convert first)",
            args.weights.display()
        );
    }

    let device = args.device.device();
    let started = Instant::now();
    let model = Model::from_file(&args.weights, &device);
    if args.verbose {
        eprintln!(
            "loaded {} in {:.2?}",
            args.weights.display(),
            started.elapsed()
        );
    }

    let max_samples = (args.max_seconds * SAMPLE_RATE as f32) as usize;
    let mut failed = false;
    for path in &args.audio {
        match transcribe(&model, &device, &tokenizer, path, max_samples, &args) {
            Ok(segments) => println!("{}\t{}", path.display(), ctc::format_segments(&segments)),
            Err(e) => {
                eprintln!("{}: {e:#}", path.display());
                failed = true;
            }
        }
    }
    if failed {
        std::process::exit(1);
    }
    Ok(())
}

fn transcribe(
    model: &Model,
    device: &Device,
    tokenizer: &Tokenizer,
    path: &Path,
    max_samples: usize,
    args: &Args,
) -> Result<Vec<Segment>> {
    let wav = audio::read_wav(path)?;
    // The front end frames with a 25 ms window and the subsampling needs a few frames.
    ensure!(
        wav.len() >= SAMPLE_RATE as usize / 10,
        "audio is shorter than 0.1 s"
    );

    let started = Instant::now();
    let mut segments: Vec<Segment> = Vec::new();
    for (i, piece) in audio_pieces(&wav, max_samples).into_iter().enumerate() {
        let dump = args.dump_log_probs.as_ref().map(|dir| {
            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
            dir.join(format!("{stem}.{i}.f32"))
        });
        let frame_ids = run_model(model, device, piece, dump.as_deref())?;
        for seg in ctc::greedy(&frame_ids, tokenizer) {
            // A piece without its own tag continues the language of the previous piece.
            match (seg.language, segments.last_mut()) {
                (None, Some(prev)) => {
                    prev.text.push(' ');
                    prev.text.push_str(&seg.text);
                }
                _ => segments.push(seg),
            }
        }
    }
    if args.verbose {
        let secs = wav.len() as f32 / SAMPLE_RATE as f32;
        let took = started.elapsed().as_secs_f32();
        eprintln!(
            "{}: {secs:.1} s audio in {took:.2} s (RTF {:.3})",
            path.display(),
            took / secs
        );
    }
    Ok(segments)
}

/// Runs one utterance through the model and returns the best class of each valid frame.
fn run_model(
    model: &Model,
    device: &Device,
    samples: &[f32],
    dump: Option<&Path>,
) -> Result<Vec<usize>> {
    let n = samples.len();
    let wav = Tensor::<2>::from_data(TensorData::new(samples.to_vec(), [1, n]), device);
    // The ONNX graph's integer constants are int64; the length input must match them
    // (the backend's default integer type may be int32).
    let wav_lengths =
        Tensor::<1, Int>::from_data(TensorData::new(vec![n as i64], [1]), (device, DType::I64));

    let (log_probs, lengths) = model.forward(wav, wav_lengths);

    let [batch, frames, vocab] = log_probs.dims();
    ensure!(
        batch == 1 && vocab == VOCAB,
        "unexpected output shape [{batch}, {frames}, {vocab}]"
    );
    let valid = lengths
        .into_data()
        .convert::<i64>()
        .try_to_vec::<i64>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?[0];
    let valid = usize::try_from(valid)
        .context("negative length")?
        .min(frames);

    if let Some(dump) = dump {
        let values = log_probs
            .clone()
            .slice([0..1, 0..valid])
            .into_data()
            .convert::<f32>();
        let values = values
            .try_to_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dump, bytes).with_context(|| format!("cannot write {}", dump.display()))?;
    }

    // Argmax on the device: only `frames` ids come back instead of frames x 1804 floats.
    let ids = log_probs.argmax(2).into_data().convert::<i64>();
    let ids = ids
        .try_to_vec::<i64>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    Ok(ids[..valid].iter().map(|&i| i as usize).collect())
}

/// Splits `wav` into pieces of at most `max` samples, each cut at the quietest 50 ms of
/// the last 5 s before the limit (so words are rarely split). `max == 0` disables cutting.
fn audio_pieces(wav: &[f32], max: usize) -> Vec<&[f32]> {
    const WINDOW: usize = SAMPLE_RATE as usize / 20; // 50 ms
    const SEARCH: usize = SAMPLE_RATE as usize * 5;
    const MIN_PIECE: usize = SAMPLE_RATE as usize / 10;
    let mut cuts = vec![0];
    let mut start = 0;
    while max > 0 && wav.len() - start > max {
        let rest = &wav[start..];
        let mut best = (max, f32::INFINITY);
        let mut at = max.saturating_sub(SEARCH).max(max / 2);
        while at + WINDOW <= max {
            let energy: f32 = rest[at..at + WINDOW].iter().map(|s| s * s).sum();
            if energy < best.1 {
                best = (at + WINDOW / 2, energy);
            }
            at += WINDOW / 2;
        }
        start += best.0;
        cuts.push(start);
    }
    // A very short tail would be shorter than the model's receptive field: merge it into
    // the previous piece (which may then exceed `max` by less than MIN_PIECE).
    if cuts.len() > 1 && wav.len() - start < MIN_PIECE {
        cuts.pop();
    }
    cuts.push(wav.len());
    cuts.windows(2).map(|w| &wav[w[0]..w[1]]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_cover_the_input_and_respect_the_limit() {
        let wav: Vec<f32> = (0..SAMPLE_RATE as usize * 70)
            .map(|i| ((i % 400) as f32 / 400.0) - 0.5)
            .collect();
        let max = SAMPLE_RATE as usize * 30;
        let pieces = audio_pieces(&wav, max);
        assert_eq!(pieces.iter().map(|p| p.len()).sum::<usize>(), wav.len());
        assert!(pieces.iter().all(|p| p.len() <= max));
        assert_eq!(pieces.len(), 3);
        assert_eq!(audio_pieces(&wav, 0).len(), 1);
    }

    #[test]
    fn cuts_at_silence() {
        let sr = SAMPLE_RATE as usize;
        let mut wav = vec![0.5f32; sr * 12];
        wav[sr * 8..sr * 8 + sr / 5].fill(0.0); // 200 ms of silence at 8 s
        let pieces = audio_pieces(&wav, sr * 10);
        let cut = pieces[0].len();
        assert!((sr * 8..sr * 8 + sr / 5).contains(&cut), "cut at {cut}");
    }
}
