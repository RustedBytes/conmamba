//! WAV loading: 16 kHz, any channel count (averaged to mono), int or float samples.

use std::path::Path;

use anyhow::{Context, Result, bail};

pub const SAMPLE_RATE: u32 = 16_000;

/// Reads a WAV file as mono f32 samples in [-1, 1].
pub fn read_wav(path: &Path) -> Result<Vec<f32>> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let spec = reader.spec();
    if spec.sample_rate != SAMPLE_RATE {
        bail!(
            "{}: {} Hz; the model needs {SAMPLE_RATE} Hz (e.g. ffmpeg -i in -ar 16000 -ac 1 out.wav)",
            path.display(),
            spec.sample_rate
        );
    }
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            // Same scaling as soundfile/libsndfile: divide by 2^(bits-1).
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<_, _>>()?
        }
    };
    let channels = usize::from(spec.channels.max(1));
    if channels == 1 {
        return Ok(interleaved);
    }
    Ok(interleaved
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect())
}
