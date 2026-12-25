//! Audio helpers: reading WAV files and cutting long recordings at pauses.

use std::ops::Range;

use crate::{MIN_SAMPLES, SAMPLE_RATE};

/// Reads a 16 kHz WAV file as mono `f32` samples in `[-1, 1]`.
///
/// Integer and float formats are accepted; channels are averaged. Other sample rates are
/// rejected with [`Error::SampleRate`](crate::Error::SampleRate): resample first, e.g.
/// `ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`.
#[cfg(feature = "wav")]
pub fn read_wav(path: impl AsRef<std::path::Path>) -> crate::Result<Vec<f32>> {
    let path = path.as_ref();
    let mut reader = hound::WavReader::open(path).map_err(|e| match e {
        hound::Error::IoError(source) => crate::Error::Io {
            path: path.to_path_buf(),
            source,
        },
        other => crate::Error::Wav(other),
    })?;
    let spec = reader.spec();
    if spec.sample_rate != SAMPLE_RATE {
        return Err(crate::Error::SampleRate(spec.sample_rate));
    }
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            // Same scaling as libsndfile: divide by 2^(bits - 1).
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

/// Splits `samples` into consecutive ranges of at most `max_len` samples, each cut at the
/// quietest 50 ms of the last 5 s before the limit, so that words are rarely split.
///
/// The ranges cover the input exactly. A tail shorter than [`MIN_SAMPLES`] is merged into
/// the previous range (which may then exceed `max_len` by less than `MIN_SAMPLES`).
/// `max_len == 0` returns the whole input as one range.
pub fn split_at_pauses(samples: &[f32], max_len: usize) -> Vec<Range<usize>> {
    const WINDOW: usize = SAMPLE_RATE as usize / 20; // 50 ms
    const SEARCH: usize = SAMPLE_RATE as usize * 5;
    let mut cuts = vec![0];
    let mut start = 0;
    while max_len > 0 && samples.len() - start > max_len {
        let rest = &samples[start..];
        let mut best = (max_len, f32::INFINITY);
        let mut at = max_len.saturating_sub(SEARCH).max(max_len / 2);
        while at + WINDOW <= max_len {
            let energy: f32 = rest[at..at + WINDOW].iter().map(|s| s * s).sum();
            if energy < best.1 {
                best = (at + WINDOW / 2, energy);
            }
            at += (WINDOW / 2).max(1);
        }
        start += best.0.max(1);
        cuts.push(start);
    }
    if cuts.len() > 1 && samples.len() - start < MIN_SAMPLES {
        cuts.pop();
    }
    cuts.push(samples.len());
    cuts.windows(2).map(|w| w[0]..w[1]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: usize = SAMPLE_RATE as usize;

    #[test]
    fn ranges_cover_the_input_and_respect_the_limit() {
        let wav: Vec<f32> = (0..SR * 70)
            .map(|i| ((i % 400) as f32 / 400.0) - 0.5)
            .collect();
        let ranges = split_at_pauses(&wav, SR * 30);
        assert_eq!(ranges.len(), 3);
        assert_eq!(ranges.first().unwrap().start, 0);
        assert_eq!(ranges.last().unwrap().end, wav.len());
        assert!(ranges.windows(2).all(|w| w[0].end == w[1].start));
        assert!(ranges.iter().all(|r| r.len() <= SR * 30));
        assert_eq!(split_at_pauses(&wav, 0), vec![0..wav.len()]);
    }

    #[test]
    fn cuts_at_silence() {
        let mut wav = vec![0.5f32; SR * 12];
        wav[SR * 8..SR * 8 + SR / 5].fill(0.0); // 200 ms of silence at 8 s
        let cut = split_at_pauses(&wav, SR * 10)[0].end;
        assert!((SR * 8..SR * 8 + SR / 5).contains(&cut), "cut at {cut}");
    }

    #[test]
    fn short_tail_is_merged() {
        // Loud except for a pause right before the limit, so the cut lands ~25 ms before it
        // and leaves a tail shorter than MIN_SAMPLES.
        let mut wav = vec![0.5f32; SR * 10 + MIN_SAMPLES / 2];
        wav[SR * 10 - SR / 20..SR * 10].fill(0.0);
        let ranges = split_at_pauses(&wav, SR * 10);
        assert_eq!(ranges.len(), 1);
    }
}
