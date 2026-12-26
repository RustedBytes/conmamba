//! High-level transcription: long-audio splitting, decoding and segment merging.

use std::fmt;
use std::ops::Range;

use crate::ctc::{Segment, greedy_decode};
use crate::{ConMamba, Error, Language, MIN_SAMPLES, Result, SAMPLE_RATE, Tokenizer, VOCAB_SIZE};

/// Default longest piece fed to the model at once, in seconds.
const DEFAULT_MAX_PIECE_SECONDS: f32 = 30.0;

/// Turns audio into a [`Transcript`] with greedy CTC decoding.
///
/// Recordings longer than the piece limit (30 s by default) are cut at quiet points and
/// decoded piece by piece; a piece that does not start with a language tag continues the
/// previous piece's segment.
#[derive(Debug)]
pub struct Transcriber {
    model: ConMamba,
    tokenizer: Tokenizer,
    max_piece_samples: usize,
}

impl Transcriber {
    /// Combines a model and its tokenizer.
    ///
    /// Fails with [`Error::TokenizerMismatch`] if the tokenizer does not fit the model's
    /// output vocabulary.
    pub fn new(model: ConMamba, tokenizer: Tokenizer) -> Result<Self> {
        let expected = VOCAB_SIZE - Language::ALL.len();
        if tokenizer.len() != expected {
            return Err(Error::TokenizerMismatch {
                pieces: tokenizer.len(),
                expected,
            });
        }
        Ok(Self {
            model,
            tokenizer,
            max_piece_samples: seconds_to_samples(DEFAULT_MAX_PIECE_SECONDS),
        })
    }

    /// Sets the longest piece fed to the model at once, in seconds; `None` feeds whole
    /// inputs. Time and memory grow linearly with this value; the model card recommends
    /// pieces of up to about a minute.
    pub fn with_max_piece_seconds(mut self, seconds: Option<f32>) -> Self {
        self.max_piece_samples = seconds.map_or(0, seconds_to_samples);
        self
    }

    /// The underlying model.
    pub fn model(&self) -> &ConMamba {
        &self.model
    }

    /// The tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Sample ranges in which [`transcribe`](Self::transcribe) feeds `samples` to the model.
    pub fn pieces(&self, samples: &[f32]) -> Vec<Range<usize>> {
        crate::audio::split_at_pauses(samples, self.max_piece_samples)
    }

    /// Transcribes 16 kHz mono samples in `[-1, 1]`.
    ///
    /// Fails with [`Error::TooShort`] if there are fewer than [`MIN_SAMPLES`] samples.
    pub fn transcribe(&self, samples: &[f32]) -> Result<Transcript> {
        if samples.len() < MIN_SAMPLES {
            return Err(Error::TooShort {
                samples: samples.len(),
                min: MIN_SAMPLES,
            });
        }
        self.transcribe_ranges(samples, std::iter::once(0..samples.len()))
    }

    /// Transcribes only the given sample ranges of `samples`, such as the speech regions a
    /// voice-activity detector found, and skips the rest.
    ///
    /// Each range starts a new piece, so the model tags its language afresh. Ranges longer
    /// than the piece limit are still cut at quiet points. Segment times are in seconds from
    /// the start of `samples`, and [`Transcript::duration`] is the length of all of
    /// `samples`.
    ///
    /// The ranges are cleaned up first rather than rejected: they are clamped to
    /// `samples`, sorted, and merged where they overlap or touch, and those shorter than
    /// [`MIN_SAMPLES`] after that are skipped. With no usable range, the transcript has no
    /// segments.
    ///
    /// ```no_run
    /// # fn main() -> conmamba::Result<()> {
    /// # let transcriber: conmamba::Transcriber = unimplemented!();
    /// let samples = conmamba::audio::read_wav("talk.wav")?;
    /// // Speech from 1.0 s to 4.5 s and from 6.0 s to the end, e.g. from a VAD.
    /// let speech = [16_000..72_000, 96_000..samples.len()];
    /// let transcript = transcriber.transcribe_ranges(&samples, speech)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn transcribe_ranges(
        &self,
        samples: &[f32],
        ranges: impl IntoIterator<Item = Range<usize>>,
    ) -> Result<Transcript> {
        let mut segments: Vec<Segment> = Vec::new();
        for range in normalize_ranges(ranges, samples.len()) {
            for piece in self.pieces(&samples[range.clone()]) {
                let piece = range.start + piece.start..range.start + piece.end;
                self.decode_piece(samples, piece, &mut segments)?;
            }
        }
        Ok(Transcript {
            segments,
            duration: samples.len() as f32 / SAMPLE_RATE as f32,
        })
    }

    /// Decodes `samples[piece]` and appends its segments, with times from the start of
    /// `samples`. A segment without a language tag continues the previous one.
    fn decode_piece(
        &self,
        samples: &[f32],
        piece: Range<usize>,
        segments: &mut Vec<Segment>,
    ) -> Result<()> {
        let offset = piece.start as f64 / f64::from(SAMPLE_RATE);
        let path = self.model.best_path(&samples[piece])?;
        for mut seg in greedy_decode(&path, &self.tokenizer) {
            seg.start = shift(seg.start, offset);
            seg.end = shift(seg.end, offset);
            match (seg.language, segments.last_mut()) {
                (None, Some(prev)) => {
                    prev.text.push(' ');
                    prev.text.push_str(&seg.text);
                    prev.end = seg.end;
                }
                _ => segments.push(seg),
            }
        }
        Ok(())
    }

    /// Reads a 16 kHz WAV file ([`audio::read_wav`](crate::audio::read_wav)) and transcribes it.
    #[cfg(feature = "wav")]
    pub fn transcribe_file(&self, path: impl AsRef<std::path::Path>) -> Result<Transcript> {
        self.transcribe(&crate::audio::read_wav(path)?)
    }
}

/// Clamps `ranges` to `0..len`, sorts them, merges those that overlap or touch, and drops
/// those shorter than [`MIN_SAMPLES`].
fn normalize_ranges(
    ranges: impl IntoIterator<Item = Range<usize>>,
    len: usize,
) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = ranges
        .into_iter()
        .map(|r| {
            let end = r.end.min(len);
            r.start.min(end)..end
        })
        .filter(|r| !r.is_empty())
        .collect();
    ranges.sort_unstable_by_key(|r| r.start);
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    for r in ranges {
        match merged.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => merged.push(r),
        }
    }
    merged.retain(|r| r.len() >= MIN_SAMPLES);
    merged
}

/// `time + offset`, rounded to centiseconds (the 40 ms frame grid).
fn shift(time: f32, offset: f64) -> f32 {
    ((f64::from(time) + offset) * 100.0).round() as f32 / 100.0
}

fn seconds_to_samples(seconds: f32) -> usize {
    (seconds.max(0.0) * SAMPLE_RATE as f32) as usize
}

/// The result of [`Transcriber::transcribe`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Transcript {
    /// Per-language runs of text, in time order.
    pub segments: Vec<Segment>,
    /// Length of the audio, in seconds.
    pub duration: f32,
}

impl Transcript {
    /// The text without language tags, segments joined by spaces.
    pub fn text(&self) -> String {
        self.segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The languages of the segments, in order (consecutive repeats kept).
    pub fn languages(&self) -> impl Iterator<Item = Language> {
        self.segments.iter().filter_map(|s| s.language)
    }
}

/// Formats as `<uk> text <en> text`, like the reference `transcribe.py`.
impl fmt::Display for Transcript {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, s) in self.segments.iter().enumerate() {
            if i > 0 {
                f.write_str(" ")?;
            }
            if let Some(lang) = s.language {
                write!(f, "<{lang}> ")?;
            }
            f.write_str(&s.text)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(language: Option<Language>, text: &str) -> Segment {
        Segment {
            language,
            text: text.into(),
            start: 0.0,
            end: 1.0,
        }
    }

    #[test]
    fn normalize_ranges_clamps_sorts_merges_and_drops_short_ones() {
        let m = MIN_SAMPLES;
        // Past the end: clamped.
        assert_eq!(
            normalize_ranges(std::iter::once(0..10 * m), 5 * m),
            vec![0..5 * m]
        );
        // Starting past the end, inverted, empty or too short: dropped.
        #[allow(clippy::reversed_empty_ranges, reason = "testing inverted input")]
        let junk = [6 * m..7 * m, 3 * m..2 * m, m..m, 0..m - 1];
        assert!(normalize_ranges(junk, 5 * m).is_empty());
        // Unsorted, overlapping and touching ranges: sorted and merged.
        assert_eq!(
            normalize_ranges([8 * m..9 * m, 0..2 * m, m..3 * m, 3 * m..4 * m], 10 * m),
            vec![0..4 * m, 8 * m..9 * m]
        );
        // Two short pieces that touch can make one long enough to keep.
        assert_eq!(normalize_ranges([0..m / 2, m / 2..m], 10 * m), vec![0..m]);
    }

    #[test]
    fn display_and_text() {
        let t = Transcript {
            segments: vec![
                seg(None, "hm"),
                seg(Some(Language::Ukrainian), "Добрий день."),
                seg(Some(Language::English), "Hi."),
            ],
            duration: 3.0,
        };
        assert_eq!(t.to_string(), "hm <uk> Добрий день. <en> Hi.");
        assert_eq!(t.text(), "hm Добрий день. Hi.");
        assert_eq!(
            t.languages().collect::<Vec<_>>(),
            vec![Language::Ukrainian, Language::English]
        );
    }
}
