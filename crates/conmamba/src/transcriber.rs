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
    /// inputs. The exported Mamba scan is quadratic in length, so memory grows with the
    /// square of this value; the model card recommends pieces of up to about a minute.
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
    pub fn transcribe(&self, samples: &[f32]) -> Result<Transcript> {
        if samples.len() < MIN_SAMPLES {
            return Err(Error::TooShort {
                samples: samples.len(),
                min: MIN_SAMPLES,
            });
        }
        let mut segments: Vec<Segment> = Vec::new();
        for range in self.pieces(samples) {
            let offset = range.start as f64 / f64::from(SAMPLE_RATE);
            let path = self.model.best_path(&samples[range])?;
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
        }
        Ok(Transcript {
            segments,
            duration: samples.len() as f32 / SAMPLE_RATE as f32,
        })
    }

    /// Reads a 16 kHz WAV file ([`audio::read_wav`](crate::audio::read_wav)) and transcribes it.
    #[cfg(feature = "wav")]
    pub fn transcribe_file(&self, path: impl AsRef<std::path::Path>) -> Result<Transcript> {
        self.transcribe(&crate::audio::read_wav(path)?)
    }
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
    pub fn languages(&self) -> impl Iterator<Item = Language> + '_ {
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
