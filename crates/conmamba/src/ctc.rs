//! Greedy CTC decoding with language segmentation and timestamps.
//!
//! The model emits [`VOCAB_SIZE`](crate::VOCAB_SIZE) classes per 40 ms frame: id 0 is the
//! CTC blank, ids below the tokenizer's piece count are SentencePiece pieces, and the next
//! three ids are the language tags `<uk>`, `<ru>`, `<en>`, written at the start of each
//! language run.

use crate::{BLANK_ID, Language, Tokenizer};

/// A run of text in one language.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Segment {
    /// The language tag that opened the run; `None` for text before the first tag.
    pub language: Option<Language>,
    /// Decoded text (cased and punctuated).
    pub text: String,
    /// Start time in seconds: the frame of the language tag, or of the first piece.
    pub start: f32,
    /// End time in seconds: the end of the frame of the last piece.
    pub end: f32,
}

/// Decodes the greedy CTC path (best class per frame, e.g. from
/// [`ConMamba::best_path`](crate::ConMamba::best_path)): collapses repeats, drops blanks and
/// splits the text at language tags. Times are relative to the first frame.
pub fn greedy_decode(frame_ids: &[u32], tokenizer: &Tokenizer) -> Vec<Segment> {
    struct Run {
        language: Option<Language>,
        ids: Vec<usize>,
        start: Option<usize>,
        end: usize,
    }
    let n_pieces = tokenizer.len();
    let mut runs = vec![Run {
        language: None,
        ids: Vec::new(),
        start: None,
        end: 0,
    }];
    let mut prev = None;
    for (frame, &id) in frame_ids.iter().enumerate() {
        let id = id as usize;
        if Some(id) == prev {
            continue;
        }
        prev = Some(id);
        if id == BLANK_ID {
            continue;
        }
        if id >= n_pieces {
            let language = Language::from_token_id(id, n_pieces);
            runs.push(Run {
                language,
                ids: Vec::new(),
                start: Some(frame),
                end: frame + 1,
            });
        } else {
            let run = runs.last_mut().expect("runs is never empty");
            run.ids.push(id);
            run.start.get_or_insert(frame);
            run.end = frame + 1;
        }
    }
    runs.into_iter()
        .filter(|r| !r.ids.is_empty())
        .map(|r| Segment {
            language: r.language,
            text: tokenizer.decode(r.ids),
            start: frame_time(r.start.unwrap_or(0)),
            end: frame_time(r.end),
        })
        .collect()
}

/// Start time of `frame` in seconds ([`FRAME_SECONDS`](crate::FRAME_SECONDS) per frame),
/// computed in centiseconds so that it prints exactly (`5.32`, not `5.3199997`).
fn frame_time(frame: usize) -> f32 {
    /// [`FRAME_SECONDS`](crate::FRAME_SECONDS) in centiseconds.
    const FRAME_CENTISECONDS: usize = 4;
    (frame * FRAME_CENTISECONDS) as f32 / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pieces: 0 `<pad>` (blank), 1 `▁a`, 2 `b`; tags: 3 `<uk>`, 4 `<ru>`, 5 `<en>`.
    fn tokenizer() -> Tokenizer {
        let mut model = Vec::new();
        for (text, kind) in [("<pad>", 3u8), ("\u{2581}a", 1), ("b", 1)] {
            let mut p = vec![0x0a, text.len() as u8];
            p.extend_from_slice(text.as_bytes());
            p.extend_from_slice(&[0x18, kind]);
            model.extend([0x0a, p.len() as u8]);
            model.extend(p);
        }
        Tokenizer::from_bytes(&model).unwrap()
    }

    #[test]
    fn collapses_repeats_and_splits_at_tags() {
        let tok = tokenizer();
        // frames: <uk> a a _ a b _ <en> _ b b
        let ids = [3, 1, 1, 0, 1, 2, 0, 5, 0, 2, 2];
        let segs = greedy_decode(&ids, &tok);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].language, Some(Language::Ukrainian));
        assert_eq!(segs[0].text, "a ab");
        assert_eq!((segs[0].start, segs[0].end), (0.0, 0.24));
        assert_eq!(segs[1].language, Some(Language::English));
        assert_eq!(segs[1].text, "b");
        assert_eq!((segs[1].start, segs[1].end), (0.28, 0.4));
    }

    #[test]
    fn text_before_any_tag_and_empty_runs() {
        let tok = tokenizer();
        let segs = greedy_decode(&[0, 1, 4, 0], &tok);
        assert_eq!(segs.len(), 1, "a tag without text yields no segment");
        assert_eq!(segs[0].language, None);
        assert_eq!(segs[0].start, 0.04);
        assert!(greedy_decode(&[], &tok).is_empty());
    }
}
