//! Greedy CTC decoding with language-tag segmentation.
//!
//! The model emits 1804 classes per 40 ms frame: 0 is the CTC blank, 1..=1800 are
//! SentencePiece pieces, and the ids right after the SentencePiece table (1801, 1802, 1803)
//! are the language tags `<uk>`, `<ru>`, `<en>`, emitted at the start of each language run.

use crate::tokenizer::Tokenizer;

pub const BLANK: usize = 0;
pub const LANGUAGES: [&str; 3] = ["uk", "ru", "en"];

/// One run of text in a single language (`None` before the first tag).
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub language: Option<&'static str>,
    pub text: String,
}

/// Collapses repeats, drops blanks and splits the ids at language tags.
pub fn greedy(frame_ids: &[usize], tokenizer: &Tokenizer) -> Vec<Segment> {
    let n_pieces = tokenizer.len();
    let mut runs: Vec<(Option<&'static str>, Vec<usize>)> = vec![(None, Vec::new())];
    let mut prev = None;
    for &id in frame_ids {
        if Some(id) == prev {
            continue;
        }
        prev = Some(id);
        if id == BLANK {
            continue;
        }
        if id >= n_pieces {
            runs.push((LANGUAGES.get(id - n_pieces).copied(), Vec::new()));
        } else {
            runs.last_mut().expect("runs is never empty").1.push(id);
        }
    }
    runs.into_iter()
        .filter(|(_, ids)| !ids.is_empty())
        .map(|(language, ids)| Segment {
            language,
            text: tokenizer.decode(&ids),
        })
        .collect()
}

/// `<uk> text <en> text`, like the reference transcribe.py.
pub fn format_segments(segments: &[Segment]) -> String {
    segments
        .iter()
        .map(|s| match s.language {
            Some(lang) => format!("<{lang}> {}", s.text),
            None => s.text.clone(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}
