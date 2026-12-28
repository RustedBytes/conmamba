//! Ukrainian, Russian and English speech recognition with
//! [ConMamba-uk-107M-long](https://huggingface.co/Yehor/conmamba-uk-107m-long) or
//! [ConMamba-uk-37M + radiofree](https://huggingface.co/Yehor/conmamba-uk-37m-radiofree)
//! ([`Variant`]) in pure Rust, on any [Burn](https://burn.dev) backend.
//!
//! The model is a CTC recogniser: Conformer blocks whose self-attention is replaced by a
//! bidirectional Attentive Mamba mixer, 107M or 37M parameters. It writes case and punctuation and
//! marks the language of each run of speech with a tag, so it also handles code-switching.
//!
//! The network code is generated from the ONNX export by `conmamba-convert` and ships
//! with this crate; the weights (`conmamba.bpk`, 430 or 148 MB) are loaded at run time. The weights
//! are licensed for research use only (see the
//! [model card](https://huggingface.co/Yehor/conmamba-uk-107m-long)); this crate's code is
//! Apache-2.0.
//!
//! # Example
//!
//! ```no_run
//! use conmamba::{ConMamba, Device, Tokenizer, Transcriber};
//!
//! # fn main() -> conmamba::Result<()> {
//! let device = Device::default();
//! let model = ConMamba::from_file("conmamba.bpk", &device)?;
//! let transcriber = Transcriber::new(model, Tokenizer::embedded()?)?;
//!
//! let transcript = transcriber.transcribe_file("audio.wav")?;
//! for segment in &transcript.segments {
//!     println!("[{:6.2} - {:6.2}] {:?}: {}", segment.start, segment.end, segment.language, segment.text);
//! }
//! println!("{transcript}"); // "<uk> Добрий день ..."
//! # Ok(())
//! # }
//! ```
//!
//! Lower-level pieces are public too: [`ConMamba::log_probs`] for the raw CTC output (for
//! your own beam search or language model), [`ctc::greedy_decode`] and [`Tokenizer`].
//!
//! # Input
//!
//! 16 kHz mono `f32` samples in `[-1, 1]` ([`SAMPLE_RATE`]); log-mel features are computed
//! inside the model. Time and memory grow linearly with the input length (the Mamba scan
//! runs in chunked form); [`Transcriber`] cuts long recordings into pieces of at most 30 s
//! at quiet points ([`Transcriber::with_max_piece_seconds`]), so that each piece gets its
//! own language tag.
//!
//! # Features
//!
//! - `flex` (default): pure-Rust CPU backend. `metal`, `wgpu`, `cuda`: GPU backends.
//! - `apple-amx`: flex with matrix products on the Apple Silicon AMX coprocessor (about 2×
//!   faster on an M2; uses gemm's experimental support for undocumented instructions).
//! - `wav` (default): [`audio::read_wav`] and [`Transcriber::transcribe_file`].
//! - `embedded-tokenizer` (default): [`Tokenizer::embedded`].
//! - `serde`: `Serialize` for [`Transcript`], [`Segment`] and [`Language`].

#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]

pub mod audio;
pub mod ctc;
mod error;
mod language;
mod model;
mod tokenizer;
mod transcriber;

pub use ctc::Segment;
pub use error::{Error, Result};
pub use language::{Language, UnknownLanguage};
pub use model::{ConMamba, LogProbs, Variant};
pub use tokenizer::Tokenizer;
pub use transcriber::{Transcriber, Transcript};

/// Compiles the README's examples with the doctests, so they cannot go stale.
#[cfg(all(doctest, feature = "wav", feature = "embedded-tokenizer"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// The Burn version this crate is built on, for constructing devices and tensors.
pub use burn;
/// A compute device (backend and device index), e.g. `Device::default()` or `Device::metal()`.
pub use burn::tensor::Device;

/// Sample rate the model expects, in Hz.
pub const SAMPLE_RATE: u32 = 16_000;

/// Shortest input the model accepts, in samples (0.1 s).
pub const MIN_SAMPLES: usize = SAMPLE_RATE as usize / 10;

/// Number of output classes per frame: the 1801 SentencePiece pieces (piece 0, `<pad>`, is
/// the CTC blank) and 3 language tags.
pub const VOCAB_SIZE: usize = 1804;

/// Id of the CTC blank.
pub const BLANK_ID: usize = 0;

/// Duration of one output frame, in seconds (40 ms).
pub const FRAME_SECONDS: f32 = 0.04;
