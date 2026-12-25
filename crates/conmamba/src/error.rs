use std::path::PathBuf;

/// Errors returned by this crate.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A file could not be read.
    #[error("cannot read {}", path.display())]
    Io {
        /// The file.
        path: PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },

    /// The weights could not be loaded (wrong file, or weights from another conversion).
    #[error("cannot load model weights: {0}")]
    Weights(String),

    /// The SentencePiece model could not be parsed.
    #[error("invalid tokenizer model: {0}")]
    Tokenizer(String),

    /// The tokenizer does not match the model's output vocabulary.
    #[error("the tokenizer has {pieces} pieces, the model expects {expected}")]
    TokenizerMismatch {
        /// Pieces in the given tokenizer.
        pieces: usize,
        /// Pieces the model was trained with.
        expected: usize,
    },

    /// The audio is not sampled at [`SAMPLE_RATE`](crate::SAMPLE_RATE).
    #[error("audio is sampled at {0} Hz; the model needs 16000 Hz")]
    SampleRate(u32),

    /// The audio is shorter than [`MIN_SAMPLES`](crate::MIN_SAMPLES).
    #[error("audio is too short: {samples} samples, at least {min} needed")]
    TooShort {
        /// Samples given.
        samples: usize,
        /// Minimum number of samples.
        min: usize,
    },

    /// The audio contains NaN or infinite samples.
    #[error("audio contains NaN or infinite samples")]
    NonFiniteAudio,

    /// A WAV file could not be decoded.
    #[cfg(feature = "wav")]
    #[error("cannot decode WAV")]
    Wav(#[from] hound::Error),

    /// The model returned an output of an unexpected shape or type.
    #[error("unexpected model output: {0}")]
    Output(String),
}

/// `Result` with this crate's [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;
