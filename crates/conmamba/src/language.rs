use std::fmt;
use std::str::FromStr;

/// A language the model recognises. The model writes a language tag at the start of each
/// run of speech in one language, so a transcript is a sequence of per-language segments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub enum Language {
    /// Ukrainian, tag `<uk>`.
    #[cfg_attr(feature = "serde", serde(rename = "uk"))]
    Ukrainian,
    /// Russian, tag `<ru>`.
    #[cfg_attr(feature = "serde", serde(rename = "ru"))]
    Russian,
    /// English, tag `<en>`.
    #[cfg_attr(feature = "serde", serde(rename = "en"))]
    English,
}

impl Language {
    /// All languages, in the order of their tag ids.
    pub const ALL: [Language; 3] = [Language::Ukrainian, Language::Russian, Language::English];

    /// ISO 639-1 code: `uk`, `ru` or `en`.
    pub fn code(self) -> &'static str {
        match self {
            Language::Ukrainian => "uk",
            Language::Russian => "ru",
            Language::English => "en",
        }
    }

    /// The language whose tag has output id `id`. Tags follow the tokenizer's pieces:
    /// `<uk>` is `piece_count`, `<ru>` is `piece_count + 1`, `<en>` is `piece_count + 2`.
    pub fn from_token_id(id: usize, piece_count: usize) -> Option<Self> {
        id.checked_sub(piece_count)
            .and_then(|i| Self::ALL.get(i).copied())
    }
}

impl fmt::Display for Language {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// Error returned by [`Language::from_str`] for an unknown code.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown language code {0:?} (expected uk, ru or en)")]
pub struct UnknownLanguage(pub String);

impl FromStr for Language {
    type Err = UnknownLanguage;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|l| l.code().eq_ignore_ascii_case(s))
            .ok_or_else(|| UnknownLanguage(s.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_ids_follow_the_pieces() {
        assert_eq!(
            Language::from_token_id(1801, 1801),
            Some(Language::Ukrainian)
        );
        assert_eq!(Language::from_token_id(1803, 1801), Some(Language::English));
        assert_eq!(Language::from_token_id(1804, 1801), None);
        assert_eq!(Language::from_token_id(5, 1801), None);
    }

    #[test]
    fn codes_round_trip() {
        for l in Language::ALL {
            assert_eq!(l.code().parse::<Language>(), Ok(l));
        }
        assert!("de".parse::<Language>().is_err());
    }
}
