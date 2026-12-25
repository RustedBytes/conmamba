//! Minimal SentencePiece *decoder*: reads the piece table from `tokenizer.model`
//! (a `sentencepiece.ModelProto` protobuf) and turns ids back into text.
//!
//! Only decoding is needed for CTC output, so this avoids linking the C++ library.
//! Supported piece types: NORMAL, USER_DEFINED, BYTE (`<0xNN>`), and CONTROL/UNKNOWN/UNUSED
//! (which decode to nothing, or to ` ⁇ ` for UNKNOWN, as in SentencePiece).

use std::path::Path;

use anyhow::{Context, Result, bail};

/// Word-boundary marker used by SentencePiece (U+2581).
const SPACE_MARK: char = '\u{2581}';

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PieceKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Byte(u8),
    Unused,
}

#[derive(Debug, Clone)]
struct Piece {
    text: String,
    kind: PieceKind,
}

pub struct Tokenizer {
    pieces: Vec<Piece>,
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        Self::from_bytes(&bytes)
            .with_context(|| format!("{} is not a SentencePiece model", path.display()))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut pieces = Vec::new();
        let mut r = Reader::new(bytes);
        while !r.is_empty() {
            let (field, wire) = r.key()?;
            match (field, wire) {
                // ModelProto.pieces = 1 (repeated SentencePiece)
                (1, WIRE_LEN) => pieces.push(parse_piece(r.bytes()?)?),
                _ => r.skip(wire)?,
            }
        }
        if pieces.is_empty() {
            bail!("no pieces found");
        }
        Ok(Self { pieces })
    }

    /// Number of pieces (vocabulary size of the SentencePiece model itself).
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    /// Decodes ids to text like `SentencePieceProcessor::decode`. Ids outside the table are skipped.
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            let Some(p) = self.pieces.get(id) else {
                continue;
            };
            match p.kind {
                PieceKind::Normal | PieceKind::UserDefined => {
                    bytes.extend_from_slice(p.text.as_bytes())
                }
                PieceKind::Byte(b) => bytes.push(b),
                PieceKind::Unknown => bytes.extend_from_slice(" \u{2047} ".as_bytes()),
                PieceKind::Control | PieceKind::Unused => {}
            }
        }
        let text = String::from_utf8_lossy(&bytes).replace(SPACE_MARK, " ");
        text.strip_prefix(' ').unwrap_or(&text).to_string()
    }
}

fn parse_piece(bytes: &[u8]) -> Result<Piece> {
    let mut text = String::new();
    let mut kind_code = 1u64; // NORMAL is the proto default
    let mut r = Reader::new(bytes);
    while !r.is_empty() {
        let (field, wire) = r.key()?;
        match (field, wire) {
            (1, WIRE_LEN) => {
                text = String::from_utf8(r.bytes()?.to_vec()).context("piece is not UTF-8")?
            }
            (3, WIRE_VARINT) => kind_code = r.varint()?,
            _ => r.skip(wire)?,
        }
    }
    let kind = match kind_code {
        1 => PieceKind::Normal,
        2 => PieceKind::Unknown,
        3 => PieceKind::Control,
        4 => PieceKind::UserDefined,
        5 => PieceKind::Unused,
        6 => PieceKind::Byte(
            parse_byte_piece(&text).with_context(|| format!("bad byte piece {text:?}"))?,
        ),
        other => bail!("unknown piece type {other}"),
    };
    Ok(Piece { text, kind })
}

/// `<0x41>` -> 0x41
fn parse_byte_piece(text: &str) -> Option<u8> {
    let hex = text.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(hex, 16).ok()
}

const WIRE_VARINT: u8 = 0;
const WIRE_I64: u8 = 1;
const WIRE_LEN: u8 = 2;
const WIRE_I32: u8 = 5;

/// Just enough of the protobuf wire format to walk a message.
struct Reader<'a> {
    buf: &'a [u8],
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }

    fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    fn varint(&mut self) -> Result<u64> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let (&b, rest) = self.buf.split_first().context("truncated varint")?;
            self.buf = rest;
            value |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(value);
            }
        }
        bail!("varint too long")
    }

    fn key(&mut self) -> Result<(u64, u8)> {
        let k = self.varint()?;
        Ok((k >> 3, (k & 7) as u8))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.buf.len() {
            bail!("truncated field");
        }
        let (head, rest) = self.buf.split_at(n);
        self.buf = rest;
        Ok(head)
    }

    fn bytes(&mut self) -> Result<&'a [u8]> {
        let n = usize::try_from(self.varint()?)?;
        self.take(n)
    }

    fn skip(&mut self, wire: u8) -> Result<()> {
        match wire {
            WIRE_VARINT => self.varint().map(|_| ()),
            WIRE_I64 => self.take(8).map(|_| ()),
            WIRE_LEN => self.bytes().map(|_| ()),
            WIRE_I32 => self.take(4).map(|_| ()),
            other => bail!("unsupported wire type {other}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(text: &str, kind: u64) -> Vec<u8> {
        let mut p = vec![0x0a, text.len() as u8];
        p.extend_from_slice(text.as_bytes());
        p.extend_from_slice(&[0x15, 0, 0, 0, 0]); // score (fixed32), skipped
        p.extend_from_slice(&[0x18, kind as u8]);
        let mut m = vec![0x0a, p.len() as u8];
        m.extend(p);
        m
    }

    #[test]
    fn decodes_pieces_and_bytes() {
        let mut model = Vec::new();
        for (t, k) in [
            ("<unk>", 2),
            ("<s>", 3),
            ("\u{2581}При", 1),
            ("віт", 1),
            ("<0x21>", 6),
        ] {
            model.extend(piece(t, k));
        }
        let tok = Tokenizer::from_bytes(&model).unwrap();
        assert_eq!(tok.len(), 5);
        assert_eq!(tok.decode(&[1, 2, 3, 4]), "Привіт!");
        assert_eq!(tok.decode(&[2, 3, 2]), "Привіт При");
    }

    #[test]
    fn rejects_garbage() {
        assert!(Tokenizer::from_bytes(&[0xff]).is_err());
        assert!(Tokenizer::from_bytes(&[]).is_err());
    }
}
