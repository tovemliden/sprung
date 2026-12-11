//! Frame header (bitstream v0). Every frame is self-describing:
//!
//! ```text
//! "SPRG" | version u8 | kind u8 | qp u8 | width u16le | height u16le | range-coded payload
//! ```

pub const MAGIC: [u8; 4] = *b"SPRG";
pub const VERSION: u8 = 0;
pub const HEADER_LEN: usize = 11;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    Intra = 0,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub kind: FrameKind,
    pub qp: u8,
    pub width: u16,
    pub height: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    BadMagic,
    UnsupportedVersion(u8),
    UnsupportedKind(u8),
    BadHeader,
    /// Payload ended early or a coded value was out of range.
    Corrupt,
    /// The payload signalled a prediction mode whose neighbours are missing.
    InvalidMode,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DecodeError {}

impl FrameHeader {
    pub fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&MAGIC);
        out.push(VERSION);
        out.push(self.kind as u8);
        out.push(self.qp);
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
    }

    pub fn parse(data: &[u8]) -> Result<(FrameHeader, &[u8]), DecodeError> {
        if data.len() < HEADER_LEN {
            return Err(DecodeError::BadHeader);
        }
        if data[..4] != MAGIC {
            return Err(DecodeError::BadMagic);
        }
        if data[4] != VERSION {
            return Err(DecodeError::UnsupportedVersion(data[4]));
        }
        let kind = match data[5] {
            0 => FrameKind::Intra,
            k => return Err(DecodeError::UnsupportedKind(k)),
        };
        let qp = data[6];
        let width = u16::from_le_bytes([data[7], data[8]]);
        let height = u16::from_le_bytes([data[9], data[10]]);
        if qp > crate::transform::QP_MAX || width == 0 || height == 0 {
            return Err(DecodeError::BadHeader);
        }
        Ok((
            FrameHeader {
                kind,
                qp,
                width,
                height,
            },
            &data[HEADER_LEN..],
        ))
    }
}
