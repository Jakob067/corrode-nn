//! Parser for the IDX file format used by MNIST.
//!
//! Layout (all integers big-endian):
//!
//! ```text
//! byte 0-1  zero
//! byte 2    element type (0x08 = unsigned byte; the only one supported)
//! byte 3    number of dimensions d
//! then      d × u32 dimension sizes
//! then      the elements, row-major
//! ```

use std::fmt;
use std::path::Path;

/// A parsed IDX file of unsigned bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Idx {
    /// Dimension sizes from the header.
    pub dims: Vec<usize>,
    /// The elements in row-major order.
    pub data: Vec<u8>,
}

/// Why an IDX file (or a dataset built from IDX files) could not be loaded.
#[derive(Debug)]
pub enum IdxError {
    /// Reading the file failed.
    Io(std::io::Error),
    /// The file ends before its header or data is complete.
    Truncated,
    /// The first two bytes are not zero.
    BadMagic([u8; 4]),
    /// The element type is not unsigned byte (0x08).
    UnsupportedType(u8),
    /// The data length does not match the dimensions in the header.
    LengthMismatch {
        /// Element count implied by the header.
        expected: usize,
        /// Element count actually present.
        actual: usize,
    },
    /// The file parsed, but its contents do not fit the dataset.
    Invalid(String),
}

impl fmt::Display for IdxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IdxError::Io(e) => write!(f, "I/O error: {e}"),
            IdxError::Truncated => write!(f, "file is truncated"),
            IdxError::BadMagic(m) => write!(f, "bad magic number {m:02x?}"),
            IdxError::UnsupportedType(t) => write!(f, "unsupported element type 0x{t:02x}"),
            IdxError::LengthMismatch { expected, actual } => {
                write!(f, "header promises {expected} elements, file has {actual}")
            }
            IdxError::Invalid(msg) => write!(f, "invalid dataset: {msg}"),
        }
    }
}

impl std::error::Error for IdxError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            IdxError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for IdxError {
    fn from(e: std::io::Error) -> Self {
        IdxError::Io(e)
    }
}

/// Parses an IDX file of unsigned bytes from memory.
///
/// ```
/// use corrode_nn::datasets::idx::parse_idx;
///
/// // A 2 × 3 matrix.
/// let bytes = [0, 0, 0x08, 2, 0, 0, 0, 2, 0, 0, 0, 3, 1, 2, 3, 4, 5, 6];
/// let idx = parse_idx(&bytes).unwrap();
/// assert_eq!(idx.dims, vec![2, 3]);
/// assert_eq!(idx.data, vec![1, 2, 3, 4, 5, 6]);
/// ```
///
/// # Errors
///
/// Returns an [`IdxError`] if the header is malformed, the element type is
/// not unsigned byte, or the data length does not match the header.
pub fn parse_idx(bytes: &[u8]) -> Result<Idx, IdxError> {
    let magic: [u8; 4] = bytes.get(..4).ok_or(IdxError::Truncated)?.try_into().unwrap_or([0; 4]);
    if magic[0] != 0 || magic[1] != 0 {
        return Err(IdxError::BadMagic(magic));
    }
    if magic[2] != 0x08 {
        return Err(IdxError::UnsupportedType(magic[2]));
    }
    let ndim = usize::from(magic[3]);
    let header_len = 4 + 4 * ndim;
    let header = bytes.get(4..header_len).ok_or(IdxError::Truncated)?;
    let dims: Vec<usize> = header
        .chunks_exact(4)
        .map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]]) as usize)
        .collect();
    let data = &bytes[header_len..];
    let expected = dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or(IdxError::LengthMismatch { expected: usize::MAX, actual: data.len() })?;
    if data.len() != expected {
        return Err(IdxError::LengthMismatch { expected, actual: data.len() });
    }
    Ok(Idx { dims, data: data.to_vec() })
}

/// Reads and parses an IDX file from disk.
///
/// # Errors
///
/// Returns [`IdxError::Io`] if the file cannot be read, otherwise as
/// [`parse_idx`].
pub fn read_idx(path: impl AsRef<Path>) -> Result<Idx, IdxError> {
    parse_idx(&std::fs::read(path)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_vector() {
        let idx = parse_idx(&[0, 0, 8, 1, 0, 0, 0, 3, 7, 8, 9]).unwrap();
        assert_eq!((idx.dims, idx.data), (vec![3], vec![7, 8, 9]));
    }

    #[test]
    fn rejects_malformed_files() {
        assert!(matches!(parse_idx(&[0, 0]), Err(IdxError::Truncated)));
        assert!(matches!(parse_idx(&[1, 0, 8, 1]), Err(IdxError::BadMagic(_))));
        assert!(matches!(parse_idx(&[0, 0, 0x0D, 1]), Err(IdxError::UnsupportedType(0x0D))));
        assert!(matches!(parse_idx(&[0, 0, 8, 1, 0, 0]), Err(IdxError::Truncated)));
        assert!(matches!(
            parse_idx(&[0, 0, 8, 1, 0, 0, 0, 3, 1, 2]),
            Err(IdxError::LengthMismatch { expected: 3, actual: 2 })
        ));
        assert!(matches!(
            parse_idx(&[0, 0, 8, 1, 0, 0, 0, 1, 1, 2]),
            Err(IdxError::LengthMismatch { expected: 1, actual: 2 })
        ));
    }

    #[test]
    fn errors_display_readably() {
        let e = parse_idx(&[0, 0, 0x0D, 1]).unwrap_err();
        assert_eq!(e.to_string(), "unsupported element type 0x0d");
    }
}
