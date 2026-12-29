use std::fmt;

/// Fortran TRIM removes only trailing ASCII blanks, preserving leading
/// blanks and all other bytes, including tabs.
pub(crate) fn trim(bytes: &[u8]) -> &[u8] {
    let end = bytes.iter().rposition(|&c| c != b' ').map_or(0, |i| i + 1);
    &bytes[..end]
}

/// Forward Fortran INDEX as a zero-based byte offset. The caller selects
/// the character lengths, including any trailing blanks to keep.
pub(crate) fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack
        .windows(needle.len())
        .position(|part| part == needle)
}

/// Fixed-width Fortran CHARACTER: byte indexing, blank padding and truncation.
#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FChar<const N: usize> {
    bytes: [u8; N],
}

impl<const N: usize> FChar<N> {
    #[must_use]
    pub const fn blank() -> Self {
        Self { bytes: [b' '; N] }
    }

    #[must_use]
    pub fn from_bytes(value: &[u8]) -> Self {
        let mut result = Self::blank();
        result.assign(value);
        result
    }

    pub fn assign(&mut self, value: &[u8]) {
        self.bytes.fill(b' ');
        let size = value.len().min(N);
        self.bytes[..size].copy_from_slice(&value[..size]);
    }

    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; N] {
        &self.bytes
    }

    /// Fortran TRIM removes trailing blank bytes, not arbitrary whitespace.
    #[must_use]
    pub fn trimmed_bytes(&self) -> &[u8] {
        trim(&self.bytes)
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        N
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        N == 0
    }
}

impl<const N: usize> Default for FChar<N> {
    fn default() -> Self {
        Self::blank()
    }
}

impl<const N: usize> From<&str> for FChar<N> {
    fn from(value: &str) -> Self {
        Self::from_bytes(value.as_bytes())
    }
}

impl<const N: usize> fmt::Debug for FChar<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("FChar")
            .field(&self.bytes.as_slice())
            .finish()
    }
}

impl<const N: usize> fmt::Display for FChar<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", String::from_utf8_lossy(self.trimmed_bytes()))
    }
}

#[cfg(test)]
mod tests {
    use super::find;

    #[test]
    fn forward_index_uses_the_first_byte_offset() {
        assert_eq!(find(b"", b""), Some(0));
        assert_eq!(find(b"\xff\0ababa", b"aba"), Some(2));
        assert_eq!(find(b"x", b"x "), None);
    }
}
