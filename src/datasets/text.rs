//! Character-level text for language models.

use crate::rng::Rng;

/// A bijection between the distinct characters of a text and `0..len`.
///
/// ```
/// use corrode_nn::datasets::text::CharVocab;
///
/// let v = CharVocab::new("hello");
/// assert_eq!(v.len(), 4); // e h l o
/// assert_eq!(v.encode("hole"), Some(vec![1, 3, 2, 0]));
/// assert_eq!(v.encode("help"), None);
/// assert_eq!(v.decode(&[1, 0]), "he");
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharVocab {
    /// Sorted and distinct.
    chars: Vec<char>,
}

impl CharVocab {
    /// The vocabulary of all characters in `text`, in code point order.
    pub fn new(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        Self { chars }
    }

    /// Number of distinct characters.
    pub fn len(&self) -> usize {
        self.chars.len()
    }

    /// Returns `true` if the vocabulary came from an empty text.
    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    /// Token indices of `text`, or `None` if it has an unknown character.
    pub fn encode(&self, text: &str) -> Option<Vec<usize>> {
        text.chars().map(|c| self.chars.binary_search(&c).ok()).collect()
    }

    /// The text for some token indices.
    ///
    /// # Panics
    ///
    /// Panics if an index is not in the vocabulary.
    pub fn decode(&self, tokens: &[usize]) -> String {
        tokens.iter().map(|&t| self.chars[t]).collect()
    }
}

/// Copies the windows of `len` tokens beginning at `starts`, and the same
/// windows shifted by one: at each position, the target is the next token.
/// Both are flat, one window after another.
///
/// ```
/// use corrode_nn::datasets::text::windows;
///
/// let (x, y) = windows(&[10, 11, 12, 13, 14], &[0, 2], 2);
/// assert_eq!(x, [10, 11, 12, 13]);
/// assert_eq!(y, [11, 12, 13, 14]);
/// ```
///
/// # Panics
///
/// Panics if a window or its shifted copy does not fit into `tokens`.
pub fn windows(tokens: &[usize], starts: &[usize], len: usize) -> (Vec<usize>, Vec<usize>) {
    let cut =
        |shift| starts.iter().flat_map(move |&s| &tokens[s + shift..s + shift + len]).copied();
    (cut(0).collect(), cut(1).collect())
}

/// [`windows`] at `batch` uniformly random positions, for training.
///
/// # Panics
///
/// Panics if `tokens` has no more than `len` elements.
pub fn random_windows(
    tokens: &[usize],
    batch: usize,
    len: usize,
    rng: &mut Rng,
) -> (Vec<usize>, Vec<usize>) {
    assert!(tokens.len() > len, "{} tokens are too few for windows of {len}", tokens.len());
    let starts: Vec<usize> = (0..batch).map(|_| rng.below(tokens.len() - len)).collect();
    windows(tokens, &starts, len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding_round_trips_beyond_ascii() {
        let text = "∂L/∂a = Σ g·b\n";
        let v = CharVocab::new(text);
        assert_eq!(v.decode(&v.encode(text).unwrap()), text);
    }

    #[test]
    fn random_windows_reach_both_ends_and_stay_aligned() {
        let tokens: Vec<usize> = (0..6).collect();
        let (x, y) = random_windows(&tokens, 200, 3, &mut Rng::new(0));
        assert_eq!((x.len(), y.len()), (600, 600));
        assert!(x.iter().zip(&y).all(|(a, b)| a + 1 == *b));
        assert_eq!((x.iter().min(), y.iter().max()), (Some(&0), Some(&5)));
    }

    #[test]
    #[should_panic(expected = "too few")]
    fn text_shorter_than_a_window_panics() {
        let _ = random_windows(&[1, 2, 3], 1, 3, &mut Rng::new(0));
    }
}
