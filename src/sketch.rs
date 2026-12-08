//! One-permutation MinHash over the 16-bit word universe, for curation only.
//!
//! Selection compares references by k-mer content, and the word universe here
//! is exactly 65,536 values wide (`K = 8`). A bijective permutation of `u16`
//! therefore gives a genuine, *collision-free* min-hash: two distinct words can
//! never share a hash, so the usual "hash collisions bias the estimate" caveat
//! does not apply.
//!
//! The permuted range is split into `S` equal bins and each bin keeps its
//! minimum (one-permutation hashing). Bins line up across records, so a band
//! of [`BAND`] bins agrees with probability about `J^4`. An empty bin borrows
//! from the first non-empty bin on a fixed probe sequence (densification), so
//! short records keep that curve too.
//!
//! Version 1 cut its bands from one sorted bottom-32 sample, which matched
//! far less often beyond the first band.
//!
//! This module is not part of the classification contract. Changing it changes
//! which references a curated database keeps, never how a query is scored, so
//! it carries its own version rather than moving `ALGORITHM_VERSION`.

/// Selection contract version. Independent of `ALGORITHM_VERSION`: curation
/// changes the database, never the classifier.
///
/// 2: aligned, densified bins instead of a sliced bottom-k sample. Changes
/// every selector's output and invalidates survey caches.
pub const CURATION_VERSION: u32 = 2;

/// Bins per LSH band. Four `u16` fill a `u64` key exactly.
pub const BAND: usize = 4;

/// A bijection on `u16`.
///
/// Each step is invertible mod 2^16 -- xor-shift-right is its own inverse
/// family, and an odd multiplier is a unit -- so the composition is a
/// permutation, which is what makes each bin's minimum a uniform draw.
pub fn permute(word: u16) -> u16 {
    let mut x = word;
    x ^= x >> 8;
    x = x.wrapping_mul(0x88b5);
    x ^= x >> 7;
    x = x.wrapping_mul(0xe1b5);
    x ^= x >> 9;
    x
}

/// The smallest permuted word in each of `S` equal bins, densified.
/// Empty only for an empty word set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sketch<const S: usize> {
    values: [u16; S],
    len: u16,
}

impl<const S: usize> Default for Sketch<S> {
    fn default() -> Self {
        Self {
            values: [u16::MAX; S],
            len: 0,
        }
    }
}

impl<const S: usize> Sketch<S> {
    /// The bins, in bin order: all `S` of them, or none for an empty word set.
    pub fn values(&self) -> &[u16] {
        &self.values[..self.len as usize]
    }
    /// Rebuild from the values [`Sketch::values`] returned, for the curation
    /// survey cache.
    ///
    /// The unused tail is `u16::MAX`, exactly as [`sketch`] leaves it, so a
    /// restored sketch compares equal to the one it was serialized from. Longer
    /// input than `S` is truncated rather than trusted: a corrupt cache must not
    /// be able to produce a sketch claiming more values than it holds.
    pub fn restore(values: &[u16]) -> Self {
        let mut out = [u16::MAX; S];
        let len = values.len().min(S);
        out[..len].copy_from_slice(&values[..len]);
        Self {
            values: out,
            len: len as u16,
        }
    }
    /// A `u64` LSH key over band `band`, or `None` past the end of the sketch.
    /// Equal keys mean `BAND` aligned bins agree, which is the standard
    /// amplified estimator for "these two are close".
    pub fn band(&self, band: usize) -> Option<u64> {
        let start = band * BAND;
        let end = start + BAND;
        if end > self.len as usize {
            return None;
        }
        let mut key = 0u64;
        for &v in &self.values[start..end] {
            key = (key << 16) | u64::from(v);
        }
        Some(key)
    }
}

/// One-permutation sketch of a distinct word list (as produced by
/// [`crate::sequence::unique_words`]).
///
/// An empty bin `i` probes bins `(a·t + c) mod S` with an odd `a` and `c` from
/// `permute(i)`, which visits every bin. A borrowed value lies in its source
/// bin's range, so it only matches a record that borrowed from the same bin.
pub fn sketch<const S: usize>(words: &[u16]) -> Sketch<S> {
    const { assert!(S.is_power_of_two() && S >= 2 && S <= 1 << 16) };
    let shift = 16 - S.trailing_zeros();
    let mut bins = [None::<u16>; S];
    for &word in words {
        let value = permute(word);
        let bin = &mut bins[usize::from(value >> shift)];
        if bin.is_none_or(|min| value < min) {
            *bin = Some(value);
        }
    }
    let mut out = Sketch::<S>::default();
    if words.is_empty() {
        return out;
    }
    for (i, slot) in out.values.iter_mut().enumerate() {
        *slot = match bins[i] {
            Some(value) => value,
            None => {
                let h = usize::from(permute(i as u16));
                let (a, c) = ((h >> 8) | 1, h);
                (0..S)
                    .find_map(|t| bins[(a * t + c) % S])
                    .expect("a non-empty word set fills some bin")
            }
        };
    }
    out.len = S as u16;
    out
}

/// One-permutation Jaccard estimate: the fraction of aligned bins that agree.
///
/// Unbiased for densified bins.
pub fn jaccard<const S: usize>(a: &Sketch<S>, b: &Sketch<S>) -> f32 {
    let (x, y) = (a.values(), b.values());
    if x.is_empty() || y.is_empty() {
        return 0.0;
    }
    let shared = x.iter().zip(y).filter(|(u, v)| u == v).count();
    shared as f32 / S as f32
}
