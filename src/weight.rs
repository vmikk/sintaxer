//! Per-word integer weights for the scoring stage.
//!
//! SINTAX counts every matched word as exactly one, so a word present in
//! almost every reference contributes as much to a bootstrap score as a
//! genus-diagnostic one. At k=8 over ITS that is not a marginal effect: the
//! median word sits in 0.29% of references while 52 words sit in over 90% of
//! them. This module turns "how many taxa contain this word" into a small
//! integer the scoring kernels multiply by.
//!
//! Three properties are load-bearing.
//!
//! **Only scoring is weighted.** The rank pass is O(references); scoring is
//! bounded by `--candidates`. Pruning or
//! reweighting the rank pass was measured to wreck candidate ranking
//! (docs/V2_STATUS.md), and candidate generation only has to *contain* the
//! winner, not order it.
//!
//! **Weights are powers of two.** Adding `2^s` to bit-sliced counters is one
//! `ripple_add_dense` starting at plane `s`, so weighting costs nothing per sampled
//! word over the unweighted kernel.
//!
//! **Weights never touch a float.** The tier is chosen by integer comparison,
//! so no `ln`/`powf` result -- which routes to platform libm and is not
//! bit-specified -- can land a word on the far side of a boundary on one
//! machine and not another.
use crate::{WORDS, index::Index};
use anyhow::{Result, ensure};

/// Weight of a word the database does not consider informative.
pub const MIN_WEIGHT: u8 = 1;

/// Weight of an informative word.
///
/// The ratio is what matters, and it was measured rather than assumed. On
/// `rdp_its` at 90% identity, matched against the unweighted classifier at the
/// cutoff that produces the same over-classification rate:
///
/// | tiers | ratio | genus TPR at matched OCR |
/// |---|---:|---:|
/// | {2,4} | 2:1 | +0.1 -- indistinguishable from unweighted |
/// | {1,4} | 4:1 | **+2.1** |
///
/// 4 is also the ceiling a `u8` score allows: `SAMPLE_SIZE * 4` is 128, and
/// the next tier up would overflow at 256. Going further means widening
/// `scoring::Top::score`, which has not been shown to be worth it.
pub const MAX_WEIGHT: u8 = 4;

/// Share of the words that occur in the database, as a percentage, promoted to
/// [`MAX_WEIGHT`]: the rarest `SHARE`% of words are the informative ones.
///
/// A quantile rather than a fixed fraction of the database, because the
/// document-frequency distribution at k=8 is extremely skewed and its shape
/// does not scale with reference count. A fixed `df < N/20` cut promotes 98% of
/// the vocabulary on ITS, which multiplies every score by a constant and cannot
/// change a single call. A quantile controls directly what the tiers are for --
/// how much of the vocabulary counts as informative -- and means a threshold
/// calibrated on a 16,000-reference database still means something on a
/// 1,500,000-reference one.
/// 25 measured best at genus on `rdp_its`; 50 gives up sensitivity for a
/// little more specificity, and 10 is close enough to unweighted to be
/// indistinguishable from it.
pub const DEFAULT_SHARE: u8 = 25;

/// The floor a replicate's score must clear before it may vote.
///
/// This is `2 * MIN_WEIGHT`, which is 2 -- the same value the unweighted
/// classifier uses, so abstention behaves identically whether or not weighting
/// is on. Note that the floor has never meant "two distinct words matched":
/// draws are with replacement and a repeated word contributes repeatedly, so a
/// score of two has always been reachable from one word drawn twice.
pub const FLOOR: u8 = 2 * MIN_WEIGHT;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, clap::ValueEnum)]
pub enum Source {
    /// Every word weighs one. Bit-identical to the unweighted classifier.
    #[default]
    Off,
    /// Inverse document frequency over references.
    ///
    /// Free -- `df` is already in every word-directory entry -- but it tracks
    /// sequencing effort as much as biology: duplicating a genus's records
    /// makes its words look common. The control arm, not the default.
    Df,
    /// Inverse document frequency over distinct genera.
    ///
    /// Invariant to database redundancy by construction: duplicating records
    /// cannot change how many genera contain a word. That matters on a
    /// database like EUKARYOME, where one genus holds 42,757 members and
    /// another holds one.
    Genus,
    /// Inverse document frequency over distinct families. Coarser than
    /// `Genus`, and correspondingly less discriminating.
    Family,
}

impl Source {
    fn label(self) -> &'static str {
        match self {
            Source::Off => "off",
            Source::Df => "df",
            Source::Genus => "genus",
            Source::Family => "family",
        }
    }
}

/// A 64 KiB word-indexed weight table, built once and shared by every worker.
pub struct Table {
    weights: Box<[u8; WORDS]>,
    source: Source,
    max: u8,
}

impl Table {
    /// The identity table. `Table::off().get(w) == 1` for every word.
    pub fn off() -> Self {
        Self {
            weights: Box::new([1; WORDS]),
            source: Source::Off,
            max: 1,
        }
    }

    pub fn build(index: &Index, source: Source, share: u8) -> Result<Self> {
        if source == Source::Off {
            return Ok(Self::off());
        }
        ensure!(
            (1..=99).contains(&share),
            "weight share must be a percentage in 1..=99"
        );
        ensure!(index.references > 0, "empty reference database");
        let counts: Vec<u32> = (0..WORDS)
            .map(|word| match source {
                Source::Off => unreachable!(),
                Source::Df => index.document_frequency(word as u16),
                Source::Genus => index.genus_frequency(word as u16),
                Source::Family => index.family_frequency(word as u16),
            })
            .collect();

        // The threshold is the `share`-th percentile of the counts of words
        // that actually occur. Absent words are excluded: 65,536 - 65,392 of
        // them on ITS, but on a small or narrow database they would otherwise
        // dominate the quantile and drag the threshold to zero.
        let mut occurring: Vec<u32> = counts.iter().copied().filter(|&c| c > 0).collect();
        ensure!(!occurring.is_empty(), "no words occur in the database");
        occurring.sort_unstable();
        let rank = (occurring.len() * share as usize / 100).min(occurring.len() - 1);
        let threshold = occurring[rank];

        let mut weights = Box::new([MIN_WEIGHT; WORDS]);
        for (word, slot) in weights.iter_mut().enumerate() {
            // At or below, so a run of tied counts straddling the quantile
            // goes wholly to the informative tier rather than splitting on
            // word order. It has to resolve one way or the other, and this way
            // round the table is never empty: on a small or highly redundant
            // database most words occur exactly once, the quantile *is* one,
            // and a strict comparison would promote nothing at all. The
            // realised share is reported by `tiers` and printed by --profile.
            //
            // A word absent from the database contributes zero to every
            // reference whatever its weight, so it stays plain rather than
            // being called maximally informative by an empty count.
            if counts[word] > 0 && counts[word] <= threshold {
                *slot = MAX_WEIGHT;
            }
        }
        Ok(Self {
            weights,
            source,
            max: MAX_WEIGHT,
        })
    }

    #[inline]
    pub fn get(&self, word: u16) -> u8 {
        self.weights[word as usize]
    }
    pub fn source(&self) -> Source {
        self.source
    }
    /// The largest weight any word can carry, which sizes the counter planes
    /// and the score ceiling.
    pub fn max(&self) -> u8 {
        self.max
    }
    /// Words at each tier, for `--profile`.
    pub fn tiers(&self) -> (usize, usize) {
        let informative = self
            .weights
            .iter()
            .filter(|&&w| w == MAX_WEIGHT && self.max > 1)
            .count();
        (WORDS - informative, informative)
    }
    pub fn digest(&self) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"sintaxer/weights\0");
        hasher.update(self.source.label().as_bytes());
        hasher.update(self.weights.as_slice());
        hasher.finalize().to_hex()[..16].to_string()
    }
    pub fn label(&self) -> &'static str {
        self.source.label()
    }
}

impl Default for Table {
    fn default() -> Self {
        Self::off()
    }
}
