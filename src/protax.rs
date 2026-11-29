//! PROTAX-flavoured scoring: a calibrated probability with an explicit
//! novel-taxon outcome, built from evidence the rank pass already produces.
//!
//! The published SINTAX confidence is a bootstrap vote fraction. It is a useful
//! ordering and it is not a probability: nothing in it can say "this query
//! belongs to a taxon that is not in the database", so all of that mass is
//! forced onto whichever taxon happened to win. On EUKARYOME -- 55% of
//! references carry a genus, and the ones that do not are unannotated *because*
//! they are divergent -- that is the dominant error mode, measured at 15.5%
//! genus over-classification in docs/ABSTENTION.md.
//!
//! PROTAX (Somervuo et al. 2016) is the published fix, and it is not a rival
//! classifier: it is a calibration layer that turns similarity covariates into
//! probabilities over a taxonomy. At each node it runs a multinomial logistic
//! over the children, with one extra outcome whose design row is all zeros --
//! so its score is always `exp(0)`, and every coefficient means "log-odds of
//! this child relative to the query belonging to something absent from the
//! database". The deployed PROTAX-fungi model uses SINTAX's own output as one
//! of its six predictors; this module computes the other five natively.
//!
//! See docs/PROTAX.md for the reading of the papers and the mapping.

use crate::{K, WORDS, index::Index};
use anyhow::{Context, Result, bail, ensure};
use std::path::Path;

/// Stored ranks, `d` through `g`. One coefficient block per rank, as PROTAX
/// fits one `beta_l` per taxonomic level rather than one per taxon.
pub const LEVELS: usize = 7;

/// Design-matrix columns. The unknown branch is all zeros and is never built.
pub const FEATURES: usize = 7;
/// Intercept for a named child with at least one scored reference.
pub const F_PRESENT: usize = 0;
/// Best PROTAX similarity to any reference under the child.
pub const F_S1: usize = 1;
/// Within-taxon mislabelling evidence; see [`gap`].
pub const F_GAP: usize = 2;
/// Share of bootstrap replicates whose winner fell under the child.
pub const F_VOTE: usize = 3;
/// `ln` of genus-rank descendants, standing in for PROTAX's `log(prior)`.
pub const F_GENERA: usize = 4;
/// Best similarity to the parent's *unnamed* references. Shared by every row.
pub const F_SENTINEL: usize = 5;
/// Intercept for a named child no scored reference fell under.
pub const F_ABSENT: usize = 6;

pub const COLUMNS: [&str; FEATURES] = [
    "present", "s1", "gap", "vote", "genera", "sentinel", "absent",
];

/// Identity below which PROTAX treats a match as carrying no information.
///
/// Verbatim from `classify.pl:92`, `$sim = $seqsim/100 - 0.7`, clamped at zero.
/// It is a rescaling rather than a threshold: it puts the informative range of
/// ITS identity into [0, 0.3] so a single coefficient can span it.
const FLOOR_IDENTITY: f32 = 0.7;

/// Fitted coefficients, one block per rank.
#[derive(Clone, Debug)]
pub struct Params {
    beta: [[f64; FEATURES]; LEVELS],
    digest: String,
}

impl Params {
    pub fn beta(&self, rank: usize) -> &[f64; FEATURES] {
        &self.beta[rank]
    }
    /// BLAKE3 of the file as read, so `--profile` can pin which fit produced a
    /// run the way `weights_blake3` already does for the weight table.
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Parse the whitespace-separated table written by `taxxi/fit_protax.py`.
    ///
    /// Deliberately not JSON: the crate's dependency list is seven crates and
    /// none of them is a deserializer. The shape also echoes PROTAX's own
    /// `params.*.level*` files, which are one line of floats each.
    pub fn parse(text: &str, digest: String) -> Result<Self> {
        let mut beta = [[0.0f64; FEATURES]; LEVELS];
        let mut seen = [false; LEVELS];
        for (number, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap().trim();
            if line.is_empty() {
                continue;
            }
            let mut fields = line.split_whitespace();
            let code = fields.next().unwrap();
            let rank = crate::taxonomy::RANKS
                .iter()
                .position(|r| code.as_bytes() == [*r])
                .with_context(|| format!("line {}: unknown rank {code:?}", number + 1))?;
            ensure!(!seen[rank], "line {}: rank {code} repeated", number + 1);
            seen[rank] = true;
            for (column, slot) in beta[rank].iter_mut().enumerate() {
                let value = fields.next().with_context(|| {
                    format!(
                        "line {}: rank {code} is missing column {}",
                        number + 1,
                        COLUMNS[column]
                    )
                })?;
                *slot = value
                    .parse::<f64>()
                    .with_context(|| format!("line {}: {value:?} is not a number", number + 1))?;
                ensure!(
                    slot.is_finite(),
                    "line {}: rank {code} column {} is not finite",
                    number + 1,
                    COLUMNS[column]
                );
            }
            ensure!(
                fields.next().is_none(),
                "line {}: rank {code} has more than {FEATURES} columns",
                number + 1
            );
        }
        if let Some(missing) = seen.iter().position(|s| !s) {
            bail!(
                "no coefficients for rank {}",
                crate::taxonomy::RANKS[missing] as char
            );
        }
        Ok(Self { beta, digest })
    }

    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading protax parameters {}", path.display()))?;
        let digest = blake3::hash(&bytes).to_hex().to_string();
        let text = String::from_utf8(bytes).context("protax parameters must be UTF-8")?;
        Self::parse(&text, digest)
    }
}

/// One scored reference: a candidate, or a replicate winner from outside the
/// candidate set.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub reference: u32,
    pub similarity: f32,
}

/// Estimated sequence identity between the query and one reference, on
/// PROTAX's scale.
///
/// `count` is `|W(query) intersect W(reference)|`, which the rank pass computes
/// exactly for every reference in the database and then discards. Turning it
/// into an identity takes two steps.
///
/// **Background.** A reference holding `v` distinct words matches an arbitrary
/// query word with probability `v / WORDS` whether or not it is related. That
/// is not a rounding error here: docs/APPROACHES.md records a 12 kb untrimmed
/// protist operon holding 27.9% of the entire 8-mer space, against which a real
/// fungal ITS query scored a median 14.4 of 32. Subtracting the chance rate and
/// renormalizing is the standard containment correction, and it is the reason
/// the per-reference vocabulary size is stored in the index.
///
/// **Identity.** Under the usual model -- substitutions at rate `d`, a k-mer
/// survives iff none of its `K` positions is hit -- containment is `(1-d)^K`,
/// so `containment^(1/K)` estimates `1-d`. This is the Mash estimator, applied
/// to containment rather than Jaccard because containment is what `counts`
/// holds and because it does not punish a reference for being longer than the
/// query.
///
/// It does punish a reference for being *shorter*: a fragment covering half the
/// query cannot exceed containment 0.5 however identical it is. That bias is
/// real, it is shared with every k-mer method, and it is left for the fitted
/// coefficients to absorb rather than modelled here.
pub fn similarity(index: &Index, reference: usize, count: u16, vocabulary: usize) -> f32 {
    if count == 0 || vocabulary == 0 {
        return 0.0;
    }
    let observed = f32::from(count) / vocabulary as f32;
    let chance = index.vocabulary(reference) as f32 / WORDS as f32;
    if chance >= 1.0 {
        return 0.0;
    }
    let adjusted = ((observed - chance) / (1.0 - chance)).clamp(0.0, 1.0);
    let identity = adjusted.powf(1.0 / K as f32);
    (identity - FLOOR_IDENTITY).max(0.0)
}

/// PROTAX's `eml`: how far the best reference in a taxon stands above the rest
/// of that same taxon.
///
/// `classify.pl:181-214`. One reference matching well while the taxon's other
/// members match poorly is evidence that the good match is *mislabelled*, and
/// the more members it stands above, the stronger the evidence. Note what the
/// shrinkage `1 - n^-0.2` divides: `n` is every reference under the node,
/// matched or not, which is why the index stores it.
///
/// PROTAX takes the 97th-percentile similarity excluding the maximum. For
/// `n <= 16` its index expression `1 + floor(0.03n + 0.5)` is exactly 1, so the
/// statistic *is* the gap to the second-nearest neighbour -- which is what
/// FinPROTAX and PROTAX-GPU use unconditionally, because top-2 is the largest
/// order statistic a single segmented reduction can produce. Since the majority
/// of nodes in a sparse database are that small, this takes the top-2 form.
///
/// `scored < 2` leaves `second` at zero, reproducing PROTAX's `q97 = 0` branch:
/// a taxon with many references and one hit is the strongest mislabelling
/// signal there is, not the weakest.
pub fn gap(first: f32, second: f32, references: u32, scored: u32) -> f64 {
    if references <= 1 {
        return 0.0;
    }
    let second = if scored >= 2 { second } else { 0.0 };
    let weight = 1.0 - f64::from(references).powf(-0.2);
    weight * f64::from(first - second).max(0.0)
}

/// One rank of a resolved lineage.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub rank: u8,
    pub node: u32,
    /// `P(query belongs to this node)`, the product down the path.
    pub probability: f64,
    /// `P(query belongs to no named child of this node's parent)`, on the same
    /// absolute scale. Pools PROTAX's unknown branch with the parent's children
    /// that no scored reference fell under, exactly as `classify.pl:437-452`
    /// pools `unk` with the children that have no reference sequences.
    pub novel: f64,
}

/// One design-matrix row: a named child of the current node that at least one
/// scored reference fell under.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub node: u32,
    pub s1: f32,
    pub gap: f64,
    pub vote: f64,
    pub genera: f64,
}

impl Row {
    fn score(&self, beta: &[f64; FEATURES], sentinel: f32) -> f64 {
        beta[F_PRESENT]
            + beta[F_S1] * f64::from(self.s1)
            + beta[F_GAP] * self.gap
            + beta[F_VOTE] * self.vote
            + beta[F_GENERA] * self.genera
            + beta[F_SENTINEL] * f64::from(sentinel)
    }
}

/// The multinomial's whole design matrix at one node.
///
/// Three kinds of row, matching PROTAX's three (`classify.pl:223,250,254`):
/// the named children something matched, which are [`Design::rows`]; the named
/// children nothing matched, which are identical to each other and so are
/// carried as a count; and the unknown branch, which is all zeros and is never
/// materialised because its score is always `exp(0)`.
#[derive(Default, Debug)]
pub struct Design {
    pub rows: Vec<Row>,
    /// Named children of this node that no scored reference fell under.
    pub absent: u32,
    /// Best similarity among the node's *unnamed* references, shared by every
    /// row. Zero when the node has no unnamed child.
    pub sentinel: f32,
    /// The unnamed child itself, when there is one. Not a row: it is not a
    /// taxon, and a lineage can only pass through it when nothing else is
    /// named at this rank.
    pub sentinel_node: Option<u32>,
}

impl Design {
    fn absent_score(&self, beta: &[f64; FEATURES]) -> f64 {
        beta[F_ABSENT] + beta[F_SENTINEL] * f64::from(self.sentinel)
    }
    /// Softmax over `rows`, the pooled absent children, and the unknown branch.
    ///
    /// Returns each row's probability in order, plus the pooled probability of
    /// "none of the named children this query can see" -- the outcome a vote
    /// fraction has no way to express.
    fn probabilities(&self, beta: &[f64; FEATURES], into: &mut Vec<f64>) -> f64 {
        into.clear();
        let absent_z = self.absent_score(beta);
        let mut peak = 0.0f64;
        for row in &self.rows {
            peak = peak.max(row.score(beta, self.sentinel));
        }
        if self.absent > 0 {
            peak = peak.max(absent_z);
        }
        // The unknown branch's design row is all zeros, so its unscaled score
        // is exp(0) and its scaled one is exp(-peak): the one term in the whole
        // model that is not built from coefficients, and the reason every
        // coefficient reads as "log-odds against the query being novel".
        let mut unknown = (-peak).exp();
        let mut total = unknown;
        if self.absent > 0 {
            let pooled = f64::from(self.absent) * (absent_z - peak).exp();
            unknown += pooled;
            total += pooled;
        }
        for row in &self.rows {
            let term = (row.score(beta, self.sentinel) - peak).exp();
            total += term;
            into.push(term);
        }
        for p in into.iter_mut() {
            *p /= total;
        }
        unknown / total
    }
}

/// Per-node evidence accumulated over the scored references under one parent.
#[derive(Clone, Copy)]
struct Entry {
    stamp: u32,
    node: u32,
    first: f32,
    second: f32,
    scored: u32,
    votes: u32,
}

/// Open-addressed node tally, reused across ranks and across queries.
///
/// A generation stamp replaces clearing: the table is sized once and only the
/// occupied slots of a round are ever revisited. The alternative, a `BTreeMap`
/// keyed by node, is what `classify::consensus` uses -- affordable there
/// because it runs once per query over 100 winners, not seven times over a
/// couple of thousand candidates.
pub struct Workspace {
    entries: Vec<Entry>,
    mask: usize,
    stamp: u32,
    occupied: Vec<u32>,
    lineages: Vec<[u32; LEVELS]>,
    winners: Vec<[u32; LEVELS]>,
    design: Design,
    probabilities: Vec<f64>,
}

const SLOTS: usize = 8192;

impl Default for Workspace {
    fn default() -> Self {
        Self {
            entries: vec![
                Entry {
                    stamp: 0,
                    node: 0,
                    first: 0.0,
                    second: 0.0,
                    scored: 0,
                    votes: 0,
                };
                SLOTS
            ],
            mask: SLOTS - 1,
            stamp: 0,
            occupied: Vec::new(),
            lineages: Vec::new(),
            winners: Vec::new(),
            design: Design::default(),
            probabilities: Vec::new(),
        }
    }
}

impl Workspace {
    /// Slot index for `node`, inserting an empty entry if it is new.
    fn slot(&mut self, node: u32) -> usize {
        // Fibonacci hashing: node ids are small and dense, so the low bits
        // alone would cluster badly under linear probing.
        let mut i = (node.wrapping_mul(2_654_435_769) as usize >> 13) & self.mask;
        loop {
            let entry = &mut self.entries[i];
            if entry.stamp == self.stamp && entry.node == node {
                return i;
            }
            if entry.stamp != self.stamp {
                *entry = Entry {
                    stamp: self.stamp,
                    node,
                    first: 0.0,
                    second: 0.0,
                    scored: 0,
                    votes: 0,
                };
                self.occupied.push(i as u32);
                return i;
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Cache the lineage of every scored reference and every replicate winner.
    ///
    /// Seven parent hops each through the mapped node table, paid once for the
    /// whole descent rather than once per rank.
    pub fn prepare(&mut self, index: &Index, hits: &[Hit], winners: &[u32]) {
        self.lineages.clear();
        self.lineages
            .extend(hits.iter().map(|h| index.lineage(h.reference as usize)));
        self.winners.clear();
        self.winners
            .extend(winners.iter().map(|&r| index.lineage(r as usize)));
    }

    /// Build the design matrix for the children of `parent` at `rank`.
    ///
    /// Call [`Workspace::prepare`] first. Returns `None` when no scored
    /// reference lies under `parent` at all, which ends a descent.
    pub fn design(
        &mut self,
        index: &Index,
        hits: &[Hit],
        winners: usize,
        rank: usize,
        parent: u32,
    ) -> Option<&Design> {
        // A wrap would make stale entries look current, so take the one-off
        // clear rather than carry a subtle aliasing bug into year nine.
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.entries.iter_mut().for_each(|e| e.stamp = u32::MAX);
            self.stamp = 1;
        }
        self.occupied.clear();
        for (i, hit) in hits.iter().enumerate() {
            let lineage = self.lineages[i];
            if rank > 0 && lineage[rank - 1] != parent {
                continue;
            }
            let slot = self.slot(lineage[rank]);
            let entry = &mut self.entries[slot];
            entry.scored += 1;
            if hit.similarity > entry.first {
                entry.second = entry.first;
                entry.first = hit.similarity;
            } else if hit.similarity > entry.second {
                entry.second = hit.similarity;
            }
        }
        for i in 0..self.winners.len() {
            let lineage = self.winners[i];
            if rank == 0 || lineage[rank - 1] == parent {
                let slot = self.slot(lineage[rank]);
                self.entries[slot].votes += 1;
            }
        }
        if self.occupied.is_empty() {
            return None;
        }

        // A reference that names no taxon at this rank is interned under one
        // empty-named sentinel per parent. It is not a rival taxon -- that was
        // settled in docs/ABSTENTION.md -- but it is not silent either. A
        // reference that matches well and declines to name a genus is evidence
        // that the query's genus is absent from the database, because a genus
        // that were present would be expected to field at least as good a
        // match. So its similarity enters every row and a fitted coefficient
        // prices it, instead of a policy switch choosing a denominator.
        let design = &mut self.design;
        design.rows.clear();
        design.sentinel = 0.0;
        design.sentinel_node = None;
        let mut named = 0u32;
        let votes = winners.max(1) as f64;
        for &slot in &self.occupied {
            let entry = self.entries[slot as usize];
            if index.name(entry.node).is_empty() {
                design.sentinel = entry.first;
                design.sentinel_node = Some(entry.node);
                continue;
            }
            named += 1;
            design.rows.push(Row {
                node: entry.node,
                s1: entry.first,
                gap: gap(
                    entry.first,
                    entry.second,
                    index.node_references(entry.node),
                    entry.scored,
                ),
                vote: f64::from(entry.votes) / votes,
                genera: f64::from(index.node_genera(entry.node).max(1)).ln(),
            });
        }
        // Children of `parent` nothing matched. PROTAX gives them an indicator
        // row of their own and pools their probability with the unknown branch,
        // because a taxon this query saw nothing of is, for this query,
        // indistinguishable from one that is not in the database at all.
        // `node_children` counts named children only, so subtracting the named
        // ones seen here leaves exactly the named children this query saw
        // nothing of. The sentinel is on neither side of that subtraction.
        design.absent = index.node_children(parent).saturating_sub(named);
        Some(design)
    }
}

/// Walk the taxonomy from the root, one multinomial logistic per rank.
///
/// `hits` are the scored references -- the candidate set, plus any replicate
/// winner from outside it -- and `winners` are the replicate winners, whose
/// share supplies the `vote` predictor.
///
/// Probabilities multiply down the path, which makes the reported confidence
/// monotone *structurally*: `classify::Prediction::confidences` has to impose a
/// running minimum to keep `--support adjusted` from putting a genus above its
/// own family, and nothing of the sort is needed here.
pub fn resolve(
    index: &Index,
    params: &Params,
    hits: &[Hit],
    winners: &[u32],
    floor: f64,
    ws: &mut Workspace,
) -> Vec<Step> {
    ws.prepare(index, hits, winners);
    let mut steps = Vec::with_capacity(LEVELS);
    let mut parent = 0u32;
    let mut reached = 1.0f64;

    for rank in 0..LEVELS {
        if reached < floor {
            break;
        }
        let beta = *params.beta(rank);
        let mut probabilities = std::mem::take(&mut ws.probabilities);
        let Some(design) = ws.design(index, hits, winners.len(), rank, parent) else {
            ws.probabilities = probabilities;
            break;
        };
        let unknown = design.probabilities(&beta, &mut probabilities);
        let best = design
            .rows
            .iter()
            .zip(&probabilities)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(row, &p)| (row.node, p));
        let sentinel = design.sentinel_node;
        ws.probabilities = probabilities;

        let novel = reached * unknown;
        let Some((node, conditional)) = best else {
            // No named candidate at all. A lineage with an internal annotation
            // gap -- EUKARYOME v2.1 has 2,672 of them, `d:_mitochondrion,
            // g:Lecanicillium` among them -- still has named ranks below this
            // one, so descend through the sentinel without spending
            // probability and without emitting a rank.
            match sentinel {
                Some(node) => {
                    parent = node;
                    continue;
                }
                None => break,
            }
        };
        reached *= conditional;
        steps.push(Step {
            rank: rank as u8,
            node,
            probability: reached,
            novel,
        });
        parent = node;
    }
    steps
}
