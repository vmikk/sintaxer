use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use sintaxer::{
    classify::Workspace,
    classify::{self, Config, Strand, Timings},
    curate,
    index::{self, Index, Locator},
    input, protax, rank, taxonomy, weight,
};
use std::{
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    sync::mpsc,
    time::{Duration, Instant},
};

#[derive(Parser)]
#[command(
    version,
    about = "Deterministic SINTAX-style amplicon classification using reusable indexes"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    /// Build an immutable index from tax= annotated FASTA.
    Index {
        reference: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Classify FASTA/FASTQ (plain, gzip, zstd, or stdin).
    Classify {
        #[arg(default_value = "-")]
        reads: PathBuf,
        #[arg(long)]
        db: PathBuf,
        #[arg(short, long, default_value = "-")]
        output: PathBuf,
        #[arg(short, long, default_value_t = default_threads())]
        threads: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 0.8)]
        cutoff: f64,
        #[arg(long, value_enum, default_value_t = Strand::Plus)]
        strand: Strand,
        /// Score every reference in every replicate, as published SINTAX does.
        /// Much slower; this is the reference the fast path is checked against.
        #[arg(long)]
        exact: bool,
        /// References carried into the replicates. Larger is safer and slower.
        /// Databases smaller than roughly four times this skip the ranking
        /// entirely, because there is nothing worth pruning.
        #[arg(long, default_value_t = 2048)]
        candidates: usize,
        /// Opt-in conservative mode: escalate to the exact path whenever the
        /// expected number of replicates a pruned reference could have tied
        /// exceeds this. Zero disables it. Be aware it barely discriminates --
        /// on divergent queries it escalates nearly always.
        #[arg(long, default_value_t = 0.0)]
        risk: f64,
        /// Per-word scoring weights. `off` is the published algorithm.
        ///
        /// A word present in nearly every reference carries no taxonomic
        /// information but scores the same as a diagnostic one. These sources
        /// weigh each matched word by how rare it is.
        #[arg(long, value_enum, default_value_t = weight::Source::Off)]
        weights: weight::Source,
        /// Percentage of the words occurring in the database treated as
        /// informative. Ignored when --weights is off.
        #[arg(long, default_value_t = weight::DEFAULT_SHARE)]
        weight_share: u8,
        /// What a per-rank confidence is a fraction of.
        ///
        /// A reference annotated no deeper than family says nothing about
        /// genus. `raw` still counts it against every genus, which is the
        /// published denominator and the conservative one. `adjusted` divides
        /// by the replicates that could speak to the rank instead.
        #[arg(long, value_enum, default_value_t = classify::Support::Raw)]
        support: classify::Support,
        /// Share of the replicates that must be able to speak to a rank before
        /// `--support adjusted` renormalizes it. Below this the rank keeps its
        /// raw support. Ignored when `--support` is `raw`.
        #[arg(long, default_value_t = 0.5)]
        min_informative: f64,
        /// Append a fifth column: replicates carrying a name at each rank.
        /// Four-column output is unchanged without this.
        #[arg(long)]
        emit_informative: bool,
        /// Decision rule turning scored references into a lineage.
        ///
        /// `sintax` is the published one: a per-rank plurality vote over the
        /// replicate winners, reported as the share that agreed. `protax`
        /// replaces it with a per-rank multinomial logistic over sibling taxa
        /// that carries an explicit novel-taxon outcome, so the confidence is
        /// a probability and there is somewhere for the mass to go when the
        /// query belongs to nothing in the database. It needs coefficients
        /// fitted against this database; see docs/PROTAX.md.
        #[arg(long, value_enum, default_value_t = classify::Scorer::Sintax)]
        scorer: classify::Scorer,
        /// Coefficients for `--scorer protax`, as written by
        /// `taxxi/fit_protax.py`. Required by that scorer and rejected without
        /// it, because a fit made against a different database is not a
        /// calibration.
        #[arg(long)]
        protax_params: Option<PathBuf>,
        /// Smallest cumulative probability worth descending below under
        /// `--scorer protax`. PROTAX's `prob_th`; it bounds work, not calls.
        #[arg(long, default_value_t = 0.001)]
        floor: f64,
        /// Hide part of the database from every query, using the query's own
        /// `tax=` annotation.
        ///
        /// `self` hides the query's own record and its duplicates; a rank code
        /// hides that whole clade, so `g` makes the query's genus novel and
        /// `f` makes its whole family novel. This is PROTAX's per-query
        /// `seq_dont_use`: it turns one pass over the production index into
        /// leave-one-clade-out cross-validation, with no second index to build
        /// and no change in database size. Training and validation only.
        #[arg(long, value_enum)]
        holdout: Option<classify::Holdout>,
        /// Write design-matrix rows for `taxxi/fit_protax.py` instead of
        /// calls. Requires `--holdout`; see docs/PROTAX.md.
        #[arg(long)]
        emit_features: bool,
        /// Print summed worker-stage timings and first-result latency to stderr.
        #[arg(long)]
        profile: bool,
        /// How the candidate path scores its candidates: decode their
        /// sequences, or read the index rows in place. Output is identical
        /// either way; `auto` picks the cheaper per query. A development and
        /// benchmarking switch, hence hidden.
        #[arg(long, value_enum, default_value_t = classify::Projection::Auto, hide = true)]
        projection: classify::Projection,
    },
    /// Survey a reference database and report what curation would do to it.
    Curate {
        reference: PathBuf,
        /// Survey and report only; write no curated FASTA.
        #[arg(long)]
        plan: bool,
        /// Curated FASTA to write. Required unless --plan.
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Provenance manifest. Defaults to <output>.curation.json.
        #[arg(long)]
        report: Option<PathBuf>,
        /// How representatives are chosen once a group exceeds the cap.
        #[arg(long, value_enum, default_value_t = curate::Selector::Random)]
        select: curate::Selector,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Representatives to keep per distinct stored lineage. Lower is
        /// faster and less sensitive; see docs/CURATION.md for the measured
        /// trade-off on EUKARYOME ITS.
        #[arg(long, default_value_t = 1000)]
        cap: usize,
        /// Soft length threshold. Flags a reference as a saturation hazard and
        /// sorts it last among candidates; never drops it.
        #[arg(long, default_value_t = 2000)]
        demote_length: usize,
        /// Hard length ceiling. Off by default: on an untrimmed database a
        /// ceiling deletes whole genera.
        #[arg(long)]
        max_length: Option<usize>,
        #[arg(long, default_value_t = 0.10)]
        max_ambiguity: f64,
        #[arg(long, default_value_t = 32)]
        min_words: usize,
        /// Sketch distance past which candidates count as equally diverse.
        #[arg(long, default_value_t = curate::DIVERSITY_CEILING)]
        ceiling: f32,
        /// LSH bands `--select cover` consults, 1..=8. More bands means a
        /// looser radius and so more compression; see the docs on
        /// `curate::BANDS` for the implied Jaccard.
        #[arg(long, default_value_t = 4)]
        cover_bands: usize,
        /// Caps for records with neither family nor genus, as
        /// covered,orphan-order,unplaced. These guard against
        /// over-classification, so they are capped rather than dropped.
        #[arg(long, default_value = "50,50,50", value_delimiter = ',')]
        shallow_cap: Vec<usize>,
        /// Cap covered shallow groups relative to their annotated siblings too.
        #[arg(long, default_value_t = 0.10)]
        shallow_ratio: f64,
        /// Validation arm: drop every under-annotated record. This measures
        /// what the over-classification guards are worth; it is not a
        /// production setting.
        #[arg(long)]
        drop_shallow: bool,
        /// Validation arm: drop organellar and spike-in decoys.
        #[arg(long)]
        drop_organellar: bool,
        /// Write every label past --demote-length here, as a worklist for a
        /// trimming pipeline.
        #[arg(long)]
        oversize_list: Option<PathBuf>,
        /// Reuse pass 1 across runs. Written if absent, read if present.
        ///
        /// The survey is measurements, not decisions, so one serves any policy.
        /// A sweep over caps or selectors pays for parsing the database once
        /// instead of once per arm.
        #[arg(long)]
        survey_cache: Option<PathBuf>,
        /// Workers for the survey pass. Its output is the same at any count.
        #[arg(short, long, default_value_t = default_threads())]
        threads: usize,
    },
    /// Read metadata, optionally verifying the entire index.
    Inspect {
        db: PathBuf,
        #[arg(long)]
        verify: bool,
    },
}
fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(8))
}

/// Logical CPUs per physical core, from Linux's CPU topology: `0,4` or `0-1`
/// both read as two. One where the topology cannot be read.
fn threads_per_core() -> usize {
    std::fs::read_to_string("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list")
        .ok()
        .map(|list| {
            list.trim()
                .split(',')
                .map(|part| match part.split_once('-') {
                    Some((low, high)) => match (low.parse::<usize>(), high.parse::<usize>()) {
                        (Ok(low), Ok(high)) if high >= low => high - low + 1,
                        _ => 1,
                    },
                    None => 1,
                })
                .sum::<usize>()
        })
        .filter(|&n| n > 0)
        .unwrap_or(1)
}

/// Gather every blocked posting while each worker can have a physical core to
/// itself, and only the short blocks once SMT siblings must share one; see
/// [`rank::Staging`]. Output is identical either way, so a wrong guess about
/// the machine costs time, never a call.
fn staging_for(threads: usize) -> rank::Staging {
    let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
    if threads <= (logical / threads_per_core()).max(1) {
        rank::Staging::All
    } else {
        rank::Staging::Short
    }
}

struct Record {
    label: String,
    sequence: Vec<u8>,
}
struct BatchResult {
    output: String,
    reads: usize,
    bases: usize,
    escalated: usize,
    /// Queries whose reverse strand `--strand both` could skip.
    skipped: usize,
    /// Queries with at least one rank where the unnamed bloc matched or beat
    /// the best named taxon. Those are the ranks the pre-abstention vote gave
    /// away, and the ones `--support adjusted` acts on.
    contested: usize,
    timings: Timings,
}

#[allow(clippy::too_many_arguments)]
fn process(
    index: &Index,
    config: &Config,
    weights: &weight::Table,
    params: Option<&protax::Params>,
    locator: Option<&Locator>,
    batch: Vec<Record>,
    group: usize,
    workspace: &mut Workspace,
) -> Result<BatchResult> {
    let mut result = BatchResult {
        output: String::new(),
        reads: 0,
        bases: 0,
        escalated: 0,
        skipped: 0,
        contested: 0,
        timings: Timings::default(),
    };
    let context = |record: &Record| format!("query {:?}", record.label);
    let tally = |result: &mut BatchResult, record: &Record, times: &Timings| {
        result.reads += 1;
        result.bases += record.sequence.len();
        result.escalated += usize::from(times.escalated);
        result.timings.extraction += times.extraction;
        result.timings.sampling += times.sampling;
        result.timings.scoring += times.scoring;
        result.timings.rank += times.rank;
        result.timings.taxonomy += times.taxonomy;
        result.skipped += usize::from(times.reverse_skipped);
        result.timings.candidates += times.candidates;
        result.timings.candidate_strands += times.candidate_strands;
    };
    if config.emit_features {
        for record in &batch {
            let (rows, times) = classify::training_rows(
                index,
                &record.sequence,
                &record.label,
                config,
                weights,
                locator.expect("--emit-features builds a locator"),
                workspace,
            )
            .with_context(|| context(record))?;
            result.output.push_str(&rows);
            tally(&mut result, record, &times);
        }
        return Ok(result);
    }
    // Queries are classified `group` at a time so that their rank sweeps can
    // share one pass over the index; output order is unchanged.
    for records in batch.chunks(group.max(1)) {
        let mut hides = Vec::with_capacity(records.len());
        for record in records {
            hides.push(match locator {
                Some(locator) => classify::hide_for(config, locator, &record.label)
                    .with_context(|| context(record))?,
                None => None,
            });
        }
        let sequences: Vec<&[u8]> = records.iter().map(|r| &r.sequence[..]).collect();
        let results = classify::classify_batch(
            index, &sequences, config, weights, params, &hides, workspace,
        );
        for (record, outcome) in records.iter().zip(results) {
            let (prediction, times) = outcome.with_context(|| context(record))?;
            result.contested += usize::from(prediction.abstention_pluralities > 0);
            result
                .output
                .push_str(&prediction.tsv(&record.label, config));
            tally(&mut result, record, &times);
        }
    }
    Ok(result)
}

fn run_classify(
    reads: &Path,
    db: &Path,
    output: &Path,
    threads: usize,
    config: Config,
    protax_params: Option<PathBuf>,
    profile: bool,
) -> Result<()> {
    ensure!((1..=1024).contains(&threads), "threads must be in 1..=1024");
    config.validate()?;
    ensure!(
        protax_params.is_none() || config.scorer == classify::Scorer::Protax,
        "--protax-params only applies to --scorer protax"
    );
    let wall = Instant::now();
    let index = Index::open(db)?;
    let weights = weight::Table::build(&index, config.weights, config.weight_share)?;
    // Resolving a query's own annotation back to index nodes needs a downward
    // map the format does not carry, so it is built here and only when a
    // training flag asks for it.
    let locator =
        (config.holdout.is_some() || config.emit_features).then(|| Locator::build(&index));
    let params = match &protax_params {
        Some(path) => Some(protax::Params::load(path)?),
        None => {
            ensure!(
                config.scorer == classify::Scorer::Sintax || config.emit_features,
                "--scorer protax requires --protax-params; fit one with taxxi/fit_protax.py"
            );
            None
        }
    };
    let open_time = wall.elapsed();
    // Queries per shared rank sweep (docs/RANK_round3.md §E).
    let group = classify::BATCH;
    let staging = staging_for(threads);
    let mut reader = input::reader(reads)?;
    // File outputs are transactional. A parse/worker failure preserves an old output.
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temp = if output.as_os_str() == "-" {
        None
    } else {
        for source in [reads, db] {
            if output.exists() && source.exists() {
                ensure!(
                    std::fs::canonicalize(output)? != std::fs::canonicalize(source)?,
                    "output must differ from input and database"
                );
            }
        }
        Some(tempfile::NamedTempFile::new_in(parent)?)
    };
    let sink: Box<dyn Write + '_> = match &mut temp {
        Some(file) => Box::new(file.as_file_mut()),
        None => Box::new(io::stdout()),
    };
    let mut writer = BufWriter::with_capacity(256 * 1024, sink);
    if config.emit_features {
        writer.write_all(classify::FEATURE_HEADER.as_bytes())?;
    }
    let (mut total_reads, mut total_bases, mut escalated) = (0usize, 0usize, 0usize);
    let (mut contested, mut skipped) = (0usize, 0usize);
    let mut totals = Timings::default();
    let (mut parsing, mut writing) = (Duration::ZERO, Duration::ZERO);
    let mut first_result = None;
    std::thread::scope(|scope| -> Result<()> {
        let mut senders = Vec::new();
        let mut receivers = Vec::new();
        let mut handles = Vec::new();
        for worker in 0..threads {
            let (tx, rx) = mpsc::sync_channel::<Vec<Record>>(1);
            let (result_tx, result_rx) = mpsc::sync_channel::<Result<BatchResult>>(1);
            let index = &index;
            let config = &config;
            let weights = &weights;
            let params = params.as_ref();
            let locator = locator.as_ref();
            handles.push(
                std::thread::Builder::new()
                    .name(format!("sintaxer-{worker}"))
                    .spawn_scoped(scope, move || {
                        let mut workspace = Workspace::default();
                        workspace.set_staging(staging);
                        while let Ok(batch) = rx.recv() {
                            if result_tx
                                .send(process(
                                    index,
                                    config,
                                    weights,
                                    params,
                                    locator,
                                    batch,
                                    group,
                                    &mut workspace,
                                ))
                                .is_err()
                            {
                                break;
                            }
                        }
                    })?,
            );
            senders.push(tx);
            receivers.push(result_rx);
        }
        let result = (|| -> Result<()> {
            let mut eof = false;
            while !eof {
                let mut sent = 0;
                for sender in &senders {
                    let start = Instant::now();
                    let mut batch = Vec::new();
                    let mut bytes = 0;
                    while batch.len() < 8 && bytes < 2 * 1024 * 1024 {
                        match reader.as_mut().and_then(|r| r.next()) {
                            None => {
                                eof = true;
                                break;
                            }
                            Some(record) => {
                                let record = record.context("reading query FASTA/FASTQ")?;
                                let label = input::label(record.id())?;
                                ensure!(
                                    record.qual().is_none_or(|q| q
                                        .iter()
                                        .all(|b| (b'!'..=b'~').contains(b))),
                                    "invalid FASTQ quality byte in {label:?}"
                                );
                                let sequence = record.seq().into_owned();
                                bytes += label.len() + sequence.len();
                                batch.push(Record { label, sequence });
                            }
                        }
                    }
                    parsing += start.elapsed();
                    if batch.is_empty() {
                        break;
                    }
                    sender
                        .send(batch)
                        .context("classification worker stopped")?;
                    sent += 1;
                    if eof {
                        break;
                    }
                }
                for receiver in receivers.iter().take(sent) {
                    let result = receiver.recv().context("classification worker stopped")??;
                    let start = Instant::now();
                    writer.write_all(result.output.as_bytes())?;
                    if first_result.is_none() {
                        writer.flush()?;
                        first_result = Some(wall.elapsed());
                    }
                    writing += start.elapsed();
                    total_reads += result.reads;
                    total_bases += result.bases;
                    escalated += result.escalated;
                    contested += result.contested;
                    skipped += result.skipped;
                    totals.candidates += result.timings.candidates;
                    totals.candidate_strands += result.timings.candidate_strands;
                    totals.extraction += result.timings.extraction;
                    totals.sampling += result.timings.sampling;
                    totals.scoring += result.timings.scoring;
                    totals.rank += result.timings.rank;
                    totals.taxonomy += result.timings.taxonomy;
                }
            }
            Ok(())
        })();
        drop(senders);
        drop(receivers);
        let mut panicked = false;
        for handle in handles {
            panicked |= handle.join().is_err();
        }
        ensure!(!panicked, "classification worker panicked");
        result
    })?;
    writer.flush()?;
    drop(writer);
    if let Some(temp) = temp {
        temp.as_file().sync_all()?;
        temp.persist(output).map_err(|e| e.error)?;
    }
    let elapsed = wall.elapsed().as_secs_f64();
    eprintln!(
        "reads={total_reads} bases={total_bases} wall_s={elapsed:.6} reads_per_s={:.2} bases_per_s={:.2}",
        total_reads as f64 / elapsed,
        total_bases as f64 / elapsed
    );
    if profile {
        eprintln!(
            "index_open_s={:.6} first_result_s={:.6} parse_decompress_s={:.6} write_s={:.6} extraction_worker_s={:.6} sampling_worker_s={:.6} scoring_worker_s={:.6} rank_worker_s={:.6} taxonomy_worker_s={:.6}",
            open_time.as_secs_f64(),
            first_result.unwrap_or_default().as_secs_f64(),
            parsing.as_secs_f64(),
            writing.as_secs_f64(),
            totals.extraction.as_secs_f64(),
            totals.sampling.as_secs_f64(),
            totals.scoring.as_secs_f64(),
            totals.rank.as_secs_f64(),
            totals.taxonomy.as_secs_f64()
        );
        // The failure mode of candidate restriction is not a wrong answer, it
        // is silently escalating every query and losing the speedup with no
        // other symptom. Make it visible.
        eprintln!(
            "escalated_queries={escalated} escalated_pct={:.3}",
            if total_reads > 0 {
                100.0 * escalated as f64 / total_reads as f64
            } else {
                0.0
            }
        );
        // Projection and the replicates scale with the candidate set, which
        // ties at the threshold can carry well past `--candidates`; and under
        // `--strand both`, how often the reverse strand was provably not
        // worth scoring.
        eprintln!(
            "candidates_mean={:.1} reverse_skipped_queries={skipped} reverse_skipped_pct={:.3} blocked_staging={}",
            if totals.candidate_strands > 0 {
                totals.candidates as f64 / totals.candidate_strands as f64
            } else {
                0.0
            },
            if total_reads > 0 {
                100.0 * skipped as f64 / total_reads as f64
            } else {
                0.0
            },
            match staging {
                rank::Staging::All => "all",
                rank::Staging::Short => "short",
            }
        );
        // How often unannotated references held a rank against the best named
        // candidate. These are the calls the pre-abstention vote discarded
        // silently, and the population `--support adjusted` reweighs.
        // `--emit-informative` gives the per-query detail behind this number.
        eprintln!(
            "abstention_contested_queries={contested} abstention_contested_pct={:.3}",
            if total_reads > 0 {
                100.0 * contested as f64 / total_reads as f64
            } else {
                0.0
            }
        );
        // Which weights actually reached the kernel. A table that is all one
        // tier scales every score by a constant and cannot change a single
        // call, which looks exactly like the flag not being wired up.
        let (plain, informative) = weights.tiers();
        eprintln!(
            "classifier={} weights={} weights_blake3={} words_informative={informative} words_plain={plain}",
            sintaxer::CLASSIFIER_VERSION,
            weights.label(),
            weights.digest()
        );
    }
    Ok(())
}

/// `annotated=d:..,k:..,...` -- references carrying a name at each stored rank.
///
/// Printed after every build and by `inspect` because a reference FASTA whose
/// rank separator is not `,` still indexes successfully, just with one rank per
/// record. A near-zero genus count here is that failure, made loud.
fn census_line(index: &Index) -> String {
    let census = index.rank_census();
    let ranks = std::str::from_utf8(taxonomy::RANKS).expect("ascii");
    let fields: Vec<String> = ranks
        .chars()
        .zip(census)
        .map(|(rank, count)| format!("{rank}:{count}"))
        .collect();
    format!("annotated={}", fields.join(","))
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Index { reference, output } => {
            if reference.exists() && output.exists() {
                ensure!(
                    std::fs::canonicalize(&reference)? != std::fs::canonicalize(&output)?,
                    "index output must differ from reference input"
                );
            }
            let start = Instant::now();
            index::build(&reference, &output)?;
            let elapsed = start.elapsed().as_secs_f64();
            let opened = Index::open(&output)?;
            eprintln!(
                "index={} build_s={elapsed:.6} references={} {}",
                output.display(),
                opened.references,
                census_line(&opened)
            );
        }
        Command::Curate {
            reference,
            plan,
            output,
            report,
            select,
            seed,
            cap,
            demote_length,
            max_length,
            max_ambiguity,
            min_words,
            ceiling,
            cover_bands,
            shallow_cap,
            shallow_ratio,
            drop_shallow,
            drop_organellar,
            oversize_list,
            survey_cache,
            threads,
        } => {
            // Curation reads the input twice, so it cannot take a stream.
            ensure!(
                reference.as_os_str() != "-",
                "curate needs a seekable reference file, not stdin"
            );
            ensure!(
                plan != output.is_some(),
                "pass either --output <fasta> or --plan, not both"
            );
            if let Some(output) = output.as_deref()
                && reference.exists()
                && output.exists()
            {
                ensure!(
                    std::fs::canonicalize(&reference)? != std::fs::canonicalize(output)?,
                    "curated output must differ from reference input"
                );
            }
            ensure!(cap > 0, "cap must be at least 1");
            ensure!((1..=1024).contains(&threads), "threads must be in 1..=1024");
            ensure!(
                shallow_cap.len() == 3 && shallow_cap.iter().all(|&c| c > 0),
                "shallow-cap takes three positive values: covered,orphan-order,unplaced"
            );
            ensure!(
                (0.0..=1.0).contains(&shallow_ratio),
                "shallow-ratio must be in 0..=1"
            );
            ensure!(
                (1..=curate::BANDS).contains(&cover_bands),
                "--cover-bands must be in 1..={}",
                curate::BANDS
            );
            ensure!(
                (0.0..=1.0).contains(&max_ambiguity),
                "max-ambiguity must be in 0..=1"
            );
            let policy = curate::Policy {
                cap,
                demote_length,
                max_length,
                max_ambiguity,
                min_words,
                ceiling,
                cover_bands,
                shallow: curate::ShallowCaps {
                    covered: shallow_cap[0],
                    orphan_order: shallow_cap[1],
                    unplaced: shallow_cap[2],
                    ratio: shallow_ratio,
                },
                drop_shallow,
                drop_organellar,
            };
            let mut oversize = oversize_list
                .as_deref()
                .map(|p| -> Result<_> {
                    Ok(BufWriter::new(
                        std::fs::File::create(p)
                            .with_context(|| format!("creating {}", p.display()))?,
                    ))
                })
                .transpose()?;
            let start = Instant::now();
            let cached = match survey_cache.as_deref() {
                Some(path) => curate::load(&reference, path)?,
                None => None,
            };
            // The oversize list is the one thing the cache cannot reproduce --
            // it needs the labels, which a summary deliberately does not keep.
            ensure!(
                !(cached.is_some() && oversize.is_some()),
                "--oversize-list needs the labels, which a survey cache does not store; \
                 run it without --survey-cache"
            );
            let survey = match cached {
                Some(survey) => {
                    eprintln!("survey_cache=hit records={}", survey.records);
                    survey
                }
                None => {
                    let survey = curate::survey(
                        &reference,
                        oversize
                            .as_mut()
                            .map(|w| (policy.demote_length, w as &mut dyn Write)),
                        threads,
                    )?;
                    if let Some(path) = survey_cache.as_deref() {
                        curate::save(&survey, &reference, path)?;
                        eprintln!("survey_cache=wrote records={}", survey.records);
                    }
                    survey
                }
            };
            if let Some(mut list) = oversize {
                list.flush()?;
            }
            let summary = curate::plan(&survey, &policy);
            for (ordinal, error) in survey.parse_failures.iter().take(5) {
                eprintln!("warning: skipped record {ordinal}: {error}");
            }

            if plan {
                print!("{}", summary.render());
                io::stdout().flush()?;
                if let Some(hazard) = summary.hazard() {
                    eprintln!();
                    eprint!("{hazard}");
                }
                eprintln!("curate_s={:.6}", start.elapsed().as_secs_f64());
            } else {
                let output = output.expect("checked above");
                let selection = curate::select(&survey, &policy, select, seed);
                let invariants = curate::invariants(&survey, &selection);
                // A lineage that vanished is a bug, not a policy outcome: the
                // whole design rests on being able to validate a curated
                // database against uncurated name counts.
                ensure!(
                    invariants.groups_preserved && invariants.names_preserved,
                    "group preservation failed; lineages lost: {:?}",
                    invariants.missing
                );
                let emitted = curate::emit(&reference, &output, &selection, survey.records)?;
                let wall = start.elapsed().as_secs_f64();
                let manifest = report.unwrap_or_else(|| {
                    PathBuf::from(format!("{}.curation.json", output.display()))
                });
                std::fs::write(
                    &manifest,
                    curate::report(&curate::Provenance {
                        plan: &summary,
                        policy: &policy,
                        selector: select,
                        seed,
                        selection: &selection,
                        emitted: Some(&emitted),
                        invariants: &invariants,
                        reference: &reference,
                        output: Some(&output),
                        wall,
                    }),
                )
                .with_context(|| format!("writing {}", manifest.display()))?;
                let after = curate::hazard_after(&survey, &selection, &policy);
                if let Some(hazard) = summary.hazard_with(Some(&after)) {
                    eprintln!();
                    eprint!("{hazard}");
                    eprintln!();
                }
                let c = &selection.counts;
                eprintln!(
                    "curated={} in={} out={} groups={} dropped_dup={} dropped_cap={} \
                     dropped_shallow_cap={} dropped_filter={} restored={} curate_s={wall:.6}",
                    output.display(),
                    summary.parsed,
                    emitted.records,
                    summary.groups,
                    c.duplicates,
                    c.over_cap,
                    c.over_shallow_cap + c.deliberate,
                    c.low_complexity + c.ambiguous + c.oversize,
                    c.restored,
                );
            }
        }
        Command::Inspect { db, verify } => {
            let index = Index::open(&db)?;
            if verify {
                index.verify()?;
            }
            println!(
                "format={}\nalgorithm={}\nk=8\nreferences={}\n{}\ntaxonomy_nodes={}\ndense_rows={}\nblocked_rows={}\nbytes={}\nsequence_bytes={}\nsource_blake3={}\nverified={verify}",
                index.format_version(),
                index.algorithm_version(),
                index.references,
                census_line(&index),
                index.nodes,
                index.dense_rows(),
                index.rows_with(sintaxer::index::Layout::Blocked),
                index.file_bytes(),
                index.sequence_bytes(),
                index.source_hash()
            );
        }
        Command::Classify {
            reads,
            db,
            output,
            threads,
            seed,
            cutoff,
            strand,
            exact,
            candidates,
            risk,
            weights,
            weight_share,
            support,
            min_informative,
            emit_informative,
            scorer,
            protax_params,
            floor,
            holdout,
            emit_features,
            profile,
            projection,
        } => {
            run_classify(
                &reads,
                &db,
                &output,
                threads,
                Config {
                    seed,
                    cutoff,
                    strand,
                    exact,
                    candidates,
                    risk,
                    weights,
                    weight_share,
                    support,
                    min_informative,
                    emit_informative,
                    scorer,
                    floor,
                    holdout,
                    emit_features,
                    projection,
                },
                protax_params,
                profile,
            )?;
        }
    }
    Ok(())
}
