
## [0.16.0]

### Added
- `curate --threads` (`-t`) runs the survey pass on several workers, all cores by default. The survey, and so the curated output, is identical at any thread count; on a million-reference database the pass drops from about 21 s to 6 s.

### Changed
- Index format bumped to 6: a blocked row stores a tile with more than 256 postings as a bitmap instead of a list of offsets. Indexes are about 8.5% smaller on a 1.5M-reference database. Rebuild existing indexes; format 5 is rejected on open.
- `curate` sketches records with one-permutation MinHash over aligned, densified bins (curation version 2) instead of a sliced bottom-32 sample. LSH bands now agree with probability `J^4` as documented, so `--select cover` and `--cover-bands` collapse near-duplicates more than before. Curated sets change, and survey caches and manifests from earlier releases are rejected.
- Release builds align loops to 32 bytes (`.cargo/config.toml`), so hot-loop speed no longer depends on where unrelated code lands.

### Performance
- The rank sweep folds a blocked row's bitmap blocks together with the dense rows' tiles. About 4% fewer cycles at one thread on a million-reference database, and about 5% more reads per second at four and eight threads.
- The rank sweep's dense folds use an AVX-512 kernel where available, chosen once at startup: about 2-3% fewer cycles.
- Replicate and candidate buffers start on a cache line, so no vector load straddles two lines: 4-8% fewer cycles on several workloads.
- Classification output is unchanged.

### Performance
- Bootstrap seed hashing is batched eight-wide over AVX2, falling back to one BLAKE3 hash per seed where it isn't available.
- A new counting network for postings runs on AVX-512 where present, chosen once at startup; the existing network is used otherwise.
- The consensus vote is tallied by reference id instead of by name, and blocked-row counting adapts to the number of threads in use.
- First-touch validation is branch-free, bitmap rows are read in place on the forward strand, and the rank sweep's row lookups are reused instead of redone.
- Noticeably faster on `--strand plus`, the default: roughly 10-25% fewer cycles on typical single-thread runs, and up to about 11% fewer cycles on the smallest databases on AVX-512 hardware. Gains shrink at higher thread counts, where the largest runs become memory-bound.


### Performance
- Bootstrap replicates are counted with a bit-sliced carry-save network instead of adding each drawn row in turn. Output is unchanged.
- `--exact` runs on the same tiled engine and is many times faster, most of all on large databases. The candidate path's exact fallback uses it too.
- On small and mid-sized databases, candidates are scored in place from the index rows rather than by decoding their sequences. The cheaper method is picked per query.
- Replicates in which a reference matches every draw are resolved by intersecting rows, and skipped altogether when a candidate holds the whole query vocabulary, as with exact database matches.
- The rank sweep folds dense rows in pairs straight from the index, and bootstrap sampling is cheaper.
- Roughly ten times faster overall on databases of tens of thousands of references; million-reference databases gain a few percent.

## [0.13.0]

### Performance
- Queries are now classified in pairs that share a single rank sweep over the index; output order and results are unchanged.
- K-mer decoding of packed reference sequences reads whole 64-bit words instead of rolling one base at a time.
- Tighter blocked-row walk, candidate selection and replicate kernels; noticeably faster overall, most of all on one or four threads.

## [0.12.0]

### Added
- `--profile` now also reports the mean candidate-set size and how many queries had their reverse strand skipped.

### Changed
- `classify` now defaults to `--strand plus` and scores only the query as given. Pass `--strand both` for input of mixed orientation.

### Performance
- Under `--strand both`, the reverse strand is skipped whenever it provably cannot beat the forward result.
- The single-strand default roughly halves the work per query on oriented amplicons and lowers peak memory.

### Changed
- Index format bumped to 5 (blocked posting rows); rebuild existing indexes. Indexes come out roughly a third smaller.
- Release builds now target x86-64-v3, so an AVX2-capable CPU is required.
- `inspect` reports the number of blocked rows, and `--profile` reports rank-sweep time separately.

### Performance
- Rewritten rank sweep: separate dense and sparse kernels, carry-save accumulation and a bit-matrix transpose. Throughput on million-reference databases is several times higher, peak memory is lower, and output is unchanged.

### Added
- `--scorer protax`: a PROTAX-style calibrated probability per rank that includes an explicit novel-taxon outcome. It needs database-specific coefficients passed with `--protax-params`, and `--floor` bounds how deep it descends. It adds a fifth output column with the per-rank novelty probability. `sintax` stays the default.
- `--holdout self|d|k|p|c|o|f|g` hides the query's own record or clade from the search, for leave-one-out validation against a production index.
- `--emit-features` writes design-matrix rows for fitting protax coefficients instead of calls.

### Changed
- Index format bumped to 4 (reference vocabulary and per-node statistics); rebuild existing indexes.

## [0.9.0]

### Changed
- MSRV raised to Rust 1.90.
- Builds target x86-64-v2 by default, set in `.cargo/config.toml`.
- Gzip input is decompressed through zlib-rs rather than miniz_oxide.
- Release builds keep line-table debug info, and `unsafe` code is denied outside the two mmap call sites.

### Performance
- The rank pass converts its counter planes by walking only the set bits, which is a little faster on large databases.


### Added
- `--support raw|adjusted` sets the confidence denominator. `adjusted` counts only replicates that name the rank, and `--min-informative` fences it.
- `--emit-informative` appends a column with the number of informative replicates at each rank.
- `--profile` reports how many queries had a rank contested by unannotated references.

### Changed
- References with no name at a rank now abstain from that rank's vote instead of competing as one unnamed bloc. This changes calls on under-annotated databases.


### Added
- `curate --select cover` sizes each lineage's representative set by its own k-mer diversity. `--cover-bands` tunes it.
- `curate --survey-cache` saves the first pass over the database and reuses it, so sweeps over curation policies are cheap.

### Changed
- The cap curve in `curate --plan` now extends to caps of 2500.

## [0.6.0]

### Added
- `--weights off|df|genus|family` scores each matched word by its rarity, and `--weight-share` sets the informative share of the vocabulary. The default `off` reproduces the unweighted output exactly.
- `index` and `inspect` print a per-rank count of annotated references, which makes a wrongly delimited `tax=` field obvious.

### Changed
- Index format bumped to 3 (per-word distinct-taxon counts); rebuild existing indexes.
- `--risk` can no longer be combined with `--weights`.

## [0.5.0]

### Added
- New `curate` subcommand that subsamples a redundant reference FASTA to at most `--cap` representatives (default 1000) per distinct lineage while keeping every rank name.
- `curate --plan` surveys the database and reports saturation hazards and a cap curve without writing anything. Real runs write a JSON provenance manifest next to the output.
- Curation options include `--select random|maxmin|first`, length demotion (`--demote-length`, `--max-length`), shallow-lineage caps and `--oversize-list`.

## [0.4.0]

### Changed
- Default `--candidates` raised from 1024 to 2048.
- Unrecognised sequence bytes are now treated as `N` rather than rejected, and `U` is read as `T`. `index` warns with a count.

### Fixed
- Trailing or doubled commas in `tax=` annotations, and empty rank names such as `c:`, no longer abort index builds.
- Queries whose vocabulary covers almost the whole 8-mer space no longer overflow the rank counters.

## [0.3.0]

### Added
- `--exact` runs the published every-reference, every-replicate algorithm, for checking the fast path.
- `--risk`, an opt-in conservative mode that escalates to a wider candidate set. `--profile` reports how often escalation happened.

### Changed
- Classification ranks every reference against the whole query vocabulary once per strand, then runs the bootstrap replicates only on the top `--candidates` (default 1024). Small databases skip the ranking.

### Removed
- The experimental `--engine`, `--tile-size` and `--bootstrap-batch` options.

### Performance
- Much faster on large databases, and the advantage grows with database size.


### Changed
- Index format bumped to 2, which stores packed reference sequences alongside the postings. Rebuild existing indexes, since older ones are rejected with a clear error.
- `inspect` now prints the format version and the size of the sequence section.


## [0.1.0]

Initial release.

- `index`, `classify` and `inspect` subcommands for SINTAX-style 16S/ITS classification down to genus.
- Reusable, memory-mapped `.stx` index built from `tax=` annotated FASTA. `inspect --verify` checks it with BLAKE3.
- Accepts FASTA/FASTQ queries, plain, gzip or zstd, including stdin. Output is four-column TSV with bootstrap support and a `--cutoff` filter.
- Seeded, deterministic bootstrap sampling that gives identical output regardless of thread count or batching.
- Experimental scoring engines selectable with `--engine` (scalar default, plus batched, bitslice, avx2, projected and auto).
