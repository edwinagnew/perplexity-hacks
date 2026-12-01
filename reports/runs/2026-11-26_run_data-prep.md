# Data prep (2026-11-26)

Code: `src/perplex/data.py`, `scripts/prep_data.py` (stages `fineweb`, `cc-warcs`, `cc-select`, `math`, `manifest`).
Outputs: `~/perplex/data/datasets/`, with `manifest.json` (counts, bytes, revisions, seeds) and one `<stage>_stats.json`
per stage. Slurm jobs 68827 (fineweb), 68828 (math), 68832 (C pilot, 1 WARC, discarded), 68903 (C, 8 WARCs); the
selection and manifest ran through `fleet/cpu-run`. Logs: `~/perplex/data/logs/data-prep/`.

| file | records | size | source |
|---|---|---|---|
| fineweb_A.jsonl | 30,000 | 99 MB | HuggingFaceFW/fineweb sample-10BT @ 9bb295dd |
| fineweb_B.jsonl | 2,000 | 6.4 MB | same stream, disjoint from A |
| web2026_C.jsonl | 2,000 | 10.2 MB | Common Crawl CC-MAIN-2026-43, FineWeb-like processing |
| numina_train.jsonl | 858,719 | 1.36 GB | AI-MO/NuminaMath-CoT @ 9d8d210c, deduplicated against MATH-500 |
| math500_test.jsonl | 500 | 0.16 MB | HuggingFaceH4/MATH-500 @ 6e4ed1a2 |

## Text filter (all text splits)
`quality_reasons`: at least 200 chars and 50 words, plus Gopher-style rules (stop words, alphabetic words, symbols,
bullet lines, mean word length) and FineWeb's line rules (at least 12% of lines end in punctuation, at most 67% of
lines are under 30 chars, at most 10% of characters in duplicated lines). A doc is also dropped as boilerplate when
more than 30% of its characters are in short lines that match nav, cookie or legal phrases.

## A and B
FineWeb sample-10BT was streamed with `shuffle(seed=20261126, buffer_size=10000)`. 32,482 docs were read, and 482
were dropped by the filter (183 few words, 132 boilerplate, 74 alpha, 50 bullets, 38 stop words, ...). The 32,000
kept docs have unique ids and unique sha1 text hashes. A seeded permutation (seed 20261126) puts the first 2,000 in
B and the next 30,000 in A. Disjointness by id and by text hash is asserted in code and was checked again with
`comm`. The records also carry `url` and `dump`, and B covers dumps from 2013 to 2024.

## C: the source, and why
- (a) is not available. FineWeb and FineWeb-Edu end at CC-MAIN-2025-26 (June 2025, last updated 2025-07). FineWeb-2
  is non-English. A Hub search turned up only small, single-language or single-topic 2026 CC dumps.
- So C uses **(b)**. Eight WARC files were picked at random (seed 20261126) from the 100,000 in **CC-MAIN-2026-43**
  (crawled in October 2026). The pipeline: HTML responses, then trafilatura 2.4 text (no comments or tables), then
  py3langid English with p ≥ 0.65 (FineWeb used fastText at 0.65), then the same quality filter.
- The **publication date had to be in 2026**. Crawl date alone says nothing about when a page was written. The date
  comes from trafilatura's htmldate with `original_date=True` and `extensive_search=False`: markup and metadata
  only, with no guessing from copyright footers. It must fall between 2026-01-01 and the crawl date.
- The pilot found a 1986 LA Times archive page that its metadata dated to 2026, so selection adds two staleness
  checks. A doc is dropped if its URL contains a 1950–2025 year token (121 dropped), or if its text names years and
  none is 2025 or later (908 dropped). A small URL spam and adult blocklist dropped 98 more, exact-text duplicates
  73, and a cap of 2 docs per domain 49.
- Funnel: 170,669 HTML pages, 7,586 candidates, 6,337 eligible, 2,000 sampled with seed 20261126. The dates run
  Jan–Oct 2026, skewed recent (Sep 451, Oct 406, about 90–180 for each earlier month). 63% of the docs are on .com.
  Mean text is 4.8 KB per doc, against 3.0 KB for B.

**Caveats for C**
- Not all of it is necessarily post-cutoff. The dates are page metadata. A page whose content is old but whose
  "published" date was refreshed can survive the checks if it names no year at all. Only 584 of the 2,000 docs (29%)
  contain the string "2026". Most of the rest are evergreen pages (how-tos, product pages, listings) whose 2026
  date comes only from metadata.
- The register is close to FineWeb's but not identical. FineWeb's MinHash dedup, its C4 line filters and its full
  URL blocklist were not reproduced. Requiring a 2026 date also tilts C towards news, events, listings and commercial
  pages, more than in B. A perplexity gap between B and C is therefore partly a domain gap, not only contamination.
- Language ID is py3langid, not FineWeb's fastText model.

## NuminaMath-CoT dedup against MATH-500
Words are normalised by lowercasing and splitting on whitespace. A training problem is dropped if it equals a
MATH-500 problem after normalisation, or shares a 13-gram with one. It is also dropped if it contains a whole
MATH-500 problem shorter than 13 words (82 such problems, which the 13-gram rule can't see). That third rule matched
nothing.

**775 of 859,494 were dropped** (774 by n-gram, 1 exact). By source: synthetic_math 673, math 91, and 13 across
cn_k12, synthetic_amc, olympiads, aops_forum and orca_math. 58 distinct MATH-500 problems were hit. Every dropped
problem, with the MATH-500 problem it matched, is in `numina_dropped.jsonl`.

Examples:
- A rephrased near-duplicate: "The following line is parameterized so that its direction vector is of the form
  (a, -2). Find a. [asy] ...". It matches test/precalculus/96, which is the same question with (-7, b).
- A different question with shared scaffolding: "Find the curve defined by the equation r = 3 cot θ csc θ. (A) Line
  (B) Circle ... Enter the letter of the correct option." It matches test/precalculus/452 through the answer-option
  boilerplate. That problem accounts for 109 of the drops, and precalculus/659 and /819 for another 155.
- Asymptote grid code (`for (i = -8; i <= 8; ++i) { draw...`) causes matches between unrelated diagram problems.

So the rule is conservative. It over-drops template-sharing problems, at a cost of 0.09% of the data. Because it
splits only on whitespace, a paraphrase with different LaTeX spacing can slip through. A punctuation-stripping or
embedding check would be stricter, and was not run.
