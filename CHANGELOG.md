# Changelog

## Unreleased

- Dataset files saved with a UTF-8 byte order mark load. The mark made the first JSONL line
  invalid JSON and the qrels header an unknown row.
- `ragbench run --json PATH` checks the path before the run, so a directory or a path under a
  file fails at once instead of after the whole benchmark, and a write that fails at the end
  prints an error and exits 2 instead of a traceback.
- Voyage requests are cut at 240,000 characters as well as 128 texts. Long chunks (whole
  documents, say) could put one request over Voyage's per-request token cap, and the run failed
  with a 400 part way through, after the earlier batches had been paid for.
- A voyage embedder name other than `voyage` or `voyage:<model>` is refused. `dense:voyage-3-large`
  used to run `voyage-3.5` while the results table named the retriever after another model.
- `ragbench compare base.json new.json` pairs two saved runs of the same dataset query by
  query and marks each configuration better, worse, or no clear change with one simultaneous
  95% bound. `--fail-on-worse` turns it into a CI gate.
- nDCG uses relevance grades: BEIR qrels keep their grades (a grade-2 document is worth twice a
  grade-1 one, as in BEIR's own evaluation), and native queries may label documents as
  `{"id": grade}`. Binary datasets score and fingerprint exactly as before; graded ones get a
  new fingerprint, so `compare` refuses to pair them with reports scored as binary.
- BM25 and dense results with equal scores (duplicate passages, for example) are scored as a
  tie, as hybrid results already were. Before, the document listed first in the corpus won the
  tie, so reordering documents could change recall, MRR, and nDCG. The bundled results are
  unchanged.
- Hybrid fusion no longer takes each part's corpus order as the order of its tied chunks. Chunks
  a part scores equally (duplicate passages, or several chunks the trigram embedder scores 0)
  each get the reciprocal rank they would get on average if the tie were broken at random, so
  reordering the corpus cannot change hybrid scores either. The bundled results are unchanged.
- The paragraph chunker now splits a paragraph longer than `max_words` into windows of
  `max_words` words. Before, such a paragraph became one chunk over the limit, so a document
  with long paragraphs was chunked coarser than configured. Reports of datasets with
  paragraphs over the limit will change; the bundled results are unchanged.
- `ragbench compare` refuses a report whose scores are not numbers or whose row lacks its mean
  or `k`, with exit 2 and a message naming the configuration. Before, such a report crashed
  with a traceback.

## 0.2.0 - 2026-11-09

- Bootstrap 95% confidence intervals for nDCG, and a paired comparison that marks each
  configuration as a tie with the best or worse. On the bundled 20 queries every configuration
  ties, so the README no longer draws conclusions the data cannot support.
- BEIR-format datasets (`corpus.jsonl`, `queries.jsonl`, `qrels/test.tsv`) load directly.
- Embedding API failures (bad key, outage) print a clear error instead of a traceback.
- CI on Linux, macOS, and Windows with Python 3.11 and 3.13; coverage gate at 95 percent.

## 0.1.0

Chunkers (document, fixed windows, paragraphs), BM25, dense, and hybrid retrievers, recall/MRR/
nDCG at the document level, YAML configs, JSON output.
