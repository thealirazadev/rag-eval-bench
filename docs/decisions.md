# Design decisions

- **Document-level metrics.** Retrievers return chunks, but users need documents. Ranking a
  document by its first chunk keeps chunking strategies comparable: a strategy that produces more
  chunks per document cannot win by repeating the same document in the top k.
- **Fetch 5k chunks, widen until there are k documents.** After de-duplicating chunks into
  documents there must still be k distinct documents to score. 5k is the first fetch; when one
  document's chunks fill it, the fetch grows (up to every chunk) until k documents appear, so a
  chunker that cuts documents finely is not scored on a short list. Hybrid asks each part for at
  least k chunks for the same reason.
- **Reciprocal rank fusion for hybrid.** BM25 scores and cosine similarities live on different
  scales. RRF combines ranks, so it needs no score normalization or weight tuning. When a part
  gives several chunks the same score, each gets the reciprocal rank it would get on average if
  the tie were broken at random, so a part's corpus order cannot decide the fused ranking.
- **BM25 implemented here.** About 30 lines with no dependency, and the parameters (k1 = 1.5,
  b = 0.75) are explicit.
- **Deterministic default embedder.** Character trigrams make every run reproducible and free, so
  the test suite and CI need no network. Real embeddings are opt-in through Voyage AI.
- **Embed once, in batches.** A run shares one cached embedder per name, so `dense:voyage` and
  `hybrid:voyage` over the same chunks pay for the corpus once. Queries are embedded in one batched
  call per evaluation (not one request per query, per fetch), inside the timed loop, so ms/query
  still includes query embedding and stays comparable between retrievers. Query vectors are not
  shared across evaluations for the same reason. A Voyage request holds at most 128 texts and
  240,000 characters, so whole-document chunks stay under the API's per-request token cap.
- **Strict dataset loading.** A query labeled with an unknown document id is a dataset bug that
  would silently lower recall; the loader fails instead.
- **Bootstrap intervals, not p-values.** A seeded bootstrap over queries needs no distribution
  assumptions or dependencies, reproduces exactly, and answers the practical question: could the
  gap between two configurations be noise? Comparisons are paired (same queries), which is far
  more sensitive than overlapping two unpaired intervals.
- **One bound for the whole "vs best" column.** Testing each row against the observed best at
  95% runs one test per row and favours whichever row won by luck: with nine equally good
  configurations, about two runs in three marked one of them worse. The table instead uses the
  95% quantile of the largest resampled shift between any two configurations, which keeps that
  rate at 5% for any number of rows. It flags fewer real but small gaps; more queries fix that,
  a looser test does not.
- **BEIR as the second dataset format.** It is the common format for public IR benchmarks, so a
  user can test on hundreds of real queries without writing a converter.
- **Graded nDCG, linear gain.** Datasets such as TREC-COVID grade documents 0 to 2, and
  BEIR's published nDCG uses the grade as the gain (trec_eval's definition), so scoring them as
  binary would give numbers no one else reports. Recall and MRR stay binary (grade above 0).
  Unit grades are binary labels, so they hash the same in the fingerprint and old reports stay
  comparable; any other grade changes the fingerprint.
- **Compare saved runs on the queries, not on their means.** `ragbench compare` pairs each
  configuration's per-query scores from two reports and refuses reports whose corpus or labels
  differ, because a change in the data would read as a change in retrieval. It uses the same idea
  as "vs best": one bound for all rows, the 95% quantile of the largest resampled shift of any
  row's mean change, so the verdicts stay honest when many configurations are compared at once.
