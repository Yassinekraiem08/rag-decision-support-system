# Do literary texts displace technical sources?

The March 13, 2026 study examined a collection of technical papers and Gutenberg texts. It asked whether literary passages appeared among the first three results for technical questions.

## Retrieval on technical questions

The [corpus analysis](../../scripts/corpus_contamination_analysis.py) compares keyword-assisted vector search with vector search alone. P@3 counts distinct expected filenames among the first three chunks and divides by three.

| Search method | Mean P@3 | Questions with a literary result in the top three |
| --- | ---: | ---: |
| Hybrid search | 0.244 | 0/15 |
| Vector search alone | 0.200 | 1/15 |

A [separate domain filter experiment](../domain_filter/domain_filter_benchmark_20260313_031135.json) compared hybrid search with and without a restriction to technical documents. Both conditions achieved P@3 of 0.244 and returned no literary results in the first three slots. The sample provides little evidence about the filter's impact on broader questions.

## Why the refusal check uses a separate score

Keyword matches can raise a hybrid ranking score even when semantic similarity is low. The analysis groups scores by filename, so the two scores for a given file may come from different chunks. To measure how much a keyword match changes a score, compare the same chunk under both scoring methods.

The [query endpoint](../../../app/api/routes.py) filters the initial search to technical documents. It then checks the maximum raw cosine similarity against a [threshold of 0.43](../../../app/services/confidence.py) before generation.

In the [50-question calibration run](../calibration/confidence_calibration_20260313_033034.json), the threshold blocked 7 of 10 unanswerable questions and 9 of 40 answerable questions. These counts measure the decision to proceed. The run skipped generation and cannot establish a hallucination rate.

[Full evaluation and methodology](../../../FINDINGS.md)
