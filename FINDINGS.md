# Where retrieval and refusal break down

The experiments below use the saved runs from March 13, 2026. The 50-question stress test covers six categories. Separate experiments isolate the refusal threshold, multi-document search, reranking, domain filtering and latency. Sample sizes differ across runs.

## Retrieval

For each answerable question, count a **hit** if any of the first three chunks comes from an expected source. For **precision at three (P@3)**, count the distinct expected filenames in those three slots and divide by three. Repeated chunks from one paper earn credit once. A question with only one expected paper can score at most 1/3 on this metric.

| Question type | Hits / answerable questions | Mean P@3 |
| --- | ---: | ---: |
| Specificity | 8/13 | 0.231 |
| Comparative analysis | 4/7 | 0.286 |
| Cross-document synthesis | 5/9 | 0.259 |
| Multi-hop reasoning | 5/8 | 0.208 |
| Domain confusion | 3/3 | 0.333 |
| **Total** | **25/40 (62.5%)** | **0.250** |

The [stress-test records](evaluation/results/failure_analysis/failure_analysis_20260313_004417.json) contain 30 distinct expected-source matches across 120 slots. A hit alone cannot establish that the retrieved passage supports the answer. Synthesis questions can also require more documents than the three available slots.

The ten questions without expected sources include seven in the unanswerable category and three in domain confusion. The [evaluation script](evaluation/scripts/run_failure_analysis.py) assigns full precision to an empty expected set, so the table excludes those ten questions.

## Refusal threshold

The original stress test counted 27 successes by adding 25 retrieval hits and two responses that matched refusal phrases. The phrase check missed explicit refusals in `FA021`, `FA023`, `FA024` and `FA049`. For example, the answer to the NVIDIA stock question said the sources lacked pricing information. A failed phrase match cannot establish that an answer contained fabricated information.

A [separate calibration run](evaluation/results/calibration/confidence_calibration_20260313_033034.json) tested whether the maximum raw cosine similarity reached 0.43.

| Question label | Blocked | Passed | Total |
| --- | ---: | ---: | ---: |
| Unanswerable | 7 | 3 | 10 |
| Answerable | 9 | 31 | 40 |

The threshold blocked seven out-of-scope questions at the cost of nine false refusals. Three unanswerable questions passed. This experiment stopped before generation, so the answers those three questions would receive remain unknown. Measuring hallucination rates requires checking generated claims against source passages.

### Confidence calibration

The [calibration script](evaluation/scripts/confidence_calibration.py) sets confidence to zero for refusals and uses a fixed `PARTIALLY_SUPPORTED` verdict for questions that pass. It awards credit for correctly refusing an unanswerable question or retrieving an expected source for an answerable one.

| Decision | Questions | Mean confidence | Met criterion |
| --- | ---: | ---: | ---: |
| Blocked | 16 | 0.000 | 7/16 |
| Passed | 34 | 0.671 | 17/34 |

The reported expected calibration error (ECE) of **0.256** measures the weighted gap between confidence and this combined criterion. A correct refusal receives credit even though its confidence is zero. To evaluate the confidence shown in the UI, run generation and verification, grade the answers, and report refusals separately.

## Multi-document search

The [benchmark](evaluation/results/benchmarks/multi_doc_benchmark_20260313_010259.json) compares single-pass retrieval with a strategy that can issue a second search on synthesis questions. The adaptive strategy returned six chunks on ten of the 24 questions. The standard strategy returned three.

| Metric | Standard | Adaptive |
| --- | ---: | ---: |
| Hit anywhere in the returned list | 14/24 | 15/24 |
| Hit in the first three chunks | 14/24 | 14/24 |
| Mean P@3 | 0.250 | 0.264 |
| Mean latency | 3,674 ms | 5,741 ms |

For `FA050`, the only additional hit, the first expected file appeared at rank four. Comparing the same three slots removes the difference in hit rate. The slightly higher P@3 reflects an extra expected source on a question that already had a hit.

## Reranking

In the [25-question ablation](TECHNICAL_NOTE.md), LLM reranking moved a second relevant paper into the first three results for one comparison question. Mean P@3 rose from 0.187 to 0.200. The other 24 scores stayed the same. The small sample leaves open whether selective reranking would save time without losing relevant sources.

## Domain filtering

The [ingestion code](ingest_folder.py) tags Gutenberg filenames as literary. The [query route](app/api/routes.py) restricts its initial search to technical documents. In the [15-question domain experiment](evaluation/results/domain_filter/domain_filter_benchmark_20260313_031135.json), both conditions produced mean P@3 of 0.244 and zero literary documents in the first three results. These questions showed no measurable benefit from filtering. See the [mixed-corpus analysis](evaluation/results/contamination/CONTAMINATION_FINDINGS.md) for the distinction between keyword scores and the refusal threshold.

## Latency

| Saved run | Requests | Mean reranking | Mean total |
| --- | ---: | ---: | ---: |
| [Sequential profile](evaluation/results/benchmarks/latency_profile_20260313_011053.json) | 5 | 3,504 ms | 9,665 ms |
| [Parallel scoring, cache misses](evaluation/results/benchmarks/latency_benchmark_20260313_011431.json) | 5 | 848 ms | 9,938 ms |
| [Parallel scoring, cache hits](evaluation/results/benchmarks/latency_benchmark_20260313_011431.json) | 2 | 777 ms | 4,242 ms |

Only two questions matched exactly across the two five-request runs. The scripts also grouped embedding and retrieval time differently. The [parallel implementation](app/services/reranker.py) scored candidates concurrently, but these timings cannot isolate the speedup from concurrency or caching.

## What to test next

- Grade the same generated answers for factual support and refusal behavior with the threshold enabled and disabled. Tune on a separate set of questions.
- Compare retrieval methods at a fixed cutoff and measure how many required sources each synthesis question recovers.
- Repeat identical prompts with the same model, corpus and cache state. Change one optimization at a time and report median and p95 latency.
