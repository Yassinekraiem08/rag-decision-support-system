# What changed when an LLM reranked six passages?

**Yassine Kraiem** · AI Decision Support System · Experiment of March 13, 2026

Across 25 answerable questions, reranking moved one additional expected paper into the first three results. That single change accounts for the entire increase in mean precision at three (P@3). Scoring the six candidates took an average of 966 ms per question.

[Per-question records](evaluation/results/ablations/reranker_ablation_20260313_030028.json) · [Ablation script](evaluation/scripts/reranker_ablation.py) · [Scoring implementation](app/services/reranker.py)

## Experiment

The baseline keeps the first three chunks from a six-chunk hybrid search. The reranker asks an LLM to rate each candidate independently on a scale of 1 to 10. It adds the rating to the search score and keeps the three highest totals. The six calls run concurrently.

The metric counts distinct expected filenames among the first three chunks and divides by three. Two passages from the same relevant paper earn one match. This measures source coverage and says little about the quality of a specific passage or the final answer.

| Condition | Expected source matches across 75 slots | Mean P@3 | Mean time per question |
| --- | ---: | ---: | ---: |
| Hybrid retrieval | 14 | 0.187 | 401 ms |
| Hybrid retrieval and LLM reranking | 15 | 0.200 | 1,366 ms |
| Best possible choice from the candidate pool | 16 | 0.213 | — |

The timing difference uses the unrounded measurements. The study records search and scoring time only.

## Which questions changed?

The ordered list of filenames changed on 13 of 25 questions. The set of distinct filenames changed on five. P@3 increased on one question, held steady on 24 and declined on none.

| Category | Questions | Baseline P@3 | Reranked P@3 |
| --- | ---: | ---: | ---: |
| Comparative analysis | 5 | 0.267 | 0.333 |
| Cross-document synthesis | 5 | 0.133 | 0.133 |
| Multi-hop reasoning | 5 | 0.133 | 0.133 |
| Specificity | 10 | 0.200 | 0.200 |

The gain came from `FA009`, a comparison of carbon pathfinding and robot path planning. The baseline returned `hrb1.pdf` and two chunks from `cntrlrbt.pdf`. The reranker brought `carbonpathfinding.pdf` into second place, covering both expected papers.

## Why the upper bound changed

The script's original oracle sorts relevant chunks first, then takes three before counting distinct filenames. Duplicate chunks can occupy every slot. For `FA011`, the pool contained four chunks from `rbt.pdf` and one from `hrb1.pdf`. Both files were expected. The recorded oracle credited only `rbt.pdf`.

For a metric that rewards distinct sources, the maximum per question is the number of distinct expected files available in the pool, capped at three. This calculation reproduces the corrected upper bound from the repository root.

```python
import json
from pathlib import Path

path = Path("evaluation/results/ablations/reranker_ablation_20260313_030028.json")
rows = json.loads(path.read_text())["per_query"]
matches = sum(
    min(3, len(set(row["pool_filenames"]) & set(row["expected_sources"])))
    for row in rows
)
print(matches, matches / (3 * len(rows)))  # 16, approximately 0.213
```

## Next experiment

The only improvement came from one of five comparison questions. Before restricting reranking to that category, test the selection rule on unseen questions against both the baseline and always-on reranking. Include the cost of classification and compare source coverage, answer quality and total latency. The current run did not measure selective reranking.
