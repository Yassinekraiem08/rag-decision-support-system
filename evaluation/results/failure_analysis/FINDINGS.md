# Failure analysis · March 13, 2026

The [evaluation report](../../../FINDINGS.md) explains the [50-question run](failure_analysis_20260313_004417.json), including the separate retrieval and refusal results.

Among the 40 answerable questions, 25 had an expected source in the first three chunks. The original phrase matcher missed several explicit refusals on the ten unanswerable questions. Its failure labels cannot establish a hallucination rate.

See the [threshold analysis](../../../FINDINGS.md#refusal-threshold) for the trade-off between blocking out-of-scope questions and declining answerable ones.
