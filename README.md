# AI Decision Support System

Ask questions about a collection of PDFs and text files, then check the answer against the passages it cites. This retrieval-augmented generation (RAG) project also tests where document search fails and when the system should decline to answer.

[Evaluation findings](FINDINGS.md) · [Reranking study](TECHNICAL_NOTE.md) · [Streamlit UI](demo/chat_demo.py) · [API routes](app/api/routes.py)

**Stack** · Python · FastAPI · PostgreSQL with pgvector · OpenAI embeddings and chat models · Streamlit

## What the experiments show

The March 2026 evaluation used a mix of AI and robotics papers and literary texts. Each row describes a separate experiment. A source hit means at least one expected filename appeared among the first three chunks. Answer quality needs a separate review.

| Experiment | Result |
| --- | --- |
| [Retrieval](FINDINGS.md#retrieval) | 25 of 40 answerable questions had a source hit. |
| [Refusal threshold](FINDINGS.md#refusal-threshold) | The threshold blocked 7 of 10 unanswerable questions and 9 of 40 answerable ones. |
| [Multi-document search](FINDINGS.md#multi-document-search) | Both strategies found an expected source in the top three for 14 of 24 questions. |
| [LLM reranking](TECHNICAL_NOTE.md) | Reranking surfaced one additional expected source across 25 questions. Scoring took 966 ms per question on average. |

## How a question moves through the API

1. `POST /ingest` splits a PDF or text file into chunks and stores their embeddings in PostgreSQL.
2. `POST /query` combines vector similarity and keyword matches to retrieve six candidate chunks from technical documents. An LLM scores the candidates in parallel and the API keeps three.
3. A separate check compares the highest raw cosine similarity to 0.43. The API declines questions below this threshold.
4. For questions that pass, the API generates a cited answer, checks it against the passages and returns the sources, verification verdict and a confidence score.

The [streaming route](app/api/routes.py) skips the technical document filter, refusal check and verification. The [two-pass retrieval experiment](evaluation/scripts/benchmark_multi_doc.py) runs separately from both routes.

## Run locally

Use a PostgreSQL database with pgvector available and permission to enable the extension. Indexing and querying call the OpenAI API and may incur charges.

```bash
git clone https://github.com/Yassinekraiem08/rag-decision-support-system
cd rag-decision-support-system
python -m pip install -r requirements.txt
```

Set these variables in your environment or a local `.env` file. The database expects 1,536-dimensional embeddings.

```dotenv
OPENAI_API_KEY=your-key
DATABASE_URL=postgresql://user:password@localhost:5432/rag
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4.1-mini
```

Put the PDFs and text files you want to index in `docs/`. The folder importer skips ingestion if the database already contains documents.

```bash
python scripts/migrate_add_domain.py
python ingest_folder.py
uvicorn app.main:app --reload
```

Open [the local API docs](http://localhost:8000/docs) or run the UI in a second terminal from the repository root.

```bash
streamlit run demo/chat_demo.py
```

## Evaluation scripts

The [ablation planner](evaluation/pipelines/ablation_studies.py) lists configurations without measuring them. For observed reranking results, see the [25-question experiment](TECHNICAL_NOTE.md).

The evaluation uses expected filenames tied to the original corpus. Update the labels before scoring a different collection. The [findings](FINDINGS.md) explain how to interpret the scripts' historical metrics.

```bash
python evaluation/scripts/run_failure_analysis.py
python evaluation/scripts/confidence_calibration.py
python evaluation/scripts/reranker_ablation.py
python evaluation/scripts/corpus_contamination_analysis.py
python evaluation/scripts/domain_filter_benchmark.py
python evaluation/scripts/benchmark_multi_doc.py
```
