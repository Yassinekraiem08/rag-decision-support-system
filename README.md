# When should a document assistant say “I don’t know”?

I built a retrieval-augmented question answering system for PDFs and text files. A similarity threshold lets it decline questions when the evidence looks weak. In a 50-question test, that threshold blocked seven questions the collection couldn’t answer. It also blocked nine that it could.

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

Use a fresh PostgreSQL database with pgvector available and permission to enable the extension. Indexing and querying send content to the OpenAI API and may incur charges. The short example below uses just one [sample document](sample_doc.txt).

```bash
git clone https://github.com/Yassinekraiem08/rag-decision-support-system
cd rag-decision-support-system
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set these variables in your environment or a local `.env` file. The database expects 1,536-dimensional embeddings.

```dotenv
OPENAI_API_KEY=your-key
DATABASE_URL=postgresql://user:password@localhost:5432/rag
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4.1-mini
```

Create the tables and start the API. Avoid `init_db.py` on an existing database because it drops tables.

```bash
python scripts/migrate_add_domain.py
python -m uvicorn app.main:app --reload
```

In another terminal, run these commands from the repository root.

```bash
curl -fsS -F 'file=@sample_doc.txt' http://127.0.0.1:8000/ingest
curl -fsS http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"Why does a retrieval system split documents into chunks?"}'
```

Compare the answer with `retrieved_chunks` and check whether the cited text supports it. You can also open the [API docs](http://127.0.0.1:8000/docs) or run `.venv/bin/streamlit run demo/chat_demo.py`.

For the full collection, use a separate empty database, run the migration and then run `python ingest_folder.py`. The [importer](ingest_folder.py) skips the folder if the database already has documents.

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
