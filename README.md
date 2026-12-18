# Margin · Search research papers with citations

[Ask a question](https://margin-papers.vercel.app/) · [Browse 12 papers](https://margin-papers.vercel.app/#papers) · [Inspect the 48 questions](https://margin-papers.vercel.app/#evaluation) · [Run locally](#run-locally)

Finding the right paper was the easy part. On 36 answerable questions, both search methods put the right paper first every time. The best-ranked passage came from a labeled page only 26 times. I built Margin so you can see that gap and check each answer against the original PDF.

[![Margin shows three robot platforms, numbered citations and the highlighted page from the RACAS paper](web/docs/margin.webp)](https://margin-papers.vercel.app/)

## Try it

Ask **What was the underwater robot used in the RACAS experiments called?** Click the citation to see the vehicle in Figure 2. Then try **Outside the collection** to see when the system declines to answer.

- **Search only** ranks passages without calling a model. Each result opens the page with the passage highlighted.
- **Ask AI** sends the question and retrieved text to NVIDIA via Vercel AI Gateway. Use public information only. Inputs may be logged. The model selects excerpt IDs, and the server inserts the source text. This prevents invented quotations. A real excerpt can still be misinterpreted.
- **Worked examples** pair prepared answers with retrieved passages. They stay usable if the free model is unavailable. The [gateway client](web/lib/model.ts) checks both token prices before each attempt and has no paid fallback. A malformed answer gets one retry. If only the source selection passes, the reader shows the original excerpt. A refusal is final.

## Does the right page surface?

The [indexer](web/scripts/build-index.mjs) extracts 879 passages from 147 pages of [12 papers](web/lib/papers.json) on AI and robotics. Each passage stays on one page and retains the positions of its lines. The [ranker](web/lib/search.ts) starts with BM25, adds title and phrase matches, weights query coverage and takes at most one passage per page.

I compared both methods on the same [synthetic questions](evaluation/datasets/paper_search.json). Each paper has three answerable questions. The 12 negatives include six questions about missing details in related topics and six outside the collection.

| Check | Plain BM25 | Margin |
| --- | ---: | ---: |
| Expected paper first | 36/36 | 36/36 |
| Labeled page first | 26/36 | 26/36 |
| Labeled page in the first three results | 30/36 | 31/36 |
| Labeled page in the first three and allowed through the gate | 28/36 | 29/36 |
| Unsupported questions blocked | 8/12 | 8/12 |
| Answerable questions blocked by mistake | 2/36 | 2/36 |

The extra ranking rules recovered one more labeled page overall. The gate checks term coverage and how distinctive the matches are. It let four unsupported questions through, including one about the age of workshop participants. Passing the gate only permits generation. The model can still decline.

These are single-document retrieval results. The labels can miss alternative pages, and the sample is too small to claim a general improvement. [Every row](web/lib/results.json) includes the returned passage IDs and gate decision. The evaluation stops before generation, so it cannot establish answer accuracy.

## Python API

The public site runs a fixed collection in Next.js and TypeScript. The [FastAPI service](app/api/routes.py) supports your own PDFs and text files with PostgreSQL, pgvector and OpenAI. It runs separately. The [March 2026 study](FINDINGS.md) and [reranking experiment](TECHNICAL_NOTE.md) cover an earlier version of this pipeline on different data.

1. Ingestion embeds chunks before replacing a document in one transaction. A failed replacement leaves the previous version intact.
2. Both query routes search technical documents. Each candidate must reach 0.43 raw cosine similarity before any keyword boost. The service reranks up to six candidates in parallel and keeps three.
3. An answer needs valid passage numbers and a supported verdict from the verifier. The streaming route buffers the draft until verification finishes. Confidence is a heuristic.

## Run locally

For the demo, use Node.js 24 from a full checkout. The first build renders page previews. Search, the examples and the [evaluation replay](web/scripts/evaluate.mjs) need no API key. Live generation requires a Vercel identity and an available zero-price model.

```bash
cd web
npm ci
npm test
npm run evaluate -- --check
npm run dev
```

For the API, start from the repository root with Python 3.12. The tests use simulated provider responses. Set `RAG_TEST_DATABASE_URL` to a disposable PostgreSQL database with pgvector to run the four [database tests](tests/test_postgres.py) locally. [CI](.github/workflows/evaluation.yml) runs them automatically.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

To use the API, set `OPENAI_API_KEY` and `DATABASE_URL` in a local `.env` file. Use a fresh PostgreSQL database with permission to enable pgvector. The default embedding model is `text-embedding-3-small` with 1,536 dimensions. Indexing and querying send content to OpenAI and may incur charges.

```bash
python scripts/migrate_add_domain.py
python -m uvicorn app.main:app --reload
```

In a second terminal, try the [sample document](sample_doc.txt) or open [Swagger UI](http://127.0.0.1:8000/docs).

```bash
curl -fsS -F 'file=@sample_doc.txt' http://127.0.0.1:8000/ingest
curl -fsS http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"Why does a retrieval system split documents into chunks?"}'
```
