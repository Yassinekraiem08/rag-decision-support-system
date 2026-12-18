"""Exercise FastAPI and its guardrails without model requests or database credentials."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

# SQLAlchemy constructs the engine on import. No test connects to this URL.
with patch.dict(os.environ, DATABASE_URL="postgresql://localhost:1/unused"):
    from app.api import routes
    from app.main import app
    from app.services import embeddings, generation, pgvector_store, reranker, verifier
    from app.services.cache import TTLCache

ROUTES = ("/query", "/query/stream")
QUESTION = "What gives the robot feedback?"
CHUNKS = [
    ("The robot moves.", "robot.pdf", 0.9),
    ("Tactile sensors measure force.", "hand.pdf", 0.8),
]


def completion(content, finish="stop"):
    choice = SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)
    return SimpleNamespace(choices=[choice])


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(TestClient(app))
        self.search = self.enterContext(
            patch.object(routes, "search_chunks_in_db", return_value=CHUNKS)
        )
        self.rank = self.enterContext(patch.object(routes, "rerank_chunks", return_value=CHUNKS))
        self.generate = self.enterContext(
            patch.object(routes, "generate_answer", return_value="Touch [2][2].")
        )
        self.verify = self.enterContext(
            patch.object(
                routes,
                "verify_answer",
                return_value={"verdict": "SUPPORTED", "reason": "The second passage explains it."},
            )
        )

    def ask(self, route):
        result = self.client.post(route, json={"question": f"  {QUESTION} "})
        self.assertEqual(result.status_code, 200)
        return result

    def test_routes_use_the_same_gate_and_only_cited_references(self):
        result = self.ask("/query").json()
        self.assertEqual(result["references"], ["[2] hand.pdf"])
        self.assertEqual(result["retrieved_chunks"][1]["filename"], "hand.pdf")
        stream = self.ask("/query/stream")
        self.assertEqual(stream.text, "Touch [2][2].\n\n[2] hand.pdf")
        self.assertTrue(stream.headers["content-type"].startswith("text/plain"))
        for args in self.search.call_args_list:
            self.assertEqual(args.args, (QUESTION,))
            self.assertEqual(
                args.kwargs, {"top_k": 6, "domain_filter": "technical", "min_cosine": 0.43}
            )
        for stage in [self.search, self.rank, self.generate, self.verify]:
            self.assertEqual(stage.call_count, 2)

    def test_empty_or_long_question_stops_before_embedding(self):
        for route in ROUTES:
            for question in [" \n\t", "a" * 2049]:
                self.assertEqual(
                    self.client.post(route, json={"question": question}).status_code, 422
                )
        self.search.assert_not_called()

    def test_no_candidates_skips_all_chat_calls(self):
        self.search.return_value = []
        result = self.ask("/query").json()
        self.assertEqual(result["confidence"], 0)
        self.assertEqual(result["references"], [])
        self.assertEqual(self.ask("/query/stream").text, result["answer"])
        self.rank.assert_not_called()
        self.generate.assert_not_called()
        self.verify.assert_not_called()

    def test_unusable_citations_never_reach_verification_or_client(self):
        for answer in [
            "",
            "Hallucination",
            "[0]",
            "[1][3]",
            "[1, 2]",
            "[1][other]",
            "[1] [2",
            "[[1]]",
        ]:
            with self.subTest(answer=answer):
                self.generate.return_value = "Rejected draft " + answer
                for route in ROUTES:
                    self.assertNotIn("Rejected draft", self.ask(route).text)
        self.verify.assert_not_called()

    def test_failed_verification_does_not_leak_the_draft(self):
        for verdict in ("UNSUPPORTED", "PARTIALLY_SUPPORTED"):
            self.verify.return_value = {"verdict": verdict, "reason": "Touch lacked support."}
            result = self.ask("/query").json()
            self.assertEqual(result["verification"]["verdict"], verdict)
            self.assertEqual(result["confidence"], 0)
            self.assertNotIn("Touch", str(result))
            self.assertEqual(self.ask("/query/stream").text, result["answer"])

    def test_bad_uploads_do_not_overwrite_sources(self):
        with patch.object(routes, "store_document_chunks") as store:
            for name, content in [
                ("a.txt", b"  "),
                ("a.txt", b"\xff"),
                ("a.pdf", b"bad"),
                ("a.xls", b"x"),
            ]:
                result = self.client.post("/ingest", files={"file": (name, content)})
                self.assertEqual(result.status_code, 400)
            store.assert_not_called()
            result = self.client.post("/ingest", files={"file": ("PG123.TXT", b"classic")})
            self.assertEqual(result.status_code, 200)
            store.assert_called_once_with("PG123.TXT", ["classic"], domain="literary")


class ServiceTests(unittest.TestCase):
    def test_gate_runs_before_lexical_scoring(self):
        rows = [
            ("robot " * 100, "weak.pdf", 0.58),
            ("robot", "ok.pdf", 0.56),
            ("robot", "bad.pdf", float("nan")),
        ]
        with patch.object(pgvector_store, "_nearest", return_value=rows):
            result = pgvector_store.search_chunks_in_db("robot", min_cosine=0.43, min_score=0.5)
        self.assertEqual([row[1] for row in result], ["ok.pdf"])

    def test_invalid_or_truncated_verdict_fails_closed(self):
        with patch.object(verifier, "get_client") as client:
            call = client.return_value.chat.completions.create
            call.side_effect = [
                completion("bad JSON"),
                completion('{"verdict":"SUPPORTED","reason":1}'),
                completion('{"verdict":"SUPPORTED","reason":"ok"}', "length"),
                RuntimeError("secret"),
            ]
            for _ in range(4):
                result = verifier.verify_answer(QUESTION, "Force [2]", CHUNKS)
                self.assertEqual(result["verdict"], "UNSUPPORTED")
                self.assertNotIn("secret", result["reason"])

    def test_truncated_answer_is_withheld(self):
        with patch.object(generation, "get_client") as client:
            client.return_value.chat.completions.create.return_value = completion(
                "Force [2]", "length"
            )
            self.assertEqual(generation.generate_answer(QUESTION, CHUNKS), "")

    def test_reranker_handles_empty_and_invalid_scores(self):
        self.assertEqual(reranker.rerank_chunks(QUESTION, []), [])
        with patch.object(reranker, "get_client") as client:
            client.return_value.chat.completions.create.side_effect = [
                completion("nan"),
                completion("99"),
            ]
            self.assertEqual(reranker.rerank_chunks(QUESTION, CHUNKS), CHUNKS)

    def test_embedding_cache_respects_model_and_bypass(self):
        with (
            patch.object(embeddings, "get_client") as client,
            patch.object(embeddings, "embedding_cache", TTLCache()),
            patch.dict(os.environ, EMBEDDING_MODEL="first"),
        ):
            embed = client.return_value.embeddings.create
            embed.return_value.data = [SimpleNamespace(index=0, embedding=[1])]
            for _ in range(2):
                self.assertEqual(embeddings.generate_embedding("x"), [1])
            embed.assert_called_once()
            embeddings.generate_embedding("x", use_cache=False)
            os.environ["EMBEDDING_MODEL"] = "second"
            embeddings.generate_embedding("x")
            self.assertEqual(embed.call_count, 3)

    def test_embedding_positions_are_validated(self):
        with patch.object(embeddings, "get_client") as client:
            response = client.return_value.embeddings.create.return_value
            response.data = [SimpleNamespace(index=i, embedding=[i]) for i in (1, 0)]
            self.assertEqual(
                embeddings.generate_embeddings(["a", "b"], use_cache=False), [[0], [1]]
            )
            response.data.pop()
            with self.assertRaises(ValueError):
                embeddings.generate_embeddings(["a", "b"], use_cache=False)


class BenchmarkTests(unittest.TestCase):
    def test_elapsed_time_is_not_used_to_guess_cache_hits(self):
        from evaluation.scripts import benchmark_latency as timing

        with (
            patch.object(timing, "perf_counter", side_effect=[1.0, 1.001, 2.0, 2.333]),
            patch.object(timing, "query_rag") as handler,
        ):
            handler.return_value.references = []
            handler.return_value.verification.verdict = "UNSUPPORTED"
            report = timing.run_pass(["question A", "question B"])
        self.assertEqual(report["answered"], 0)
        self.assertEqual(handler.call_count, 2)
        self.assertAlmostEqual(report["median_ms"], 167.0)
        for row in report["results"]:
            self.assertNotIn("cache_hit", row)
