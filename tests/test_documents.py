"""Deterministic checks for the original single-document examples."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from app.services.chunking import chunk_text
from app.services.retrieval import retrieve_top_chunks
from app.services.similarity import cosine_similarity
from app.services.vector_store import InMemoryVectorStore
from app.utils.loaders import load_text_file


class DocumentTests(TestCase):
    def test_sample_is_searchable_after_chunking(self):
        sample = Path(__file__).resolve().parents[1] / "sample_doc.txt"
        windows = chunk_text(load_text_file(sample), chunk_size=20, overlap=5)
        self.assertGreater(len(windows), 1)
        self.assertTrue(any("pgvector" in window for window in windows))
        for left, right in zip(windows, windows[1:]):
            self.assertEqual(left.split()[-5:], right.split()[:5])

    def test_exact_boundary_does_not_add_an_overlap_only_chunk(self):
        self.assertEqual(chunk_text("a b c d", 3, 2), ["a b c", "b c d"])
        self.assertEqual(chunk_text("a \t b\nc", 3, 1), ["a b c"])
        self.assertEqual(chunk_text(" \n ", 3, 1), [])

    def test_invalid_chunk_windows_cannot_loop_forever(self):
        for size, overlap in [(0, 0), (2, 2), (3, 4), (3, -1)]:
            with self.assertRaises(ValueError):
                chunk_text("one two three", size, overlap)

    def test_cosine_handles_zero_and_opposite_vectors(self):
        self.assertEqual(cosine_similarity([0, 0], [1, 2]), 0)
        self.assertEqual(cosine_similarity([1, 0], [-2, 0]), -1)

    def test_in_memory_search_matches_standalone_search(self):
        vectors = {"map": [2, 0], "novel": [0, 1], "route": [1, 0]}
        texts = ["novel", "map"]
        with patch("app.services.retrieval.generate_embedding", side_effect=vectors.__getitem__):
            ranked = retrieve_top_chunks("route", texts, top_k=1)
        with patch("app.services.vector_store.generate_embedding", side_effect=vectors.__getitem__):
            store = InMemoryVectorStore()
            store.add_chunks(texts)
            self.assertEqual(store.search("route", top_k=1), ranked)
        self.assertEqual(ranked, [("map", 1.0)])
